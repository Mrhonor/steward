"""Boundary between an agent-owned Git tree and a controller-owned, validated robot payload."""

from __future__ import annotations

import base64
from pathlib import Path
import tempfile
import time
import zlib

import actors96 as actors
from baseline96 import policysha
from link96 import load, save
import native_tree as box
from research_diagnostic import _project
from research_policy import decode, encode, source
from research_workspace import _SCRATCH, _check, _META, TOOL_CONFIG


def _policy(k):
    return "rsi_policy/" + k + ".txt"


def seed(lab):
    # Never clone the repository, its history, worktree links or git config.
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve() / "public"
        _project(source(), work, decode(lab.previous["robot"]))
        data = {p.relative_to(work).as_posix(): (0, p.read_bytes())
                for p in work.rglob("*") if p.is_file() and p.name != _META}
    data.update({_policy(k): (0, lab.previous[k].encode()) for k in actors._CORE_FILES})
    for name in lab.ws.list("scratch"):
        data[name] = (0, (lab.ws.root / name).read_bytes())
    return data


def sources(tree):
    # All support files in the projection are protected, including generated FK readers.
    return {name: body for name, body in tree.items() if not name.startswith(
        (".git/", ".branches/", "scratch/", "tests/", "evidence/"))}


class Repository:
    def __init__(self, lab, spec):
        self.lab = lab
        self.resident = spec.get("runtime") == "resident"
        self.session = None
        self.root = lab.root / "native"
        self.store = box.Store(self.root / "objects")
        initial = seed(lab)
        self.base = sources(initial)
        self.binding = dict(spec=spec, parent=policysha(lab.parent), previous=policysha(lab.previous),
                            public=self.store.freeze(self.base), round=lab.n, attempt=lab.attempt,
                            data=box.digest(lab.evidence))
        path = self.root / "seed.json"
        if path.exists():
            state = load(path)
            if state["binding"] != self.binding:
                raise ValueError("Different native research inputs")
        else:
            if lab.log or list(self.root.glob("[0-9]*.json")):
                raise ValueError("Cannot attach native development to another notebook")
            tree, result = box.run(initial, box.INIT)
            if result["code"] or not tree.get(".git/HEAD") or sources(tree) != self.base:
                raise RuntimeError("Could not initialize the isolated Git repository")
            self.evidence(tree)
            state = save(path, dict(binding=self.binding, before=self.store.freeze(initial),
                                    cmd=box.INIT, output=result, head=self.store.freeze(tree)))
        self.head, self.last = state["head"], box.digest(state)
        self.count = 0
        for row in lab.log:
            if row["op"] in ("exec_command", "lab_process", "resident_checkpoint"):
                entry = self.entry(self.count)
                if (entry["previous"] != self.last or entry["before"] != self.head
                        or entry["key"] != row["key"] or box.digest(entry) != row["receipt"]):
                    raise ValueError("Broken shell receipt chain")
                self.advance(entry)
        self.store.restore(self.head)

    def evidence(self, tree):
        # Only materialized public exports enter the box. Never trust a Git copy as evidence.
        for name in self.lab.ws.list("evidence"):
            p = self.lab.ws.root / name
            _check(p)
            tree[name] = (0, p.read_bytes())
        return tree

    def entry(self, n):
        return load(self.root / f"{n:05d}.json")

    def advance(self, entry):
        self.head = entry["after"]
        self.last = box.digest(entry)
        self.count += 1

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def command(self, cmd, row, owner, *, request=None, incoming=None):
        path = self.root / f"{self.count:05d}.json"
        intent = dict(key=row["key"], previous=self.last, before=self.head, owner=owner,
                      args=dict(cmd=cmd), image=box.config()[1], tool=row["op"])
        if self.resident:
            intent["request"] = request or dict(op="shell", cmd=cmd, name="")
            intent["incoming"] = incoming
        elif request is not None or incoming is not None:
            raise ValueError("A resident session is required")
        if path.exists():
            entry = load(path)
            if any(entry.get(k) != v for k, v in intent.items()):
                raise RuntimeError("Conflicting shell receipt")
        else:
            before = self.evidence(self.store.restore(self.head))
            if incoming:
                incoming_files = self.store.restore(incoming)
                if any(not k.startswith("scratch/helpers/") or k in before for k in incoming_files):
                    raise ValueError("Helper delivery conflict")
                before.update(incoming_files)
            actual = self.store.freeze(before)
            try:
                if self.resident:
                    from native_resident import Session
                    if self.session is None:
                        self.session = Session()
                    intent.update(resident=self.session.identity, sequence=self.session.sequence + 1,
                                  started=time.time())
                    observed, after, result = self.session.run(before, intent["request"])
                    intent.update(jobs=self.session.jobs, observed=self.store.freeze(observed), ended=time.time())
                else:
                    after, result = box.run(before, cmd)
                if row["phase"] == "investigate" and sources(after) != self.base:
                    raise ValueError("Investigation can edit only scratch, tests or private Git branches")
                if any(after.get(k) != v for k, v in before.items() if k.startswith("evidence/")) or any(
                    k.startswith("evidence/") and k not in before for k in after
                ):
                    raise ValueError("Do not modify public evidence")
                ref = self.store.freeze(after)
            except (ValueError, TypeError, KeyError, OSError, RuntimeError, zlib.error) as exc:
                self.close()
                result = dict(code=-1, stdout=str(exc)[:320] if isinstance(exc, ValueError)
                              else "Isolated command failed", truncated=False)
                if self.resident:
                    result["stdout"] += ". Session closed. Restored last checkpoint. Restart required jobs."
                ref = self.head
                intent["error"] = True
            entry = save(path, dict(intent, input=actual, after=ref, output=result))
        row.update(receipt=box.digest(entry), command=self.count)
        self.advance(entry)
        result = entry["output"].copy()
        if self.resident and "jobs" in entry:
            result["jobs"] = entry["jobs"]
            result["fresh_session"] = entry["sequence"] == 1
        if result["code"]:
            row["error"] = True
        return result

    def candidate(self):
        tree = sources(self.store.restore(self.head))
        if missing := self.base.keys() - tree.keys():
            raise ValueError(f"Missing required source {min(missing)}")
        policy = {}
        for k in actors._CORE_FILES:
            policy[k] = tree.pop(_policy(k))[1].decode("utf8")
        delta = decode(self.lab.previous["robot"])
        for name, (mode, raw) in tree.items():
            if (mode, raw) == self.base.get(name):
                continue
            if mode or (name not in self.lab.ws._parent and name != TOOL_CONFIG
                        and not name.startswith("src/steward/ego/")):
                raise ValueError("Only robot sources and policy are exported. Put tests in tests/ or scratch/.")
            if name not in self.lab.ws._parent and name in self.base:
                raise ValueError("Protected support file changed")
            text = raw.decode("utf8")
            if self.lab.ws._base.get(name) == text:
                delta.pop(name, None)
            else:
                delta[name] = text
        # encode includes the runtime guards, size and syntax gates. No Git or candidate
        # executable, .pth, hook, config, branch, scratch file or test is run by the host.
        actors.validate_lite(policy)
        return dict(policy, robot=encode(delta))

    def script(self, name):
        if not _SCRATCH.fullmatch(name) or not name.endswith(".py"):
            raise ValueError("Expected a scratch/*.py script")
        raw = self.store.restore(self.head)[name][1]
        if len(raw) > 32000:
            raise ValueError("Diagnostic exceeds 32000 bytes")
        self.lab.ws.write(name, raw.decode("utf8"))

    def view(self, name):
        tree = self.store.restore(self.head)
        body = tree[name][1]
        if not name.endswith(".png") or len(body) > 4 * 1024 * 1024 or not body.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Expected a bounded PNG")
        return "data:image/png;base64," + base64.b64encode(body).decode()
