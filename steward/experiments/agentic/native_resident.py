"""One attached, private CPU container per research draft or parallel helper."""

from __future__ import annotations

import atexit
import base64
import json
import os
from pathlib import Path
import re
import secrets
import struct
import subprocess
import threading
import time
import zlib

from link96 import load
import native_tree as box


def enabled():
    mode = os.getenv("RSI_NATIVE_RUNTIME", "disposable")
    if mode not in ("disposable", "resident"):
        raise ValueError("Select disposable or resident for RSI_NATIVE_RUNTIME")
    return mode == "resident"


def valid(request):
    op, cmd, name = (request[k] for k in ("op", "cmd", "name"))
    if (op not in ("start", "stop", "list", "status", "logs", "wait", "shell", "checkpoint")
            or not isinstance(cmd, str) or len(cmd.encode()) > 100000 or "\0" in cmd
            or bool(cmd.strip()) != (op in ("shell", "start"))
            or not isinstance(name, str)
            or (name != "" if op in ("shell", "list", "checkpoint")
                else not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,39}", name))):
        raise ValueError("Use a simple job name. Only start and shell accept a nonempty command")
    return request


def unpack(data):
    decoder = zlib.decompressobj()
    body = decoder.decompress(data, box.WIRE + 1)
    if not decoder.eof or decoder.unused_data or len(body) > box.WIRE:
        raise ValueError("Invalid response frame")
    return json.loads(body)


def apply_delta(tree, patch):
    updated = dict(tree)
    for name in patch["deleted"]:
        del updated[box.name_ok(name)]
    for name, (mode, data) in patch["writes"].items():
        updated[box.name_ok(name)] = (mode, base64.b64decode(data, validate=True))
    box.check(updated)
    return updated


def _jobs(entries):
    if not isinstance(entries, list) or len(entries) > 16:
        raise ValueError("Invalid job table")
    known = set()
    for item in entries:
        if (not isinstance(item, dict) or set(item) != {"name", "age_s", "state", "exit_code"}
                or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,39}", item["name"])
                or item["name"] in known or not 0 <= item["age_s"] <= 1e8
                or not ((item["state"] == "running" and item["exit_code"] is None)
                        or (item["state"] == "exited" and type(item["exit_code"]) is int))):
            raise ValueError("Malformed job receipt")
        known.add(item["name"])
    return entries


_lock = threading.Lock()
_active = set()


def close_all():
    with _lock:
        sessions = list(_active)
    for session in sessions:
        session.close()


atexit.register(close_all)


class Session:
    """The SSH/Docker argv is constant. Credentials and model shell text stay out of it."""

    def __init__(self):
        self.proc = None
        self.tree = {}
        self.jobs = []
        self.sequence = 0
        self.identity = secrets.token_hex(16)

    def close(self):
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()
        with _lock:
            _active.discard(self)
        self.tree, self.jobs = {}, []

    def _exchange(self, payload):
        raw = zlib.compress(box.packed(payload), 2)
        if len(raw) > box.WIRE:
            raise ValueError("Oversized request frame")
        if self.proc is None:
            if self.sequence != 1:
                raise RuntimeError("Closed resident session")
            self.proc = subprocess.Popen(box.command(resident=True), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, shell=False)
            with _lock:
                _active.add(self)
        proc = self.proc
        timer = threading.Timer(155, proc.kill)
        timer.start()
        try:
            proc.stdin.write(struct.pack(">I", len(raw)) + raw)
            proc.stdin.flush()
            header = proc.stdout.read(4)
            if len(header) != 4:
                raise RuntimeError("Lost resident session")
            size, = struct.unpack(">I", header)
            if size > box.WIRE:
                raise ValueError("Oversized resident response")
            data = proc.stdout.read(size)
            if len(data) != size:
                raise RuntimeError("Interrupted resident response")
            return unpack(data)
        finally:
            timer.cancel()

    def run(self, tree, request):
        from native_repo import sources
        box.check(tree)
        valid(request)
        changed = {k: v for k, v in tree.items() if self.tree.get(k) != v}
        if self.sequence and (self.tree.keys() - tree.keys() or
                              any(not k.startswith(("evidence/", "scratch/helpers/")) for k in changed)):
            raise ValueError("Resident worktree does not match the controller checkpoint")
        files = {k: [mode, base64.b64encode(data).decode()] for k, (mode, data) in changed.items()}
        self.sequence += 1
        try:
            response = self._exchange(dict(request, seq=self.sequence, files=files))
            if response.get("seq") != self.sequence:
                raise ValueError("Unverified response or invalid workspace")
            observed = apply_delta(tree, response["pre"])
            after = apply_delta(observed, response["post"])
            # Services may write tests and scratch artifacts. A change outside a recorded
            # command cannot silently become the next policy, even between research phases.
            if sources(tree) != sources(observed):
                raise ValueError("Background source drift. Restoring last verified snapshot")
            if any({k: v for k, v in x.items() if k.startswith("evidence/")} !=
                   {k: v for k, v in tree.items() if k.startswith("evidence/")} for x in (observed, after)):
                raise ValueError("Public evidence changed in guest")
            result = response["result"]
            if (type(result["code"]) is not int or type(result["truncated"]) is not bool or
                    not isinstance(result["stdout"], str) or len(result["stdout"]) > 512000):
                raise ValueError("Invalid shell result")
            self.jobs = _jobs(response["jobs"])
            self.tree = after
            return observed, after, {k: result[k] for k in ("code", "stdout", "truncated")}
        except BaseException:
            self.close()
            raise


def replay_session(root: Path, index):
    """Start a separate box. Recreate process history before comparing the requested step."""
    target = load(root / f"{index:05d}.json")
    if target["image"] != box.config()[1] or target.get("error"):
        raise ValueError("Replay needs the pinned image and a completed action")
    helper = (root / "helper.json").exists()
    journal = load(root / "log.json" if helper else root.parent / "log.json")
    bound = {r["key"]: r["receipt"] for r in journal if "receipt" in r}
    store = box.Store((root.parent if helper else root) / "objects")
    session = Session()
    steps = []
    identity = target["resident"]
    try:
        for i in range(index + 1):
            entry = load(root / f"{i:05d}.json")
            if entry.get("resident") != identity:
                continue
            if (entry["image"] != target["image"] or bound.get(entry["key"]) != box.digest(entry)
                    or entry.get("sequence") != len(steps) + 1):
                raise ValueError("Unverified prior session action")
            before = store.restore(entry["input"])
            if steps:
                # Do not overwrite newly generated scratch data. Replay only the original host imports.
                origin = store.restore(entry["before"])
                updated = {k: v for k, v in before.items() if origin.get(k) != v}
                before = {**session.tree, **updated}
            _, actual, result = session.run(before, entry["request"])
            expected = store.restore(entry["after"])
            changes = {k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k)}
            same_jobs = lambda rows: [(r["name"], r["state"], r["exit_code"]) for r in rows]
            steps.append(dict(index=i, stdout_match=result == entry["output"], tree_match=not changes,
                              jobs_match=same_jobs(session.jobs) == same_jobs(entry["jobs"]),
                              source_match=not any(not k.startswith((".git/", ".branches/")) for k in changes),
                              differences=sorted(changes)[:40]))
        if not steps or steps[-1]["index"] != index:
            raise ValueError("Incomplete resident trace")
        return dict(**steps[-1], steps=steps, output=result, scored=False)
    finally:
        session.close()
