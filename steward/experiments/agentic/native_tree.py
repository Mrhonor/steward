"""Content-addressed Git and worktree snapshots. Never check out agent output on the host."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess
import threading
import zlib

from link96 import load
from research_workspace import _check

MAX = 96 * 1024 * 1024
WIRE = 2 * MAX
INIT = """set -e
mkdir /tmp/empty
git init -q --template=/tmp/empty -b main
mkdir -p .git/info
printf 'scratch/\\nevidence/\\n.branches/\\n__pycache__/\\n' >> .git/info/exclude
git add --all
git commit -qm 'Public parent'
git rev-parse HEAD
"""


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(data):
    return sha(packed(data))


def config():
    host = os.environ.get("RSI_NATIVE_HOST", "")
    image = os.environ.get("RSI_NATIVE_IMAGE", "")
    if host and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,100}", host):
        raise ValueError("Invalid SSH alias")
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
        raise ValueError("A pinned native development image digest is required")
    return host, image


def command(resident=False):
    host, image = config()
    args = ["docker", "--config", "/dev/null", "run", "--rm", "--pull=never", "-i",
            "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--pids-limit=96", "--memory=768m", "--memory-swap=768m", "--cpus=2",
            "--ulimit", "nofile=256:256", "--ulimit", "fsize=134217728:134217728",
            "--user=65534:65534", "--ipc=private", "--ulimit", "core=0:0",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=96m,mode=1777",
            "--tmpfs", "/work:rw,nosuid,nodev,size=192m,mode=700,uid=65534,gid=65534", image]
    if resident:
        args[-1:] = ["--init", "--label=steward.role=resident-evolver", "--entrypoint",
                     "/opt/runtime/bin/python", image, "-I", "-u", "/opt/resident_guest.py"]
    if host:
        return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ForwardAgent=no",
                "-o", "ClearAllForwardings=yes", host, shlex.join(args)]
    return args


def name_ok(name):
    # Keys never become host paths. Check canonical POSIX names before rehydrating a box.
    if (not isinstance(name, str) or not 0 < len(name) <= 512 or "\\" in name or
            not name.isprintable() or any(x in ("", ".", "..") for x in name.split("/"))):
        raise ValueError("Invalid worktree name")
    return name


def check(tree):
    if len(tree) > 4096:
        raise ValueError("Too many files")
    size = 0
    for name, (mode, raw) in tree.items():
        name_ok(name)
        if type(mode) is not int or mode not in (0, 1) or not isinstance(raw, bytes):
            raise ValueError("Invalid snapshot")
        size += len(raw)
    if size > MAX:
        raise ValueError("Oversized worktree")


def run(tree, cmd):
    """The remote command is fixed. Only the disposable box decodes model-authored input."""
    check(tree)
    if not isinstance(cmd, str) or len(cmd.encode()) > 100000 or "\0" in cmd:
        raise ValueError("Invalid shell command")
    payload = dict(cmd=cmd, files={k: [mode, base64.b64encode(raw).decode()]
                                   for k, (mode, raw) in tree.items()})
    blob = zlib.compress(packed(payload), 2)
    with subprocess.Popen(command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          shell=False) as proc:
        timer = threading.Timer(160, proc.kill)
        timer.start()
        try:
            proc.stdin.write(blob)
            proc.stdin.close()
            data = proc.stdout.read(WIRE + 1)
            if len(data) > WIRE:
                proc.kill()
                raise ValueError("Oversized box response")
            if proc.wait():
                raise RuntimeError("Isolated Git worker unavailable. Previous snapshot retained.")
        finally:
            timer.cancel()
    decoder = zlib.decompressobj()
    raw = decoder.decompress(data, WIRE + 1)
    if not decoder.eof or decoder.unused_data or len(raw) > WIRE:
        raise ValueError("Incomplete or oversized box response")
    reply = json.loads(raw)
    if reply.get("error"):
        raise ValueError(str(reply["error"])[:180])
    if (type(reply["code"]) is not int or type(reply["truncated"]) is not bool
            or not isinstance(reply["stdout"], str) or len(reply["stdout"]) > 512000):
        raise ValueError("Malformed output")
    after = dict(tree)
    for name in reply.pop("deleted"):
        del after[name_ok(name)]
    for name, (mode, body) in reply.pop("writes").items():
        after[name_ok(name)] = (mode, base64.b64decode(body, validate=True))
    check(after)
    return after, {k: reply[k] for k in ("code", "stdout", "truncated")}


class Store:
    """Host-only immutable objects. A tree has no authority to select any path on the controller."""

    _publish = threading.Lock()

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)
        _check(self.root, directory=True)

    def put(self, raw):
        key = sha(raw)
        path = self.root / key
        if not path.exists():
            temp = self.root / (secrets.token_hex(12) + ".tmp")
            try:
                temp.write_bytes(zlib.compress(raw, 2))
                # Helpers can generate identical blobs and tree manifests. Never
                # replace a published object that another helper might be reading.
                with self._publish:
                    if not path.exists():
                        try:
                            temp.rename(path)
                            return key
                        except OSError:
                            if not path.exists():
                                raise
                self.get(key)  # validate the winner before accepting its digest
            finally:
                temp.unlink(missing_ok=True)
        return key

    def get(self, key):
        if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("Invalid blob key")
        path = self.root / key
        _check(path)
        data = zlib.decompress(path.read_bytes())
        if sha(data) != key:
            raise ValueError("Snapshot checksum mismatch")
        return data

    def freeze(self, tree):
        check(tree)
        return self.put(packed({name: [mode, self.put(raw)] for name, (mode, raw) in tree.items()}))

    def restore(self, ref):
        result = {name: (mode, self.get(key)) for name, (mode, key) in json.loads(self.get(ref)).items()}
        check(result)
        return result


def replay(root, index):
    """Run one shell command on its exact prior snapshot. Does not update the notebook or candidate."""
    root = Path(root)
    entry = load(root / f"{index:05d}.json")
    if entry.get("resident"):
        from native_resident import replay_session
        return replay_session(root, index)
    if entry["tool"] != "exec_command" or entry["image"] != config()[1] or entry.get("error"):
        raise ValueError("Requires a completed shell receipt and original image")
    store = Store(root / "objects")
    if not any(r.get("receipt") == digest(entry) and r["key"] == entry["key"]
               for r in load(root.parent / "log.json")):
        raise ValueError("Unbound receipt")
    before, expected = store.restore(entry["input"]), store.restore(entry["after"])
    current, result = run(before, entry["args"]["cmd"])
    changed = {name for name in expected.keys() | current.keys() if expected.get(name) != current.get(name)}
    return dict(stdout_match=result == entry["output"], tree_match=not changed,
                source_match=not any(not n.startswith((".git/", ".branches/")) for n in changed),
                differences=sorted(changed)[:40], output=result)


if __name__ == "__main__":
    import sys

    print(json.dumps(replay(sys.argv[1], int(sys.argv[2])), ensure_ascii=True))
