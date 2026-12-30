"""Lives exclusively inside a network-disabled Docker container. No host directory or socket."""

import base64
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
import zlib

# Isolated mode keeps /work and PYTHONPATH out of the supervisor's import path.
spec = importlib.util.spec_from_file_location("_box", "/opt/native_box.py")
box = importlib.util.module_from_spec(spec)
spec.loader.exec_module(box)
ROOT = box.ROOT
JOBS = {}
BASH = ["/bin/bash", "--noprofile", "--norc", "-c"]
SETUP = "if [[ -f /work/scratch/env.sh ]]; then source /work/scratch/env.sh || exit 125; fi\n"


def output(file, tail=False):
    size = os.fstat(file.fileno()).st_size
    start = max(0, size - 512000) if tail else 0
    return dict(stdout=os.pread(file.fileno(), 512000, start).decode("utf8", "replace"),
                truncated=size > 512000)


def group_stop(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=2)
    except ProcessLookupError:
        proc.poll()


def launch(cmd, file):
    return subprocess.Popen([*BASH, SETUP + cmd], stdin=subprocess.DEVNULL, stdout=file,
                            stderr=subprocess.STDOUT, cwd=ROOT, close_fds=True, start_new_session=True)


def report(name):
    proc, _, start = JOBS[name]
    status = proc.poll()
    return dict(name=name, state="running" if status is None else "exited", exit_code=status,
                age_s=round(time.monotonic() - start, 2))


def execute(op, cmd, name):
    if op == "shell":
        with tempfile.TemporaryFile() as f:
            proc = launch(cmd, f)
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                group_stop(proc)
                raise ValueError("Foreground timeout")
            return dict(code=proc.returncode, **output(f))
    if op in ("list", "checkpoint"):
        return dict(code=0, stdout="", truncated=False)
    if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,39}", name):
        raise ValueError("Invalid job name")
    if op == "start":
        if name in JOBS:
            if JOBS[name][0].poll() is None:
                return dict(code=1, stdout="Job already running", truncated=False)
            JOBS.pop(name)[1].close()
        if len(JOBS) >= 16:
            retired = next((k for k, v in JOBS.items() if v[0].poll() is not None), None)
            if retired:
                JOBS.pop(retired)[1].close()
        if sum(v[0].poll() is None for v in JOBS.values()) >= 8:
            return dict(code=1, stdout="Eight active jobs", truncated=False)
        f = tempfile.TemporaryFile()
        JOBS[name] = (launch(cmd, f), f, time.monotonic())
    if name not in JOBS:
        return dict(code=1, stdout="Unknown job in this session", truncated=False)
    proc, f, _ = JOBS[name]
    if op == "stop":
        group_stop(proc)
    elif op == "wait":
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass
    return dict(code=0, **(output(f, tail=True) if op in ("logs", "wait", "stop")
                           else dict(stdout="", truncated=False)))


def install(files):
    for name, (mode, raw) in files.items():
        path = ROOT / name
        if name.startswith("/") or ".." in path.parts:
            raise ValueError("Invalid path")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(base64.b64decode(raw, validate=True))
        os.chmod(f.name, 0o700 if mode else 0o600)
        os.replace(f.name, path)
    (ROOT / "scratch").mkdir(exist_ok=True)


def changes(before, after):
    return dict(deleted=sorted(before.keys() - after.keys()),
                writes={k: v for k, v in after.items() if before.get(k) != v})


def receive():
    header = sys.stdin.buffer.read(4)
    if not header:
        return None
    size, = struct.unpack(">I", header)
    if size > 2 * box.LIMIT:
        raise ValueError("Oversized request")
    return json.loads(zlib.decompress(sys.stdin.buffer.read(size)))


def send(reply):
    data = zlib.compress(json.dumps(reply, ensure_ascii=False).encode(), 2)
    sys.stdout.buffer.write(struct.pack(">I", len(data)) + data)
    sys.stdout.buffer.flush()


def main():
    # PID 1 is docker-init. Even a disconnected shell cannot keep this container alive indefinitely.
    signal.signal(signal.SIGALRM, lambda *_: os._exit(124))
    previous = {}
    while True:
        signal.alarm(3600)
        data = receive()
        if not data or data["op"] == "close":
            return
        signal.alarm(120)
        install(data["files"])
        previous.update(data["files"])
        start = box.contents()
        result = execute(data["op"], data["cmd"], data["name"])
        end = box.contents()
        send(dict(seq=data["seq"], pre=changes(previous, start), post=changes(start, end),
                  jobs=[report(k) for k in sorted(JOBS)], result=result))
        previous = end


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError, KeyError):
        send(dict(error="Resident job timed out or produced an invalid worktree"))
