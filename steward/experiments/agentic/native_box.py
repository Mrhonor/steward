"""Entrypoint in a disposable CPU-only container. Treat its entire reply as untrusted."""

import base64
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import zlib

ROOT = Path("/work")
LIMIT = 96 * 1024 * 1024


def contents():
    total = 0
    files = {}
    for folder, dirs, names in os.walk(ROOT):
        for sub in dirs:
            if (Path(folder) / sub).is_symlink():
                raise ValueError("symlink directory")
        for name in names:
            path = Path(folder) / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("special file or alias")
            total += info.st_size
            if total > LIMIT or len(files) >= 4096:
                raise ValueError("oversized workspace")
            files[path.relative_to(ROOT).as_posix()] = [
                int(bool(info.st_mode & stat.S_IXUSR)), base64.b64encode(path.read_bytes()).decode()
            ]
    return files


def main():
    data = json.loads(zlib.decompress(sys.stdin.buffer.read()))
    files = data["files"]
    for name, (mode, raw) in files.items():
        path = ROOT / name
        if name.startswith("/") or ".." in path.parts:
            raise ValueError("nonrelative path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(raw, validate=True))
        path.chmod(0o700 if mode else 0o600)
    (ROOT / "scratch").mkdir(exist_ok=True)
    with tempfile.TemporaryFile() as out:
        try:
            proc = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", data["cmd"]],
                                  cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out,
                                  stderr=out, timeout=90, close_fds=True)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            # No partial write is recoverable from a timed-out child.
            return dict(error="90s box timeout. Previous snapshot retained.")
        out.seek(0)
        raw = out.read(512001)
    try:
        after = contents()
    except (ValueError, OSError):
        return dict(error="Invalid workspace, link, special file or size limit. Previous snapshot retained.")
    return dict(code=code, stdout=raw[:512000].decode("utf-8", "replace"), truncated=len(raw) > 512000,
                deleted=sorted(files.keys() - after.keys()),
                writes={k: v for k, v in after.items() if files.get(k) != v})


if __name__ == "__main__":
    sys.stdout.buffer.write(zlib.compress(json.dumps(main(), ensure_ascii=False).encode(), 2))
