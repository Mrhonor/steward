"""Serve exactly one trusted benchmark simulator. Never share this socket with PR code."""
from multiprocessing import shared_memory
from pathlib import Path
import os, re, runpy, socket, sys

root = Path(__file__).parent
work = Path.cwd()


def shared_frame(name, flags, mode=0o600, **kwargs):
    filename = name.lstrip("/")
    if not re.fullmatch(r"psm_[0-9a-f]{8,20}", filename):
        raise ValueError("Invalid shared frame")
    return os.open(work / "shm" / filename, flags | os.O_NOFOLLOW, mode)


if __name__ == "__main__":
    group = sys.argv[1]
    if group not in ("robotwin", "libero", "robocasa"):
        raise ValueError("Unreviewed renderer")
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind("t2.sock")
        listener.listen(1)
        notify = os.environ.pop("NOTIFY_SOCKET", "")
        if notify:
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
                channel.sendto(b"READY=1", ("\0" + notify[1:]) if notify.startswith("@") else notify)
        listener.settimeout(360)
        peer, _ = listener.accept()
        os.dup2(peer.fileno(), 0)
        os.dup2(peer.fileno(), 1)
        peer.close()
    shared_memory._posixshmem.shm_open = shared_frame
    if group == "robotwin":
        sys.argv = [str(root / "sapien3_renderer.py"), "--worker"]
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        runpy.run_module("steward_npu.renderer_tex.worker", run_name="__main__")
