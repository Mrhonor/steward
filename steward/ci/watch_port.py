"""Expose the trusted simulator's live score to the existing RSI driver."""
from pathlib import Path
import socket
import sys
import time

score = Path("/evaluation/eval.json")
if not score.is_file():
    raise RuntimeError("No initial simulator score")
(Path(sys.argv[1]) / "eval.json").symlink_to(score)
while True:
    time.sleep(3)
    if not score.is_file():
        raise RuntimeError("T2 worker stopped")
    try:
        with socket.create_connection(("127.0.0.1", 18660), timeout=10):
            pass
    except TimeoutError:
        # A busy simulator can keep its accept queue full during a long action.
        continue
