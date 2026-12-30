"""Route public sensor replays through the same sandbox used by the Evolver."""

import json
import sys

from experiment96 import catalog, host
from link96 import call
from rsi_worker import JOB


def replay(tag, frames):
    match = JOB.fullmatch(tag)
    if not match or match[1] or len(frames) not in (1, 2) or any(cell <= 0 for cell in frames):
        raise ValueError("Choose a public run and one or two positive cell numbers")
    key = match[3], int(match[4])
    if key not in catalog:
        raise ValueError("Unknown public case")
    return call(host(key), "replay_cell", tag=tag, frames=frames)


if __name__ == "__main__":
    print(json.dumps(replay(sys.argv[1], list(map(int, sys.argv[2:]))), indent=2))
