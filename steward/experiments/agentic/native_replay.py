"""Recheck a saved CPU diagnostic on the configured public worker, without any scoring action."""

import json
from pathlib import Path

from baseline96 import policysha
import link96
from native_tree import Store, sha
from research_policy import decode
from research_session import _host
from research_workspace import patch_sha256


def replay(notebook, key):
    root = Path(notebook)
    rows = [r for r in link96.load(root / "log.json") if r["key"] == key]
    if len(rows) != 1 or rows[0]["op"] not in ("run", "replay"):
        raise ValueError("Only a recorded CPU diagnostic or cell replay can be rechecked")
    row = rows[0]
    measurement = row["measurement"]
    policy = json.loads(Store(root / "native" / "objects").get(row["diagnostic_revision"]))
    robot = decode(policy["robot"])
    if policysha(policy) != row["policy"] or patch_sha256(robot) != measurement["robot_sha256"]:
        raise ValueError("Diagnostic revision mismatch")
    tag = measurement["tag"]
    args = dict(tag=tag, frames=row["requested_frames"], robot=robot)
    if row["op"] == "run":
        operation = "diagnose"
        if sha(measurement["program"].encode()) != measurement["program_sha256"]:
            raise ValueError("Program checksum mismatch")
        args.update(program=measurement["program"])
    else:
        operation = "replay_cell"
        args.update(probe=measurement["probe"], omit=row["omit"])
    now = link96.call(_host(tag) if tag else "kitchen", operation, **args)
    inputs = ["robot_sha256", "program_sha256", "image", "selected", "index_sha256"]
    outputs = ["ok", "reason", "exit_code", "stdout_sha256", "stderr_sha256", "truncated", "timed_out"]

    def compare(names):
        return {k: now[k] == measurement[k] if k in now and k in measurement else None for k in names}

    return dict(inputs=compare(inputs), outputs=compare(outputs), scored=False)


if __name__ == "__main__":
    import sys

    print(json.dumps(replay(sys.argv[1], sys.argv[2]), indent=2))
