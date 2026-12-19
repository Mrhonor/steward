"""Pinned v2 validation selectors. Index and fixed parameters must agree before dispatch."""

import json
import hashlib

REVISION = "ee05797f17a333e95d53bdb9098a9567e33ee1fd11dd229ebb48395da41d5107"
CASES = {
    "robotwin": {0: "click_bell", 1: "handover_mic", 2: "pick_dual_bottles",
                 5: "place_empty_cup", 6: "place_mouse_pad", 7: "shake_bottle_horizontally"},
    "libero": {0: "libero_10/3", 6: "libero_90/22", 21: "libero_goal/7",
               22: "libero_object/7", 24: "libero_spatial/0", 25: "libero_spatial/2"},
    "robocasa": {6: "ChooseMeasuringCup", 9: "CloseFridgeDrawer", 11: "CoffeeServeMug",
                 23: "OpenToasterOvenDoor", 50: "TurnOnBlender", 52: "TurnSinkSpout"},
}


def selector(group, index):
    task = CASES[group][index]
    if group == "libero":
        suite, task_id = task.split("/")
        return {"suite": suite, "task-id": task_id}
    if group == "robocasa":
        return {"task": task, "split": "pretrain"}
    return {"task": task}


def validate(raw):
    manifest = json.loads(raw)
    if hashlib.sha256(raw).hexdigest() != REVISION or manifest["version"] != 2:
        raise ValueError("Review validation cases for the new benchmark revision")
    for group, cases in CASES.items():
        entries = manifest["benchmarks"][group]["validation"]
        for i in cases:
            if selector(group, i) != entries[i]:
                raise ValueError(f"Changed selector: {group} validation {i}")


def outcome(group, index, result):
    if (result.get("mode") != "agent" or result.get("scenario") != "bench:" + group
            or result.get("split") != "validation" or result.get("splitVersion") != "v2"
            or result.get("manifestSha256") != REVISION or result.get("index") != index
            or not selector(group, index).items() <= result.get("params", {}).items()):
        raise ValueError("Wrong episode or split")
    success = result.get("eval", {}).get("success")
    if success is True and result.get("status") == "passed":
        return 0
    if success is False and result.get("status") == "incomplete":
        return 10
    return 1


if __name__ == "__main__":
    from pathlib import Path
    import sys

    group, index = sys.argv[1], int(sys.argv[2])
    if sys.argv[3] == "validate":
        validate(Path("/home/steward-benchmarks/config/benchmark-splits.v2.json").read_bytes())
        if json.loads(Path("src/steward/benchmark_downloads.json").read_bytes())["split"] != REVISION:
            raise SystemExit(78)
        selector(group, index)
    else:
        files = Path("/tmp/results/batches/benchmarks").glob("validation-*/*/result.json")
        path, = files
        result = json.loads(path.read_bytes())
        code = outcome(group, index, result)
        raise SystemExit(code if int(sys.argv[3]) == int(code != 0) else 1)
