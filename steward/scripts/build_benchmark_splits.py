"""Build a reproducible scene index from the installed 910B benchmark sources."""

import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import tomllib


SPLITS = ("train", "validation", "test")


def counts(n):
    """Allocate whole scenes by largest remainder, preferring test when tied."""
    products = [n * weight for weight in (6, 3, 1)]
    sizes = [x // 10 for x in products]
    order = sorted(range(3), key=lambda i: (products[i] % 10, i), reverse=True)
    for i in order[:n - sum(sizes)]:
        sizes[i] += 1
    return sizes


def partition(entries, salt, sizes=None):
    """Hash stable scene IDs so filesystem and catalog ordering do not affect membership."""
    def key(item):
        return hashlib.sha256((salt + json.dumps(item, sort_keys=True)).encode()).digest()

    ordered = sorted(entries, key=key)
    train, val, test = sizes or counts(len(ordered))
    if train + val + test != len(ordered):
        raise ValueError(f"count mismatch in {salt}")
    return dict(zip(SPLITS, (ordered[:train], ordered[train:train + val], ordered[train + val:])))


def assignment(path, name):
    """Read a literal registry without importing the simulator."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return node.value
    raise ValueError(f"{path} has no {name}")


def steward(root):
    names = set(tomllib.loads((root / "scenarios/steward.toml").read_text())["scene"])
    validation = {"puzzle-dog", "screw-board", "phase0-shuttle", "cobot-kitchen",
                  "test-lab-rack-deep-retrieval", "test-covered-stock-replenishment",
                  "test-inspect-and-file", "test-pack-through-gate", "test-protected-glass",
                  "test-table-cleanup"}
    test = {"puzzle-greatwall", "test-lab-rack-sliding-load", "test-obstacle-detour", "test-occluded-search"}
    groups = [names - validation - test, validation, test]
    if not names.issuperset(validation | test) or list(map(len, groups)) != counts(len(names)):
        raise ValueError("review the changed Steward scene catalog")
    return {k: [{"scenario": x} for x in sorted(v)] for k, v in zip(SPLITS, groups)}


def libero(sources, result):
    def registry(version):
        path = sources / f"LIBERO-{version}/libero/libero/benchmark/libero_suite_task_map.py"
        return ast.literal_eval(assignment(path, "libero_task_map"))

    base, plus = registry("master"), registry("plus")
    pro = sources / "LIBERO-PRO/liberopro/liberopro/bddl_files"
    for name in ("libero", "libero-plus", "libero-pro"):
        result[name] = {s: [] for s in SPLITS}
    for suite, tasks in base.items():
        ids = partition(range(len(tasks)), suite)
        for label, values in ids.items():
            for i in values:
                row = {"suite": suite, "task-id": str(i)}
                result["libero"][label].append(row)
                for suffix in ("lan", "object", "task", "swap"):
                    extended = suite + "_" + suffix
                    if (pro / extended).is_dir():
                        if not (pro / extended / (tasks[i] + ".bddl")).is_file():
                            raise ValueError(f"incomplete PRO suite {extended}")
                        result["libero-pro"][label].append(row | {"suite": extended})
        if plus[suite] == tasks:
            for label, values in ids.items():
                result["libero-plus"][label].extend({"suite": suite, "task-id": str(i)} for i in values)
        else:
            for label, values in partition(range(len(plus[suite])), "plus-" + suite).items():
                result["libero-plus"][label].extend({"suite": suite, "task-id": str(i)} for i in values)


def build(root):
    sources = root / "sources"
    ports = root / "adapters/benchmarks/robot_ports"
    groups = {"steward": steward(root)}
    libero(sources, groups)
    mw = next((root / "envs/metaworld/lib").glob("python*/site-packages/metaworld/env_dict.py"))
    tasks = ast.literal_eval(assignment(mw, "ALL_V3_ENVIRONMENTS").args[0])
    groups["metaworld"] = partition([{"task": t} for t in tasks], "metaworld")
    groups["aloha"] = {s: [] for s in SPLITS}
    for task in ("transfer_cube", "insertion"):
        for label, seeds in partition(range(10), task).items():
            groups["aloha"][label].extend({"task": task, "seed": str(seed)} for seed in seeds)
    jobs = json.loads((root / "assets/calvin/jobs.json").read_text())
    groups["calvin"] = partition([{"job": j["key"]} for j in jobs], "calvin")
    tracks = sources / "VLABench/VLABench/configs/evaluation/tracks"
    groups["vlabench"] = {"train": [], "validation": [], "test": [
        {"track": f.stem, "task": task, "episode": str(i)}
        for f in sorted(tracks.glob("*.json"))
        for task, episodes in sorted(json.loads(f.read_text()).items())
        for i in range(len(episodes))
    ]}
    for version in ("maniskill2", "maniskill3"):
        tasks = ast.literal_eval(assignment(ports / (version + "_port.py"), "TASK_TEXT"))
        groups[version] = partition([{"env": t} for t in tasks], version)
    tasks = [line.split(":")[0] for line in (sources / "RoboTwin/env_cfg/task_config/_eval_step_limit.yml")
             .read_text().splitlines() if re.match(r"^[a-z0-9_]+:", line)]
    groups["robotwin"] = partition([{"task": t} for t in tasks], "robotwin")
    # Keep task assignment independent of the demo key. The bottle tips at reset for key 0 on 910B.
    for entries in groups["robotwin"].values():
        for entry in entries:
            if entry["task"] == "adjust_bottle":
                entry["key"] = "1"
    episodes = json.loads((root / "assets/molmospaces/FrankaPickHardBench/benchmark.json").read_text())
    houses = defaultdict(list)
    for i, episode in enumerate(episodes):
        houses[episode["house_index"]].append({"episode": str(i)})
    groups["molmospaces"] = {s: [] for s in SPLITS}
    for size, quotas in ((2, (19, 10, 3)), (1, (3, 1, 1))):
        for label, keys in partition([k for k, v in houses.items() if len(v) == size], "ithor", quotas).items():
            for k in keys:
                groups["molmospaces"][label].extend(houses[k])
    registry = sources / "robocasa/robocasa/utils/dataset_registry.py"
    tasks = {}
    for name, variant in (("PRETRAINING_TASKS", "pretrain"), ("TARGET_TASKS", "target")):
        for group in assignment(registry, name).keywords:
            for task in ast.literal_eval(group.value):
                tasks[task] = variant
    groups["robocasa"] = partition([{"task": t, "split": v} for t, v in tasks.items()], "robocasa")
    # Recoloring a layout must preserve its split.
    groups["simplerenv"] = {s: [] for s in SPLITS}
    layouts = [(key, i, n) for key, n in (("coke_h", 25), ("coke_s", 25), ("coke_v", 25), ("move_near", 60))
               for i in range(n)]
    for label, selected in partition(layouts, "simplerenv").items():
        groups["simplerenv"][label] = [{"key": key, "idx": str(i + color * n)}
                                       for key, i, n in selected for color in range(4)]
    for name, partitions in groups.items():
        sizes = [len(partitions[s]) for s in SPLITS]
        if name == "vlabench":
            if not sizes[2] or any(sizes[:2]):
                raise ValueError("VLABench requires a nonempty test-only partition")
            continue
        unit = 4 if name == "simplerenv" else 1
        if not all(sizes) or sizes != [unit * n for n in counts(sum(sizes) // unit)]:
            raise ValueError(f"review {name} allocation: {sizes}")
    return {"version": 1, "holdout": "vlabench", "benchmarks": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = build(args.root)
    for name, group in data["benchmarks"].items():
        sizes = [len(group[s]) for s in SPLITS]
        print(name, *sizes, counts(sum(sizes)))
    args.output.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
