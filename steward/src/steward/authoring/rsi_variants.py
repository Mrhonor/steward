"""Compile bounded RSI layout changes against a scored built-in robot test."""

from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path

from steward.authoring.robot_tests import ROBOT_TESTS, RobotTest


def variant_id(base: str, recipe: dict) -> str:
    """Name a variant by its base scenario and content."""
    digest = sha256(json.dumps([base, recipe], sort_keys=True).encode()).hexdigest()[:16]
    return f"rsi-{digest}"


def compile_variant(base: str, recipe: dict) -> RobotTest:
    """Compile a constrained layout or a certified contradictory holding goal."""
    if not isinstance(base, str) or base not in ROBOT_TESTS:
        raise ValueError("RSI variants require a scored robot-test base")
    if not isinstance(recipe, dict):
        raise ValueError("RSI layout must be an object")
    case = ROBOT_TESTS[base]
    if recipe.keys() == {"contradict_holding"}:
        entity = recipe["contradict_holding"]
        if entity not in case_inventory(base)["hold_targets"]:
            raise ValueError("contradict_holding must select an existing movable object")
        goal = {**case.goal, "outcomes": [*case.goal["outcomes"], {
            "id": "rsi-contradiction", "all": [{"kind": "holding", "entity": entity, "required": value}
                                              for value in (True, False)],
        }]}
        return replace(case, goal=goal, task=case.task + "\n结束时，同一物品必须同时处于持有和未持有状态。")
    if recipe.keys() - {"start_delta", "remove", "add"}:
        raise ValueError("RSI layout expects start_delta, remove, or add")
    delta = recipe.get("start_delta", [0, 0])
    if (not isinstance(delta, list) or len(delta) != 2 or
            any(type(v) not in (int, float) or not -0.25 <= v <= 0.25 for v in delta)):
        raise ValueError("RSI start_delta must be two offsets within ±0.25 m")
    remove = recipe.get("remove", [])
    if not isinstance(remove, list) or len(remove) > 4 or any(not isinstance(v, str) for v in remove):
        raise ValueError("RSI remove must list at most four entity IDs")
    if len(set(remove)) != len(remove) or set(remove) - set(case_inventory(base)["removable"]):
        raise ValueError("RSI may only remove supported distractors unused by the scene and goal")
    placements = recipe.get("add", [])
    table_ids = {item["id"] for item in case.tables}
    if not isinstance(placements, list) or len(placements) > 2:
        raise ValueError("RSI may add at most two distractors")
    added = []
    for item in placements:
        if not isinstance(item, dict) or item.keys() != {"table", "slot"} or (
                not isinstance(item["table"], str) or item["table"] not in table_ids or
                type(item["slot"]) is not int or not 0 <= item["slot"] < 4):
            raise ValueError("RSI distractor needs a known table and slot from 0 to 3")
        offset = [-0.28 if item["slot"] < 2 else 0.28, -0.20 if item["slot"] % 2 else 0.20]
        if any(other["on"] == item["table"] and other["offset"] == offset for other in added):
            raise ValueError("RSI distractors must occupy distinct slots")
        added.append({"id": f"w:rsi-distractor-{len(added) + 1}", "asset": "test-blue-bowl",
                      "on": item["table"], "offset": offset, "yaw": 0.0})
    moved = (case.start[0] + delta[0], case.start[1] + delta[1], *case.start[2:])
    if not all(math.isfinite(value) for value in moved):
        raise ValueError("RSI start pose is invalid")
    objects = tuple(item for item in case.objects if item["id"] not in remove) + tuple(added)
    return replace(case, start=moved, objects=objects)


def case_inventory(base: str) -> dict:
    """Describe the supported variation points of one scored training case."""
    case = ROBOT_TESTS.get(base)
    if case is None:
        return {}
    protected = json.dumps(case.goal, ensure_ascii=False)
    references = {item.get(key) for item in (*case.tables, *case.objects) for key in ("on", "in")}
    return {"removable": sorted(item["id"] for item in case.objects if "on" in item and
                                item["id"] not in references and json.dumps(item["id"]) not in protected),
            "tables": [item["id"] for item in case.tables],
            "hold_targets": sorted(item["id"] for item in case.objects if "on" in item)}


def load_variants() -> dict[str, RobotTest]:
    """Read and validate ephemeral variants from the trusted batch launcher."""
    filename = os.environ.get("STEWARD_RSI_VARIANTS")
    if not filename:
        return {}
    declarations = json.loads(Path(filename).read_text(encoding="utf-8"))
    if not isinstance(declarations, dict):
        raise ValueError("RSI variants must map IDs to declarations")
    result = {}
    for name, value in declarations.items():
        if (not isinstance(value, dict) or value.keys() != {"base", "recipe"} or
                name != variant_id(value["base"], value["recipe"])):
            raise ValueError("RSI variant ID does not match its declaration")
        result[name] = compile_variant(value["base"], value["recipe"])
    return result
