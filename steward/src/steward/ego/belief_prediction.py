"""Run ESim on bounded, isolated variations of the belief behind a motion receipt."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from itertools import zip_longest
import math

import numpy as np

from steward.ego.priors import default_affordances
from steward.ego.skills import MotionConfig
from steward.math3d import quat_from_yaw, quat_mul, wrap_angle, yaw_from_quat
from steward.scene.schema import Est


_MEASUREMENT = {
    "identity": ("identity", "Compare the candidate instances in the same registered image."),
    "category": ("label", "Measure features that distinguish the competing categories."),
    "position": ("center_m", "Measure the target position in calibrated RGB-D."),
    "size": ("size_m", "Measure the outer span along the disputed object axis in RGB-D."),
    "yaw": ("yaw_deg", "Measure a directed orientation feature in the target image."),
}


def _apply(scene, owner, row, nominal_row):
    """Vary one track. Keep the intended action parameters and all other estimates fixed."""
    entity = scene.find(owner)
    if entity is None or owner == scene.self_id or row["track_id"] != owner:
        raise ValueError("alternative references an unavailable object")
    kind = row["kind"]
    if kind == "identity":
        other = scene.find(row["candidate_id"])
        if other is None or other.id in (scene.self_id, owner):
            raise ValueError("alternative identity is unavailable")
        swap = {owner: other.id, other.id: owner}
        entity.id, other.id = other.id, owner
        for relation in scene.relations:
            for endpoint in (relation.a, relation.b):
                token = endpoint.get("entity")
                if token in swap:
                    endpoint["entity"] = swap[token]
    elif kind == "position":
        xyz = row["center_m"]
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise ValueError("no finite alternative position")
        entity.pose.value["p"] = list(xyz)
    elif kind == "size":
        axis = ("x", "y", "z").index(row["axis"])
        baseline = (nominal_row or {}).get("size_m")
        dims = row["size_m"]
        if not baseline or not dims or len(baseline) != 3 or len(dims) != 3:
            raise ValueError("size alternatives need nominal and alternative box extents")
        shapes = entity.rigid.links[0].geometry.get("collision", [])
        if len(shapes) != 1 or shapes[0].get("shape") != "box":
            raise ValueError("planner geometry has no single estimated box")
        if not all(math.isfinite(n) and n > 0 for n in (*baseline, *dims)):
            raise ValueError("size alternatives need finite positive extents")
        box = shapes[0]["size"]
        size = box[axis] + dims[axis] - baseline[axis]
        if size <= 0:
            raise ValueError("alternative box extent is inconsistent with planner geometry")
        box[axis] = size  # Preserve the planner's covariance inflation on all axes.
    elif kind == "yaw":
        pose = entity.pose.value
        delta = math.radians(row["yaw_deg"]) - yaw_from_quat(pose["q"])
        if not math.isfinite(delta):
            raise ValueError("no finite alternative orientation")
        pose["q"] = list(quat_mul(quat_from_yaw(delta), pose["q"]))
    elif kind == "category":
        label = row["label"]
        if not isinstance(label, str) or not label:
            raise ValueError("no alternative category")
        entity.category.value = label
        # Replace only category-derived affordances. Preserve measured interfaces and
        # the caller's explicit affordance annotations on the track.
        link = entity.rigid.links[0]
        prior = [a for a in link.affordances if a.src == "prior" and isinstance(a.value, str)]
        if prior or not any(isinstance(a.value, str) for a in link.affordances):
            x, y, z = row["size_m"]
            h = entity.pose.value["p"][2]
            link.affordances = [a for a in link.affordances if a not in prior]
            link.affordances.extend(Est(value=v, src="prior") for v in
                                    default_affordances(label, max(x, y), h - z / 2, h + z / 2))
    else:
        raise ValueError("unsupported hypothesis")


def _decision(receipt, limit):
    feasible = bool(receipt["feasible"])
    return feasible, feasible and receipt["risk"] <= limit


def _path_delta(first, second):
    """Maximum separation at matched fractional path length, including all corners."""
    paths = [np.array(path, dtype=float) for path in (first, second)]
    knots = []
    for points in paths:
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        knots.append(distances / distances[-1] if distances[-1] else distances)
    fractions = np.union1d(*knots)
    sampled = [np.column_stack([np.interp(fractions, ts, xy) for xy in points.T])
               for ts, points in zip(knots, paths)]
    return float(np.max(np.linalg.norm(sampled[0] - sampled[1], axis=1)))


def _differences(nominal, alternate, limit, config, motion):
    before = _decision(nominal, limit)
    after = _decision(alternate, limit)
    changes = [{"field": key, "nominal": a, "alternate": b}
               for key, a, b in zip(("feasible", "withinRiskLimit"), before, after) if a != b]
    if not (before[1] and after[1]):
        return changes
    a, b = nominal["plan"], alternate["plan"]
    for key in ("object", "target", "support", "hole", "gentle", "method"):
        if a.get(key) != b.get(key):
            changes.append({"field": key, "nominal": a.get(key), "alternate": b.get(key)})
    capture = min(a.get("captureRadius", config.capture_radius), b.get("captureRadius", config.capture_radius))
    release = min(a.get("placementToleranceM", motion.position_tol),
                  b.get("placementToleranceM", motion.position_tol))
    budgets = {
        "targetP": capture, "handle": capture, "graspOffset": capture,
        "dock": motion.dock_tol, "spot": release, "gripSpot": release,
        "reach": motion.joint_tol, "lift": motion.joint_tol, "yaw": motion.dock_yaw_tol,
        "wristYaw": motion.joint_tol, "roll": motion.joint_tol,
    }
    for key, tol in budgets.items():
        if key not in a and key not in b:
            continue
        va, vb = a.get(key), b.get(key)
        if va is None or vb is None:
            changes.append({"field": key, "nominal": va, "alternate": vb})
            continue
        if isinstance(va, (tuple, list)):
            delta = math.dist(va, vb)
        elif key in ("yaw", "wristYaw", "roll"):
            delta = abs(wrap_angle(va - vb))
        else:
            delta = abs(va - vb)
        if delta > tol:
            changes.append({"field": key, "nominal": va, "alternate": vb, "delta": delta,
                            "tolerance": tol, "unit": "rad" if key in ("yaw", "wristYaw", "roll") else "m"})
    if nominal["skill"] == "navigate" and a.get("path") and b.get("path"):
        delta = _path_delta(a["path"], b["path"])
        if delta > motion.position_tol:
            changes.append({"field": "navigation_path", "delta": delta,
                            "tolerance": motion.position_tol, "unit": "m"})
    return changes


def _variants(beliefs):
    by_owner = []
    for owner, belief in beliefs.items():
        groups = defaultdict(list)
        for row in belief.get("alternatives", ()):
            if row.get("kind") != "nominal":
                groups[(row.get("kind"), str(row.get("axis", "")))].append((owner, row))
        by_owner.append([v for batch in zip_longest(*groups.values()) for v in batch if v is not None])
    # Give each affected entity a turn before testing more fields on the first one,
    # and each field/axis a turn before testing its opposite displacement.
    return [v for batch in zip_longest(*by_owner) for v in batch if v is not None]


def forecast_action(planner, scene, receipt, beliefs, *, motion=None, max_variants=10):
    """Assess one fixed skill/goal through native ESim, without issuing motion receipts.

    beliefs maps each relevant track ID to its describe_belief report. motion is
    the active executor's MotionConfig. A stable result covers the listed belief
    alternatives and native plan fields only. Task-specific visual semantics and
    interactions between several simultaneous errors are outside this forecast.
    """
    rows = _variants(beliefs)
    report = {"status": "unknown", "scope": "single-track native motion consequences",
              "semanticGoalChecked": False, "available": len(rows), "tested": 0, "variants": [], "checks": []}
    skill = receipt["skill"]
    if skill not in ("pick", "place", "open", "close", "pour", "navigate") or not rows:
        report["reason"] = "unsupported skill or no alternative belief available"
        return report
    if "maxRisk" not in receipt or "withinRiskLimit" not in receipt:
        report["reason"] = "runtime admission threshold unavailable"
        return report
    limit = receipt["maxRisk"]
    motion = motion or MotionConfig()
    params = receipt["params"]
    try:
        # Even the nominal replay starts with its own receipt counter, arm and
        # collision bookkeeping. Hardware planners with non-copyable state abstain.
        native = deepcopy(planner).predict(deepcopy(scene), skill, deepcopy(params))
    except (KeyError, TypeError, ValueError, RuntimeError, ArithmeticError) as exc:
        report["reason"] = f"isolated nominal prediction unavailable: {exc}"
        return report
    if (any(native.get(k) != receipt.get(k) for k in ("feasible", "risk", "issues", "plan"))
            or _decision(native, limit)[1] != receipt["withinRiskLimit"]):
        report["reason"] = "nominal native replay differs from the issued runtime receipt"
        return report
    for owner, row in rows[:max(0, min(max_variants, 12))]:
        example = {"entity": owner, "kind": row["kind"],
                   "alternative": {k: row[k] for k in ("candidate_id", "axis", "offset_m", "label",
                                                        "center_m", "size_m", "yaw_deg") if k in row}}
        report["variants"].append(example)
        try:
            alt = deepcopy(scene)
            nominal_row = next((v for v in beliefs[owner]["alternatives"] if v["kind"] == "nominal"), None)
            _apply(alt, owner, row, nominal_row)
            other = deepcopy(planner).predict(alt, skill, deepcopy(params))
            changes = _differences(native, other, limit, planner.config, motion)
        except (KeyError, TypeError, ValueError, RuntimeError, ArithmeticError) as exc:
            example["unavailable"] = str(exc)
            continue
        example.update(feasible=other["feasible"], withinRiskLimit=_decision(other, limit)[1],
                       risk=other["risk"], issues=other["issues"], changes=changes)
        report["tested"] += 1
        if changes:
            field, measurement = _MEASUREMENT[row["kind"]]
            check = {"entity": owner, "field": field, "measurement": measurement}
            if check not in report["checks"]:
                report["checks"].append(check)
    if report["checks"]:
        report["status"] = "critical"
    elif report["tested"] == len(rows):
        report["status"] = "stable"
    else:
        report["reason"] = "remaining hypotheses exceed the budget or could not be evaluated"
    return report
