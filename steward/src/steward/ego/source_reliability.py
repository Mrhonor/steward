"""Local, reversible veto weights for repeated sensor disagreements.

The host checks that a program's box intersects depth from two distinct viewpoints.
This can justify a preference for operational planning. It cannot certify object identity.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import product
import math

import numpy as np


FIELDS = ("center_m", "size_m", "yaw_deg", "label")
MIN_BASELINE_M = .02
REPEAT_TOLERANCE_M = .01
AXIS_TOLERANCE_DEG = 10.
CORNERS = np.array(list(product((-.5, .5), repeat=3)))


def _rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _support(t, points):
    """Require multiple depths spread over a patch, allowing 5 mm for surface noise."""
    if points is None or len(points) < 12:
        return 0
    local = (points - t.pos) @ _rotation(t.yaw)
    patch = local[(np.abs(local) <= .5 * t.size + .005).all(axis=1)]
    if len(patch) < 12 or (np.ptp(patch, axis=0) >= .20 * t.size).sum() < 2:
        return 0
    return len(patch)


def witness(t, sample, frame, stamp):
    """Read only the runtime's original f0. A frame handle alone carries no evidence."""
    if (t.held or t.carried or not all(k in sample for k in ("stamp", "T_odom_camera", "K", "depth_mm"))
            or float(sample["stamp"]) != stamp):
        return None
    pose, intr, depth = sample["T_odom_camera"], sample["K"], sample["depth_mm"]
    if (pose.shape != (4, 4) or intr.shape != (3, 3) or depth.ndim != 2 or
            not np.isfinite(pose).all() or not np.isfinite(intr).all() or min(intr[0, 0], intr[1, 1]) <= 0):
        return None
    origin, rot = pose[:3, 3], pose[:3, :3]
    corners = (CORNERS * t.size @ _rotation(t.yaw).T + t.pos - origin) @ rot
    if min(corners[:, 2]) <= 0:
        return None
    pixels = corners @ intr.T
    uv = pixels[:, :2] / pixels[:, 2:]
    lo = np.maximum(0, np.floor(uv.min(axis=0)))
    hi = np.minimum(np.array(depth.shape[::-1]) - 1, np.ceil(uv.max(axis=0)))
    if (hi <= lo).any():
        return None
    # At most 576 depth lookups per corrected object, independent of sensor resolution.
    u, v = np.meshgrid(*(np.unique(np.linspace(a, b, 24).astype(int)) for a, b in zip(lo, hi)))
    z = depth[v, u].astype(float) / 1000.
    xyz = np.stack(((u - intr[0, 2]) / intr[0, 0] * z, (v - intr[1, 2]) / intr[1, 1] * z, z), axis=-1)
    hits = _support(t, xyz[z > 0] @ rot.T + origin)
    if hits:
        return dict(frame=frame, stamp=stamp, camera=str(sample.get("camera", "")),
                    origin=origin.tolist(), hits=hits)
    return None


def _same(name, a, b):
    if name == "label":
        return a == b
    if name == "yaw_deg":
        return abs(math.remainder(float(a) - float(b), 180.)) <= AXIS_TOLERANCE_DEG
    return bool(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))) <= REPEAT_TOLERANCE_M)


def _independent(first, second, age):
    return (first and second and first["frame"] != second["frame"]
            and 0 < second["stamp"] - first["stamp"] <= age
            and np.linalg.norm(np.subtract(first["origin"], second["origin"])) >= MIN_BASELINE_M)


def _state(field):
    sources = field.get("sources", {}).values()
    if any(s.get("blocked") for s in sources):
        return "conflict"
    if any(s.get("veto") == 0 for s in sources):
        return "python_preferred"
    if field.get("agrees"):
        return "corroborated" if field["count"] >= 2 else "proposed"
    return "disputed" if field.get("count") else "proposed"


def remeasure(name, field, old, view, age):
    """Preserve a bounded history across matching writes, without sharing staged mutable state."""
    if view:
        view = {**view, "value": deepcopy(field["value"])}
        field["view"] = view
    if not old or old.get("state") == "superseded_by_motion" or "value" not in old:
        return
    if not _same(name, old["value"], field["value"]):
        return
    first = old.get("view")
    if first and (not _same(name, first["value"], field["value"])
                  or not 0 <= field["stamp"] - first["stamp"] <= age):
        first = None
    if first:
        field["view"] = first
    for key, prior in old.get("sources", {}).items():
        if not prior.get("blocked") and prior.get("veto") != 0:
            continue
        # A fresh measured correction can retire an obsolete disagreement, but
        # a dormant source must earn a new preference when it reappears.
        if view and view["stamp"] - prior["stamp"] > age:
            continue
        src = deepcopy(prior)
        if src.get("veto") == 0:
            if not _same(name, src["python"], field["value"]):
                continue
        elif (src.get("consistent") and _independent(first, view, age)
              and 0 <= view["stamp"] - src["stamp"] <= age):
            src.update(veto=0, blocked=False, reference=src["proposal"], python=deepcopy(field["value"]),
                       frames=[first["frame"], view["frame"]], since=view["stamp"], suppressed=0)
            field["view"] = view
        field.setdefault("sources", {})[key] = src
    field["state"] = _state(field)


def compare(t, name, field, raw, proposal, agrees, age, points):
    """Ignore only a known residual from its original source. Keep the reference fixed."""
    stamp = float(raw["stamp"])
    camera = raw.get("camera")
    key = f"{raw.get('source') or 'rgbd_segment'}/{camera or 'unknown'}"
    sources = field.setdefault("sources", {})
    # 'veto' applies only to blocking an action on this recurring discrepancy.
    # All sensor measurements remain accessible, including downweighted ones.
    src = sources.setdefault(key, {"veto": 1})
    if stamp <= max(field["stamp"], src.get("stamp", -math.inf)):
        return
    previous = field["state"]
    recent = stamp - src.get("stamp", -math.inf) <= age
    if src["veto"] == 0:
        if recent and not agrees and _same(name, proposal, src["reference"]):
            src.update(stamp=stamp, proposal=proposal, suppressed=src["suppressed"] + 1)
            # A biased center alone must never refresh pose age. Require live depth
            # inside the preferred box before extending its use beyond the write.
            if name == "center_m" and _support(t, points):
                field["depth_at"] = stamp
            return
        src = sources[key] = {"veto": 1}
        recent = False
        field.pop("depth_at", None)
    repeat = recent and src.get("agrees") == agrees
    count = min(2, src["count"] + 1) if repeat else 1
    consistent = repeat and _same(name, src["proposal"], proposal)
    src.update(stamp=stamp, count=count, proposal=proposal, agrees=agrees, consistent=consistent)
    if count == 2:
        src["blocked"] = not agrees
    field.update(checked_at=stamp, count=count, agrees=agrees, native=proposal, camera=camera)
    field["state"] = _state(field)
    if field["state"] != previous:
        t.python_revision += 1


def invalidate(t):
    """No learned source preference survives an action anomaly, motion or disappearance."""
    changed = False
    for field in t.python_fields.values():
        if not ("sources" in field or "view" in field):
            continue
        for key in ("sources", "view", "depth_at", "count", "agrees", "checked_at", "native", "camera"):
            field.pop(key, None)
        if field["state"] != "superseded_by_motion":
            field["state"] = "proposed"
        changed = True
    if changed:
        t.python_revision += 1
