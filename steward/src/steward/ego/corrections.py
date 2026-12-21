"""Episode-local field ownership. Sensor hypotheses never silently replace a program measurement."""

from __future__ import annotations

import math
from copy import deepcopy
from functools import wraps

import numpy as np

from steward.ego import source_reliability as reliability


# These are the existing evidence tolerances, not probabilities or object-specific priors.
DEFAULT_LIMITS = {"center_m": .02, "size_m": .02, "max_age_s": 10.}
POSE = ("center_m", "yaw_deg", "sigma_m")


def record(t, row, frame, stamp, sample):
    """Called on the staged copy only. Each field can have its own exposure and revision."""
    t.python_revision += 1
    t.python_key = row.get("key") or t.python_key
    t.python_fields = dict(t.python_fields)
    view = (reliability.witness(t, sample, frame, stamp)
            if any(k in row for k in reliability.FIELDS) else None)
    for name in row.keys() - {"id", "key"}:
        field = dict(frame=frame, stamp=stamp, created=t.python_created, revision=t.python_revision,
                     value=deepcopy(row[name]), state="proposed")
        if name in reliability.FIELDS:
            reliability.remeasure(name, field, t.python_fields.get(name), view, DEFAULT_LIMITS["max_age_s"])
        t.python_fields[name] = field
    if "center_m" in row:
        if t.python_created:
            # Remeasurement can recover a decayed proposal. Retain the detector's
            # stronger evidence but never promote the program's own confidence.
            t.existence = max(t.existence, min(.5, float(row.get("confidence", .5))))
        t.python_needs_pose = False
        t.absent_views = []
    restore(t)


def moved(t):
    """Invalidate map-frame measurements, including their precision, at a physical transition."""
    if not t.python_fields:
        return
    reliability.invalidate(t)
    for name in POSE:
        if name in t.python_fields:
            t.python_fields[name]["state"] = "superseded_by_motion"
    t.python_needs_pose = True
    t.python_revision += 1


def active(t, name):
    field = t.python_fields.get(name, {})
    return "value" in field and field.get("state") != "superseded_by_motion"


def restore(t):
    """Project the selected fields into the planning track; keep all raw evidence separate."""
    if not t.python_fields:
        return
    for name, entry in t.python_fields.items():
        if not active(t, name) or (name in POSE and (t.held or t.carried)):
            continue
        value = entry["value"]
        if name == "center_m":
            t.pos = np.array(value, dtype=float)
        elif name == "size_m":
            t.size = np.array(value, dtype=float)
        elif name == "yaw_deg":
            t.yaw = math.radians(float(value))
        elif name == "sigma_m":
            t.var = np.full(3, float(value)**2)
        elif name == "label":
            t.label = value
        elif name == "affordances":
            t.annotated_affordances = list(value)
        # A program's confidence is a claim. It must not refresh native existence on each frame.


def preserve(method):
    """Native geometry passes also edit tracks outside _fuse_cloud, including seating and trimming."""
    @wraps(method)
    def run(est, *args, **kwargs):
        try:
            return method(est, *args, **kwargs)
        finally:
            for t in est.tracks.values():
                if t.python_fields:
                    if (t.held or t.carried) and not t.python_needs_pose:
                        moved(t)
                    restore(t)
    return run


def observe(t, raw, points=None):
    """Each source gets one vote per acquisition time, using accepted, uncut exposures."""
    if (not t.python_fields or t.held or t.carried or raw["entity"] != t.id or
            raw.get("truncated") is not False or raw.get("invalidDepthFraction") != 0):
        return
    stamp = float(raw["stamp"])
    if not math.isfinite(stamp) or stamp <= max(t.interface_motion_at or 0.,
                                                (t.placement or {}).get("releasedAt") or 0.):
        return
    centre = np.asarray(raw["centreM"], dtype=float)
    size = np.array(raw["visibleSizeM"], dtype=float)
    if not np.all(np.isfinite([centre, size])) or min(size) <= 0:
        return
    coverage = [*raw["across"], raw["bottomSeen"]]
    reference_yaw = (math.radians(float(t.python_fields["yaw_deg"]["value"]))
                     if active(t, "yaw_deg") else t.yaw)
    if abs(math.cos(raw["boxYawRad"] - reference_yaw)) < math.sqrt(.5):
        size[:2] = size[1::-1].copy()
        coverage[0], coverage[1] = coverage[1], coverage[0]
    # A post-release accepted exposure can replace a prediction, never the pre-grasp pose.
    if t.python_needs_pose and t.settled and t.predicted_spot is None:
        t.python_needs_pose = False
        t.python_revision += 1
    for name in reliability.FIELDS:
        if not active(t, name):
            continue
        field = t.python_fields[name]
        if stamp <= field["stamp"]:
            continue
        if name == "yaw_deg":
            # An undirected box cannot verify polarity. Only compare an identifiable long axis.
            if max(size[:2]) < 1.2 * min(size[:2]):
                continue
            expected_dims = t.python_fields["size_m"]["value"] if active(t, "size_m") else t.size
            if max(expected_dims[:2]) < 1.2 * min(expected_dims[:2]):
                continue
            measured = raw["boxYawRad"]
            if (raw["visibleSizeM"][0] < raw["visibleSizeM"][1]) != (expected_dims[0] < expected_dims[1]):
                measured += math.pi / 2
            proposal = math.degrees(math.remainder(measured, math.pi))
            agrees = abs(math.remainder(measured - math.radians(float(field["value"])), math.pi)) <= (
                2 * math.sqrt(max(0., t.yaw_var)))
        elif name == "label":
            scores = raw.get("semantics") or {}
            if not scores or max(scores.values()) < .6:
                continue
            proposal = max(scores, key=scores.get)
            agrees = proposal == field["value"]
        else:
            measured = centre if name == "center_m" else size
            delta = abs(measured - np.asarray(field["value"], dtype=float))
            if name == "size_m" and not all(coverage):
                # A partial extent is a lower bound. A smaller fragment proves nothing.
                if not np.any(size > np.asarray(field["value"], dtype=float) + DEFAULT_LIMITS[name]):
                    continue
            agrees = bool(np.max(delta) <= DEFAULT_LIMITS[name])
            proposal = measured.tolist()
        reliability.compare(t, name, field, raw, proposal, agrees, DEFAULT_LIMITS["max_age_s"], points)


def issues(t, now):
    """Only block actions depending on the affected object. Re-observation remains available."""
    if not t.python_fields or now is None:
        return {}
    result = {k: "conflict" for k, v in t.python_fields.items() if v.get("state") == "conflict"}
    if not (t.held or t.carried):
        if t.python_needs_pose:
            result["center_m"] = "motion_without_fresh_pose"
        elif active(t, "center_m"):
            field = t.python_fields["center_m"]
            last = field["checked_at"] if field.get("state") == "corroborated" else field["stamp"]
            if field.get("state") == "python_preferred":
                last = max(last, field.get("depth_at", last))
            if now - last > DEFAULT_LIMITS["max_age_s"]:
                result.setdefault("center_m", "stale")
            if t.absent_views:
                result.setdefault("center_m", "absent")
    return result


def describe(t, now):
    """Public provenance plus bounded counter-evidence. Never expose mutable references."""
    return {"key": t.python_key, "revision": t.python_revision,
            "fields": deepcopy(t.python_fields), "requiresRemeasurement": issues(t, now)}
