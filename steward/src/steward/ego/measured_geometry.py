"""Measurement-first RGB-D observations for the Python correction runtime.

A confirmed region is still only a visible surface. Keep shape completion and
category-specific cleanup out of the native movable-object path.
"""
from __future__ import annotations

import math
import numpy as np

from steward.ego import corrections
from steward.ego.track_lifecycle import _distance


def scores(semantics):
    """One detector response is a hint, never a template for a missing dimension."""
    ranked = sorted(((float(p), label) for label, p in (semantics or {}).items()
                     if math.isfinite(p) and 0 < p <= 1), reverse=True)
    if not ranked or ranked[0][0] < .6 or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < .15):
        return {"unknown": 1.}
    return {ranked[0][1]: ranked[0][0]}


def cost(t, m):
    # Compare the last raw bounds to the new ones. Python can own a full box
    # whose center is not the center of the visible patch.
    previous = t.rgbd_measurements[-1] if t.rgbd_measurements else None
    if previous and t.predicted_spot is None and not t.python_needs_pose and previous["stamp"] == t.last_seen:
        return _distance(m["centre"], m["size"], previous["centreM"], previous["visibleSizeM"])
    return _distance(m["centre"], m["size"], t.pos, t.size)


def update(est, track, m):
    """Keep a single observed box. Use independent captures to bound precision and label claims."""
    from steward.ego.estimator import _voxelize

    seg = m["seg"]
    stamp = float(m["acquiredAt"])
    if (seg.border or not len(seg.points) or not np.isfinite(seg.points).all()
            or not np.isfinite([m["centre"], m["size"]]).all() or min(m["size"]) < 0):
        return False
    history = track.rgbd_measurements
    if history and stamp <= history[-1]["stamp"]:
        return False
    previous = history[-1] if history else None
    candidate = scores(seg.semantics)
    same = previous and scores(previous["semantics"]).keys() == candidate.keys()
    track.category_counts = candidate if same else {"unknown": 1.}
    track.semantic_counts = dict(seg.semantics or {})
    track.semantic_views = (2 if same else 1) if seg.semantics else 0
    track.pos = m["centre"].copy()
    track.size = np.maximum(m["size"], .001)
    track.yaw = float(m["yaw"])
    sigma = est.config.pos_sigma_base + .5 * est.config.pos_sigma_per_m * seg.range
    delta = track.pos - previous["centreM"] if previous else np.zeros(3)
    track.var = np.maximum(sigma ** 2 / min(track.observations + 1, 12) + .002 ** 2, .5 * delta ** 2)
    track.mean_rgb = np.asarray(seg.color, float)
    track.mean_invalid = float(seg.invalid_frac)
    track.bottom_seen = bool(seg.bottom_seen)
    track.span = seg.span
    track.voxels = _voxelize(seg.points[::max(1, math.ceil(len(seg.points) / est.config.points_per_cloud))])
    track.visible_only = True
    track.observations += 1
    track.last_seen = stamp
    track.existence = min(.9, track.existence + .2 * (1. - track.existence))
    track.absent_views.clear()
    track.settled = True
    track.predicted_spot = None
    return True


def competing(tracks, target):
    """Two overlapping objects at the requested grasp cannot be identified by proximity."""
    p = target.pos
    for t in tracks.values():
        if t is target or t.held or t.carried:
            continue
        if abs(float(t.top() - target.top())) > .05:
            continue
        if t.footprint > 2 * target.footprint:
            continue  # large support, not a competing load
        radius = .5 * max(target.footprint, t.footprint)
        if math.dist(p[:2], t.pos[:2]) < radius:
            return True
    return False


def needs_measurement(tracks, t):
    if t.held or t.carried:
        return False
    if corrections.active(t, "center_m") and corrections.active(t, "size_m"):
        return False
    return t.visible_only and (t.category == "unknown" or competing(tracks, t))


def unverified(t):
    return bool(t.held and t.grasp_association and not t.grasp_association.get("identityVerified"))


def checked_after_grasp(t, field):
    return (corrections.active(t, field) and
            t.python_fields[field].get("stamp", -math.inf) > t.grasp_association.get("recordedAt", math.inf))


def public(t, obj):
    """Do not turn an intended pickup into visual evidence that the load has that identity."""
    if t.visible_only:
        obj["geometrySource"] = ("python" if corrections.active(t, "size_m") else "visible_rgbd")
    if not unverified(t):
        return obj
    obj["loadIdentity"] = "unverified"
    obj["preGraspLabel"] = t.grasp_association.get("category", "unknown")
    if not checked_after_grasp(t, "label"):
        if "label" in obj:
            obj["label"] = "unknown"
        if "category" in obj:
            obj.update(category="unknown", categories={"unknown": 1.}, categoryVoteShare=None)
        obj["affordances"] = []
    if not checked_after_grasp(t, "size_m"):
        obj["geometrySource"] = "pre_grasp_estimate"
    return obj
