"""Evidence summaries and representative alternatives for a queried Ego track.

All results are computed from robot-side beliefs. Vote shares, covariance and
sample ranges have distinct meanings; none is a calibrated probability of success.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from steward.ego.estimator import SQUARE_SIDES

from steward.ego.corrections import DEFAULT_LIMITS, issues


def _number(value):
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _vec(value):
    if value is None:
        return None
    try:
        result = [_number(x) for x in value]
    except TypeError:
        return None
    return result if len(result) == 3 and None not in result else None


def _size(track):
    value = _vec(track.size)
    return value if value and min(value) > 0 else None


def _sigma(track):
    var = _vec(track.var)
    return [math.sqrt(v) for v in var] if var and min(var) >= 0 else None


def _state(track, target_id, kind):
    yaw = _number(track.yaw)
    return {"kind": kind, "track_id": target_id, "candidate_id": track.id,
            "label": track.category, "center_m": _vec(track.pos), "size_m": _size(track),
            "yaw_deg": math.degrees(math.remainder(yaw, math.tau)) if yaw is not None else None}


def _votes(counts):
    positive = {k: float(v) for k, v in counts.items()
                if isinstance(k, str) and _number(v) is not None and float(v) > 0}
    if not positive:
        return []
    scale = max(positive.values())
    total = sum(v / scale for v in positive.values())
    return [{"label": k, "count": v, "vote_share": v / scale / total}
            for k, v in sorted(positive.items(), key=lambda pair: (-pair[1], pair[0]))]


def _association_candidates(track, tracks, nominal, sigma):
    if not nominal["center_m"] or not nominal["size_m"] or not sigma:
        return []
    ranked = []
    for other in tracks.values() if isinstance(tracks, Mapping) else tracks:
        if other.id == track.id or other.held != track.held or other.held_by != track.held_by:
            continue
        if other.carried_by != track.carried_by:
            continue
        s, p, dims = _sigma(other), _vec(other.pos), _size(other)
        if not s or not p or not dims:
            continue
        # Labels never establish identity. Compare shapes independent of XY axis naming.
        a = sorted(nominal["size_m"][:2]) + nominal["size_m"][2:]
        b = sorted(dims[:2]) + dims[2:]
        if any(max(x, y) / min(x, y) > 1.5 for x, y in zip(a, b)):
            continue
        displacement = [x - y for x, y in zip(nominal["center_m"], p)]
        errors = [math.hypot(x, y) for x, y in zip(sigma, s)]
        normalized = [d / sd if sd else (math.inf if d else 0.) for d, sd in zip(displacement, errors)]
        distance = math.hypot(*normalized)
        if distance <= 2.0:
            ranked.append((distance, other.id, other))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [{**_state(t, track.id, "identity"), "distance_in_combined_sigma": d}
            for d, _, t in ranked[:2]]


def _complete_boxes(track, now, max_age, cutoff):
    """Use one accepted, uncut raw measurement per distinct fresh acquisition time."""
    by_time = {}
    for obs in getattr(track, "rgbd_measurements", ()):
        stamp = _number(obs.get("stamp"))
        if (obs.get("entity") != track.id or stamp is None or now is None or not 0 <= now - stamp <= max_age
                or (cutoff is not None and stamp <= cutoff) or stamp in by_time):
            continue
        center, dims = _vec(obs.get("centreM")), _vec(obs.get("visibleSizeM"))
        if (obs.get("truncated") is not False or _number(obs.get("invalidDepthFraction")) != 0
                or not center or not dims or min(dims) <= 0):
            continue
        across = list(obs.get("across", [False, False]))
        observed_yaw, yaw = _number(obs.get("boxYawRad")), _number(track.yaw)
        if observed_yaw is not None and yaw is not None and abs(math.cos(observed_yaw - yaw)) < math.sqrt(.5):
            dims[0], dims[1] = dims[1], dims[0]
            across.reverse()
        by_time[stamp] = {"stamp": stamp, "camera": obs.get("camera"), "center": center, "size": dims,
                          "coverage": [*across, obs.get("bottomSeen") is True], "semantics": obs.get("semantics") or {}}
    return [by_time[t] for t in sorted(by_time)]


def describe_belief(track, tracks, sources, *, field_history=None, now=None, tolerances=None,
                    include_neighbors=True):
    """Return a JSON-safe, read-only summary for one track.

    field_history is {track_id: {field: {frame: handle, stamp: sensor_time}}}.
    Supply now in robot time. Per-action limits override the heuristic defaults.
    Use include_neighbors=False for bulk summaries to keep total processing linear.
    """
    nominal = _state(track, track.id, "nominal")
    sigma = _sigma(track)
    yaw_var = _number(track.yaw_var)
    yaw_sigma = math.degrees(math.sqrt(yaw_var)) if yaw_var is not None and yaw_var >= 0 else None
    period = None
    if nominal["size_m"]:
        x, y = nominal["size_m"][:2]
        period = 90 if min(x, y) >= SQUARE_SIDES * max(x, y) else 180
    limits = dict(DEFAULT_LIMITS)
    for key, val in (tolerances or {}).items():
        key = "center_m" if key == "position_m" else key
        if key in limits and (n := _number(val)) is not None and n > 0:
            limits[key] = n
    now = _number(now)
    last_seen = _number(track.last_seen)
    history = (field_history or {}).get(track.id, {})
    frame = (sources or {}).get(track.id)
    placement = track.placement or {}
    obs = placement.get("observation") or {}
    released_at = _number(placement.get("releasedAt"))
    post_stamp = _number(obs.get("stamp"))
    fresh_release = post_stamp is not None and released_at is not None and post_stamp > released_at
    raw = track.manipulation_view or {}
    raw_stamp = _number(raw.get("stamp"))
    assembly_stamp = _number((track.assembly_observation or {}).get("stamp"))
    ledger = getattr(track, "rgbd_measurements", ())
    newest = max(ledger, key=lambda r: r["stamp"], default={})
    independent = [s for s in (raw_stamp, assembly_stamp, _number(newest.get("stamp")),
                               post_stamp if fresh_release else None) if s is not None]
    last_observation = max(independent, default=None)
    notes = []
    conflicts = issues(track, now) if now is not None else {}
    if track.python_handoff_at is not None and (not newest or newest["stamp"] <= track.python_handoff_at):
        notes.append("returned to native fusion; awaiting a new observation")
    if track.held or track.carried_by:
        notes.append("pose follows gripper or carrier")
    if (track.predicted_spot is not None or not track.settled or (placement and not fresh_release)):
        notes.append("release or motion lacks a settled independent measurement")
    if getattr(track, "restored_prior", None) is not None:
        notes.append("track was restored as a prior")
    if track.absent_views:
        notes.append("target missing in later views")
    if track.pinned:
        notes.append("track is protected against visual updates")
    rejection = track.interface_sample_status.get("outcome")
    if rejection in ("fusion_rejected", "swollen_union", "hollow_union"):
        notes.append("last raw proposal was rejected by native geometry fusion")
    if (_number(track.mean_invalid) or 0.) > .1 or (
            raw.get("truncated") or obs.get("truncated") or newest.get("truncated")
            or (_number(newest.get("invalidDepthFraction")) or 0.) > .1
            or (_number(raw.get("invalidDepthFraction")) or 0.) > .1):
        notes.append("truncated or incomplete depth")
    last_write = max((t for entry in history.values() if (t := _number(entry.get("stamp"))) is not None),
                     default=None)
    created_by_python = any(entry.get("created") for entry in history.values())
    # New native-track corrections preserve native last_seen. For older logs with
    # only a frame handle, a Python write itself may have advanced that clock.
    native_clock = not frame or (history and not created_by_python)
    if created_by_python and last_write is not None and last_seen is not None and last_seen > last_write:
        native_clock = bool(track.recent or independent)
    # An old, partial or occluded observation still has a real timestamp; its
    # quality is reported separately. A restored prior has no local exposure.
    if native_clock and not hasattr(track, "restored_prior") and track.observations > 0 and last_seen is not None:
        last_observation = max(last_observation if last_observation is not None else last_seen, last_seen)
    if now is None or last_observation is None:
        notes.append("age of sensor evidence unknown")
    elif not 0 <= now - last_observation <= limits["max_age_s"]:
        notes.append("sensor evidence outside requested freshness window")

    grasp = _number(track.held_since)
    cutoffs = [track.python_handoff_at, released_at, grasp if grasp and grasp > 0 else None, _number(track.interface_motion_at)]
    for fieldname in ("center_m", "size_m", "yaw_deg"):
        cutoffs.append(_number((history.get(fieldname) or {}).get("stamp")))
    cutoff = max((t for t in cutoffs if t is not None), default=None)
    complete = _complete_boxes(track, now, limits["max_age_s"], cutoff)
    cloud_count = len(track.voxels) if track.voxels is not None else 0
    fields = {}

    def field(name, status, reason, uncertainty, source, evidence_stamp=None):
        entry = history.get(name) or {}
        stamp = last_observation if evidence_stamp is None else evidence_stamp
        if entry.get("state") == "superseded_by_motion":
            if track.held or track.carried or track.predicted_spot is not None:
                source, status, reason = "motion_prediction", "uncertain", "pre-motion pose retired"
        elif "value" in entry:
            source = "python_measurement"
            stamp = _number(entry["stamp"])
            if entry["state"] == "python_preferred":
                status, reason = "uncertain", "independent program views agree; repeated source discrepancy downweighted"
            elif name in conflicts or entry["state"] != "corroborated":
                status, reason = "uncertain", conflicts.get(name) or "program estimate awaiting independent observations"
            else:
                source = "python_with_independent_rgbd"
                stamp = _number(entry["checked_at"])
        elif entry:
            write_stamp = _number(entry.get("stamp"))
            annotated = (name == "label" and track.label is not None or
                         name == "affordances" and track.annotated_affordances is not None)
            if annotated or last_observation is None or write_stamp is None or last_observation <= write_stamp:
                source = "python_measurement"
                stamp = write_stamp
                if status == "supported":
                    status, reason = "uncertain", "Python write lacks subsequent independent confirmation"
            else:
                source += "_after_python_write"
        elif frame and not history:
            source = "field_origin_unknown_with_python_history"
            if status == "supported":
                status, reason = "uncertain", "last Python write was recorded only at track level"
        if stamp is not None and now is not None and not 0 <= now - stamp <= limits["max_age_s"]:
            if status == "supported":
                status = "uncertain"
            reason += "; field evidence outside requested freshness window"
        if name in conflicts:
            status, reason = "uncertain", conflicts[name]
        if status != "supported" and "axis_status" in uncertainty and (
                name in conflicts or entry.get("state") in {"proposed", "disputed", "conflict", "python_preferred"}):
            uncertainty["axis_status"] = dict.fromkeys("xyz", "uncertain")
        item = {"status": status, "source": source, "stamp": stamp,
                "reason": reason, "uncertainty": uncertainty}
        if entry:
            item["last_python_write"] = {"frame": entry.get("frame"), "stamp": _number(entry.get("stamp"))}
        fields[name] = item

    votes = _votes(track.category_counts)
    dominant = bool(votes and votes[0]["label"] == nominal["label"] and votes[0]["vote_share"] >= .8)
    label_cutoff = _number((history.get("label") or {}).get("stamp"))
    semantic = [r for r in complete if r["semantics"] and (label_cutoff is None or r["stamp"] > label_cutoff)]
    scores = [_number(r["semantics"].get(nominal["label"])) or 0. for r in semantic]
    mean_score = sum(scores) / len(scores) if scores else None
    competing = {}
    for row in semantic[-2:]:
        for name, value in row["semantics"].items():
            score = _number(value)
            if name != nominal["label"] and score is not None and score >= .6:
                competing[name] = max(score, competing.get(name, 0.))
    label_supported = (dominant and len(scores) >= 2 and all(v >= .6 for v in scores[-2:])
                       and not competing and not notes and (not track.label or (history.get("label") or {}).get("state") == "corroborated"))
    field("label", "supported" if label_supported else "uncertain" if votes or track.label else "unknown",
          "dominant category across observations" if label_supported else
          "recent sensor evidence also supports a competing category" if competing else
          "annotation, ambiguous votes, or insufficient recent observations",
          {"votes": votes[:4], "semantic_views": len(semantic), "mean_semantic_score": mean_score,
           "competing_sensor_scores": competing,
           "lifetime_semantic_views": int(track.semantic_views),
           "interpretation": "normalized estimator counts and segmenter scores, uncalibrated"},
          "annotation" if track.label else "estimator_category_counts", semantic[-1]["stamp"] if semantic else None)
    if nominal["label"] == "unknown":
        fields["label"]["status"] = "unknown"
    evidence_stamp = complete[-1]["stamp"] if complete else None
    center_axes = {axis: "supported" if sigma and nominal["center_m"] and not notes and len(complete) >= 2
                   and 2 * sigma[i] <= limits["center_m"]
                   and all(abs(r["center"][i] - nominal["center_m"][i]) <= limits["center_m"] for r in complete[-2:])
                   else "uncertain" for i, axis in enumerate("xyz")}
    center_ok = all(v == "supported" for v in center_axes.values())
    field("center_m", "supported" if center_ok else "uncertain" if nominal["center_m"] else "unknown",
          "two uncut depth boxes agree within requested tolerance" if center_ok else
          "insufficient independent depth agreement, freshness, or precision",
          {"sigma_m": sigma, "axis_status": center_axes, "kind": "estimator per-axis standard deviations, uncalibrated"},
          "estimator_pose", evidence_stamp)
    dims = nominal["size_m"]
    size_bounds = [[min(v), max(v)] for v in zip(*(r["size"] for r in complete))] if complete else None
    covered = [any(r["coverage"][i] for r in complete) and
               (i == 2 or track.interface_axis_consistent is not False) for i in range(3)]
    size_axes = {axis: "supported" if covered[i] and dims and not notes and len(complete) >= 2
                 and max(abs(v - dims[i]) for v in size_bounds[i]) <= limits["size_m"] else "uncertain"
                 for i, axis in enumerate("xyz")}
    extent_ok = all(v == "supported" for v in size_axes.values())
    field("size_m", "supported" if extent_ok else "uncertain" if dims else "unknown",
          "measured horizontal spans and base agree with multiple uncut boxes" if extent_ok else
          "full spans or base unconfirmed, sample spread or freshness may exceed tolerance",
          {"observed_extent_range_m": size_bounds, "axis_status": size_axes,
           "kind": "sample extrema, not a bound on hidden surfaces"}, "estimator_visible_geometry", evidence_stamp)
    field("yaw_deg", "uncertain" if nominal["yaw_deg"] is not None else "unknown",
          "box-axis fits cannot resolve directed heading",
          {"axis_period_deg": period, "axis_sigma_deg": yaw_sigma, "directed_verified": False}, "estimated_box")
    # A shaft's measured end polarity can identify its *feature* heading. It
    # does not define a front for an arbitrary fitted box or a task identity.
    feature = track.tool_feature or {}
    axis, feature_stamp = _vec(feature.get("axis")), _number(feature.get("stamp"))
    if (not notes and feature.get("polarityObserved") is True and feature.get("source") == "rgbd_endpoint_width"
            and axis and feature_stamp is not None and now is not None and 0 <= now-feature_stamp <= limits["max_age_s"]
            and (cutoff is None or feature_stamp > cutoff) and math.hypot(*axis[:2]) > .5 * math.hypot(*axis)):
        fields["yaw_deg"]["uncertainty"]["directed_feature"] = {
            "source": "rgbd_endpoint_width", "stamp": feature_stamp,
            "shaft_heading_deg": math.degrees(math.atan2(axis[1], axis[0])),
            "interpretation": "projected polarity of the observed shaft",
        }
    affordance = track.annotated_affordances
    field("affordances", "uncertain", "action feasibility needs independent action evidence",
          {"kind": "unverified action properties"}, "annotation" if affordance is not None else "category_size_prior")
    neighbors = _association_candidates(track, tracks, nominal, sigma) if include_neighbors else []
    field("identity", "uncertain" if neighbors else "unknown",
          "nearby compatible track associations overlap" if neighbors else
          "no independently established physical identity",
          {"candidate_track_ids": [x["candidate_id"] for x in neighbors], "neighbors_checked": include_neighbors,
           "kind": "possible geometric associations, uncalibrated"}, "track_association")

    alternatives = [nominal, *neighbors]
    if nominal["center_m"] and sigma:
        for i, name in enumerate("xyz"):
            if not sigma[i]:
                continue
            for offset in (-sigma[i], sigma[i]):
                center = nominal["center_m"].copy()
                center[i] += offset
                if math.isfinite(center[i]):
                    alternatives.append({**nominal, "kind": "position", "center_m": center, "axis": name,
                                         "offset_m": offset})
    if dims and size_bounds and len(complete) >= 2 and not notes:
        for i, name in enumerate("xyz"):
            if covered[i]:
                for endpoint in sorted(set(size_bounds[i])):
                    if not math.isclose(endpoint, dims[i], abs_tol=1e-6):
                        measured = dims.copy()
                        measured[i] = endpoint
                        alternatives.append({**nominal, "kind": "size", "axis": name, "size_m": measured})
    if period and nominal["yaw_deg"] is not None:
        for angle in range(period, 360, period):
            alternatives.append({**nominal, "kind": "yaw", "yaw_deg": math.remainder(nominal["yaw_deg"] + angle, 360.)})
    labels = [v for v in votes if v["label"] != nominal["label"]
              and (v["vote_share"] >= .1 or math.isclose(v["vote_share"], .1))]
    categories = {row["label"]: {"vote_share": row["vote_share"]} for row in labels}
    for name in sorted(competing, key=competing.get, reverse=True):
        categories.setdefault(name, {})["sensor_score"] = competing[name]
    for name in sorted(categories, key=lambda key: (-competing.get(key, 0.), -categories[key].get("vote_share", 0.)))[:2]:
        alternatives.append({**nominal, "kind": "category", "label": name, **categories[name]})
    supported = {name: nominal[name] for name, item in fields.items()
                 if item["status"] == "supported" and name in nominal}
    return {"track_id": track.id, "fields": fields, "supported": supported, "alternatives": alternatives,
            "last_seen": last_seen, "last_observation_stamp": last_observation, "last_python_frame": frame,
            "limits": limits, "cautions": notes, "complete_box_samples": len(complete),
            "complete_captures": [{k: r[k] for k in ("stamp", "camera")} for r in complete],
            "untimed_geometry_history_rows": len(track.recent),
            "occupied_voxel_count": cloud_count, "assessment": "heuristic, conditional on observed track and action tolerances"}
