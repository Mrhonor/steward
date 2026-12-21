"""A per-episode registry for measurements published by the agent. No visual inference."""
from __future__ import annotations

from copy import copy
import json
import math
import re

import numpy as np

from steward.ego.estimator import Track
from steward.ego import track_motion
from steward.ego.priors import default_affordances


class ProgramTracks:
    """Only explicit key/ID updates associate objects. Motor feedback can move a held pose."""

    def __init__(self):
        self.lost = {}
        self.revision = 0
        self.last_action = None

    def snapshot(self, robot):
        rows = []
        for ref, t in (robot.estimator.tracks | self.lost).items():
            if ref not in robot.program_sources:
                continue
            state = ("lost" if ref in self.lost else "held" if t.held else
                     "predicted" if t.python_needs_pose or t.predicted_spot is not None or t.placement
                     or t.interface_motion_at > t.last_seen else "measured")
            rows.append(dict(id=ref, key=t.python_key, state=state, revision=t.python_revision,
                             label=t.label if not t.held else "unknown", reported_label=t.label,
                             center_m=t.pos.tolist(), size_m=t.size.tolist(), yaw_deg=math.degrees(t.yaw),
                             navigation_geometry=track_motion.envelope(t), grasp_offset_m=t.python_grasp_offset,
                             requires_measurement=t.python_needs_pose, affordances=t.affordances, affordances_source=(
                                 'program' if t.annotated_affordances is not None else 'default'),
                             last_position_stamp=t.last_seen, frame=robot.program_sources[ref]))
        return rows

    def commit(self, robot, rows, frame_id, stamp, snapshot):
        """Called under the runtime lock. Publish the entire transaction or none of it."""
        from steward.ego.program_belief import FIELDS, describe, scalar, vector

        est = robot.estimator
        before = {r["id"]:r for r in json.loads(str(snapshot["program_tracks_json"]))}
        active, lost = dict(est.tracks), dict(self.lost)
        keys, sources = dict(robot.program_keys), dict(robot.program_sources)
        ids, changed, log, writes = copy(est._ids), set(), [], []
        for row in rows:
            row = track_motion.normalize(row)
            residual = None
            if not isinstance(row, dict):
                raise ValueError("each measurement must be an object")
            op = row.get("op", "measure")
            allowed = FIELDS | {"op", "navigation_geometry", "grasp_offset_m"} if op == "measure" else {"id", "key", "op"}
            if op not in ("measure", "lost", "retire") or set(row) - allowed:
                raise ValueError("supply measurements, or op lost / retire")
            ref, key = row.get("id"), row.get("key")
            if key is not None and (not isinstance(key, str) or not key.strip() or len(key) > 64):
                raise ValueError("invalid stable key")
            if ref is not None and (not isinstance(ref, str) or not re.fullmatch(r"e:[0-9]+", ref)):
                raise ValueError("invalid object id")
            if ref and key and keys.get(key) != ref:
                raise ValueError("key and id do not match")
            ref = ref or keys.get(key)
            if ref in changed:
                raise ValueError("duplicate update in one transaction")
            if ref is None:
                if not key or op != "measure" or not {"label","center_m","size_m"} <= row.keys():
                    raise ValueError("new tracks need key, label, center_m, size_m")
                ref = f"e:{next(ids)}"
                t = Track(ref, {}, np.zeros(3), np.full(3, .01**2), 0., .01, np.ones(3),
                          0, stamp, stamp, python_created=True, python_key=key)
                keys[key] = ref
                prev, action = None, "created"
            else:
                t = active.get(ref) or lost.get(ref)
                seen = before.get(ref)
                if not t or not seen or ref not in sources or seen["revision"] != t.python_revision:
                    raise ValueError("missing or changed track, read a fresh snapshot")
                if (t.held != (seen["state"] == "held") or
                        seen["center_m"] != t.pos.tolist() or stamp < t.last_seen or
                        stamp < float((t.placement or {}).get("releasedAt", -math.inf))):
                    raise ValueError("track moved or observation is stale")
                if t.held or t.carried or t.pinned:
                    if op != "measure" or row.keys() & {"center_m","yaw_deg","sigma_m","navigation_geometry","grasp_offset_m"}:
                        raise ValueError("motion owns this pose until release")
                t = copy(t)
                key, prev = t.python_key, describe(t)
                action = "updated"
            changed.add(ref)
            t.python_revision += 1
            if op == "measure":
                if not row.keys() - {"key", "id", "op"}:
                    raise ValueError("no measurement supplied")
                if ref in lost:
                    if "center_m" not in row:
                        raise ValueError("recover a lost object with a fresh center_m")
                    lost.pop(ref)
                    action = "reacquired"
                if "center_m" in row:
                    t.pos = vector(row, "center_m", -30., 30.)
                    if t.python_needs_pose and t.placement:
                        planned = t.placement.get("expectedXYM")
                        if planned is not None:
                            distance = math.dist(t.pos[:2], planned[:2])
                            limit = track_motion.position_limit(t.size[:2])
                            residual = dict(expectedXYM=list(planned[:2]), measuredXYM=t.pos[:2].tolist(),
                                            deltaXYM=distance, limitM=limit, status=(
                                                "mismatch" if distance > limit else "consistent"))
                    t.python_needs_pose = False
                    t.predicted_spot = t.placement = None
                    t.last_seen = stamp
                    t.observations += 1
                if "size_m" in row:
                    t.size = vector(row, "size_m", .001, 15.)
                if "navigation_geometry" in row:
                    t.python_navigation = track_motion.navigation(row["navigation_geometry"])
                if "grasp_offset_m" in row:
                    offset = row["grasp_offset_m"]
                    t.python_grasp_offset = None if offset is None else track_motion.pair(offset,"grasp_offset_m")
                if t.python_grasp_offset and any(abs(dx) >= extent/2 for dx, extent in
                                                 zip(t.python_grasp_offset, t.size[:2])):
                    raise ValueError("grasp_offset_m must be inside the measured footprint")
                if "label" in row:
                    label = row["label"]
                    if not isinstance(label, str) or not label.strip() or len(label)>64:
                        raise ValueError("invalid label")
                    t.label, t.category_counts = label, {label:1.}
                if "affordances" in row:
                    names = row["affordances"]
                    if names is not None and (not isinstance(names,list) or len(names)>24 or any(
                            not isinstance(v,str) or not v or len(v)>64 for v in names)):
                        raise ValueError("affordances must be a list, or null to restore defaults")
                    t.annotated_affordances = None if names is None else list(names)
                if "yaw_deg" in row:
                    t.yaw = math.radians(scalar(row, "yaw_deg", 0., -360., 360.))
                if "sigma_m" in row:
                    t.var = np.full(3, scalar(row, "sigma_m", .01, .0001, 2.)**2)
                t.existence = scalar(row, "confidence", t.existence if prev else .90, 0., 1.)
                active[ref], sources[ref] = t, frame_id
            elif op == "lost":
                if ref in lost:
                    raise ValueError("track is already lost")
                active.pop(ref)
                lost[ref], action = t, "lost"
            else:
                active.pop(ref, None)
                lost.pop(ref, None)
                sources.pop(ref)
                keys.pop(key)
                action = "retired"
            log.append(dict(id=ref, key=key, operation=action, before=prev, measured=row,
                            after=describe(t) if ref in active else None, revision=t.python_revision))
            writes.append(dict(id=ref, key=key, operation=action, revision=t.python_revision,
                               **({"center_m":t.pos.tolist(),"label":t.label} if ref in active else {})))

            if ref in active:
                if residual is not None:
                    log[-1]["placement_check"] = writes[-1]["placement_check"] = residual
                writes[-1]["navigation_geometry"] = track_motion.envelope(t)
                writes[-1]["affordances"] = t.affordances
                if t.annotated_affordances is not None:
                    defaults = default_affordances(t.category, t.footprint, t.bottom(), t.top())
                    if set(defaults) != set(t.affordances):
                        writes[-1]["replacedDefaults"] = defaults
                        writes[-1]["hint"] = (
                            "Your affordances replace planner defaults. Exact names include graspable, "
                            "support-surface (place on), receptacle (place in), pourable (pour). "
                            "Update this id with affordances=None to restore defaults; [] disables all."
                        )

        robot._audit("python-object-writes.jsonl", dict(mode=robot.belief_mode, policy="tracks",
                     frame=frame_id, stamp=stamp, episode=robot._episode, objects=log))
        est._ids, est.tracks, self.lost = ids, active, lost
        robot.program_keys, robot.program_sources = keys, sources
        for w in writes:
            if "placement_check" in w and self.last_action and self.last_action["detail"].get("target") == w["id"]:
                self.last_action = {**self.last_action, "placement_check": w["placement_check"]}
        self.revision += 1
        est.version += 1
        robot._keep_motion_belief()
        robot._publish_view_scene()
        return writes
