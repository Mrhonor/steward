"""Opt-in Ego Runtime policies for robot-authored object measurements."""
from __future__ import annotations

from copy import copy
import json
import math
import os
import re
import time
from threading import local

import numpy as np

from steward.assembly_profile import enabled as assembly_enabled
from steward.ego import corrections, measured_geometry, track_motion
from steward.ego.estimator_plugins import EstimatorPlugins
from steward.ego.runtime_hooks import route_context
from steward.ego.estimator import ProgramEstimator, Track
from steward.ego.program_tracks import ProgramTracks
from steward.ego.action_review import ActionReview
from steward.ego.review_evidence import validate_review
from steward.ego.runtime import EgoRuntime

MODES = ("python-only", "correct-egostate")
FIELDS = {"id", "key", "label", "center_m", "size_m", "yaw_deg", "sigma_m", "confidence", "affordances"}

REVIEW_GUIDE = (
    'Call ego_run_python. Read ticket=json.loads(str(f["action_review_json"])) from f0.npz. '
    'Inspect the affected object or destination in the new RGB-D frame. Set result["action_review"] '
    'with id=ticket["id"], verdict (confirmed/corrected/inconclusive), finding (what you measured '
    'and how it changes the next action), roi=[x0,y0,x1,y1] (exclusive end), and depth_median_mm '
    '(positive pixels) or rgb_mean (three channels) measured in that ROI. Use ego_updates if '
    'the tracks need correction. If inconclusive, take another view. Predict again after review.'
)


def vector(row, name, lower, upper):
    value = np.asarray(row[name], dtype=float)
    if value.shape != (3,) or not np.all(np.isfinite(value)) or np.any(value < lower) or np.any(value > upper):
        raise ValueError(f"{name} must contain three finite values in [{lower},{upper}]")
    return value


def scalar(row, field, default, low, high):
    value = float(row.get(field, default))
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{field} must be in [{low},{high}]")
    return value


def describe(t):
    return {"id": t.id, "label": t.category, "center_m": t.pos.tolist(), "size_m": t.size.tolist(),
            "yaw_deg": math.degrees(t.yaw), "sigma_m": t.sigma, "confidence": t.existence,
            "held": t.held, "affordances": list(t.affordances), "last_seen": t.last_seen}


class ProgramBeliefRuntime(EgoRuntime):
    estimator_class = ProgramEstimator

    def __init__(self, *args, belief_mode, **kwargs):
        if belief_mode not in MODES:
            raise ValueError(f"unknown Python belief mode: {belief_mode}")
        self.belief_mode = belief_mode
        policy = os.environ.get("STEWARD_RGBD_ESTIMATOR", "measured")
        if belief_mode == "correct-egostate" and policy not in ("measured", "classic"):
            raise ValueError("STEWARD_RGBD_ESTIMATOR must be measured or classic")
        self.measured_objects = (belief_mode == "correct-egostate" and policy == "measured"
                                 and not assembly_enabled())
        self.registry = ProgramTracks() if belief_mode == "python-only" and policy == "tracks" else None
        self.program_keys = {}
        self.program_sources = {}
        self.program_planning = local()
        self.action_review = ActionReview()
        self._last_reviewed_job = None
        super().__init__(*args, **kwargs)
        self.estimator.strict_grasp_identity = belief_mode == "correct-egostate" or self.registry is not None
        self.plugins = EstimatorPlugins(self) if belief_mode == "correct-egostate" else None
        # Preserve the original pure-Python control when runtime hooks are disabled.
        self.extension_manager = self.plugins
        if self.plugins is None and os.getenv("STEWARD_RUNTIME_PLUGINS") == "1":
            self.extension_manager = EstimatorPlugins(self)
        if self.extension_manager:
            self.executor.pipeline = self.extension_manager.pipeline
        self.estimator.plugins = self.plugins
        self.estimator.measured_objects = self.measured_objects
        if self.registry and not assembly_enabled():
            for planner in (self.esim, *self._arm_esims.values()):
                planner.program_motion = True

    def stop(self):
        try:
            super().stop()
        finally:
            if self.extension_manager:
                self.extension_manager.close()

    def control(self):
        return {**super().control(), "pythonBeliefMode": self.belief_mode,
                **({"runtimePlugins": True} if self.extension_manager else {}),
                **({"rgbdEstimator": "tracks"} if self.registry else {}),
                **({"estimatorPlugins": True, "rgbdEstimator": "measured" if self.measured_objects else "classic"}
                   if self.plugins else {})}

    def _restart(self):
        if self.extension_manager:
            self.extension_manager.reset()
        super()._restart()
        self.estimator.plugins = self.plugins
        self.estimator.measured_objects = self.measured_objects
        self.estimator.strict_grasp_identity = self.belief_mode == "correct-egostate" or self.registry is not None
        self.program_keys.clear()
        self.program_sources.clear()
        if self.registry:
            self.registry = ProgramTracks()
        self.action_review = ActionReview()
        self._last_reviewed_job = None

    def _poll_once(self, *args, **kwargs):
        if self.belief_mode == "correct-egostate":
            return super()._poll_once(*args, **kwargs)
        frame = self.link.sensors()
        with self._lock:
            if self._new_episode(frame):
                self._restart()
            self.perception_mode = "python-only"
            # Body feedback carries a held object forward. No detector, mapper, segmenter or
            # fixed image-fitting code creates or updates an object track in this condition.
            self.estimator.update_body(frame)
            self._keep_motion_belief()
            self._publish_view_scene()

    def _fresh_look(self, target_id):
        # Native pick and post-release callbacks normally run their own detector here.
        return False if self.belief_mode == "python-only" else super()._fresh_look(target_id)

    def observe(self):
        if self.belief_mode == "python-only":
            raise ValueError("Use ego_run_python for visual observations in python-only mode")
        return super().observe()

    def summary(self):
        report = super().summary()
        if self.belief_mode == "python-only":
            report = {k: report[k] for k in ("t", "self", "currentSkill", "perception") if k in report}
        with self._lock:
            # Same public camera IDs as public_frame(). The first is the default.
            report["rgbdCameras"] = list(self.estimator.cameras)
            # Describe only commands accepted by the active object policy.
            if self.registry:
                operations = ("Measure by stable key or id. On idle tracks use op=lost or op=retire. "
                              "affordances=null restores defaults. [] removes all.")
            elif self.belief_mode == "correct-egostate":
                operations = ("Measure by key or observed id. For an idle managed object, send only id and "
                              "op=release to return a corrected native track to the estimator, or "
                              "op=retire for a Python-created track. These operations never move the gripper.")
            else:
                operations = ("Create by stable key and update by key or id. Measurements only. "
                              "No delete, retire or release. Reuse the same key for the same object.")
            report["programOperations"] = operations
            self._sync_review_job(self.executor.current)
            if self.registry:
                report["programTracks"] = self.registry.snapshot(self)
                report["lastMotion"] = self.registry.last_action
                if not assembly_enabled():
                    report["motionPolicy"] = track_motion.GUIDE
            if self.plugins:
                report["trackLifecycle"] = self.estimator.lifecycle.report(self.estimator)
            if self.plugins and (self.plugins.current or self.plugins.last_error or self.estimator.native_plugins):
                report["estimatorPlugin"] = self.plugins.status()
            if self.extension_manager:
                pipeline = self.extension_manager.pipeline
                if pipeline.fault or pipeline.last:
                    report["runtimePlugin"] = {"fault": pipeline.fault} if pipeline.fault else pipeline.last
            if self.action_review.pending:
                report["actionReview"] = {**self.action_review.pending, "instructions": REVIEW_GUIDE}
        return report

    def program_snapshot(self, episode):
        with self._lock:
            if episode != self._episode:
                raise ValueError("sensor episode changed; acquire a new observation")
            self._sync_review_job(self.executor.current)
            snapshot = {}
            if self.registry:
                snapshot["motion_revision"] = np.int64(self.registry.revision)
                snapshot["last_motion_json"] = np.array(json.dumps(self.registry.last_action, allow_nan=False))
                snapshot["program_tracks_json"] = np.array(json.dumps(self.registry.snapshot(self), allow_nan=False))
            if self.belief_mode == "correct-egostate":
                entities = []
                for track in self.estimator.tracks.values():
                    belief = self.estimator.field_belief(track.id, self.program_sources, include_neighbors=False)
                    obj = describe(track)
                    if self.measured_objects:
                        measured_geometry.public(track, obj)
                        obj["needsPythonBeforePick"] = measured_geometry.needs_measurement(self.estimator.tracks, track)
                    entities.append({**obj, "state": "Confirmed", "fieldEvidence": belief["fields"],
                                     "supported": belief["supported"],
                                     "correction": corrections.describe(track, self.estimator.stamp),
                                     "graspAssociation": track.grasp_association if track.held else None})
                snapshot.update(track_lifecycle_json=np.array(json.dumps(
                                    self.estimator.lifecycle.report(self.estimator, detail=True), allow_nan=False)),
                                ego_objects_json=np.array(json.dumps(entities, allow_nan=False)),
                                belief_stamp=np.float64(self.estimator.stamp))
            if self.action_review.pending:
                snapshot["action_review_json"] = np.array(json.dumps(self.action_review.pending, allow_nan=False))
            return snapshot

    def review_version(self):
        """Capture before sensor acquisition; two observations may share paused-world time."""
        with self._lock:
            self._sync_review_job(self.executor.current)
            return self._generation, self.action_review.revision

    def _audit_trigger(self, previous):
        if self.action_review.pending and previous != self.action_review.revision:
            if self.plugins:
                ticket = self.action_review.pending
                self.plugins.events.append(dict(kind="review", reason=ticket["reason"], skill=ticket["skill"]))
            self._audit("python-action-reviews.jsonl", {"event": "required", "episode": self._episode,
                        "stamp": self.estimator.stamp, "ticket": self.action_review.pending})

    def _sync_review_job(self, job):
        if job is None or job is self._last_reviewed_job or job.finished is None:
            return
        if self._receipt_generation.get(job.receipt) != self._generation:
            return
        previous = self.action_review.revision
        if ((self.plugins or self.registry) and job.skill == "pick" and job.state == "succeeded"):
            # Contact alone is insufficient to assert physical identity, even for the intended ID.
            held = self.estimator.tracks.get(self.estimator.held_id)
            if held is not None and not (held.grasp_association or {}).get("identityVerified"):
                job.message = f"gripper occupied; estimated load {held.id}, identity unverified"
        receipt = self.receipts[job.receipt]
        if self.plugins and job.skill == "pick":
            self.plugins.events.append(dict(kind="grasp", state=job.state, held_id=self.estimator.held_id,
                                            target=(receipt.get("plan") or {}).get("target")))
        if self.registry and not assembly_enabled():
            track_motion.feedback(self, job, receipt)
        self.action_review.finished(receipt, job.to_dict())
        if self.belief_mode == "correct-egostate" and (
                job.state in ("failed", "stopped") or self.action_review.revision != previous):
            for ref in self._affected_ids(receipt):
                track = self.estimator.tracks.get(ref)
                if track:
                    corrections.reliability.invalidate(track)
        self._last_reviewed_job = job
        self._audit_trigger(previous)

    def _skill_finished(self, job):
        super()._skill_finished(job)
        with self._lock:
            if self.executor.current is job:
                self._sync_review_job(job)

    def job(self, job_id):
        # A controller sets the terminal state before stamping the job and invoking
        # on_finish. A fast poll must never present that provisional state as final.
        with self._lock:
            current = self.executor.current
            if self.registry and current is not None and current.id == job_id:
                if current.finished is None:
                    return {**current.to_dict(), "state": "running"}
                self._sync_review_job(current)
            return super().job(job_id)

    def wait(self, job_id, timeout=120.):
        if not self.registry:
            return super().wait(job_id, timeout)
        deadline = time.monotonic() + timeout
        job = self.executor.wait(job_id, timeout)
        while job.finished is None and time.monotonic() < deadline:
            time.sleep(.01)
        return self.job(job_id)

    def _review_block(self, skill):
        ticket = self.action_review.pending
        if not ticket:
            return None
        if skill == "navigate" and "navigate" not in (ticket["skill"], (ticket.get("latestAnomaly") or {}).get("skill")):
            return None
        return f'Python review {ticket["id"]} required ({ticket["reason"]}, {ticket["skill"]}). {REVIEW_GUIDE}'

    @staticmethod
    def _affected_ids(receipt):
        plan = receipt.get("plan") or {}
        return {v for data in (receipt.get("params") or {}, plan)
                for k, v in data.items() if k in ("target", "object", "support", "on", "part", "body", "screw")
                and isinstance(v, str) and v.startswith("e:")}

    def _correction_check(self, receipt):
        if not (self.plugins or self.registry) or receipt["skill"] in ("navigate", "look_around"):
            return {}, []
        refs = self._affected_ids(receipt)
        if (self.measured_objects or self.registry) and receipt["skill"] == "place" and self.estimator.held_id:
            refs.add(self.estimator.held_id)
        revisions, problems = {}, []
        for ref in sorted(refs):
            t = self.estimator.tracks.get(ref)
            revisions[ref] = t.python_revision if t else None
            if self.registry:
                if t is None:
                    problems.append(f"{ref} is not active. Reobserve it before planning.")
                continue
            if (self.measured_objects and t and receipt["skill"] == "pick"
                    and ref == (receipt.get("params") or {}).get("target")
                    and measured_geometry.needs_measurement(self.estimator.tracks, t)):
                problems.append(f"{ref} is a visible patch with uncertain identity or overlap. "
                                "Use ego_run_python to verify center_m and size_m for the target. "
                                "Commit both using ego_updates or publish a separate object with a stable key.")
            if (self.measured_objects and t and receipt["skill"] == "place"
                    and measured_geometry.unverified(t) and t.grasp_association.get("overlapAtGrasp")
                    and not all(measured_geometry.checked_after_grasp(t, key) for key in ("label", "size_m"))):
                problems.append(f"{ref}: overlapping targets at pickup. Gripper contact cannot identify the load. "
                                "Use ego_run_python to inspect the held object and source area. "
                                "Update this held ID's label and size_m from a fresh observation via ego_updates. "
                                "Use on plus offset for a support surface; at means floor.")
            if t and (required := corrections.issues(t, self.estimator.stamp)):
                problems.append(f"{ref} needs ego_run_python: remeasure {required} and write these fields "
                                "using ego_updates with the same id/key. For repeated conflicts, get a fresh "
                                "depth-supported view from another camera position (>=20 mm baseline). "
                                "Inspect correction.fields before predicting again.")
        return revisions, problems

    def _consume_receipt(self, receipt):
        with self._lock:
            manager = self.extension_manager
            if manager and (manager.pipeline.fault or receipt.get("runtimeRevision", 0) != manager.revision):
                raise PermissionError("plugin changed or faulted; inspect and predict again")
            current = self.executor.current
            if current and current.state != "running" and current.finished is None:
                raise PermissionError("previous skill is finishing; check skill_status before moving")
            self._sync_review_job(current)
            issue = self._review_block(receipt["skill"])
            if issue:
                raise PermissionError(issue)
            if receipt.get("actionReviewRevision") != self.action_review.revision:
                raise PermissionError("receipt predates the current Python review; call ego_predict again")
            revisions, problems = self._correction_check(receipt)
            if revisions != receipt.get("correctionRevisions", {}):
                raise PermissionError("target or its measurement changed; call ego_predict again")
            if problems:
                raise PermissionError(" | ".join(problems))
            if self.registry and receipt.get("motionRevision") != self.registry.revision:
                raise PermissionError("motion or obstacle measurement changed; call ego_predict again")
            return super()._consume_receipt(receipt)

    def _drawer_plan(self, skill, target, distance=None, handle=None, axis=None):
        # A look-around may internally plan a drawer visit outside the receipt consumption path.
        with self._lock:
            self._sync_review_job(self.executor.current)
            issue = self._review_block(skill)
            if issue:
                return None, issue
        return super()._drawer_plan(skill, target, distance, handle, axis)

    def finish_program_cell(self, result, episode, frame_id, sample, version):
        """Commit a cell's writes and accept its review under the same episode/version check."""
        with self._lock:
            if episode != self._episode:
                raise ValueError("episode changed while the cell was running")
            current_version = self.review_version()
            if version is not None and current_version[0] != version[0]:
                raise ValueError("sensor session changed since capture; reobserve")
            ticket = self.action_review.pending
            has_review = isinstance(result, dict) and "action_review" in result
            if has_review:
                if not ticket or current_version != version or "action_review_json" not in sample:
                    raise ValueError("review changed since capture; inspect a fresh f0 frame")
                review = result["action_review"]
                validate_review(review, ticket, sample)
            reply = {}
            stamp = float(sample["stamp"])
            if isinstance(result, dict) and result.get("ego_updates"):
                reply["writes"] = self.commit_program_objects(result["ego_updates"], episode, frame_id, stamp, sample)
            if ticket:
                status = "required"
                if has_review:
                    status = "inconclusive" if review["verdict"] == "inconclusive" else "resolved"
                    self._audit("python-action-reviews.jsonl", {"event": status, "episode": episode, "stamp": stamp,
                                "frame": frame_id, "review": review, "ticket": ticket})
                    if status == "resolved":
                        self.action_review.resolve()
                reply["action_review"] = {"status": status, "id": ticket["id"],
                                          "next": "call ego_predict again" if status == "resolved" else REVIEW_GUIDE}
            return reply

    def _audit(self, name, data):
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with (self.out_dir / name).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(data, allow_nan=False, ensure_ascii=False) + "\n")

    def commit_program_objects(self, rows, episode, frame_id, stamp, snapshot):
        if not isinstance(rows, list) or not 1 <= len(rows) <= 48:
            raise ValueError("ego_updates must contain 1..48 object records")
        with self._lock:
            if episode != self._episode:
                raise ValueError("episode changed while the cell was running")
            if not math.isfinite(stamp):
                raise ValueError("measurement needs a finite sensor timestamp")
            if (self.plugins or self.registry) and getattr(self.executor.current, "state", None) == "running":
                raise ValueError("wait for the active skill to finish before correcting a moving scene")
            if self.registry:
                self._sync_review_job(self.executor.current)
                current = self.executor.current
                if current and current.finished is None:
                    raise ValueError("motion is finishing, wait for feedback and capture a fresh frame")
                if int(snapshot.get("motion_revision", -1)) != self.registry.revision:
                    raise ValueError("motion or measurements changed since capture; use a fresh frame")
                return self.registry.commit(self, rows, frame_id, stamp, snapshot)
            measured_ids = {r["id"]: r for r in json.loads(str(snapshot.get("ego_objects_json", "[]")))}
            pending, seen, keys, events = {}, set(), dict(self.program_keys), []
            retired, released = set(), set()
            staged_ids = copy(self.estimator._ids)
            for row in rows:
                retire = isinstance(row, dict) and row.get("op") in ("retire", "release")
                if not isinstance(row, dict) or set(row) - ({"id", "key", "op"} if retire else FIELDS):
                    raise ValueError("unsupported object update fields. Check ego_state.programOperations. "
                                     "For measurements use only " + ", ".join(sorted(FIELDS)))
                ref, key = row.get("id"), row.get("key")
                if key is not None and (not isinstance(key, str) or not key.strip() or len(key) > 64):
                    raise ValueError("key must be a nonempty stable object name up to 64 characters")
                if ref is not None and (not isinstance(ref, str) or not re.fullmatch(r"e:[0-9]+", ref)):
                    raise ValueError("id must be an existing Ego object ID")
                if ref and key and keys.get(key, ref) != ref:
                    raise ValueError("key is already associated with another object")
                if ref is None and key is None:
                    raise ValueError("supply an observed id or a stable key")
                if not retire and not row.keys() - {"id", "key"}:
                    raise ValueError("supply a field to measure")
                ref = ref or keys.get(key)
                if ref in seen or (key and key in seen):
                    raise ValueError("duplicate object in a single transaction")
                track = self.estimator.tracks.get(ref)
                if (ref is not None or retire) and track is None:
                    raise ValueError(f"unknown or expired object {ref}; reobserve")
                if track is not None:
                    if self.belief_mode == "python-only" and ref not in self.program_sources:
                        raise ValueError("object was not created by a Python measurement")
                    if self.belief_mode == "correct-egostate" and ref not in measured_ids:
                        raise ValueError(f"{ref} was absent from this cell's input snapshot")
                    if ref in measured_ids and (measured_ids[ref]["held"] != track.held or
                            np.linalg.norm(track.pos - measured_ids[ref]["center_m"]) > .08):
                        raise ValueError(f"{ref} moved during this cell; reobserve")
                    if track.python_key and key and key != track.python_key:
                        raise ValueError("an object cannot have two stable keys")
                    if self.belief_mode == "correct-egostate":
                        revision = (measured_ids[ref].get("correction") or {}).get("revision", 0)
                        if revision != track.python_revision:
                            raise ValueError("correction changed during this cell; reobserve")
                    if any(m["stamp"] > stamp for m in track.python_fields.values()):
                        raise ValueError("older frame cannot replace a newer correction")
                    before = describe(track)
                    track = copy(track)
                    if retire:
                        if (self.belief_mode != "correct-egostate" or not track.python_fields
                                or track.held or track.carried or track.pinned or ref in seen):
                            raise ValueError("only an idle managed object can be released or retired once")
                        if track.python_created != (row["op"] == "retire"):
                            raise ValueError("retire a Python-created object or release an edited native track")
                        seen.add(ref)
                        if track.python_key:
                            keys.pop(track.python_key, None)
                            seen.add(track.python_key)
                        if track.python_created:
                            retired.add(ref)
                        else:
                            released.add(ref)
                            for name, attr in (("label", "label"), ("affordances", "annotated_affordances")):
                                if name in track.python_fields:
                                    setattr(track, attr, track.python_fields[name].get("previous_annotation"))
                            track.python_key, track.python_fields = None, {}
                            track.python_handoff_at = stamp
                            track.python_revision += 1
                            track.python_needs_pose = False
                            pending[ref] = track
                        events.append({"id":ref, "key":key, "before":before, "measured":row,
                                       "after":describe(track) if ref in released else None,
                                       "revision":track.python_revision})
                        continue
                else:
                    if not all(k in row for k in ("key","label","center_m","size_m")):
                        raise ValueError("new objects require key, label, center_m and size_m")
                    ref = f"e:{next(staged_ids)}"
                    track = Track(ref, {"unknown": 1.}, np.zeros(3), np.full(3,.0001), 0., .01,
                                  np.ones(3), 0, stamp, stamp)
                    track.python_created = True
                    before = None
                seen.add(ref)
                if key:
                    seen.add(key)
                    keys[key] = ref
                if "center_m" in row:
                    centre = vector(row, "center_m", -30., 30.)
                    if track.held and np.linalg.norm(centre-track.pos) > .04:
                        raise ValueError("a held object's pose follows the gripper; correct its identity or size")
                    if self.belief_mode == "correct-egostate" and (track.held or track.carried):
                        raise ValueError("pose follows the gripper; correct dimensions or label only")
                    track.pos = centre
                if self.belief_mode == "correct-egostate" and (track.held or track.carried) and (
                        "yaw_deg" in row or "sigma_m" in row):
                    raise ValueError("pose follows the gripper; correct dimensions or label only")
                if "size_m" in row:
                    track.size = vector(row, "size_m", .001, 15.)
                if "center_m" in row or "size_m" in row or "yaw_deg" in row:
                    track.voxels = track.span = None
                if "label" in row:
                    label = row["label"]
                    if not isinstance(label,str) or not label.strip() or len(label)>64:
                        raise ValueError("label must be a short nonempty string")
                    track.label = label
                    if self.belief_mode == "python-only":
                        track.category_counts = {label:1.}
                if "affordances" in row:
                    names=row["affordances"]
                    if not isinstance(names,list) or len(names)>24 or any(not isinstance(x,str) or not x or len(x)>64 for x in names):
                        raise ValueError("affordances must be a list of short names, e.g. ['support-surface'] "
                                         "for a measured support. The list replaces defaults.")
                    track.annotated_affordances = list(names)
                track.yaw = math.radians(scalar(row,"yaw_deg",math.degrees(track.yaw),-360.,360.))
                if "sigma_m" in row:
                    track.var = np.full(3,scalar(row,"sigma_m",track.sigma,.0001,2.)**2)
                claim = scalar(row, "confidence", track.existence if before else .90, 0., 1.)
                if self.belief_mode == "python-only":
                    track.existence = claim
                elif before is None:
                    track.existence = min(.5, claim)
                if before is None or self.belief_mode == "python-only":
                    track.observations += 1
                    track.last_seen = stamp
                # Preserve independent detector sightings and label votes on native tracks.
                # A new label or uncertainty value cannot refresh the evidence for the box.
                if self.belief_mode == "correct-egostate":
                    corrections.record(track, row, frame_id, stamp, snapshot)
                    if before:
                        original = self.estimator.tracks[ref]
                        for name, attr in (("label", "label"), ("affordances", "annotated_affordances")):
                            if name in row:
                                prior = original.python_fields.get(name, {})
                                track.python_fields[name]["previous_annotation"] = prior.get(
                                    "previous_annotation", getattr(original, attr))
                else:
                    track.python_fields = {**track.python_fields, **{
                        k: dict(frame=frame_id, stamp=stamp, created=True) for k in row.keys() - {"id", "key"}}}
                pending[ref] = track
                events.append({"id":ref, "key":track.python_key or key, "before":before, "after":describe(track),
                               "measured":row, "revision":track.python_revision,
                               "evidence":corrections.describe(track, stamp) if track.python_revision else {}})
            self._audit("python-object-writes.jsonl", {"mode":self.belief_mode,"frame":frame_id,"stamp":stamp,
                                                       "episode":episode,"objects":events})
            self.estimator._ids = staged_ids
            for ref in retired:
                retired_track = self.estimator.tracks[ref]
                retired_track.python_fields.clear()
                self.estimator._drop(retired_track, "explicit Python retirement")
                self.program_sources.pop(ref, None)
            self.estimator.tracks.update(pending)
            for track in pending.values():
                if track.python_fields:
                    self.estimator.lifecycle.supersede(track)
            self.program_keys = keys
            self.program_sources.update(dict.fromkeys(pending,frame_id))
            for ref in released:
                self.program_sources.pop(ref, None)
            self.estimator.version += 1
            self._keep_motion_belief()
            self._publish_view_scene()
            return [{"id":e["id"], "key":e["key"], **(
                {"operation":("released" if e["id"] in released else "updated" if e["before"] else "created"),
                 "revision":e["revision"],
                 **({"fieldStatus": {k:v["state"] for k,v in e["evidence"]["fields"].items()},
                     "requiresRemeasurement": e["evidence"]["requiresRemeasurement"]}
                    if e.get("evidence") else {}),
                 "center_m":e["after"]["center_m"], "label":e["after"]["label"],
                 "affordances":e["after"]["affordances"]}
                if e["after"] else {"operation":"retired"})} for e in events]

    def ego_state(self):
        scene=super().ego_state()
        if self.registry and not assembly_enabled():
            with self._lock:
                track_motion.decorate(scene, self.estimator.tracks)
        ctx=getattr(self.program_planning,"current",None)
        if ctx is not None and "objects" not in ctx:
            ids={v for v in ctx["params"].values() if isinstance(v,str) and v.startswith("e:")}
            ctx["objects"]=[{"id":e.id,"label":e.category.value,"center_m":e.pose.value["p"],
                             "size_m":e.rigid.links[0].geometry["collision"][0]["size"],
                             "python_frame":self.program_sources.get(e.id)}
                            for e in scene.entities if e.id in ids]
            if (self.plugins or self.registry):
                if ctx["skill"] in ("place", "pour"):
                    ids.update(r.a["entity"] for r in scene.relations if r.type == "attached")
                with self._lock:
                    if self.estimator.version == scene.version and self._generation == ctx["generation"]:
                        ctx["revisions_at_snapshot"] = {t.id:t.python_revision for t in self.estimator.tracks.values()}
                        if self.registry:
                            return scene
                        ctx["forecast_input"] = (scene, {
                            eid: self.estimator.field_belief(eid, self.program_sources)
                            for eid in sorted(ids) if eid in self.estimator.tracks
                        })
        return scene

    def predict(self,skill,params):
        params = self._canonical_params(params)
        version = self.review_version()
        motion_revision = self.registry.revision if self.registry else None
        manager = self.extension_manager
        revision = manager.revision if manager else 0
        route = None
        if manager and (manager.pipeline.active or manager.pipeline.fault):
            params, route = manager.pipeline.plan(skill, params, revision)
        ctx={"skill":skill,"params":params,"mode":self.belief_mode,"generation":version[0]}
        parent = getattr(self.program_planning, "current", None)
        self.program_planning.current=ctx
        token = route_context.set(route)
        try:
            receipt=super().predict(skill,params)
            if manager:
                receipt["runtimeRevision"] = revision
            if route is not None:
                receipt["runtimeRadius"] = route.radius
        finally:
            route_context.reset(token)
            self.program_planning.current=parent
        if self.belief_mode == "correct-egostate":
            from steward.ego.belief_prediction import forecast_action
            captured = ctx.pop("forecast_input", None)
            if captured is None:
                forecast = {"status": "unknown", "reason": "planner and estimator snapshot changed"}
            else:
                scene, beliefs = captured
                forecast = forecast_action(self._planner_for(receipt["params"]), scene, receipt, beliefs,
                                           motion=self.executor.config)
            receipt["beliefForecast"] = forecast
            ctx["forecast_status"] = forecast["status"]
        with self._lock:
            revisions, problems = self._correction_check(receipt)
            if manager and manager.revision != revision:
                problems.append("runtime plugin changed; call ego_predict again")
            if (self.plugins or self.registry):
                if self.registry:
                    receipt["motionRevision"] = motion_revision
                    if self.registry.revision != motion_revision:
                        problems.append("motion or obstacle changed during prediction; call ego_predict again")
                captured_revisions = ctx.pop("revisions_at_snapshot", None)
                if revisions and (captured_revisions is None or
                                  any(captured_revisions.get(k) != v for k,v in revisions.items())):
                    problems.append("target changed during prediction; call ego_predict again")
                if (self.measured_objects or self.registry) and skill == "place" and "at" in params:
                    receipt["placementSurface"] = "floor"
                receipt["correctionRevisions"] = revisions
                receipt["pluginRevision"] = revision if self.plugins else 0
                if skill == "pick" and (receipt.get("plan") or {}).get("target"):
                    receipt["plan"]["protectGraspFrame"] = True
            if problems:
                receipt.update(feasible=False, withinRiskLimit=False, issues=[*receipt["issues"], *problems])
            # The field gate already requires remeasurement. Repeated checks of that
            # same block must not also create an unrelated global controller ticket.
            if self.review_version() == version and not problems:
                self.action_review.prediction(receipt)
                self._audit_trigger(version[1])
            receipt["actionReviewRevision"] = version[1]
            issue = self._review_block(skill)
            if issue:
                receipt.update(feasible=False, withinRiskLimit=False, issues=[*receipt["issues"], issue])
            self._audit("python-planner-inputs.jsonl",{**ctx,"receipt":receipt["id"],"feasible":receipt["feasible"]})
        return receipt
