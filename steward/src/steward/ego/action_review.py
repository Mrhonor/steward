"""Episode-local triggers for sensor review, using planner and controller reports only."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from math import isclose, isfinite
from uuid import uuid4


def _intent(receipt):
    # Two releases on the same support can involve different loads or landing points.
    # Retain the public resolved destination as well as the caller's requested parameters.
    plan = receipt.get("plan") or {}
    params = receipt.get("params") or {}
    fields = ("object", "target", "support", "spot", "part", "body", "screw", "arm")
    resolved = {k: deepcopy(plan.get(k, params.get(k))) for k in fields if k in plan or k in params}
    return {
        "skill": receipt.get("skill"),
        "params": deepcopy(params),
        "resolved": resolved,
    }


def _same(a, b):
    """Ignore millimetric pose jitter, retaining categorical IDs and distinct destinations."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return isclose(a, b, rel_tol=0, abs_tol=0.005)
    return a == b


def _postcondition(job):
    post = job.get("postcondition") or {}
    checks = [post[k] for k in ("ok", "passed") if k in post]
    status = post.get("status")
    if any(v is False for v in checks) or status in ("failed", "contradicted", "mismatch"):
        return "contradicted"
    if any(v is None for v in checks) or status in ("unknown", "unverified"):
        return "unverified"
    if (job.get("posterior") or {}).get("observed") is False:
        return "unverified"
    return "completed"


def _axis_correction(post):
    """The native estimator proposes regrasp only after two consistent post-release views."""
    correction = post.get("correction")
    if not isinstance(correction, dict):
        return None
    angle = correction.get("rotateByDeg")
    steps = correction.get("steps")
    if (not isinstance(steps, list) or not steps or isinstance(angle, bool)
            or not isinstance(angle, (int, float)) or not isfinite(angle)):
        return None
    return (f"Post-release outer-axis residual {-angle:+.4g} deg (180 deg period); "
            f"native proposed rotation {angle:+.4g} deg. Recheck identity and support in RGB-D.")


def _repeatable(intent):
    # A support is shared by many releases. Missing load or destination identity
    # must yield an unknown match, especially for infeasible receipts with no plan.
    if intent["skill"] == "place":
        params, resolved = intent["params"], intent["resolved"]
        load = resolved.get("object") or params.get("object")
        return load is not None and (
            resolved.get("spot") is not None or
            any(params.get(k) is not None for k in ("at", "offset", "hole"))
        )
    return True


class ActionReview:
    """One instance per robot episode. Callers serialize updates with their runtime lock."""

    def __init__(self):
        self.pending = None
        self.revision = 0
        # Repetitions must occupy two of the six latest decisions of the same kind.
        # Speculative predictions must never age or count as physical attempts.
        self._predictions = deque(maxlen=6)
        self._actions = deque(maxlen=6)
        self._seen_predictions = deque(maxlen=64)
        self._seen_jobs = deque(maxlen=64)
        self._subject = None
        self._latest_subject = None

    @staticmethod
    def _forget(history, intent):
        # Keep an event in each vacated slot so the lookback remains six actual events.
        for i, (event_id, previous) in enumerate(history):
            if previous is not None and _same(previous, intent):
                history[i] = (event_id, None)

    def _require(self, reason, receipt, job, attempts, detail, intent):
        if self.pending is not None:
            if job:
                # A new physical anomaly invalidates evidence acquired before it. Keep
                # the original concern and make the latest one visible on the same ticket.
                self.revision += 1
                self._latest_subject = intent
                self.pending["latestAnomaly"] = {
                    "reason": reason, "job": job, "receipt": receipt["id"],
                    "skill": intent["skill"], "params": intent["params"],
                    **intent["resolved"], "detail": detail,
                }
            return
        self.revision += 1
        self._subject = intent
        self.pending = {
            "id": uuid4().hex, "reason": reason, "skill": intent["skill"],
            "params": intent["params"], **intent["resolved"],
            "receipt": receipt["id"], "job": job, "attempts": attempts, "detail": detail,
        }

    def prediction(self, receipt):
        event_id = receipt.get("id")
        if not event_id or event_id in self._seen_predictions or receipt.get("skill") == "look_around":
            return
        self._seen_predictions.append(event_id)
        intent = _intent(receipt)
        blocked = receipt.get("feasible") is False or receipt.get("withinRiskLimit") is False
        self._predictions.append((event_id, intent if blocked else None))
        if not blocked:
            self._forget(self._predictions, intent)
            return
        matches = [rid for rid, prev in self._predictions if prev and _same(prev, intent)]
        if _repeatable(intent) and len(matches) >= 2:
            issues = "; ".join(str(issue) for issue in (receipt.get("issues") or []))[:640]
            self._require("repeated_rejected_prediction", receipt, None, matches, issues, intent)

    def finished(self, receipt, job_dict):
        event_id = job_dict.get("id")
        state = job_dict.get("state")
        if (not receipt.get("id") or not event_id or event_id in self._seen_jobs
                or state not in ("succeeded", "failed", "stopped") or receipt.get("skill") == "look_around"):
            return
        self._seen_jobs.append(event_id)
        intent = _intent(receipt)
        outcome = _postcondition(job_dict)
        post = job_dict.get("postcondition") or {}
        correction = _axis_correction(post)
        uncertain = not correction and (state == "stopped" or outcome == "unverified")
        self._actions.append((event_id, intent if uncertain else None))
        detail = correction or str(post.get("reason") or job_dict.get("message") or "")[:640]
        if state == "failed" or outcome == "contradicted" or correction:
            reason = "skill_failed" if state == "failed" else "postcondition_contradicted"
            self._require(reason, receipt, event_id, [event_id], detail, intent)
        elif uncertain:
            matches = [jid for jid, prev in self._actions if prev and _same(prev, intent)]
            if _repeatable(intent) and len(matches) >= 2:
                self._require("repeated_unverified_action", receipt, event_id, matches, detail, intent)
        else:
            self._forget(self._actions, intent)
            self._forget(self._predictions, intent)

    def resolve(self):
        if self.pending is not None:
            for intent in (self._subject, self._latest_subject):
                if intent is not None:
                    self._forget(self._actions, intent)
                    self._forget(self._predictions, intent)
            self._subject = self._latest_subject = self.pending = None
            self.revision += 1
