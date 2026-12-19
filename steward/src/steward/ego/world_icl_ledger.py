"""Bounded per-episode memory from tracked poses, gripper state and completed skills.

All calls run under the Ego runtime lock. Advice is read through ego_state and never
participates in receipt admission, trajectory planning or task scoring.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ARTICULATION_SKILLS = frozenset({"open", "close", "press", "turn_on", "turn_off"})
_BASE_XY_CHANGE_M = 0.03
_BASE_YAW_CHANGE_RAD = 0.10  # ~5.7 deg
_TARGET_POS_CHANGE_M = 0.025
_ARTICULATION_MIN_DISP_M = 0.01
# A failed attempt that itself moved the object/handle this far made partial progress
_PROGRESS_OBJ_DISP_M = 0.02
_ACTION_SIG_EXCLUDED_KEYS = frozenset({"target", "on", "part", "support", "entity", "body", "arm", "owner"})
_ACTION_SIG_ROUND_M = 0.01
_TRANSPORT_TIMEOUT_TOKENS = (
    "timeouterror",
    "timed out",
    "connectionerror",
    "connection refused",
    "connection reset",
    "broken pipe",
    "remotedisconnected",
    "urlopen error",
)


def _normalize_sig_value(val: Any) -> Any:
    if isinstance(val, bool) or val is None or isinstance(val, str):
        return val
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            return str(f)
        q = round(f / _ACTION_SIG_ROUND_M) * _ACTION_SIG_ROUND_M
        return round(q, 4) + 0.0
    if isinstance(val, dict):
        return {str(k): _normalize_sig_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if isinstance(val, (list, tuple)):
        return [_normalize_sig_value(v) for v in val]
    return str(val)


def action_signature(skill: str, params: dict[str, Any] | None) -> str:
    """Normalized skill-specific action-parameter signature (target ids and arm excluded).

    Numeric parameters (``at``, ``offset``, ``endOffset``, ``delta``, contact points, ...) are rounded
    to 1 cm so that a genuinely different placement spot, wipe offset or press contact never collides
    with the failed attempt, while float noise in an identical retry does.
    """
    if not isinstance(params, dict):
        return ""
    kept: dict[str, Any] = {}
    for k, v in params.items():
        key = str(k)
        if key in _ACTION_SIG_EXCLUDED_KEYS or v is None:
            continue
        if key == "into" and isinstance(v, str):
            continue  # ``into=<id>`` names the target
        kept[key] = _normalize_sig_value(v)
    if not kept:
        return ""
    return f"{skill}:" + json.dumps(kept, sort_keys=True, separators=(",", ":"), default=str)


def _angle_diff(a: float, b: float) -> float:
    d = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return abs(d)


def _dist3(a: tuple[float, float, float] | None, b: tuple[float, float, float] | None) -> float | None:
    if a is None or b is None:
        return None
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _base_changed(
    a: tuple[float, float, float] | None,
    b: tuple[float, float, float] | None,
) -> bool:
    if a is None or b is None:
        return False
    xy = math.hypot(a[0] - b[0], a[1] - b[1])
    dyaw = _angle_diff(a[2], b[2])
    return xy >= _BASE_XY_CHANGE_M or dyaw >= _BASE_YAW_CHANGE_RAD


def _holding_key(val: Any) -> str:
    if val is None or val is False or val == "":
        return ""
    if val is True:
        return "holding"
    if isinstance(val, dict):
        parts = [f"{k}={v}" for k, v in sorted(val.items()) if v]
        return ",".join(parts)
    return str(val)


def infer_stop_reason(
    skill: str,
    status: str,
    message: str,
    postcondition: dict[str, Any] | None,
    *,
    holding_before: Any = None,
    holding_after: Any = None,
    obj_disp: float = 0.0,
) -> str:
    """Derive a stop reason from execution feedback and tracked state."""
    pc = postcondition or {}
    msg = (message or "").lower()
    if pc.get("requires_reobserve"):
        return "requires_reobserve"
    contradictory = (
        pc.get("contact_confirmed") is False
        or pc.get("holding_after") is False and skill == "pick"
        or pc.get("on_target") is False and skill == "place"
        or pc.get("enclosure_closed")
        or pc.get("verified") is False
    )
    if contradictory:
        return "requires_reobserve"
    if status == "succeeded":
        if skill in _ARTICULATION_SKILLS:
            disp_pc = pc.get("handle_displacement_m", pc.get("displacement_m"))
            if isinstance(disp_pc, (int, float)) and float(disp_pc) < _ARTICULATION_MIN_DISP_M:
                return "articulation_zero_displacement"
        if skill == "place" and pc.get("on_target") is None:
            return "requires_reobserve"
        return "ok"
    if status == "stopped":
        return "aborted"

    # Classify transient RPC / transport timeouts FIRST so they never masquerade as physical misses.
    if any(tok in msg for tok in _TRANSPORT_TIMEOUT_TOKENS):
        return "transport_timeout"
    if pc.get("stalled") or "stalled" in msg:
        if skill == "navigate" or "base stalled" in msg or "base is blocked" in msg:
            return "base_stalled"
        return "stalled"
    if pc.get("budget_exceeded") or "per-skill budget" in msg or "budget" in msg:
        return "budget_exceeded"
    if any(tok in msg for tok in ("donor_retained", "midline transit", "receiving gripper")):
        return "bimanual_conflict"
    if pc.get("rolled_out_to") or "rolled_out" in msg:
        return "rolled_out_after_place"
    if skill in _ARTICULATION_SKILLS:
        disp_pc = pc.get("handle_displacement_m")
        eff_disp = float(disp_pc) if isinstance(disp_pc, (int, float)) else float(obj_disp)
        if eff_disp < _ARTICULATION_MIN_DISP_M or "missed/slipped handle" in msg or "handle_displacement_m=0.000" in msg:
            return "articulation_zero_displacement"
    if skill == "pick":
        if not _holding_key(holding_after):
            if "slip" in msg or "dropped" in msg:
                return "grasp_slip"
            return "empty_grasp"
    if _holding_key(holding_before) and not _holding_key(holding_after) and skill not in ("place", "atomic_gripper"):
        return "lost_hold"
    if any(tok in msg for tok in ("lost hold", "dropped", "empty gripper", "gripper is empty", "not holding")):
        return "lost_hold"
    if any(tok in msg for tok in ("handover", "both grippers", "other arm", "bimanual")):
        return "bimanual_conflict"
    if any(tok in msg for tok in ("out of range", "unreachable", "lift range", "too far", "off fixed arm", "ik")):
        return "out_of_reach"
    if pc.get("contact_stopped") or "contact" in msg:
        return "contact_stopped"
    return "failed"


@dataclass(frozen=True)
class Snapshot:
    """The observable state relevant to retrying one physical action."""

    target: str | None
    arm: str | None
    position: tuple[float, float, float] | None
    last_seen: float | None
    base: tuple[float, float, float]
    holding: str | None
    signature: str


@dataclass(frozen=True)
class Transition:
    skill: str
    before: Snapshot
    after: Snapshot
    status: str
    reason: str
    displacement: float | None

    def summary(self) -> dict:
        return {"skill": self.skill, "target": self.after.target, "arm": self.after.arm,
                "parameters": self.before.signature, "holdingBefore": self.before.holding,
                "holdingAfter": self.after.holding, "displacementM": self.displacement,
                "status": self.status, "stopReason": self.reason}


class EpisodeWorldLedger:
    """One runtime owns its history. Nothing here persists across episodes."""

    def __init__(self, guidance: str = "") -> None:
        self.guidance = guidance
        self.entries: deque[Transition] = deque(maxlen=200)
        self._advice: str | None = None

    @contextmanager
    def observing(self):
        """A failed observation must not alter an action or leave a worker waiting for completion."""
        try:
            yield
        except Exception:
            self.entries.clear()
            self._advice = None
            logging.getLogger(__name__).exception("Discarded incomplete World-ICL action history")

    @classmethod
    def for_episode(cls) -> EpisodeWorldLedger | None:
        path = os.environ.get("STEWARD_RSI_WORLD_ICL_CONTEXT")
        if not path:
            return None
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or not isinstance(data.get("rulesAndCards"), str)
                or not isinstance(data.get("viaBridge"), bool)):
            raise ValueError("Invalid RSI World-ICL guidance")
        return cls("" if data["viaBridge"] else data["rulesAndCards"])

    def record(self, skill: str, before: Snapshot, after: Snapshot, status: str,
               message: str, postcondition: dict | None) -> None:
        distance = _dist3(before.position, after.position)
        measured = (postcondition or {}).get("handle_displacement_m")
        if isinstance(measured, (int, float)) and not isinstance(measured, bool):
            distance = abs(float(measured))
        reason = infer_stop_reason(skill, status, message, postcondition,
                                   holding_before=before.holding, holding_after=after.holding,
                                   obj_disp=distance or 0.0)
        self.entries.append(Transition(skill, before, after, status, reason,
                                       round(distance, 4) if distance is not None else None))
        self._advice = None

    def consider(self, skill: str, current: Snapshot) -> None:
        """Only flag an unchanged retry of the last confirmed, unproductive action."""
        self._advice = None
        if not self.entries:
            return
        last = self.entries[-1]
        if last.status != "failed" or last.reason in (
            "transport_timeout", "requires_reobserve", "budget_exceeded", "stalled"
        ):
            return
        previous = last.after
        if (skill == "place" and last.skill == "pick" and last.reason in {"empty_grasp", "grasp_slip"}
                and current.arm == previous.arm and not current.holding):
            self._advice = "Grasp not confirmed. Locate the object and verify holding before placing."
            return
        if not current.target or (skill, current.target, current.arm, current.signature) != (
                last.skill, previous.target, previous.arm, last.before.signature):
            return
        if last.displacement is None or last.displacement >= _PROGRESS_OBJ_DISP_M:
            return
        if last.before.holding != previous.holding or current.holding != previous.holding:
            return
        if _base_changed(last.before.base, previous.base) or _base_changed(previous.base, current.base):
            return
        distance = _dist3(previous.position, current.position)
        if distance is None or distance >= _TARGET_POS_CHANGE_M or current.last_seen != previous.last_seen:
            return
        self._advice = f"Previous {skill} made no progress. Reobserve or change the approach before retrying."

    def summary(self) -> dict:
        result = {"recent": [entry.summary() for entry in list(self.entries)[-6:]]}
        if self.guidance:
            result["guidance"] = self.guidance
        if self._advice:
            result["advice"] = self._advice
        return result
