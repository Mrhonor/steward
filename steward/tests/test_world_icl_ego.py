"""Check the optional action memory through Ego's actual predict, worker and summary paths."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import numpy as np
import pytest

from steward.ego.universal_runtime import UniversalEgoRuntime, _SkillJob, _TrackedObject
from steward.ego.world_icl_ledger import EpisodeWorldLedger, Snapshot



class _StubLink:
    """Minimal in-memory Robot Port link requiring no sockets."""

    def __init__(self, *, fixed_base: bool = False, holding: bool = False) -> None:
        self.fixed_base = fixed_base
        self.holding = holding
        self.odometry = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self._t = 0.0

    def identity(self) -> dict[str, Any]:
        return {"body": "metaworld-sawyer" if self.fixed_base else "steward-bot", "fixedBase": self.fixed_base}

    def proprioception(self) -> dict[str, Any]:
        self._t += 0.05
        return {
            "stamp": self._t,
            "odometry": dict(self.odometry),
            "joints": {"lift": 0.55, "reach": 0.25, "wrist_yaw": 0.0, "wrist_roll": 0.0, "wrist_pitch": 0.0},
            "gripper": {"state": "closed" if self.holding else "open", "holding": self.holding},
        }

    def command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        return self.proprioception()


def _make_runtime(*, fixed_base: bool = False) -> UniversalEgoRuntime:
    link = _StubLink(fixed_base=fixed_base)
    rt = UniversalEgoRuntime(link, body=link.identity()["body"], identity=link.identity())
    rt.spec = dataclasses.replace(rt.spec, fixed_base=fixed_base)
    return rt


def _add_obj(
    rt: UniversalEgoRuntime,
    eid: str,
    category: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float] = (0.06, 0.06, 0.08),
    *,
    affordances: tuple[str, ...] = ("graspable",),
    color: str = "gray",
) -> _TrackedObject:
    c = np.asarray(center, dtype=float)
    s = np.asarray(size, dtype=float)
    obj = _TrackedObject(
        id=eid,
        category=category,
        categories={category: 0.95},
        prompts=[category],
        prompt_scores={category: 0.95},
        center=c,
        size=s,
        yaw=0.0,
        bottom_z=float(c[2] - s[2] / 2.0),
        top_z=float(c[2] + s[2] / 2.0),
        interior_z=None,
        rim_z=None,
        color=color,
        confidence=0.95,
        uncertainty_m=0.01,
        last_seen=0.0,
        affordances=list(affordances),
    )
    rt.objects[eid] = obj
    return obj


def _miss(job, plan):
    job.state = "failed"
    job.message = "gripper empty"


def _attempt(monkeypatch):
    runtime = _make_runtime()
    obj = _add_obj(runtime, "e:cup", "cup", (0.5, 0.0, 0.8))
    monkeypatch.setattr(runtime, "_execute_pick", _miss)
    params = {"target": obj.id}
    receipt = runtime.predict("pick", params)
    job = _SkillJob("j1", "pick", receipt["id"])
    runtime._execute_job_worker(job, "pick", receipt["plan"])
    assert job.done.is_set() and job.message == "gripper empty"
    retry = runtime.predict("pick", params)
    return runtime, retry


def test_memory_is_opt_in_and_does_not_change_prediction_or_admission(monkeypatch, tmp_path):
    monkeypatch.delenv("STEWARD_RSI_WORLD_ICL_CONTEXT", raising=False)
    monkeypatch.setenv("STEWARD_WORLD_ICL", "block")
    stock, original = _attempt(monkeypatch)
    assert stock._world_ledger is None
    assert "worldIcl" not in stock.summary()

    path = tmp_path / "wicl_guidance.json"
    path.write_text(json.dumps({"rulesAndCards": "test guidance", "viaBridge": True}))
    monkeypatch.setenv("STEWARD_RSI_WORLD_ICL_CONTEXT", str(path))
    runtime, retry = _attempt(monkeypatch)
    assert retry == original
    assert "worldIclWarnings" not in retry
    history = runtime.summary()["worldIcl"]
    assert "guidance" not in history
    assert history["recent"][0]["stopReason"] == "empty_grasp"
    assert "Reobserve" in history["advice"]
    runtime.predict("pick", {"target": "e:cup", "offset": [0.06, 0, 0]})
    assert "advice" not in runtime.summary()["worldIcl"]
    path.write_text(json.dumps({"rulesAndCards": "test guidance", "viaBridge": False}))
    assert _make_runtime().summary()["worldIcl"] == {"recent": [], "guidance": "test guidance"}


@pytest.mark.parametrize("change", [
    {"target": "bowl"}, {"arm": "left"}, {"position": (0.6, 0.0, 0.8)}, {"last_seen": 3.0},
    {"base": (0.1, 0.0, 0.0)}, {"holding": "cup"}, {"signature": "other"},
])
def test_new_evidence_allows_another_attempt(change):
    ledger = EpisodeWorldLedger()
    before = Snapshot("cup", "right", (0.5, 0.0, 0.8), 1.0, (0, 0, 0), None, "original")
    ledger.record("pick", before, before, "failed", "gripper empty", None)
    ledger.consider("pick", before)
    assert "advice" in ledger.summary()
    ledger.consider("pick", dataclasses.replace(before, **change))
    assert "advice" not in ledger.summary()


@pytest.mark.parametrize("message,postcondition", [
    ("connection timed out", {}), ("unverified", {"requires_reobserve": True}),
    ("partial pull", {"handle_displacement_m": 0.1}),
])
def test_uncertainty_and_partial_progress_are_not_identical_failures(message, postcondition):
    ledger = EpisodeWorldLedger()
    state = Snapshot("drawer", None, (0.5, 0.0, 0.8), 1.0, (0, 0, 0), None, "")
    ledger.record("open", state, state, "failed", message, postcondition)
    ledger.consider("open", state)
    assert "advice" not in ledger.summary()


def test_failed_memory_capture_does_not_change_or_hang_a_job(monkeypatch, tmp_path, caplog):
    path = tmp_path / "memory.json"
    path.write_text(json.dumps({"rulesAndCards": "", "viaBridge": True}))
    monkeypatch.setenv("STEWARD_RSI_WORLD_ICL_CONTEXT", str(path))

    def bad_record(*args):
        raise ValueError("invalid observed position")

    monkeypatch.setattr(EpisodeWorldLedger, "record", bad_record)
    runtime, _ = _attempt(monkeypatch)
    assert "Discarded incomplete" in caplog.text
    assert runtime.summary()["worldIcl"]["recent"] == []


def test_empty_gripper_advice_requires_a_confirmed_failure():
    ledger = EpisodeWorldLedger()
    state = Snapshot("cup", "left", (0.5, 0.0, 0.8), 1.0, (0, 0, 0), None, "")
    for message in ["timed out", "empty grasp"]:
        ledger.record("pick", state, state, "failed", message, None)
        ledger.consider("place", dataclasses.replace(state, target="basket"))
        assert ("advice" in ledger.summary()) == (message == "empty grasp")
