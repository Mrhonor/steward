"""Motion intent contracts through real skill primitives with idealized actuator feedback."""
from types import SimpleNamespace as NS

import pytest

from steward.ego import runtime_hooks as hooks
from steward.ego.skills import Job, SkillExecutor
from test_runtime_hooks import sample, sensors, setup as make_pipeline


def run(monkeypatch, skill, plan, stop_at=None):
    observed, commands = [], []
    state = sensors()
    state["gripper"]["holding"] = True

    def callback(ctx):
        if ctx["phase"] == "on_motion":
            observed.append(ctx)
            e = ctx["execution"]
            if (e["stage"], e["base_motion"]) == stop_at:
                return {"action": "pause"}

    def command(cmd):
        commands.append(cmd)
        if "base" in cmd:
            state["odometry"] = dict(zip(("x", "y", "yaw"), cmd["base"]))
        if "lift" in cmd:
            state["joints"]["lift"] = cmd["lift"]
        if cmd.get("gripper") == "open":
            state["gripper"]["holding"] = False

    def tick():
        state["stamp"] += .125
        ex._monitor.tick(state)
        return state

    pipe, _, _ = make_pipeline(monkeypatch, callback)
    monkeypatch.setattr(hooks, "exposure", lambda rt: sample(state["stamp"]))
    ex = SkillExecutor(command, lambda: state, lambda obj: obj,
                       motion_policy=NS(prepare_dock=lambda *args: None))
    ex.pipeline = pipe
    ex._tick = tick
    job = Job("job-1", skill, "r1", started=1.)
    assert "lastMotion" not in job.to_dict()
    ex._run(job, skill, dict(id="r1", plan=plan, params={}, runtimeRevision=2,
                             runtimeRadius=.33 if skill == "navigate" else 0.))
    assert ex._monitor is None
    assert job.to_dict()["lastMotion"] == observed[-1]["execution"] == pipe.last["execution"]
    assert all(c["skill"] == skill for c in observed)
    return job, observed, commands


def placement(x):
    return dict(path=[[0., 0.], [x, 0.]], predock=[x, 0.], dock=[x+.15, 0.], yaw=0.,
                object="e:1", floor=[x+.5, 0.], lift=.12)


@pytest.mark.parametrize("x", [0., .7])
def test_place_still_drives_after_approach(monkeypatch, x):
    plan = placement(x)
    job, samples, _ = run(monkeypatch, "place", plan)
    assert job.state == "succeeded", job.message
    stages = list(dict.fromkeys(c["execution"]["stage"] for c in samples))
    assert stages == ["prepare", "approach", "dock", "place", "release", "retreat"]
    goals = {}
    for sample_ctx in samples:
        e = sample_ctx["execution"]
        assert not e["sweep_known"] and not e["auto_replan"]
        if e["base_motion"] == "translate":
            assert sample_ctx["remaining_path"][1] == e["target_xy"]
            assert e["target_yaw"] == 0.
            goals[e["stage"]] = e["target_xy"]
        else:
            assert "target_xy" not in e
        if e["stage"] == "release":
            assert not sample_ctx["robot"]["gripper"]["holding"]
    assert goals["dock"] == plan["dock"] and goals["retreat"] == plan["predock"]
    assert (goals.get("approach") == plan["predock"]) == bool(x)


def test_pause_during_place_keeps_load_and_reports_interrupted_stage(monkeypatch):
    job, _, commands = run(monkeypatch, "place", placement(.7), ("dock", "translate"))
    assert job.state == "stopped"
    assert job.to_dict()["lastMotion"]["stage"] == "dock"
    assert not any("gripper" in c for c in commands)


def test_navigate_reports_turn_goal_after_path_exhausted(monkeypatch):
    job, samples, _ = run(monkeypatch, "navigate", dict(path=[[0., 0.], [.5, 0.]], yaw=.6))
    assert job.state == "succeeded", job.message
    e = job.to_dict()["lastMotion"]
    assert e["sweep_known"] and e["auto_replan"] and e["sweep_m"] == .33
    assert len(samples[-1]["remaining_path"]) == 1
    assert e["base_motion"] == "turn" and e["target_yaw"] == .6 and "target_xy" not in e


def test_preview_is_marked_synthetic():
    seen = []
    hooks.preview(NS(hooks=["on_motion"], call=lambda data, pixels: seen.append(data)), sample())
    ctx, = seen
    assert ctx["skill"] == "navigate" and ctx["execution"]["preview"]
    assert ctx["execution"]["target_xy"] == ctx["remaining_path"][1]
    assert not ctx["execution"]["sweep_known"]
