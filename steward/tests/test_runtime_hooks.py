"""Contract, isolation, route validation, and in-motion interventions."""
from collections import Counter
import os
from types import SimpleNamespace as NS
import threading

import pytest

from steward.ego import runtime_hooks as hooks
from steward.ego.motion_errors import SkillStopped
from steward.ego.planner import build_grid
from test_program_belief import runtime


def sample(stamp=1.):
    return dict(stamp=stamp, camera="front", image_shape=[1, 1],
                T_odom_camera=[], K=[]), b"\x00"*5


def sensors(stamp=1.):
    return dict(odometry=dict(x=0., y=0., yaw=0.), stamp=stamp, episode="A",
                joints={"lift": .42}, gripper={"state": "closed", "secret": True})


def setup(monkeypatch, callback):
    rt = NS(_lock=threading.RLock(), _episode="A", link=NS(sensors=sensors))
    worker = NS(hooks=list(hooks.HOOKS), call=lambda meta, pixels: callback(meta))
    mgr = NS(runtime=rt, worker=worker, counts=Counter(), revision=2,
             _audit=lambda **kw: None, _detach=lambda: setattr(mgr, "worker", None))
    monkeypatch.setattr(hooks, "exposure", lambda rt: sample())
    pipe = hooks.Pipeline(mgr)
    exe = NS(_stop=threading.Event(), _command=lambda d: commands.append(d),
             _setpoints={"lift": .8, "grip": 0.})
    commands = []
    job = NS(skill="navigate", id="test", started=1., log=[])
    monitor = hooks.Motion(pipe, exe, job, dict(params={"x": 2., "y": 0.},
                                               runtimeRevision=2, runtimeRadius=.3))
    monitor.remaining = [[2., 0.]]
    return pipe, monitor, commands


@pytest.mark.parametrize("phase, proposal", [
    ("on_plan", {"via": [[1., float("nan")]]}),
    ("on_plan", {"via": [[0., 1.]]*13}),
    ("on_plan", {"via": [[0., 1.]], "maxRisk": 1}),
    ("on_plan", {"top_grasp": True}),
    ("on_estimate", {"obstacles": [[1., 2., 0., 1.]]}),
    ("on_estimate", {"obstacles": [[1., 2., 1., 1.]]*129}),
    ("on_estimate", {"tracks": []}),
    ("on_motion", {"action": "slow_down", "scale": 2}),
    ("on_motion", {"action": "continue", "base": [0., 0., 0.]}),
    ("on_motion", {"action": "update_target", "target_xy": [False, 0.]}),
])
def test_invalid_contract(phase, proposal):
    with pytest.raises(ValueError):
        hooks.checked(phase, proposal, "navigate")


def test_unmodified_python_only_default_and_guarded_revision(tmp_path, monkeypatch):
    monkeypatch.delenv("STEWARD_RUNTIME_PLUGINS", raising=False)
    pure = runtime(tmp_path/"plain", "python-only")
    try:
        assert pure.extension_manager is None and not pure.control().get("runtimePlugins")
    finally:
        pure.stop()
    monkeypatch.setenv("STEWARD_RUNTIME_PLUGINS", "1")
    rt = runtime(tmp_path/"enabled", "python-only")
    try:
        rt._poll_once()
        manager = rt.extension_manager
        assert rt.plugins is None and rt.control()["runtimePlugins"]
        assert "tracks" not in manager.inspect()
        assert "objects" not in rt.summary()
        with pytest.raises(ValueError, match="native passes"):
            manager.command({"action": "select", "names": []})
        receipt = rt.predict("navigate", {"x": 1., "y": 0.})
        manager.reset()
        with pytest.raises(PermissionError, match="plugin changed"):
            rt._consume_receipt(receipt)
    finally:
        rt.stop()


def test_obstacles_are_additive_and_via_is_checked():
    route = hooks.Route([[.5, 0., .15, .15]], [[.5, 0.]], .2)
    boxes = route.boxes()
    grid = build_grid(boxes, .2, [(0., 0.), (1., 0.), (.5, .7)])
    assert route.through(grid, (0., 0.), (1., 0.), boxes) is None
    route.via = [[.5, .7]]
    path = route.through(grid, (0., 0.), (1., 0.), boxes)
    assert (.5, .7) in path and hooks.path_clearance(path, boxes) >= .2


def test_new_obstacle_invalidates_moving_path(monkeypatch):
    def callback(ctx):
        assert "secret" not in ctx["robot"]["gripper"]
        if ctx["phase"] == "on_estimate":
            return {"obstacles": [[1., .15, .2, .2]]}
        assert ctx["world"]["obstacles"] and ctx["remaining_path"][1] == [2., 0.]
        return {"action": "continue"}
    pipe, motion, commands = setup(monkeypatch, callback)
    with pytest.raises(hooks.ChangeRoute):
        motion.tick(sensors())
    assert commands == [{"base": [0., 0., 0.], "lift": .42}]
    assert "intersects" in motion.job.log[-1]
    assert pipe.manager.counts == {"on_motion": 1, "on_estimate": 1}


def test_replan_bound_and_no_incremental_drift(monkeypatch):
    proposed = [2.15, 0.]
    _, motion, commands = setup(monkeypatch, lambda ctx:
        {"action": "update_target", "target_xy": proposed} if ctx["phase"] == "on_motion" else {})
    with pytest.raises(hooks.ChangeRoute):
        motion.tick(sensors())
    assert motion.params["x"] == 2.15
    motion.next_sample = 0
    proposed[0] = 2.25
    with pytest.raises(SkillStopped, match="exceeds"):
        motion.tick(sensors())
    motion.next_sample = 0
    motion.replans = 2
    with pytest.raises(SkillStopped, match="budget"):
        motion.tick(sensors())
    assert len(commands) == 3


def test_timeout_stops_and_quarantines(monkeypatch):
    def timeout(ctx):
        raise TimeoutError("worker timeout")
    pipe, motion, commands = setup(monkeypatch, timeout)
    with pytest.raises(SkillStopped, match="worker timeout"):
        motion.tick(sensors())
    assert commands and pipe.fault and not pipe.active
    with pytest.raises(ValueError, match="worker timeout"):
        pipe.plan("navigate", {}, 2)


def test_stale_observation_stops_before_command(monkeypatch):
    pipe, motion, commands = setup(monkeypatch, lambda ctx: {})
    with pytest.raises(SkillStopped, match="unexpected sensor"):
        motion.tick(sensors(1.35))
    assert len(commands) == 1 and pipe.fault


def test_observation_ttl(monkeypatch):
    pipe, motion, commands = setup(monkeypatch, lambda ctx: {})
    pipe.world = {"obstacles": [[1., 1., 1., 1.]], "stamp": .1}
    with pytest.raises(SkillStopped, match="expired"):
        motion.tick(sensors())
    assert commands and pipe.fault


def test_planner_veto_and_grasp(monkeypatch):
    def callback(ctx):
        if ctx["phase"] == "on_plan":
            return ({"reject": "visibility"} if ctx["skill"] == "navigate"
                    else {"top_grasp": True} if ctx["skill"] == "pick" else {"offset": [.02, .03]})
    pipe, _, _ = setup(monkeypatch, callback)
    with pytest.raises(ValueError, match="visibility"):
        pipe.plan("navigate", {}, 2)
    assert pipe.plan("pick", {"target": "e:1"}, 2)[0] == {"target": "e:1", "topGrasp": True}
    assert pipe.plan("place", {}, 2)[0]["offset"] == [.02, .03]
    with pytest.raises(ValueError, match="revision"):
        pipe.plan("pick", {}, 1)


def test_cancel_precedes_callback_and_non_nav_replan_stops(monkeypatch):
    pipe, motion, commands = setup(monkeypatch, lambda ctx:
        {"action": "replan"} if ctx["phase"] == "on_motion" else {})
    motion.executor._stop.set()
    with pytest.raises(SkillStopped):
        motion.tick(sensors())
    assert not commands and pipe.last is None
    motion.executor._stop.clear()
    motion.job.skill = "pick"
    with pytest.raises(SkillStopped, match="predict again"):
        motion.tick(sensors())
    assert commands


def test_motion_does_not_wait_for_slow_native_scene_update(monkeypatch):
    pipe, motion, _ = setup(monkeypatch, lambda ctx: {})
    finished = threading.Event()
    def work():
        motion.tick(sensors())
        finished.set()
    with pipe.runtime._lock:
        thread = threading.Thread(target=work)
        thread.start()
        assert finished.wait(1.)
    thread.join()


@pytest.mark.skipif(os.getenv("STEWARD_TEST_PLUGIN_DOCKER") != "1", reason="requires isolated worker")
def test_corrected_native_frame_and_runtime_roles_share_one_worker(tmp_path, monkeypatch):
    from test_estimator_plugins import inputs
    from steward.ego.plugin_frame import capture
    rt = runtime(tmp_path, "correct-egostate")
    rt.estimator.stamp = 1.
    frame, cam, ds, pairs = inputs()
    packet = capture(rt.estimator, frame, cam, ds, pairs, [], True)
    monkeypatch.setattr(hooks, "exposure", lambda rt: packet)
    source = """
def on_frame(ctx):
    ctx["state"]["native"] = len(ctx["detections"])

def on_estimate(ctx):
    assert ctx["rgb"].shape[:2] == ctx["depth_mm"].shape
    return {"obstacles": [[2., 1., .2, .3]], "note": "depth"}

def on_plan(ctx):
    if not ctx["execution"].get("preview"):
        assert ctx["state"]["native"] == 1
    assert ctx["world"]["obstacles"]
    return {"via": [[.4, .2]]}

def on_motion(ctx):
    if not ctx["execution"].get("preview"):
        assert ctx["history"][-1]["note"] == "depth"
        assert not ctx["fresh"]
    return {"action": "request_agent", "reason": "check again"}
"""
    m = rt.plugins
    try:
        m.begin(*inputs())
        result = m.command(dict(action="install", name="all", source=source))
        assert len(result["hooks"]) == 4 and result["preview"][0]["runtime"]
        assert m.begin(*inputs()) is not None
        _, route = m.pipeline.plan("navigate", dict(x=1., y=0.), m.revision)
        assert route.via == [[.4, .2]] and route.obstacles == [[2., 1., .2, .3]]
        assert m.pipeline.run("on_motion", "navigate", {})["action"] == "request_agent"
        assert m.counts["on_estimate"] == 2 and m.counts["calls"] == 1
    finally:
        rt.stop()
