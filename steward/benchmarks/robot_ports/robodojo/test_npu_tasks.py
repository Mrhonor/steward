"""Check the shared task loop on the host and exercise all hybrid layouts on one Ascend."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dojo_tasks import CONFIGS, TASKS as CATALOG
from port import Port, Rig, layout_file


SPECIALIZED = {"stack_blocks", "stack_blocks_by_language", "fold_clothes", "fold_clothes_random"}
HYBRID = sorted(set(CONFIGS) - SPECIALIZED)


def test_hybrid_excludes_dedicated_solvers_and_rejects_unknown_tasks():
    pytest.importorskip("mujoco")
    from npu_tasks import NpuTasks, TASKS

    assert sorted(TASKS) == HYBRID and len(TASKS) == 50
    for task in SPECIALIZED | {"unknown"}:
        with pytest.raises(ValueError, match="Unsupported hybrid"):
            NpuTasks(None, None, task, None)
    with pytest.raises(ValueError, match="logical device 0"):
        NpuTasks(None, None, HYBRID[0], None, device=1)


@pytest.mark.parametrize(("task", "full_grip", "thin_walls"), [
    ("fill_pen_holder", {"target1"}, set()),
    ("pour_balls_into_vase", set(), {"cup"}),
])
def test_pad_profiles_follow_the_loaded_assets(monkeypatch, task, full_grip, thin_walls):
    pytest.importorskip("mujoco")
    import npu_tasks

    assets = Path(os.environ.get("ROBODOJO_ASSETS", ""))
    if not (assets / "Object/RoboDojo").is_dir():
        pytest.skip("Requires task object metadata")
    make_solver = Mock()
    monkeypatch.setattr(npu_tasks, "_device", lambda index: "host-test")
    monkeypatch.setitem(sys.modules, "npu_constraints", SimpleNamespace(NpuConstraints=make_solver))
    monkeypatch.setitem(sys.modules, "npu_scene", SimpleNamespace(NpuScene=Mock()))
    backend = npu_tasks.NpuTasks(Rig("robodojo-arx-x5").profile, assets, task, layout_file(assets, task, 0, 0))
    config = make_solver.call_args.kwargs
    assert config["full_grip"] == {backend.model.body(k).id for k in full_grip}
    assert config["thin_walls"] == {backend.model.body(k).id for k in thin_walls}


def test_task_observation_follows_the_last_solver_tick(tmp_path, monkeypatch):
    """Move a target at the last tick and require a refreshed body pose for scoring and capture."""
    if not os.getenv("ROBODOJO_ASSETS"):
        pytest.skip("Requires the X5 task assets")
    assets = Path(os.environ["ROBODOJO_ASSETS"])
    if not (assets / "Object/RoboDojo").is_dir():
        pytest.skip("Requires task object metadata")
    import mujoco as mj
    import npu_tasks

    task = "general_pickup"
    profile = Rig("robodojo-arx-x5").profile
    solver, view = Mock(), Mock()
    monkeypatch.setattr(npu_tasks, "_device", lambda index: "host-test")
    monkeypatch.setitem(sys.modules, "npu_constraints", SimpleNamespace(NpuConstraints=lambda *args, **kwargs: solver))
    monkeypatch.setitem(sys.modules, "npu_scene", SimpleNamespace(NpuScene=lambda *args: view))
    backend = npu_tasks.NpuTasks(profile, assets, task, layout_file(assets, task, 0, 0))
    solver.evidence.return_value = dict(solver="test", host_stages=["test"])
    view.evidence.return_value = dict(device="host-test", frames=0)
    forward, step = mj.mj_forward, mj.mj_step

    def advance(data):
        step(backend.model, data)
        if solver.step.call_count == 10:
            joint = backend.model.body("target").jntadr[0]
            data.qpos[backend.model.jnt_qposadr[joint]+2] += .12

    solver.step.side_effect = advance
    solver.refresh.side_effect = lambda data: forward(backend.model, data)
    monkeypatch.setattr(mj, "mj_step", lambda *args: pytest.fail("Unexpected CPU step"))
    monkeypatch.setattr(mj, "mj_forward", lambda *args: pytest.fail("Unexpected CPU refresh"))
    port = Port(backend, profile, tmp_path, task, 0, 0)
    name = "cam_left_wrist"
    before = backend.camera(name)
    port.command({"joints": {"L_joint1": backend.state()["L_joint1"] + .08}})
    assert solver.step.call_count == 10
    solver.refresh.assert_called_once_with(backend.data)
    assert backend.done and backend.success
    assert port.frame(name) is view.capture.return_value
    data, camera, spec, matrix = view.capture.call_args.args
    assert data is backend.data and camera == name and spec is port.specs[name]
    np.testing.assert_allclose(matrix, backend.camera(name))
    assert not np.allclose(matrix, before)
    record = json.loads((tmp_path / "eval.json").read_bytes())
    assert record["development_success"] and not record["success"] and not record["official"]
    backend.close()
    backend.close()
    view.close.assert_called_once_with()


@pytest.mark.skipif(
    os.getenv("STEWARD_TEST_ISAAC_NPU") != "1" or not os.getenv("STEWARD_NPU_DYNAMICS")
    or not Path(os.environ["STEWARD_NPU_DYNAMICS"]).with_name("constraints.so").is_file(),
    reason="Requires Ascend with the hybrid constraint kernel",
)
@pytest.mark.parametrize("task", HYBRID)
def test_hybrid_device_step_and_three_views(tmp_path, task):
    from npu_tasks import NpuTasks

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    profile = Rig("robodojo-arx-x5").profile
    backend = NpuTasks(profile, assets, task, layout_file(assets, task, 0, 0))
    try:
        port = Port(backend, profile, tmp_path, task, 0, 0)
        start = backend.state()["L_joint1"]
        port.command({"joints": {"L_joint1": start + .08}})
        assert abs(backend.state()["L_joint1"] - start) > 1e-5
        assert backend.instruction and backend.limit == CATALOG[task.removesuffix("_random")][0]
        assert not backend.done and not backend.success
        assert np.isfinite(backend.data.qvel).all() and not backend.data.warning.number.any()
        frames = port.capture()
        assert len(frames) == 3
        for name, (rgb, depth) in frames.items():
            spec = port.specs[name]
            assert depth.shape == (spec["height"], spec["width"])
            assert rgb.shape == (*depth.shape, 3) and rgb.dtype == np.uint8 and rgb.std() > 0
            assert depth.dtype == np.uint16 and depth.any()
        record = json.loads((tmp_path / "eval.json").read_bytes())
        assert record["renderer"] == "ascend-t2-mujoco-pgs" and not record["leaderboard_eligible"]
        assert not record["official"] and not record["development_success"]
        evidence = record["evidence"]
        assert evidence == backend.evidence() and evidence["hybrid"] and evidence["host_stages"]
        assert evidence["physics_steps"] == 10 and evidence["render_frames"] == 3
        assert evidence["physics_device"] == evidence["render_device"] == "npu:0"
        assert evidence["solver"] and len(evidence["kernel_sha256"]) == 64
    finally:
        backend.close()
