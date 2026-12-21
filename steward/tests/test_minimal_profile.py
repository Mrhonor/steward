"""Keep the minimal tracker, motion policy and three optional hooks together."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from steward.ego.estimator import EgoEstimator, ProgramEstimator
from steward.ego.runtime import EgoRuntime
from steward.ego.runtime_hooks import HOOKS
from test_program_belief import runtime
from test_corrections import piece, write


@pytest.mark.skipif(os.name != "posix" or not shutil.which("bash"), reason="Bash activation script")
def test_minimal_profile_survives_episode_reset(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    env = subprocess.check_output(
        ["bash", "--noprofile", "--norc", "-c",
         'source "$1" && env -0', "_", str(root / "scripts/activate-minimal.sh")],
        cwd=tmp_path, text=True,
    )
    settings = dict(row.split("=", 1) for row in env.split("\0") if row.startswith("STEWARD_"))
    assert Path(settings["STEWARD_SOURCE"]) == root
    assert settings["STEWARD_ASSEMBLY_PROFILE"] == "off"
    assert settings["STEWARD_EGO_ENGINE"] == "stock"
    for key in ("STEWARD_PYTHON_BELIEF_MODE", "STEWARD_RGBD_ESTIMATOR",
                "STEWARD_RUNTIME_PLUGINS", "STEWARD_ASSEMBLY_PROFILE", "STEWARD_EGO_ENGINE"):
        monkeypatch.setenv(key, settings[key])

    assert EgoRuntime.estimator_class is EgoEstimator
    assert HOOKS == {"on_estimate", "on_plan", "on_motion"}
    robot = runtime(tmp_path, settings["STEWARD_PYTHON_BELIEF_MODE"])

    def check_mode():
        robot._poll_once()  # The fixture rejects any automatic RGB-D detection.
        config = robot.control()
        assert config["pythonBeliefMode"] == "python-only"
        assert config["rgbdEstimator"] == "tracks" and config["runtimePlugins"]
        assert isinstance(robot.estimator, ProgramEstimator)
        assert robot.estimator.strict_grasp_identity
        assert robot.registry is not None and not robot.estimator.tracks
        assert all(p.program_motion for p in (robot.esim, *robot._arm_esims.values()))
        assert robot.executor.pipeline is robot.extension_manager.pipeline
        assert not robot.executor.pipeline.active

    try:
        check_mode()
        before = robot.registry
        write(robot, piece())
        assert robot.estimator.tracks
        robot._restart()
        assert before is not robot.registry
        check_mode()
    finally:
        robot.stop()
