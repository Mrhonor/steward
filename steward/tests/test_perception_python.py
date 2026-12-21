"""Check public fields, synchronized calibration, episode isolation, and revisable failed cells."""
from io import BytesIO
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from steward.ego import perception_python as cells


@pytest.fixture
def robot(tmp_path):
    runtime = SimpleNamespace(out_dir=tmp_path, episode="first", stamp=1.0)
    rgb = np.zeros((4, 6, 3), np.uint8)
    def rgbd(camera):
        buf = BytesIO()
        np.savez(buf, camera=camera, rgb=rgb, depth=np.full((4, 6), 520, np.uint16), fovy=90.,
                 mask=np.full((4, 6), 99), header=json.dumps(dict(episode=runtime.episode, stamp=runtime.stamp,
                 joints={"lift": .2}, odometry={"x": 2., "y": 1., "yaw": 0}, detections=["private"])))
        return buf.getvalue()
    def link_pose(link, joints, odometry):
        assert link == "head" and joints["lift"] == .2 and odometry["x"] == 2.
        return {"p": [2, 1, .2], "q": [1, 0, 0, 0]}
    identity = {"p": [0, 0, 0], "q": [1, 0, 0, 0]}
    runtime.link = SimpleNamespace(rgbd=rgbd)
    runtime.estimator = SimpleNamespace(primary_camera="head", cameras={"head": ("head", {"mount": identity})},
                                        link_pose=link_pose)
    runtime.segmenter = SimpleNamespace(segment=lambda image: SimpleNamespace(mask=np.ones((4, 6), np.uint8),
                                                                              labels={1: {"photo": .8}}))
    return runtime


def test_python_exports_calibrated_robot_fields_and_opt_in_masks(robot):
    _, f = cells.public_frame(robot, None, False)
    assert set(f) == {"rgb", "depth_mm", "camera", "stamp", "K", "T_odom_camera"}
    np.testing.assert_allclose(f["K"], [[2, 0, 2.5], [0, 2, 1.5], [0, 0, 1]])
    np.testing.assert_allclose(f["T_odom_camera"] @ [0, 0, .52, 1], [2.52, 1, .2, 1])
    _, with_sam = cells.public_frame(robot, None, True)
    assert json.loads(str(with_sam["labels_json"])) == {"1": {"photo": .8}}
    assert np.all(with_sam["sam_mask"] == 1)
    robot.segmenter = None
    with pytest.raises(ValueError, match="SAM"):
        cells.public_frame(robot, None, True)


def test_python_revises_failed_observation_and_scopes_previous(robot, monkeypatch):
    def worker(source, staged, cell):
        data = cell / "inputs" / "data"
        shutil.copytree(staged, data)
        if source == "fail":
            raise ValueError("fit failed")
        Image.new("RGB", (8, 6), "green").save(cell / "view.png")
        (cell / "stderr.log").write_text("diagnostic")
        return [float(np.load(p)["stamp"]) for p in sorted(data.glob("f*.npz"))]
    monkeypatch.setattr(cells, "run_code", worker)
    service = cells.PythonPerception(robot)
    failed = service.run({"source": "fail"})
    assert not failed["ok"] and "fit failed" in failed["error"]
    robot.stamp += 1
    revised = service.run({"source": "revise", "previous": [failed["frame_id"]]})
    assert revised["result"] == [2., 1.] and revised["jpeg"] and revised["console"] == "diagnostic"
    assert (Path(robot.out_dir) / "perception-python" / failed["frame_id"] / "error.txt").is_file()
    robot.episode = "second"
    with pytest.raises(ValueError, match="frame handle"):
        service.run({"source": "revise", "previous": [failed["frame_id"]]})
    with pytest.raises(ValueError, match="available RGB-D cameras"):
        service.run({"source": "revise", "camera": "../asset"})
