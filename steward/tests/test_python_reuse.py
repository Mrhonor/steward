"""Successful source handles execute again on the newly selected camera and retain episode isolation."""
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from steward.ego import perception_python as cells


@pytest.fixture
def service(tmp_path, monkeypatch):
    runtime = SimpleNamespace(episode="episode-a", out_dir=tmp_path, stamp=0.)
    def frame(robot, camera, sam):
        robot.stamp += 1.
        return robot.episode, {"stamp": robot.stamp, "camera": camera or "head", "depth_mm": np.array([robot.stamp])}
    def worker(source, staged, cell):
        shutil.copytree(staged, cell / "inputs" / "data")
        if source == "raises":
            raise ValueError("bad fit")
        timestamps = []
        for path in sorted(staged.glob("f*.npz")):
            with np.load(path, allow_pickle=False) as f:
                timestamps.append(float(f["stamp"]))
        return {"source": source, "stamps": timestamps}
    monkeypatch.setattr(cells, "public_frame", frame)
    monkeypatch.setattr(cells, "run_code", worker)
    return cells.PythonPerception(runtime)


def test_reuse_switches_camera_reexecutes_and_retains_selected_history(service):
    one = service.run({"source": "fit"})
    two = service.run({"reuse": one["program_id"], "camera": "wrist", "previous": [one["frame_id"]]})
    assert two["result"] == {"source": "fit", "stamps": [2., 1.]}
    assert two["reused_program_id"] == two["program_id"] == one["program_id"]
    assert one["frame_id"] != two["frame_id"]
    record = {"program_id": one["program_id"], "frame_id": two["frame_id"], "stamp": 2., "camera": "wrist"}
    assert two["recent_programs"] == service.recent_programs("episode-a") == [record]
    meta = json.loads((service.root / two["frame_id"] / "observation.json").read_text())
    assert meta["reused_program_id"] == two["program_id"]
    assert not service.recent_programs("other")
    service.runtime.episode = "new"
    with pytest.raises(ValueError, match="episode"):
        service.run({"reuse": two["program_id"]})
    assert not service.recent_programs("new")


@pytest.mark.parametrize("request_body", [{}, {"source": "x", "reuse": "x"}, {"reuse": None},
                                          {"reuse": "../program.py"}, {"source": ""}])
def test_invalid_request(service, request_body):
    with pytest.raises(ValueError):
        service.run(request_body)


def test_failed_or_uncommitted_programs_do_not_get_handles(service):
    failed = service.run({"source": "raises"})
    assert not failed["ok"] and "program_id" not in failed
    with pytest.raises(ValueError, match="program handle"):
        service.run({"reuse": failed["frame_id"]})
    service.runtime.belief_mode = "correct-egostate"
    service.runtime.review_version = lambda: (0, 0)
    service.runtime.program_snapshot = lambda episode: {}
    def reject(*args):
        raise ValueError("bad evidence")
    service.runtime.finish_program_cell = reject
    rejected = service.run({"source": "bad evidence"})
    assert not rejected["ok"] and "program_id" not in rejected and rejected["recent_programs"] == []


def test_cache_bound_and_recent_success_order(service):
    first = service.run({"source": "first"})
    for n in range(48):
        last = service.run({"source": str(n)})
    assert len(last["recent_programs"]) == 8 and last["recent_programs"][0]["program_id"] == last["program_id"]
    with pytest.raises(ValueError, match="expired"):
        service.run({"reuse": first["program_id"]})
