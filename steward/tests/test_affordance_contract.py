"""The agent can check camera names and effective planner affordances without probing actions."""
import pytest

from steward.ego.esim import Esim
from test_esim_drawer_place import _drawer_place_scene
from test_program_belief import measured, runtime


@pytest.mark.parametrize("mode", ["python-only", "correct-egostate"])
def test_python_observation_and_effective_affordances(tmp_path, mode, monkeypatch):
    monkeypatch.setenv("STEWARD_RGBD_ESTIMATOR", "measured")
    robot = runtime(tmp_path, mode)
    summary = robot.summary()
    assert summary["rgbdCameras"] == list(robot.estimator.cameras)
    assert summary["rgbdCameras"][0] == robot.estimator.primary_camera
    if mode == "python-only":
        assert "objects" not in summary
        assert "Measurements only" in summary["programOperations"]
    else:
        assert "op=release" in summary["programOperations"]

    def publish(row, stamp):
        snapshot = robot.program_snapshot("episode-a")
        snapshot["stamp"] = float(stamp)
        return robot.finish_program_cell({"ego_updates": [row]}, "episode-a",
                                         f"obs_{stamp}", snapshot, None)["writes"][0]

    first = publish(measured(), 1)
    assert "support-surface" in first["affordances"]
    ref = first["id"]
    assert publish({"id": ref, "affordances": ["flat"]}, 2)["affordances"] == ["flat"]
    assert publish({"id": ref, "sigma_m": .005}, 3)["affordances"] == ["flat"]
    assert publish({"id": ref, "affordances": []}, 4)["affordances"] == []
    if mode == "correct-egostate":
        retired = publish({"id": ref, "op": "retire"}, 5)
        assert retired["operation"] == "retired" and "affordances" not in retired


@pytest.mark.parametrize("skill, names, expected", [
    ("pick", [], ["'graspable'", "replaces all defaults"]),
    ("place", [], ["'support-surface'", "'receptacle'", "replaces all defaults"]),
    ("place", ["surface"], ["'support-surface'", "replaces all defaults"]),
    ("place", ["receptacle"], ["'stackable'", "held object"]),
])
def test_refusal_names_the_relevant_affordance(skill, names, expected):
    from steward.scene.schema import Est

    model, scene = _drawer_place_scene(held=skill == "place")
    scene.find("e:21").rigid.links[0].affordances = [Est(value=n, src="inferred") for n in names]
    if skill == "place":
        scene.find("e:77").rigid.links[0].affordances = []
    params = {"on": "e:21"} if skill == "place" else {"target": "e:21"}
    receipt = Esim(model).predict(scene, skill, params)
    assert not receipt["feasible"]
    assert all(term in " ".join(receipt["issues"]) for term in expected), receipt["issues"]
