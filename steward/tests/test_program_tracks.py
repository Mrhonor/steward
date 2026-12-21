"""Minimal tracking over raw sensors, including overlapping boxes from the cat run."""
import json
import pytest
from test_program_belief import runtime, measured
from test_corrections import write, piece


@pytest.fixture
def robot(tmp_path, monkeypatch):
    monkeypatch.setenv("STEWARD_RGBD_ESTIMATOR", "tracks")
    r = runtime(tmp_path, "python-only")
    r._poll_once()
    return r


def records(r):
    return json.loads(str(r.program_snapshot("episode-a")["program_tracks_json"]))


def test_empty_by_default_and_agent_only(robot):
    assert robot.control()["rgbdEstimator"] == "tracks"
    assert robot.plugins is None and not robot._fresh_look("e:1")
    assert records(robot) == [] and "ego_objects_json" not in robot.program_snapshot("episode-a")
    ref = write(robot, measured())[0]["id"]
    for _ in range(10):
        robot._poll_once()
    assert records(robot)[0]["state"] == "measured"
    assert set(robot.estimator.tracks) == {ref}
    assert not robot.estimator.measured_objects
    assert "objects" not in robot.summary()


def test_cat_overlaps_and_missing_grasp_never_substitute(robot):
    box = measured(key="box", label="box", center_m=[.145849,-.52365,.7627], size_m=[.215,.231,.029])
    lid = measured(key="lid", label="lid", center_m=[.144,-.5245,.7758], size_m=[.21,.207,.051])
    a, b, c = [o["id"] for o in write(robot, box, lid, piece())]
    est = robot.estimator
    robot._poll_once()
    assert set(est.tracks) == {a,b,c}
    write(robot, {"key":"part", "op":"lost"})
    with pytest.raises(KeyError):
        est.mark_held(c, at=[.156,-.521,.76])
    assert not est.held_id
    assert write(robot, piece())[0]["id"] == c
    assert est.mark_held(c, at=[.156,-.521,.76]) == c
    assert not est.tracks[a].carried and not est.tracks[b].carried
    held = next(r for r in records(robot) if r["id"] == c)
    assert held["state"] == "held" and held["label"] == "unknown"
    for edit in [piece(), {"id":c,"op":"lost"}, {"key":"part","op":"retire"}]:
        with pytest.raises(ValueError, match="motion owns"):
            write(robot, edit)


def test_reacquire_retire_and_reset(robot):
    ref = write(robot, piece())[0]["id"]
    write(robot, {"id":ref,"op":"lost"})
    assert records(robot)[0]["state"] == "lost" and ref not in robot.estimator.tracks
    with pytest.raises(ValueError, match="fresh center"):
        write(robot, {"key":"part","label":"new"})
    w = write(robot, {"key":"part","center_m":[.1,.2,.3]})[0]
    assert w["operation"] == "reacquired" and w["id"] == ref
    write(robot, {"id":ref,"op":"retire"})
    assert not records(robot)
    assert write(robot, piece())[0]["id"] != ref
    write(robot, {"key":"part","op":"lost"})
    robot._restart()
    assert not robot.registry.lost and not robot.program_keys and not robot.program_sources
    assert robot.estimator.strict_grasp_identity and not robot.plugins


def test_invalid_transaction_and_stale_program(robot):
    with pytest.raises(ValueError):
        write(robot, piece(), measured(size_m=[1.,0.,.01]))
    assert not records(robot)
    assert write(robot, piece())[0]["id"] == "e:1"
    snapshot = robot.program_snapshot("episode-a")
    write(robot, {"id":"e:1","center_m":[.2,-.4,.76]})
    with pytest.raises(ValueError, match="changed"):
        write(robot, piece(), sample=snapshot)
    assert records(robot)[0]["center_m"] == [.2,-.4,.76]


def test_remeasurement_invalidates_plans(robot, tmp_path):
    ref = write(robot, piece())[0]["id"]
    plan = robot.predict("pick", {"target":ref})
    assert plan["correctionRevisions"] == {ref:1} and "beliefForecast" not in plan
    assert json.loads((tmp_path/"python-planner-inputs.jsonl").read_text())["objects"][0]["id"] == ref
    write(robot, {"key":"part","center_m":[.13,-.51,.77]})
    with pytest.raises(PermissionError, match="measurement changed"):
        robot._consume_receipt(plan)


@pytest.mark.parametrize("tag", ["surface", "support", "support_surface"])
def test_planner_vocabulary_is_visible_and_resettable_without_new_id(robot, tag):
    row = write(robot, measured(affordances=[tag]))[0]
    assert row["affordances"] == [tag]
    assert "support-surface" in row["replacedDefaults"] and "support-surface" in row["hint"]
    assert records(robot)[0]["affordances_source"] == "program"
    assert write(robot, {"key":"support","affordances":[]})[0]["affordances"] == []
    default = write(robot, {"id":row["id"],"affordances":None})[0]
    assert default["id"] == row["id"] and "support-surface" in default["affordances"]
    assert records(robot)[0]["affordances_source"] == "default"
    assert len(records(robot)) == 1
