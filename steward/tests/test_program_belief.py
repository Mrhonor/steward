"""Independently exercise sensor isolation, transactional edits and native planning with edited tracks."""
from collections import Counter
import json
from types import SimpleNamespace

import numpy as np
import pytest

from steward.ego.bodies import prepare_body
from steward.ego.program_belief import ProgramBeliefRuntime
from steward.ego.estimator import Track
from steward.ego.skills import Job


def runtime(tmp_path, mode):
    header = dict(episode="episode-a",stamp=1.,odometry=dict(x=0.,y=0.,yaw=0.,sigma={"pos":.001,"yaw":.001}),
                  joints={},gripper={"state":"open","holding":False},grippers={},cameras=[],imaging="rgbd",masks=False)
    calls = Counter()
    class Link:
        def sensors(self):
            calls["body"] += 1
            return header
        def rgbd(self,*args,**kwargs):
            raise AssertionError("the automatic object detector was invoked")
    setup = prepare_body("steward-bot")
    robot = ProgramBeliefRuntime(Link(), setup.model, setup.config, out_dir=tmp_path,
                                  arm=setup.arm,belief_mode=mode)
    robot._episode = "episode-a"
    return robot


def measured(**more):
    return {"key":"support","label":"table","center_m":[.6,.12,.36],"size_m":[1.,.7,.72],
            "sigma_m":.004,**more}


def test_only_uses_body_until_model_publishes_and_plans_with_its_track(tmp_path):
    robot=runtime(tmp_path,"python-only")
    robot._poll_once()
    assert len(robot.estimator.tracks)==0 and robot.program_snapshot("episode-a")=={}
    assert "objects" not in robot.summary()
    assert not robot._fresh_look("e:1")
    rows=robot.commit_program_objects([measured()], "episode-a","obs_1",1.,{})
    ref=rows[0]["id"]
    assert robot.estimator.tracks[ref].label=="table"
    robot._poll_once()
    assert set(robot.estimator.tracks)=={ref} and "objects" not in robot.summary()
    robot.predict("pick",{"target":ref})
    audit=json.loads((tmp_path/"python-planner-inputs.jsonl").read_text())
    assert audit["objects"][0]["id"]==ref and audit["objects"][0]["python_frame"]=="obs_1"
    assert audit["objects"][0]["center_m"]==pytest.approx([.6,.12,.36])


def test_correct_updates_real_existing_track_and_rejects_partial_or_stale_edit(tmp_path):
    robot=runtime(tmp_path,"correct-egostate")
    est=robot.estimator
    original=Track("e:19",{"picture":1.},np.array([.7,.08,.76]),np.full(3,.01**2),0.,.01,
                   np.array([.2,.2,.02]),1,1.,1.)
    est.tracks[original.id]=original
    snap=robot.program_snapshot("episode-a")
    assert json.loads(str(snap["ego_objects_json"]))[0]["center_m"]==[.7,.08,.76]
    fix={"id":"e:19","center_m":[.71,.083,.765],"label":"plate"}
    with pytest.raises(ValueError):
        robot.commit_program_objects([fix,{"id":"w:hidden"}],"episode-a","obs_bad",1.,snap)
    assert est.tracks["e:19"] is original
    out=robot.commit_program_objects([fix],"episode-a","obs_2",1.,snap)
    assert out[0]["operation"]=="updated" and est.tracks["e:19"].pos.tolist()==fix["center_m"]
    robot.predict("pick",{"target":"e:19"})
    receipt=json.loads((tmp_path/"python-planner-inputs.jsonl").read_text())
    assert receipt["objects"][0]["center_m"]==pytest.approx(fix["center_m"])
    assert receipt["objects"][0]["python_frame"]=="obs_2"
    with pytest.raises(ValueError,match="episode"):
        robot.commit_program_objects([fix],"different","obs_stale",1.,snap)


def failed_pick(robot):
    receipt = robot.predict("pick", {"target": "e:19"})
    job = Job(id="job-1", receipt=receipt["id"], skill="pick", state="failed",
              finished=1.0, message="empty gripper")
    robot.executor.current = job
    return job


@pytest.mark.parametrize("mode", ["correct-egostate", "python-only"])
def test_finished_job_requires_current_python_evidence_before_another_run(tmp_path, mode):
    robot = runtime(tmp_path, mode)
    before_capture = robot.review_version()
    job = failed_pick(robot)
    with pytest.raises(PermissionError, match="ego_run_python"):
        robot.run(job.receipt)  # Check the gate even before the finish callback.
    version = robot.review_version()
    robot._skill_finished(job)
    assert version == robot.review_version()
    ticket = robot.summary()["actionReview"]
    sample = robot.program_snapshot("episode-a")
    assert ("ego_objects_json" in sample) == (mode == "correct-egostate")
    sample.update(depth_mm=np.array([[0, 498, 502]], dtype=np.uint16), stamp=1.)
    review = dict(id=ticket["id"], roi=[0, 0, 3, 1], depth_median_mm=500,
                  finding="Two valid depth pixels at 500 mm median; use the corrected grasp.", verdict="confirmed")
    def submit(value, token=version):
        return robot.finish_program_cell(value, "episode-a", "obs_review", sample, token)

    with pytest.raises(ValueError, match="since capture"):
        submit({"action_review": review}, before_capture)
    assert submit({"any_number": 500})["action_review"]["status"] == "required"
    with pytest.raises(ValueError, match="does not match"):
        submit({"action_review": {**review, "depth_median_mm": 700}, "ego_updates": [measured()]})
    assert not robot.estimator.tracks
    inconclusive = submit({"action_review": {**review, "verdict": "inconclusive"}})
    assert inconclusive["action_review"]["status"] == "inconclusive"
    blocked = robot.predict("pick", {"target": "e:19"})
    assert not blocked["withinRiskLimit"] and "ego_run_python" in blocked["issues"][-1]
    assert robot._drawer_plan("open", "e:22")[0] is None
    assert robot._review_block("navigate") is None
    with pytest.raises(ValueError, match="unsupported"):
        submit({"action_review": review, "ego_updates": [{"private": "invalid"}]})
    assert "actionReview" in robot.summary()
    accepted = submit({"action_review": {**review, "verdict": "corrected"}, "ego_updates": [measured()]})
    assert accepted["writes"][0]["operation"] == "created"
    assert accepted["action_review"]["status"] == "resolved" and "actionReview" not in robot.summary()
    with pytest.raises(PermissionError, match="call ego_predict again"):
        robot.run(blocked["id"])
    journal = [json.loads(line) for line in (tmp_path/"python-action-reviews.jsonl").read_text().splitlines()]
    assert [record["event"] for record in journal] == ["required", "inconclusive", "resolved"]


def test_old_completion_and_review_cannot_reenter_new_episode(tmp_path):
    robot = runtime(tmp_path, "correct-egostate")
    job = failed_pick(robot)
    version = robot.review_version()
    sample = robot.program_snapshot("episode-a")
    after = json.loads(str(sample["action_review_json"]))
    robot._restart()
    robot._episode = "episode-b"
    robot._skill_finished(job)
    assert "actionReview" not in robot.summary()
    with pytest.raises(ValueError, match="episode changed"):
        robot.finish_program_cell({"action_review": {"id": after["id"]}}, "episode-a", "obs_old", sample, version)


def test_agent_can_query_field_support_at_its_required_precision(tmp_path):
    from steward.ego.server import _routes

    robot = runtime(tmp_path, "correct-egostate")
    track = Track("e:19", {"cup": 4}, np.array([.6, .1, .8]), np.full(3, .004**2),
                  0., .01, np.array([.08, .08, .12]), 3, 0., 1.)
    for _ in range(3):
        track.recent.append((track.pos.copy(), track.size.copy(), .7, 0., True))
    for stamp in (.9, 1.0):
        track.rgbd_measurements.append(dict(entity=track.id, stamp=stamp, camera="head_camera",
                                            centreM=track.pos.tolist(), visibleSizeM=track.size.tolist(),
                                            truncated=False, invalidDepthFraction=0., semantics={"cup": .9},
                                            across=[True, True], bottomSeen=True, boxYawRad=0.))
    track.semantic_counts, track.semantic_views = {"cup": 2.7}, 3
    track.bottom_seen, track.seen_across = True, 3
    robot.estimator.stamp = 1.
    robot.estimator.tracks[track.id] = track
    query = _routes(robot)[("GET", "/ego/summary")]
    summary = query({}, {})
    obj = next(obj for obj in summary["objects"] if obj["id"] == track.id)
    assert obj["fieldTrust"]["center_m"] == "supported" and obj["fieldTrust"]["identity"] == "unknown"
    detail = query({"entity":track.id, "position_tolerance_mm":"5"}, {})
    assert detail["fields"]["center_m"]["status"] == "uncertain"
    assert detail["fields"]["size_m"]["status"] == "supported" and detail["limits"]["center_m"] == .005
    for invalid in ({"position_tolerance_mm":"5"}, {"entity":track.id, "max_age_s":"nan"}):
        with pytest.raises(ValueError):
            query(invalid, {})
    snap = robot.program_snapshot("episode-a")
    robot.commit_program_objects([{"id":track.id, "label":"jar", "confidence":1.}],
                                 "episode-a","obs_label",2.,snap)
    current = robot.estimator.tracks[track.id]
    assert current.last_seen == 1. and current.observations == 3
    assert current.category_counts == {"cup":4} and np.array_equal(current.var, track.var)
    fields = query({"entity":track.id}, {})["fields"]
    assert fields["label"]["status"] == "uncertain" and fields["center_m"]["status"] == "supported"
    assert fields["label"]["last_python_write"]["frame"] == "obs_label"
    forecast = robot.predict("pick", {"target":track.id})["beliefForecast"]
    assert forecast["available"] > 0 and forecast["tested"] > 0 and not forecast["semanticGoalChecked"]
    pure = runtime(tmp_path, "python-only")
    with pytest.raises(ValueError, match="python-only"):
        _routes(pure)[("GET", "/ego/summary")]({"entity":track.id}, {})
