"""Motion contracts for python-only tracks, including reproductions from archived measurements."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from steward.ego import track_motion
from steward.ego.planner import floor_obstacles, path_clearance
from steward.ego.skills import SkillFailed, Job
from test_program_belief import runtime, measured
from test_corrections import piece, write


@pytest.fixture
def robot(tmp_path, monkeypatch):
    monkeypatch.setenv("STEWARD_RGBD_ESTIMATOR", "tracks")
    r = runtime(tmp_path, "python-only")
    r._poll_once()
    return r


def surface(**kw):
    return measured(**(dict(center_m=[.63, 0., .735], size_m=[.9, .5, .03],
                            affordances=["support-surface"]) | kw))


def item(**kw):
    return piece(**(dict(center_m=[.58, 0., .754], size_m=[.0575, .0575, .0065]) | kw))


def start(robot, x, y):
    robot.link.sensors()["odometry"].update(x=x, y=y, yaw=math.pi/2)
    robot._poll_once()


def test_navigation_keeps_thin_raised_support_out_of_base_path(robot):
    # Great Wall job 80. A 30 mm top and a base obstacle, on the same ID.
    start(robot, .4, -1.9)
    ref = write(robot, surface(center_m=[.423,.104,.735], size_m=[1.,.505,.03]))[0]["id"]
    scene = robot.ego_state()
    _, bottom, top = track_motion.measured_box(scene.find(ref))
    assert (bottom, top) == pytest.approx((.72,.75))
    obstacles = floor_obstacles(scene, set())
    assert len(obstacles) == 1 and obstacles[0].id == ref
    receipt = robot.predict("navigate", {"x":.5, "y":2.2, "yaw":-1.57})
    assert receipt["feasible"], receipt["issues"]
    plan = receipt["plan"]
    assert plan["pathLength"] > 4.11
    assert path_clearance(plan["path"], obstacles) > .2
    write(robot, {"id":ref, "navigation_geometry":{"footprint":[1.3,.6],"occupied_height":[0.,.75]}})
    with pytest.raises(PermissionError, match="changed"):
        robot._consume_receipt(receipt)
    assert floor_obstacles(robot.ego_state(), set())[0].hx == pytest.approx(.65)
    write(robot, {"id":ref,"navigation_geometry":None})
    assert floor_obstacles(robot.ego_state(), set())[0].hx == pytest.approx(.5)
    assert not robot.predict("navigate", {"x":.4, "y":.1})["feasible"]


def test_transactional_geometry_and_local_grasp(robot):
    start(robot,.55,-1.3)
    row = item(yaw_deg=90., grasp_offset_m=[.009,0.])
    row["measurement_geometry"] = {k:row.pop(k) for k in ["center_m","size_m","yaw_deg","sigma_m"]}
    ref = write(robot,surface(),row)[1]["id"]
    old = robot.registry.revision
    with pytest.raises(ValueError):
        write(robot,{"id":ref,"grasp_offset_m":[.03,.001]})
    with pytest.raises(ValueError):
        write(robot,{"id":ref,"navigation_geometry":{"footprint":[.3,.3],"occupied_height":[.2,.1]}})
    with pytest.raises(ValueError):
        write(robot,dict(row,center_m=[.2,.1,.7]))
    assert robot.registry.revision == old
    p = robot.predict("pick", {"target":ref})
    assert p["feasible"], p["issues"]
    assert p["plan"]["graspOffset"] == pytest.approx([0.,.009])
    assert p["plan"]["targetP"] == pytest.approx([.58,0.,.754])


def test_adjacent_pick_does_not_search_or_claim_a_neighbour(robot):
    # Dog job 142. The old +60 mm retry reached the next tile.
    start(robot,.78,-1.6)
    xy = [.7863044789305943,-.482099427224597]
    table = surface(center_m=[.69275173,-.54624376,.75], size_m=[1.84,.594,.02], yaw_deg=174.6168)
    target = item(center_m=xy+[.7543255300521851], yaw_deg=85.6068)
    neighbour = item(key="adjacent", center_m=[xy[0],xy[1]+.0575,.7543])
    _, ref, other = [a["id"] for a in write(robot,table,target,neighbour)]
    receipt = robot.predict("pick", {"target":ref})
    assert receipt["feasible"], receipt["issues"]
    plan = receipt["plan"]
    assert plan["strictTarget"] and plan["captureRadius"] < .015
    commands = []
    job = Job("motion1","pick",receipt["id"])
    ex = SimpleNamespace(_gripper_xy=lambda:np.array(xy), _command=commands.append,
                         _state=lambda:dict(gripper=dict(holding=False)), _wait=lambda _:None,
                         config=robot.executor.config)
    with pytest.raises(SkillFailed,match="No offset"):
        track_motion.guarded_close(ex,job,plan,xy)
    assert commands == [{"gripper":"close"},{"gripper":"open"}]
    assert job.postcondition["attempts"] == 1 and not job.postcondition["identityVerified"]
    job.state,job.finished,job.message = "failed",2.,"missed"
    robot._sync_review_job(job)
    assert robot.action_review.pending and robot.registry.last_action["detail"]["ok"] is False
    assert robot.estimator.tracks[ref].python_needs_pose and not robot.estimator.tracks[other].python_needs_pose
    snapshot = robot.program_snapshot("episode-a")
    assert json.loads(str(snapshot["last_motion_json"]))["job"] == job.id
    assert not robot.predict("pick",{"target":ref})["feasible"]
    ex._gripper_xy=lambda:np.array(xy)+[0.,.06]
    with pytest.raises(SkillFailed,match="Did not close"):
        track_motion.guarded_close(ex,job,plan,xy)
    assert job.postcondition["attempts"] == 0 and len(commands) == 2


def test_placement_never_relocates_a_requested_spot(robot):
    start(robot,.6,-1.3)
    support, ref, obstacle = [a["id"] for a in write(robot,surface(),item(),
                                    item(key="next",center_m=[.78,0.,.754]))]
    est = robot.estimator
    est.mark_held(ref,at=[.58,0.,.754])
    est.joints["lift"] = .88
    est._follow_held()
    robot._keep_motion_belief()
    ok = robot.predict("place",{"on":support,"offset":[-.1,.04], "yaw":0.})
    assert ok["feasible"],ok["issues"]
    assert ok["plan"]["spot"] == pytest.approx([.53,.04])
    blocked = robot.predict("place",{"on":support,"offset":[.15,0.]})
    assert not blocked["feasible"] and obstacle in str(blocked["issues"])
    est.tracks[ref].held=False
    est.held_id=None
    est.tracks[ref].placement={"releasedAt":1.,"expectedXYM":[.53,.04]}
    job = Job("motion2","place",ok["id"])
    job.state,job.finished="succeeded",1.
    robot._sync_review_job(job)
    assert job.postcondition["status"] == "unverified"
    check=write(robot,{"id":ref,"center_m":[.56,.08,.754]})[0]["placement_check"]
    assert check["deltaXYM"] == pytest.approx(.05) and check["status"]=="mismatch"
    assert not est.tracks[ref].python_needs_pose


@pytest.mark.parametrize("xy,yaw,ok", [
    ([.40,.20],2*math.pi,True), ([.45,.20],0.,False), ([.40,.20],.2,False)])
def test_navigation_feedback_through_executor(robot, monkeypatch, xy, yaw, ok):
    receipt=robot.predict("navigate",dict(x=.40,y=.20,yaw=0.))
    assert receipt["feasible"]
    ex=robot.executor
    job=Job("nav","navigate",receipt["id"])
    # This fixture provides synthetic odometry only. The physics smoke exercises
    # clock synchronisation and automatic homing on the real robot link.
    monkeypatch.setattr(ex,"_clock",None)
    monkeypatch.setattr(ex,"_home_empty",None)
    monkeypatch.setattr(ex,"_begin",lambda *_:None)
    monkeypatch.setattr(ex,"_drive",lambda *_:None)
    monkeypatch.setattr(ex,"_state",lambda:dict(odometry=dict(x=xy[0],y=xy[1],yaw=yaw),stamp=5.))
    monkeypatch.setattr(ex,"_on_finish",robot._sync_review_job)
    ex._run(job,"navigate",receipt)
    assert job.state == ("succeeded" if ok else "failed"),job.message
    info=robot.summary()["lastMotion"]["detail"]
    assert info["ok"] is ok
    assert info["actualXYM"] == xy and info["expectedXYM"] == [.4,.2]
    assert info["deltaXYM"] == pytest.approx(abs(xy[0]-.4))
    assert bool(robot.action_review.pending) != ok


def test_invalid_gripper_position_and_release_drift(robot):
    job=Job("motion3","place","rcpt-3")
    ex=SimpleNamespace(_gripper_xy=lambda:np.array([.1,.1]))
    with pytest.raises(SkillFailed,match="Keeping"):
        track_motion.guard_release(ex,job,{"placementToleranceM":.015},[.1,.14])
    assert job.postcondition["gripErrorM"] == pytest.approx(.04)
    ex._gripper_xy=lambda:np.array([math.nan,.1])
    with pytest.raises(SkillFailed,match="Did not close"):
        track_motion.guarded_close(ex,job,dict(captureRadius=.01,target="e:1"),[.1,.1])
    assert job.postcondition["actualXYM"] is None
    json.dumps(job.to_dict(),allow_nan=False)


def test_changed_target_stops_before_closing(robot):
    ex=SimpleNamespace(_dock=lambda *_:None,_state=lambda:dict(entities={}))
    with pytest.raises(SkillFailed,match="changed"):
        track_motion.approach_and_close(ex,Job("pick","pick","rcpt"),{"target":"e:1"})


def test_close_contact_does_not_certify_identity(robot):
    job=Job("motion4","pick","rcpt")
    ex=SimpleNamespace(_gripper_xy=lambda:np.array([.52,.0]), _command=lambda _:None,
                       _state=lambda:dict(gripper=dict(holding=True)), _wait=lambda _:None,
                       config=robot.executor.config)
    plan = dict(target="e:1",captureRadius=.01)
    track_motion.guarded_close(ex,job,plan,[.52,0.])
    assert job.postcondition["contact"] and not job.postcondition["identityVerified"]
    ex._gripper_xy=iter([np.array([.52,.0]),np.array([.54,.0])]).__next__
    with pytest.raises(SkillFailed,match="Contact outside"):
        track_motion.guarded_close(ex,job,plan,[.52,0.])
    assert job.postcondition["contactErrorM"] == pytest.approx(.02)


def test_fresh_observation_needed_after_lost_contact(robot):
    ref=write(robot,item())[0]["id"]
    robot.estimator.mark_held(ref,at=[.58,.0,.754])
    job=Job("motion5","pick","rcpt",state="failed",finished=2.,postcondition={"holdingAfterLift":False})
    track_motion.feedback(robot,job,{"plan":{"target":ref}})
    assert robot.estimator.held_id is None
    assert robot.estimator.tracks[ref].python_needs_pose
    sample=robot.program_snapshot("episode-a")
    assert json.loads(str(sample["program_tracks_json"]))[0]["requires_measurement"]
    write(robot,{"key":"part","label":"label only"})
    assert robot.estimator.tracks[ref].python_needs_pose
    write(robot,{"key":"part","center_m":[.61,.01,.75]})
    assert not robot.estimator.tracks[ref].python_needs_pose


def test_ambiguous_contact_and_stale_snapshot(robot):
    start(robot,.55,-1.3)
    _,a,b=write(robot,surface(),item(),item(key="overlapping"))
    snapshot=robot.program_snapshot("episode-a")
    p=robot.predict("pick",{"target":a["id"]})
    assert not p["feasible"] and b["id"] in str(p["issues"])
    nav=robot.predict("navigate",{"x":.7,"y":-1.2})
    job=Job("nav2","navigate",nav["id"],state="succeeded",finished=2.)
    robot._sync_review_job(job)
    with pytest.raises(ValueError,match="changed"):
        write(robot,{"id":b["id"],"op":"lost"},sample=snapshot)


def test_early_poll_waits_for_final_feedback_once(robot):
    p=robot.predict("navigate",{"x":.4,"y":.1})
    job=Job("nav3","navigate",p["id"],state="failed",message="missed")
    robot.executor.jobs[job.id]=robot.executor.current=job
    assert robot.job(job.id)["state"]=="running" and not robot.registry.last_action
    assert robot.wait(job.id,timeout=0.)["state"]=="running"
    job.finished=2.
    assert robot.wait(job.id)["postcondition"]["ok"] is False
    revision=robot.registry.revision
    robot._sync_review_job(job)
    assert robot.registry.revision==revision
