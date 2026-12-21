"""Correction runtime invariants and three two-track regressions from the cat survey."""
from __future__ import annotations

import json
import numpy as np
import pytest

from steward.ego import corrections
from steward.ego.estimator import Track
from steward.ego.perception import Segment
from test_program_belief import runtime
from test_belief_hypotheses import measured


@pytest.fixture
def robot(tmp_path):
    rt = runtime(tmp_path, "correct-egostate")
    rt.estimator.stamp = 1.
    return rt


def piece(**updates):
    return dict(key="part", center_m=[.156, -.521, .76], size_m=[.0575, .0575, .016],
                sigma_m=.003, confidence=.95, label="puzzle_piece", affordances=["graspable"]) | updates


def write(rt, *rows, stamp=None, sample=None):
    if stamp is not None:
        rt.estimator.stamp = stamp
    now = rt.estimator.stamp
    return rt.commit_program_objects(list(rows), "episode-a", f"obs_{now}", now,
                                     rt.program_snapshot("episode-a") if sample is None else sample)


def native(ref, centre, size, name="bowl"):
    return Track(ref, {name: 8.}, np.array(centre), np.full(3, .003**2), 0., .01,
                 np.array(size), 8, 0., 1.)


@pytest.mark.parametrize("support,centre,dims,target", [
    ("e:2773", [.153468,-.525470,.775452], [.205216,.213855,.050348], [.155,-.584,.76]),
    ("e:4475", [.152425,-.518256,.775134], [.210104,.211949,.055351], [.156,-.521,.76]),
    ("e:4893", [.155,-.530,.775], [.220,.210,.060], [.156,-.521,.76]),
])
def test_nested_parts_keep_distinct_identities_and_grasp(robot, support, centre, dims, target):
    est = robot.estimator
    box = native(support, centre, dims)
    est.tracks[support] = box
    ref = write(robot, piece(center_m=target))[0]["id"]
    part = est.tracks[ref]
    est._merge_same_place(np.zeros(3))
    est._merge_duplicates()
    est._drop(part, "merged: same surfaces", into=box)
    assert set(est.tracks) == {support, ref} and est.canonical_id(ref) == ref
    assert est.mark_held(ref, at=target) == ref
    assert part.held and not box.held and not box.carried
    assert part.grasp_association["identityVerified"] is False
    relation = next(r for r in est.to_scene().relations if r.type == "attached")
    assert relation.derived and relation.confidence is None
    assert robot.summary()["self"]["holdingIdentityVerified"] is False
    assert not corrections.active(part, "center_m") and corrections.active(part, "size_m")
    assert est.release_at(ref, [.7, .08, .78])
    corrections.restore(part)
    assert part.pos[:2] == pytest.approx([.7,.08])
    assert corrections.issues(part, 2.)["center_m"] == "motion_without_fresh_pose"
    write(robot, dict(key="part", center_m=[.70,.08,.76]), stamp=2.)
    assert not corrections.issues(est.tracks[ref], 2.)


def test_native_scale_guard_and_no_silent_support_substitution(robot):
    est = robot.estimator
    t = native("e:55", piece()["center_m"], piece()["size_m"], "unknown")
    box = native("e:20", [.15,-.52,.775], [.21,.21,.056])
    est.tracks.update({box.id:box, t.id:t})
    est._merge_same_place(np.zeros(3))
    assert len(est.tracks) == 2
    est._drop(t, "lost")
    assert est._held_fallback_track(t.id, t.pos) is None
    with pytest.raises(KeyError, match="identity unknown"):
        est.mark_held(t.id, at=t.pos.tolist())
    est.strict_grasp_identity = False
    assert est._held_fallback_track(t.id, t.pos) is None
    assert not box.held


def test_revision_conflict_expiry_and_partial_remeasurement(robot):
    ref = write(robot, piece())[0]["id"]
    t = robot.estimator.tracks[ref]
    stale = robot.program_snapshot("episode-a")
    summary = robot.summary()
    obj = next(o for o in summary["objects"] if o["id"] == ref)
    assert obj["categoryConfidence"] is None and not obj["supported"]
    assert obj["correction"]["fields"]["confidence"]["value"] == .95
    assert t.existence < .95
    for stamp in (1., 2., 2.):
        corrections.observe(t, measured(t, stamp, centreM=[.20,-.521,.76], semantics={}))
    assert not corrections.issues(t, 2.)
    corrections.observe(t, measured(t, 3., centreM=[.20,-.521,.76], truncated=True))
    assert not corrections.issues(t, 3.)
    corrections.observe(t, measured(t, 4., centreM=[.20,-.521,.76], semantics={}))
    assert corrections.issues(t, 4.) == {"center_m":"conflict"}
    assert t.pos.tolist() == piece()["center_m"]
    with pytest.raises(ValueError, match="changed"):
        write(robot, dict(id=ref, label="tool"), sample=stale)
    blocked = robot.predict("pick", {"target":ref})
    assert not blocked["feasible"] and "ego_run_python" in str(blocked["issues"])
    write(robot, dict(key="part", label="part"), stamp=5.)
    assert corrections.issues(robot.estimator.tracks[ref], 5.) == {"center_m":"conflict"}
    write(robot, dict(key="part", center_m=[.197,-.521,.76]), stamp=6.)
    t = robot.estimator.tracks[ref]
    assert not corrections.issues(t, 6.) and corrections.issues(t, 17.) == {"center_m":"stale"}
    assert t.python_fields["size_m"]["frame"] == "obs_1.0" and t.category == "part"
    with pytest.raises(PermissionError, match="changed"):
        robot._consume_receipt(blocked)


def test_field_ownership_survives_real_rgbd_fusion_and_cleanup(robot, monkeypatch):
    est = robot.estimator
    xx, yy, zz = np.meshgrid(np.linspace(1.,1.035,6), np.linspace(.1,.116,6), np.linspace(.75,.78,4))
    points = np.c_[xx.ravel(), yy.ravel(), zz.ravel()]
    region = Segment(points=points, color=np.array([.55,.58,.62]), pixels=len(points), invalid_frac=0.,
                     border=False, range=1.2, bottom_seen=True, semantics={"toy_screw":.95})
    monkeypatch.setattr("steward.ego.estimator.segments", lambda *a, **kw: [region])
    def ingest(stamp):
        est.update_rgbd({"header":{"stamp":stamp, "odometry":est.odometry, "joints":{}},
                         "camera":est.primary_camera, "depth":np.ones((40,60)), "fovy":60.})
    ingest(.9)
    assert not est.tracks and len(est.lifecycle.candidates) == 1
    ingest(1.)
    t, = est.tracks.values()
    row = dict(id=t.id, key="measured", center_m=[1.019,.108,.766], size_m=[.037,.017,.032],
               label="different", yaw_deg=13., sigma_m=.004)
    write(robot, row)
    for i in range(2,6):
        ingest(float(i))
    t = est.tracks[t.id]
    assert t.pos == pytest.approx(row["center_m"]) and t.size == pytest.approx(row["size_m"])
    assert t.yaw == pytest.approx(np.deg2rad(13.)) and t.sigma == pytest.approx(.004)
    assert t.label == "different" and len(t.rgbd_measurements) >= 2
    assert corrections.issues(t, 5.).get("label") == "conflict"
    assert t.python_fields["label"]["native"] == "toy_screw"
    data = json.loads(str(robot.program_snapshot("episode-a")["ego_objects_json"]))
    assert next(o for o in data if o["id"] == t.id)["correction"]["key"] == "measured"


def test_rollback_retirement_restart_and_duplicate_keys(robot):
    ref = write(robot, piece())[0]["id"]
    with pytest.raises(ValueError):
        write(robot, {"id":ref,"op":"retire"}, {"key":"bad","label":"unknown"})
    assert robot.program_keys["part"] == ref and ref in robot.estimator.tracks
    with pytest.raises(ValueError,match="stable keys"):
        write(robot, {"key":"other","id":ref,"label":"object"})
    assert write(robot, {"key":"part","op":"retire"})[0]["operation"] == "retired"
    assert ref not in robot.estimator.tracks and not robot.program_keys and not robot.program_sources
    assert write(robot, piece())[0]["id"] != ref
    robot._restart()
    assert not robot.program_keys and not robot.estimator.tracks and robot.estimator.strict_grasp_identity


def test_rejected_proposal_never_refreshes_release_or_age(robot, monkeypatch):
    est = robot.estimator
    t = native("e:22",[.15,-.52,.775],[.21,.21,.056])
    est.tracks[t.id] = t
    t.settled = False
    t.predicted_spot = t.pos.copy()
    def reject(track, m, cam):
        track.last_seen = 3.
        track.settled = True
        track.observations += 1
        track.predicted_spot = None
        track.interface_sample_status = {"outcome":"swollen_union"}
    monkeypatch.setattr(est, "_fuse_cloud", reject)
    est._ingest_cloud(t, {}, np.zeros(3))
    assert not t.settled and t.predicted_spot is not None and t.last_seen == 1. and t.observations == 8


def test_rollback_counter_and_explicit_handoff(robot):
    est = robot.estimator
    with pytest.raises(ValueError):
        write(robot, piece(), dict(key="invalid"))
    assert write(robot, piece())[0]["id"] == "e:1"
    t = native("e:10", [.5,-.52,.76], [.21,.21,.06])
    est.tracks[t.id] = t
    write(robot, {"id":t.id,"label":"tray","key":"corrected","affordances":["container"]})
    write(robot, {"key":"corrected","label":"box"})
    with pytest.raises(ValueError, match="managed field"):
        est.annotate(t.id, label="cup")
    est.forget_objects()
    assert {t.id, "e:1"} == set(est.tracks)
    assert write(robot, {"key":"corrected","op":"release"})[0]["operation"] == "released"
    assert t.id not in robot.program_sources and "corrected" not in robot.program_keys
    after = est.tracks[t.id]
    assert after.category == "bowl" and after.annotated_affordances is None and not after.python_fields
    assert not est.field_belief(t.id)["supported"]
    est._drop(after, "normal native track")
    assert t.id not in est.tracks


def test_expired_pose_blocks_execution_and_is_not_refreshed_by_unrelated_fields(robot):
    ref = write(robot, piece())[0]["id"]
    receipt = robot.predict("pick", {"target":ref})
    robot.estimator.stamp = 12.
    with pytest.raises(PermissionError, match="stale"):
        robot._consume_receipt(receipt)
    write(robot, {"id":ref,"affordances":["graspable"]})
    t = robot.estimator.tracks[ref]
    assert corrections.issues(t, 12.) == {"center_m":"stale"}
    write(robot, {"key":"part","center_m":piece()["center_m"]})
    assert not corrections.issues(robot.estimator.tracks[ref], 12.)


def test_active_correction_only_uses_independent_newer_native_frames(robot):
    ref = write(robot, piece())[0]["id"]
    t = robot.estimator.tracks[ref]
    for stamp in (1., 2., 2., 3.):
        raw = measured(t, stamp, semantics={t.category:.99})
        corrections.observe(t, raw)
        t.rgbd_measurements.append(raw)
        t.last_seen = robot.estimator.stamp = stamp
        t.observations += 1
    assert t.python_fields["center_m"]["count"] == 2
    assert t.python_fields["center_m"]["state"] == "corroborated"
    b = robot.estimator.field_belief(ref, robot.program_sources)
    assert b["supported"]["center_m"] == piece()["center_m"]
    assert b["fields"]["center_m"]["source"] == "python_with_independent_rgbd"
    assert "identity" not in b["supported"] and "yaw_deg" not in b["supported"]


def test_half_turn_equivalent_and_distinct_vertical_axis_conflict(robot):
    t = robot.estimator.tracks[write(robot, piece(yaw_deg=0., size_m=[.09,.04,.02]))[0]["id"]]
    for stamp in (2.,3.):
        corrections.observe(t, measured(t, stamp, boxYawRad=np.pi, semantics={}))
    assert t.python_fields["yaw_deg"]["state"] == "corroborated"
    for stamp in (4.,5.):
        corrections.observe(t, measured(t, stamp, boxYawRad=np.pi/2, semantics={}))
    assert corrections.issues(t, 5.)["yaw_deg"] == "conflict"
    assert t.yaw == 0.


def test_paused_capture_cannot_cross_generation(robot):
    sample = robot.program_snapshot("episode-a")
    sample["stamp"] = 1.
    version = robot.review_version()
    robot._restart()
    robot._episode = "episode-a"
    with pytest.raises(ValueError, match="session changed"):
        robot.finish_program_cell({"ego_updates":[piece()]}, "episode-a", "old", sample, version)
    assert not robot.estimator.tracks


def depth_write(rt, stamp, row, offset=.0, depth=392, frame=None):
    """Top-down calibrated observation of a thin object at the test center."""
    rt.estimator.stamp = stamp
    sample = rt.program_snapshot("episode-a")
    pose = np.diag([1., -1., -1., 1.])
    pose[:3, 3] = [.156 + offset, -.521, 1.16]
    sample.update(stamp=stamp, camera="head", T_odom_camera=pose,
                  K=np.array([[500.,0.,120.],[0.,500.,100.],[0.,0.,1.]]),
                  depth_mm=np.full((200,240), depth, dtype=np.uint16))
    return rt.commit_program_objects([row], "episode-a", frame or f"frame-{stamp}", stamp, sample)[0]


def native_vote(rt, ref, stamp, offset=.044, camera="head", source="rgbd_segment", points=None, **kwargs):
    rt.estimator.stamp = stamp
    t = rt.estimator.tracks[ref]
    raw = measured(t, stamp, camera=camera, source=source, centreM=[.156 + offset,-.521,.760], semantics={})
    corrections.observe(t, raw | kwargs, points)
    return t.python_fields["center_m"]["state"]


def first_disagreement(rt):
    ref = depth_write(rt, 1., piece())["id"]
    assert native_vote(rt, ref, 1.1) == "disputed"
    assert native_vote(rt, ref, 1.2) == "conflict"
    return ref


def prefer_program(rt):
    ref = first_disagreement(rt)
    result = depth_write(rt, 1.4, {"id":ref, "center_m":piece()["center_m"]}, .04)
    assert result["fieldStatus"]["center_m"] == "python_preferred"
    assert not result["requiresRemeasurement"]
    return ref


def test_preference_has_no_repeat_veto_and_resets_on_changed_proposal(robot):
    ref = prefer_program(robot)
    t = robot.estimator.tracks[ref]
    revision = t.python_revision
    for n in range(6):
        assert native_vote(robot, ref, 2.+n, .044 + n*.001) == "python_preferred"
        assert not corrections.issues(t, 2.+n)
    assert t.python_revision == revision
    field = t.python_fields["center_m"]
    src = field["sources"]["rgbd_segment/head"]
    assert src["suppressed"] == 6 and src["veto"] == 0
    assert src["frames"] == ["frame-1.0", "frame-1.4"]
    assert "center_m" not in robot.estimator.field_belief(ref, robot.program_sources)["supported"]
    assert native_vote(robot, ref, 8., .075) == "disputed"
    assert native_vote(robot, ref, 9., .075) == "conflict"
    assert corrections.issues(t, 9.) == {"center_m":"conflict"}


@pytest.mark.parametrize("offset,depth,stamp,frame", [
    (0.,392,1.4,None), (.005,392,1.4,None), (.04,0,1.4,None),
    (.04,490,1.4,None), (.04,392,1.4,"frame-1.0"), (.04,392,1.,None),
])
def test_unverified_rewrite_does_not_lower_source_weight(robot, offset, depth, stamp, frame):
    ref = first_disagreement(robot)
    out = depth_write(robot, stamp, {"key":"part", "center_m":piece()["center_m"]}, offset, depth, frame)
    assert out["requiresRemeasurement"] == {"center_m":"conflict"}
    for _ in range(2):
        check = robot.predict("pick", {"target":ref})
        assert not check["feasible"] and "ego_run_python" in str(check["issues"])
    assert robot.action_review.pending is None


@pytest.mark.parametrize("camera,source", [("wrist","rgbd_segment"), ("head","other_detector")])
def test_disagreements_are_local_to_a_source(robot, camera, source):
    ref = prefer_program(robot)
    for stamp in (2.,3.):
        native_vote(robot, ref, stamp, camera=camera, source=source)
        native_vote(robot, ref, stamp, camera="head")
    t = robot.estimator.tracks[ref]
    assert corrections.issues(t, 3.) == {"center_m":"conflict"}
    assert t.python_fields["center_m"]["sources"]["rgbd_segment/head"]["veto"] == 0
    assert t.python_fields["center_m"]["sources"][f"{source}/{camera}"]["veto"] == 1


def test_preference_does_not_cover_another_track_or_field(robot):
    ref = prefer_program(robot)
    second = depth_write(robot, 1.45, piece(key="second"))["id"]
    for stamp in (2., 3.):
        native_vote(robot, second, stamp)
        native_vote(robot, ref, stamp, visibleSizeM=[.210,.212,.055])
    assert corrections.issues(robot.estimator.tracks[second], 3.) == {"center_m":"conflict"}
    assert corrections.issues(robot.estimator.tracks[ref], 3.) == {"size_m":"conflict"}
    row = depth_write(robot, 3.2, {"key":"part","size_m":[.0578,.0578,.016]}, .04)
    assert row["fieldStatus"]["size_m"] == "python_preferred"
    for stamp in (4.,5.):
        native_vote(robot, ref, stamp, visibleSizeM=[.212,.210,.055])
    assert not corrections.issues(robot.estimator.tracks[ref], 5.)


def test_depth_support_needed_to_keep_static_position_fresh(robot):
    ref = prefer_program(robot)
    t = robot.estimator.tracks[ref]
    native_vote(robot, ref, 8.)
    native_vote(robot, ref, 12.)
    assert corrections.issues(t, 12.) == {"center_m":"stale"}
    x, y = np.meshgrid(np.linspace(.14,.17,5),np.linspace(-.54,-.5,5))
    points = np.c_[x.ravel(), y.ravel(), np.full(x.size, .768)]
    native_vote(robot, ref, 13., points=points)
    assert not corrections.issues(t, 13.)
    assert native_vote(robot, ref, 14., 0.) == "proposed"
    assert native_vote(robot, ref, 15., 0.) == "corroborated"
    assert native_vote(robot, ref, 16.) == "disputed"
    assert native_vote(robot, ref, 17.) == "conflict"


@pytest.mark.parametrize("event", ["motion", "missing", "failure"])
def test_new_physical_evidence_invalidates_source_preference(robot, event):
    from steward.ego.skills import Job
    ref = prefer_program(robot)
    t = robot.estimator.tracks[ref]
    if event == "motion":
        robot.estimator.mark_held(ref, at=t.pos.tolist())
        assert t.python_fields["center_m"]["state"] == "superseded_by_motion"
    elif event == "missing":
        robot.estimator._note_absence(t, [0.,0.,1.], 0., 1)
        assert corrections.issues(t, 2.) == {"center_m":"absent"}
    else:
        receipt = robot.predict("pick", {"target":ref})
        robot._sync_review_job(Job(id="job-bad", receipt=receipt["id"], skill="pick",
                                   state="failed", finished=2., message="grasp missed"))
        assert robot.action_review.pending["reason"] == "skill_failed"
    assert all("sources" not in f and "view" not in f for f in t.python_fields.values())


def test_nonidentical_native_errors_cannot_establish_a_source_preference(robot):
    ref = depth_write(robot, 1., piece())["id"]
    native_vote(robot, ref, 1.1, .044)
    native_vote(robot, ref, 1.2, -.044)
    result = depth_write(robot, 1.3, {"id":ref,"center_m":piece()["center_m"]}, .04)
    assert result["fieldStatus"]["center_m"] == "conflict"
    revised = depth_write(robot, 1.4, {"id":ref,"center_m":[.112,-.521,.76]}, .05)
    assert revised["fieldStatus"]["center_m"] == "proposed"
    assert not revised["requiresRemeasurement"]


def test_partial_and_duplicate_exposures_cannot_reopen_an_accepted_conflict(robot):
    ref = prefer_program(robot)
    assert native_vote(robot, ref, 2., .044) == "python_preferred"
    assert native_vote(robot, ref, 2., .09) == "python_preferred"
    assert native_vote(robot, ref, 3., .09, truncated=True) == "python_preferred"
    assert native_vote(robot, ref, 4., .09, invalidDepthFraction=.2) == "python_preferred"
    assert native_vote(robot, ref, 5., .051) == "python_preferred"
    assert native_vote(robot, ref, 6., .058) == "disputed"
    assert native_vote(robot, ref, 7., .058) == "conflict"


def test_preference_expires_after_observation_gap_and_release(robot):
    ref = prefer_program(robot)
    assert native_vote(robot, ref, 13.) == "disputed"
    assert native_vote(robot, ref, 14.) == "conflict"
    assert depth_write(robot, 25., {"id":ref,"center_m":piece()["center_m"]}, .04)["fieldStatus"]["center_m"] == "proposed"
    write(robot, {"id":ref, "op":"retire"})
    new = depth_write(robot, 26., piece())["id"]
    assert new != ref and native_vote(robot, new, 26.1) == "disputed"
    assert native_vote(robot, new, 26.2) == "conflict"
