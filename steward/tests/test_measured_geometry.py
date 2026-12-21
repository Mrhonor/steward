"""Non-assembly correction estimates and regression for an ambiguous pickup."""
import json
import numpy as np
import pytest

from steward.ego import measured_geometry as geom
from steward.ego.perception import Segment
from test_corrections import native, write
from test_program_belief import runtime


@pytest.fixture
def robot(tmp_path, monkeypatch):
    monkeypatch.setenv("STEWARD_RGBD_ESTIMATOR", "measured")
    rt = runtime(tmp_path, "correct-egostate")
    try:
        assert rt.control()["rgbdEstimator"] == "measured"
        yield rt
    finally:
        rt.plugins.close()


def test_profiles_and_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("STEWARD_RGBD_ESTIMATOR", "classic")
    classic = runtime(tmp_path/"a", "correct-egostate")
    try:
        assert not classic.estimator.measured_objects
        assert classic.control()["rgbdEstimator"] == "classic"
        classic._restart()
        assert not classic.estimator.measured_objects
        pure = runtime(tmp_path/"b", "python-only")
        assert not pure.estimator.measured_objects
        assert "ego_objects_json" not in pure.program_snapshot("episode-a")
    finally:
        classic.plugins.close()


def test_weak_or_split_labels_are_not_geometry():
    for v in [None, {}, {"cup": .41}, {"cup": .75, "plate": .72}]:
        assert geom.scores(v) == {"unknown": 1.}
    assert geom.scores({"cup": .9}) == {"cup": .9}


def test_visible_geometry_does_not_complete_hidden_surfaces(robot, monkeypatch):
    est = robot.estimator
    xyz = np.meshgrid(np.linspace(1., 1.056, 8), np.linspace(.1, .154, 8), np.linspace(.75, .758, 3))
    points = np.column_stack([a.ravel() for a in xyz])
    regions = []
    monkeypatch.setattr("steward.ego.estimator.segments", lambda *a, **kw: regions)

    def take(stamp, label, offset=0.):
        regions[:] = [Segment(points=points+[offset,0.,0.], color=np.array([.55,.58,.62]),
                              pixels=len(points), invalid_frac=0., border=False, range=1.2,
                              bottom_seen=False, semantics={label: .94})]
        est.update_rgbd({"header":{"stamp":stamp,"odometry":est.odometry,"joints":{}},
                         "camera":est.primary_camera,"depth":np.ones((40,60)),"fovy":60.})
    take(1., "cup")
    take(2., "bowl")
    t, = est.tracks.values()
    assert t.category == "unknown" and t.visible_only
    assert geom.needs_measurement(est.tracks, t)
    take(2., "bowl")
    assert t.observations == 2
    take(3., "bowl", .004)
    assert t.category == "bowl" and t.observations == 3
    assert t.size == pytest.approx(t.rgbd_measurements[-1]["visibleSizeM"])
    assert t.pos == pytest.approx(t.rgbd_measurements[-1]["centreM"])
    assert t.size[2] < .012
    assert not geom.needs_measurement(est.tracks, t)
    take(4., "bowl", .061)
    take(5., "bowl", .061)
    assert len(est.tracks) == 2


def test_overlapping_target_must_be_measured_and_contact_is_not_identity(robot):
    # Archived grasp and neighbouring proposal, in the first base frame.
    est = robot.estimator
    est.stamp = 20.
    a = native("e:2", [.14585,-.52366,.76274], [.215,.231,.029], "box")
    b = native("e:4", [.153,-.525,.775], [.21,.207,.051], "box")
    a.visible_only = b.visible_only = True
    a.last_seen = b.last_seen = est.stamp
    est.tracks = {t.id:t for t in (a,b)}
    pick = {"skill":"pick","params":{"target":a.id}}
    assert any("visible patch" in m for m in robot._correction_check(pick)[1])
    receipt = robot.predict("pick", pick["params"])
    assert not receipt["feasible"] and any("visible patch" in m for m in receipt["issues"])
    write(robot, dict(id=a.id, center_m=a.pos.tolist(), size_m=a.size.tolist()))
    assert not geom.needs_measurement(est.tracks, est.tracks[a.id])
    est.mark_held(a.id, at=a.pos.tolist())
    assert est.tracks[a.id].grasp_association["overlapAtGrasp"]
    place = {"skill":"place","params":{"at":[.62,.28]}}
    assert any("overlapping targets" in m for m in robot._correction_check(place)[1])
    held = next(t for t in json.loads(str(robot.program_snapshot("episode-a")["ego_objects_json"])) if t["held"])
    assert held["label"] == "unknown" and held["preGraspLabel"] == "box"
    assert held["geometrySource"] == "pre_grasp_estimate"
    assert not robot.predict("place", place["params"])["feasible"]
    write(robot, dict(id=a.id, label="part", size_m=[.057,.057,.015]), stamp=21.)
    assert not any("overlapping targets" in m for m in robot._correction_check(place)[1])
    held = next(t for t in json.loads(str(robot.program_snapshot("episode-a")["ego_objects_json"])) if t["held"])
    assert held["label"] == "part" and held["loadIdentity"] == "unverified"
    assert est.tracks[b.id] is b and not b.held
