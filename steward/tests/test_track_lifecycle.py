"""Native RGB-D lifetime and opt-in policy regressions."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from steward.ego import perception_policies
from steward.ego.perception import Segment
from test_estimator_identity import body, est
from test_program_belief import runtime


@pytest.fixture
def observe(est, monkeypatch):
    xyz = np.meshgrid(np.linspace(1., 1.035, 6), np.linspace(.1, .116, 6), np.linspace(.75, .78, 4))
    points = np.column_stack([axis.ravel() for axis in xyz])
    regions = []
    monkeypatch.setattr("steward.ego.estimator.segments", lambda *a, **kw: regions)

    def take(stamp, *offsets):
        regions[:] = [Segment(points=points + [offset, 0., 0.], color=np.array([.55,.58,.62]),
                              pixels=len(points), invalid_frac=0., border=False, range=1.2,
                              bottom_seen=True, semantics={"toy_screw": .95}) for offset in offsets]
        est.update_rgbd({"header": {"stamp": float(stamp), "odometry": est.odometry, "joints": {}},
                         "camera": est.primary_camera, "depth": np.ones((40, 60)), "fovy": 60.})
    return take


def test_candidate_expiry_without_allocating(est, observe):
    est.config = replace(est.config, candidate_window=2)
    observe(1, 0.)
    observe(1, 0.)
    assert not est.tracks and not est.dropped
    assert est.lifecycle.report(est, True)["candidate_tracks"][0]["observations"] == 1
    for i in range(2, 5):
        observe(i)
    assert not est.lifecycle.candidates and not est.dropped
    observe(5, 0.)
    assert not est.tracks
    observe(6, 0.)
    assert list(est.tracks) == ["e:1"]
    assert est.lifecycle.counts["expired"] == 1


def test_unique_reacquisition_refreshes_geometry(est, observe):
    est.config = replace(est.config, lost_after=2, lost_window=5)
    observe(1, 0.)
    observe(2, 0.)
    ref, = est.tracks
    before = est.tracks[ref]
    observe(3)
    observe(4)
    assert ref not in est.tracks and ref in est.lifecycle.lost
    observe(5, .002)
    assert not est.tracks
    observe(6, .002)
    assert list(est.tracks) == [ref] and not est.lifecycle.lost
    after = est.tracks[ref]
    assert before is not after and before.first_seen == after.first_seen
    assert [s["stamp"] for s in after.rgbd_measurements] == [5., 6.]
    assert est.lifecycle.counts["reacquired"] == 1
    assert est.lifecycle.counts["confirmed"] == 1


def test_ambiguous_lost_does_not_pick_a_neighbour(est, observe):
    observe(1, 0.)
    observe(2, 0.)
    t, = est.tracks.values()
    other = body("e:40", t.pos.copy(), size=t.size.copy())
    est.tracks[other.id] = other
    for item in [t, other]:
        est.lifecycle.miss(est, item, "occluded")
    observe(3, 0.)
    observe(4, 0.)
    assert not est.tracks and len(est.lifecycle.lost) == 2
    assert est.lifecycle.counts["ambiguous"] == 1


def test_rejected_fusion_and_late_capture_cannot_promote(est, observe, monkeypatch):
    observe(3, 0.)
    monkeypatch.setattr(est, "_ingest_cloud", lambda *args: None)
    observe(4, 0.)
    assert not est.tracks and est.lifecycle.counts["rejected"] == 1
    candidate, = est.lifecycle.candidates.values()
    est.lifecycle.observe(est, dict(centre=candidate.center, size=candidate.size, acquiredAt=2.), None)
    assert candidate.hits == 1 and len(est.lifecycle.candidates) == 1


def test_limits_and_lost_expiry(est, observe):
    est.config = replace(est.config, candidate_limit=1, lost_window=1, lost_limit=1)
    observe(1, 0., .18)
    assert len(est.lifecycle.candidates) == 1 and not est.tracks
    for ref in ("e:91", "e:92"):
        t = body(ref, (.2, .2, .76))
        est.tracks[ref] = t
        est.lifecycle.miss(est, t, "occluded")
    assert list(est.lifecycle.lost) == ["e:92"]
    observe(2)
    observe(3)
    assert not est.lifecycle.lost and est.lifecycle.counts["forgotten"] == 2


@pytest.mark.parametrize("flag", ["held", "pinned", "carried", "python_created", "python_fields"])
def test_protected_identity_is_outside_policy_cleanup(est, flag):
    t = body("e:17", (.2, .2, .76))
    if flag == "carried":
        t.carried_offset = np.zeros(3)
    else:
        setattr(t, flag, {"label": {}} if flag == "python_fields" else True)
    est.tracks[t.id] = t
    est.lifecycle.miss(est, t, "occluded")
    est.native_plugins = perception_policies.load(["household", "furniture", "tableware"])
    for final in (False, True):
        perception_policies.apply(est, np.zeros(3), final=final)
    assert est.tracks[t.id] is t and not est.lifecycle.lost


def test_policy_selection_is_revisioned_and_local(tmp_path):
    rt = runtime(tmp_path, "correct-egostate")
    try:
        pm = rt.plugins
        status = pm.status()
        assert not status["native"]
        names = list(status["catalog"])
        def select(entries, rev=status["revision"]):
            return pm.command(dict(action="select", names=entries, revision=rev))
        for entries in [["os.path"], ["furniture", "furniture"], "household"]:
            with pytest.raises(ValueError):
                select(entries)
        rt.executor.current = SimpleNamespace(state="running")
        with pytest.raises(ValueError, match="active skill"):
            select(names)
        rt.executor.current = None
        chosen = select(names)
        assert chosen["native"] == names and not chosen["active"]
        assert select(names, chosen["revision"])["revision"] == chosen["revision"]
        with pytest.raises(ValueError, match="changed"):
            select([])
        t = body("e:17", (.2, .2, .76))
        rt.estimator.tracks[t.id] = t
        rt.estimator._reconcile_cloud_tracks(np.zeros(3))
        rt.estimator.finalize_map()
        assert not select([], chosen["revision"])["native"]
    finally:
        rt.plugins.close()


def test_old_receipts_blocked_after_loss_and_reacquisition(tmp_path):
    from steward.ego.runtime import EgoRuntime

    rt = runtime(tmp_path, "correct-egostate")
    try:
        est = rt.estimator
        receipt = dict(id="old", params={"target": "c:1"}, trackCycle=2)
        with pytest.raises(PermissionError, match="candidate"):
            EgoRuntime._consume_receipt(rt, receipt)
        receipt["params"]["target"] = "e:1"
        with pytest.raises(PermissionError, match="no longer confirmed"):
            EgoRuntime._consume_receipt(rt, receipt)
        est.tracks["e:1"] = body("e:1", (.2, .2, .76))
        est.lifecycle.reacquired["e:1"] = 4
        with pytest.raises(PermissionError, match="reacquired"):
            EgoRuntime._consume_receipt(rt, receipt)
    finally:
        rt.plugins.close()


def test_older_camera_callback_is_ignored(est, observe):
    observe(3, 0.)
    observe(4, 0.)
    t, = est.tracks.values()
    observe(2, .003)
    assert t.last_seen == est.stamp == 4. and est.lifecycle.cycle == 2
    assert t.observations == 2
