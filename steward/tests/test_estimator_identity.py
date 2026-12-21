"""Regress identity loss through ambiguous geometry in either RGB-D profile."""
import numpy as np
import pytest

from steward.assets.generators import steward_bot
from steward.ego.estimator import ProgramEstimator as EgoEstimator, Track, _voxelize


@pytest.fixture
def est():
    return EgoEstimator(robot_model=steward_bot().to_dict())


def body(ref, pos, size=(.058, .055, .014), views=10, name="unknown"):
    return Track(ref, {name: float(views)}, np.array(pos), np.full(3, 1e-4), 0., .01,
                 np.array(size), views, 0., 1.)


def surface(track):
    return _voxelize(track.pos + np.array([(x, y, 0.) for x in (-.02, 0., .02)
                                          for y in (-.02, 0., .02)]))


def reconcile(est):
    est._merge_duplicates()
    est._merge_same_surface(np.zeros(3))
    est._merge_same_place(np.zeros(3))
    est._merge_same_spot()


@pytest.mark.parametrize("reverse", [False, True])
def test_new_mask_cannot_replace_two_established_tracks(est, reverse):
    # Positions and counts from the cat trial at 142.4 s. The bridge is a
    # synthetic region at their midpoint, not a recording of its initial box.
    a = body("e:1197", [.575, -.703, .752], views=120, name="toy_screw")
    b = body("e:1200", [.461, -.685, .754], [.058, .055, .019], 51, "toy_screw")
    bridge = body("e:1699", (a.pos + b.pos) / 2, [.115, .075, .026], 1, "picture")
    tracks = [a, b, bridge]
    est.tracks = {t.id: t for t in (reversed(tracks) if reverse else tracks)}
    reconcile(est)
    assert est.tracks.get(a.id) is a and est.tracks.get(b.id) is b
    assert (a.observations, b.observations) == (120, 51)
    assert not est.merged_into


def test_composite_neither_updates_nor_spawns(est, monkeypatch):
    a = body("e:8", [.45, -.70, .75])
    b = body("e:9", [.51, -.70, .75])
    est.tracks = {a.id: a, b.id: b}
    region = dict(centre=(a.pos + b.pos) / 2, size=np.array([.12, .06, .02]),
                  yaw=0., footprint=.12, probs={"picture": .8}, deferred=False)
    monkeypatch.setattr(est, "_ingest_cloud", lambda *args: pytest.fail("composite changed a track"))
    monkeypatch.setattr(est, "_new_cloud_track", lambda *args: pytest.fail("composite spawned a track"))
    for pairs in ([], [(0., 0, a.id)]):
        assert not est._apply_cloud_pairs([region], pairs, np.zeros(3), None)
    assert not est._over_several_objects(dict(region, centre=a.pos, size=a.size, footprint=a.footprint))


@pytest.mark.parametrize("delta", [(.0575, 0., 0.), (0., 0., .014)])
def test_neighbours_and_stacked_bodies_are_distinct(est, delta):
    a = body("e:1", [.45, -.70, .75])
    b = body("e:2", a.pos + delta)
    est.tracks = {a.id: a, b.id: b}
    reconcile(est)
    assert len(est.tracks) == 2


def test_distinct_depth_surfaces_override_coincident_box_priors(est):
    a = body("e:1", [.45, -.70, .75])
    b = body("e:2", a.pos)
    a.voxels = surface(a)
    b.voxels = a.voxels + [0, 0, 1]
    est.tracks = {a.id: a, b.id: b}
    reconcile(est)
    assert len(est.tracks) == 2


def test_measurements_of_the_same_body_reuse_the_established_identity(est):
    a = body("e:1", [.45, -.70, .75])
    b = body("e:2", a.pos, views=1)
    a.voxels = surface(a)
    b.voxels = a.voxels.copy()
    est.tracks = {b.id: b, a.id: a}
    reconcile(est)
    assert list(est.tracks) == [a.id] and est.canonical_id(b.id) == a.id


def test_prior_without_semantic_confirmation_does_not_erase_points(est):
    a = body("e:1", [.45, -.70, .75], name="scissors")
    a.voxels = surface(a)
    est.tracks = {a.id: a}
    est._drop_impossible(np.array([0., 0., 1.5]))
    assert est.tracks.get(a.id) is a and a.category == "unknown"


def test_failed_initial_fusion_is_never_visible(est, monkeypatch):
    region = dict(centre=np.array([.48, -.70, .75]), size=np.array([.06, .06, .02]),
                  yaw=0., footprint=.06, probs={"unknown": .8})

    def rejected(track, *args):
        assert track.id not in est.tracks

    monkeypatch.setattr(est, "_ingest_cloud", rejected)
    assert est._new_cloud_track(region, np.zeros(3)) is None
    assert not est.tracks


def test_ambiguous_matches_do_not_absorb_both_neighbours(est):
    # Each outside box overlaps the middle one but not the other outside box.
    tracks = [body("e:" + str(i), [.5 + i * .02, -.6, .75]) for i in (1, 2, 3)]
    est.tracks = {t.id: t for t in tracks}
    est._merge_same_place(np.zeros(3))
    assert len(est.tracks) == 3 and not est.merged_into
