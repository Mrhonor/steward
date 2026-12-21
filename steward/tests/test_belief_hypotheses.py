import copy
import json
import math

import numpy as np
import pytest

from steward.ego.belief_hypotheses import describe_belief
from steward.ego.estimator import Track, ProgramEstimator as EgoEstimator


def measured(t, stamp, camera="head_camera", **overrides):
    return dict(entity=t.id, stamp=stamp, camera=camera, centreM=t.pos.tolist(), visibleSizeM=t.size.tolist(),
                boxYawRad=t.yaw, semantics={"cup": .95}, truncated=False, invalidDepthFraction=0.,
                across=[True, True], bottomSeen=True) | overrides


def make(track_id="e:1", center=(.8, .2, .76), size=(.12, .06, .02)):
    t = Track(track_id, {"cup": 9., "plate": 1.}, np.array(center), np.array([.002, .003, .004])**2,
              0., .01, np.array(size), 5, 5., 10.)
    for stamp in (9., 10.):
        t.recent.append((t.pos.copy(), t.size.copy(), .6, 0., True))
        t.rgbd_measurements.append(measured(t, stamp))
    t.bottom_seen, t.seen_across = True, 3
    t.semantic_views, t.semantic_counts = 3, {"cup": 2.8}
    return t


def probe(t, *others, **kwargs):
    all_tracks = {x.id: x for x in (t, *others)}
    return describe_belief(t, all_tracks, kwargs.pop("sources", {}), now=kwargs.pop("now", 10.), **kwargs)


def test_well_measured_geometry_exposes_axis_error_and_unknown_directed_yaw_and_instance():
    t = make()
    report = probe(t)
    fields = report["fields"]
    assert fields["center_m"]["status"] == fields["size_m"]["status"] == fields["label"]["status"] == "supported"
    assert fields["center_m"]["uncertainty"]["sigma_m"] == pytest.approx([.002, .003, .004])
    assert fields["yaw_deg"]["status"] == "uncertain"
    assert fields["yaw_deg"]["uncertainty"]["axis_period_deg"] == 180
    assert fields["identity"]["status"] == "unknown"
    assert fields["affordances"]["source"] == "category_size_prior"
    assert report["last_observation_stamp"] == 10.
    states = report["alternatives"]
    assert states[0]["kind"] == "nominal"
    assert {s["offset_m"] for s in states if s["kind"] == "position"} == {-.002, .002, -.003, .003, -.004, .004}
    assert [s["yaw_deg"] for s in states if s["kind"] == "yaw"] == [180.]
    assert [{k: s[k] for k in ("candidate_id", "label")} for s in states if s["kind"] == "category"] == [
        {"candidate_id": t.id, "label": "plate"}]
    assert probe(t, tolerances={"center_m": .005})["fields"]["center_m"]["status"] == "uncertain"


def test_competing_sensor_labels_keep_semantics_uncertain_even_with_unanimous_track_votes():
    t = make()
    t.category_counts = {"cup": 20.}
    for sample in t.rgbd_measurements:
        sample["semantics"] = {"cup": .93, "bowl": .92}
    report = probe(t)
    assert report["fields"]["label"]["status"] == "uncertain"
    assert report["fields"]["label"]["uncertainty"]["competing_sensor_scores"] == {"bowl": .92}
    assert any(row["kind"] == "category" and row["label"] == "bowl" for row in report["alternatives"])
    assert report["fields"]["center_m"]["status"] == "supported"


def test_overlapping_covariance_creates_identity_candidate_without_relabeling_and_preserves_track():
    t = make(size=(.06, .059, .01))
    near = make("e:3", (.804, .20, .76), (.061, .06, .01))
    far = make("e:4", (.90, .20, .76), (.06, .06, .01))
    different = make("e:5", center=t.pos)
    held = make("e:6", center=t.pos, size=t.size)
    held.held = True
    near.label = "unknown"
    before = copy.deepcopy(t.pos)
    report = probe(t, far, near, different, held)
    assert report["fields"]["identity"]["uncertainty"]["candidate_track_ids"] == ["e:3"]
    assert report["fields"]["identity"]["status"] == "uncertain"
    ident, = [s for s in report["alternatives"] if s["kind"] == "identity"]
    assert ident["candidate_id"] == near.id and ident["center_m"] == near.pos.tolist()
    assert {s["yaw_deg"] for s in report["alternatives"] if s["kind"] == "yaw"} == {-90., 90., 180.}
    assert len(report["alternatives"]) <= 14
    assert np.array_equal(before, t.pos)
    assert not probe(t, near, include_neighbors=False)["fields"]["identity"]["uncertainty"]["neighbors_checked"]


@pytest.mark.parametrize("source", ["held", "pinned", "absent", "release", "stale", "partial", "one_view"])
def test_missing_or_prediction_only_depth_never_supports_precision(source):
    t = make()
    now = 10.
    if source == "held":
        t.held = True
    if source == "pinned":
        t.pinned = True
    if source == "absent":
        t.absent_views.append((10., 0., 0., 0.))
    if source == "release":
        t.placement = {"releasedAt": 10., "observation": {"stamp": 9.99}}
    if source == "stale":
        now = 25.
    if source == "partial":
        t.manipulation_view = {"stamp": 10., "truncated": True}
    if source == "one_view":
        t.rgbd_measurements.pop()
    report = probe(t, now=now)
    assert report["fields"]["size_m"]["status"] == report["fields"]["center_m"]["status"] == "uncertain"


def test_python_provenance_is_field_specific_and_vote_share_is_not_independent_verification():
    t = make()
    t.label = "plate"
    t.category_counts = {"plate": 1.}
    t.manipulation_view = {"stamp": 8., "truncated": False}
    t.rgbd_measurements.clear()
    t.last_seen = 8.  # native-track write preserves the last native observation
    info = {t.id: {"label": {"frame": "obs_123", "stamp": 10.}}}
    report = probe(t, sources={t.id: "obs_123"}, field_history=info)
    assert report["last_seen"] == 8. and report["last_observation_stamp"] == 8.
    assert report["fields"]["label"]["status"] == "uncertain"
    assert report["fields"]["label"]["source"] == "python_measurement"
    assert report["fields"]["label"]["stamp"] == 10.
    assert report["fields"]["label"]["last_python_write"]["frame"] == "obs_123"
    assert report["fields"]["center_m"]["source"] == "estimator_pose"
    unknown = probe(t, sources={t.id: "obs_older_run"})
    assert unknown["fields"]["center_m"]["source"] == "field_origin_unknown_with_python_history"
    assert unknown["fields"]["center_m"]["status"] != "supported"


def test_native_and_python_created_observation_clocks_and_field_age():
    t = make()
    info = {t.id: {"center_m": {"frame": "f1", "stamp": 7., "created": False},
                   "label": {"frame": "f2", "stamp": 8., "created": False}}}
    t.label = "cup"
    r = probe(t, field_history=info, sources={t.id: "f2"}, tolerances={"position_m": .005, "max_age_s": 1.})
    assert r["limits"]["center_m"] == .005
    assert r["fields"]["center_m"]["source"] == "estimator_pose_after_python_write"
    assert r["fields"]["center_m"]["stamp"] == 10.
    assert r["fields"]["label"]["stamp"] == 8.
    assert "freshness window" in r["fields"]["label"]["reason"]
    info[t.id]["center_m"].update(created=True, stamp=10.)
    t.rgbd_measurements.clear()
    r = probe(t, field_history=info, sources={t.id: "f3"})
    assert r["last_observation_stamp"] is None
    assert r["fields"]["center_m"]["source"] == "python_measurement"


def test_nonfinite_native_estimates_are_absent_instead_of_becoming_planner_numbers():
    t = make()
    t.pos[0], t.var[2], t.yaw, t.yaw_var = np.nan, np.inf, math.inf, -1.
    t.size[1], t.last_seen = -.1, math.nan
    t.category_counts = {"cup": math.inf, "glass": math.nan, "bowl": -1.}
    r = probe(t)
    json.dumps(r, allow_nan=False)
    for field in ("center_m", "size_m", "yaw_deg"):
        assert r["fields"][field]["status"] == "unknown"
    assert r["alternatives"][0]["center_m"] is None
    assert r["fields"]["label"]["uncertainty"]["votes"] == []


def test_geometry_samples_or_one_semantic_vote_cannot_verify_a_label():
    t = make()
    t.category_counts = {"cup": 20.}
    t.semantic_views, t.semantic_counts = 50, {"cup": 49.}
    for scores in ([], [.95], [.2, .9]):
        t.rgbd_measurements.clear()
        t.rgbd_measurements.extend(measured(t, 9.+i, semantics={"cup": s}) for i,s in enumerate(scores))
        assert probe(t)["fields"]["label"]["status"] == "uncertain"
    t.rgbd_measurements.clear()
    t.rgbd_measurements.extend(measured(t, stamp, semantics={"cup": .9}) for stamp in (9.,10.))
    assert probe(t)["fields"]["label"]["status"] == "supported"


def test_prerelease_samples_do_not_support_center_even_if_they_nearly_agree():
    t = make()
    def raw(stamp):
        return {"stamp": stamp, "centreM": t.pos.tolist(), "visibleSizeM": t.size.tolist(),
                "truncated": False, "invalidDepthFraction": 0., "source": "rgbd_segment"}
    t.placement = {"releasedAt": 8., "previousObservation": raw(7.), "observation": raw(10.)}
    t.manipulation_view = raw(10.)  # same frame copied by another native reader
    t.rgbd_measurements[0]["stamp"] = 7.
    assert probe(t)["complete_box_samples"] == 1
    assert probe(t)["fields"]["center_m"]["status"] == "uncertain"
    t.rgbd_measurements[0]["stamp"] = 9.
    assert probe(t)["fields"]["center_m"]["status"] == "supported"
    t.rgbd_measurements[0]["invalidDepthFraction"] = .2
    assert probe(t)["fields"]["center_m"]["status"] == "uncertain"


def test_size_variants_require_two_complete_observations_and_coverage_of_each_axis():
    t = make()
    t.rgbd_measurements[0]["visibleSizeM"] = [.114, .055, .018]
    t.rgbd_measurements[1]["visibleSizeM"] = [.124, .065, .022]
    report = probe(t)
    variants = [v for v in report["alternatives"] if v["kind"] == "size"]
    assert len(variants) == 6 and len(report["alternatives"]) <= 20
    assert all(v["candidate_id"] == t.id for v in variants)
    assert [v["size_m"] for v in variants if v["axis"] == "x"] == [[.114, .06, .02], [.124, .06, .02]]
    for r in t.rgbd_measurements:
        r.update(across=[True, False], bottomSeen=False)
    axes = probe(t)["fields"]["size_m"]["uncertainty"]["axis_status"]
    assert axes == {"x": "supported", "y": "uncertain", "z": "uncertain"}
    assert {v["axis"] for v in probe(t)["alternatives"] if v["kind"] == "size"} == {"x"}
    t.rgbd_measurements.pop()
    assert not any(v["kind"] == "size" for v in probe(t)["alternatives"])


def test_native_end_polarity_exposes_directed_feature_only_for_fresh_nonvertical_measured_axis():
    t = make()
    t.tool_feature = {"polarityObserved": True, "source": "rgbd_endpoint_width", "axis": [0., -1., 0.],
                      "stamp": 10.}
    yaw = probe(t)["fields"]["yaw_deg"]
    assert yaw["status"] == "uncertain" and not yaw["uncertainty"]["directed_verified"]
    assert yaw["uncertainty"]["directed_feature"]["shaft_heading_deg"] == -90.
    assert "directed_feature" not in probe(t, now=25.)["fields"]["yaw_deg"]["uncertainty"]
    t.tool_feature["source"] = "catalogue_pose_estimate"
    assert "directed_feature" not in probe(t)["fields"]["yaw_deg"]["uncertainty"]
    t.tool_feature.update(source="rgbd_endpoint_width", axis=[0., 0., 1.])
    assert "directed_feature" not in probe(t)["fields"]["yaw_deg"]["uncertainty"]


def test_paused_frame_two_cameras_and_untimed_boxes_cannot_certify_precision():
    t = make()
    t.rgbd_measurements.clear()
    for camera in ("head", "head", "wrist"):
        t.rgbd_measurements.append(measured(t, 10., camera))
    r = probe(t)
    assert r["complete_box_samples"] == 1 and r["untimed_geometry_history_rows"] == 2
    assert all(r["fields"][k]["status"] == "uncertain" for k in ("center_m", "size_m", "label"))
    t.rgbd_measurements.clear()
    assert probe(t)["complete_box_samples"] == 0


def test_new_partial_exposures_never_refresh_old_geometry_or_votes_and_writes_cut_off_old_frames():
    t = make()
    t.last_seen = 24.
    t.rgbd_measurements.append(measured(t, 24., truncated=True))
    r = probe(t, now=24.)
    assert r["complete_captures"] == []
    assert all(r["fields"][k]["status"] == "uncertain" for k in ("center_m", "size_m", "label"))
    t.rgbd_measurements.pop()
    t.last_seen = 10.
    r = probe(t, field_history={t.id: {"size_m": {"stamp": 9., "frame": "cell"}}})
    assert r["complete_captures"] == [{"camera": "head_camera", "stamp": 10.}]
    assert r["fields"]["size_m"]["status"] == "uncertain"


def test_rgbd_ingest_records_accepted_captures_once_and_bounds_original_camera_evidence(monkeypatch):
    from steward.assets.generators import steward_bot
    from steward.ego.perception import Segment
    estimator = EgoEstimator(robot_model=steward_bot().to_dict())
    xx, yy, zz = np.meshgrid(np.linspace(1., 1.035, 6), np.linspace(.1, .116, 6), np.linspace(.75, .78, 4))
    points = np.c_[xx.ravel(), yy.ravel(), zz.ravel()]
    region = Segment(points=points, color=np.array([.55, .58, .62]), pixels=len(points), invalid_frac=0.,
                     border=False, range=1.2, bottom_seen=True, semantics={"toy_screw": .95})
    monkeypatch.setattr("steward.ego.estimator.segments", lambda *a, **kw: [region])
    def ingest(stamp):
        estimator.update_rgbd({"header": {"stamp": stamp, "odometry": estimator.odometry, "joints": {}},
                               "camera": estimator.primary_camera, "depth": np.ones((40, 60)), "fovy": 60.})
    ingest(1.)
    assert not estimator.tracks
    ingest(1.)
    assert not estimator.tracks  # duplicate capture must not count as confirmation
    ingest(1.5)
    t, = estimator.tracks.values()
    first, second = t.rgbd_measurements
    assert second["stamp"] == 1.5 and second["entity"] == t.id
    assert (first["stamp"], first["entity"], first["camera"]) == (1., t.id, estimator.primary_camera)
    assert first["semantics"] == region.semantics and not first["truncated"] and first["bottomSeen"]
    for stamp in range(2, 19):
        ingest(float(stamp))
    assert t.rgbd_measurements[-1]["stamp"] == 18.
    assert len(t.rgbd_measurements) == t.rgbd_measurements.maxlen < 18
    t.pinned = True
    ingest(19.)
    assert t.rgbd_measurements[-1]["stamp"] == 18.
