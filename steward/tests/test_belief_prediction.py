"""Fixed-intent consequences on native Steward planner scenes."""
from copy import deepcopy
import math

import numpy as np
import pytest

from steward.assets.generators import steward_bot
from steward.ego.belief_prediction import forecast_action, _path_delta
from steward.ego.esim import Esim
from steward.ego.estimator import ProgramEstimator as EgoEstimator, Track


@pytest.fixture
def drawer_plan():
    model = steward_bot().to_dict()
    estimator = EgoEstimator(robot_model=model)
    estimator.odometry = {"x": 1.35, "y": 0., "yaw": math.pi, "sigma": {"pos": 0., "yaw": 0.}}
    estimator.joints = {"lift": .85, "reach": .15, "wrist_yaw": 0., "wrist_roll": 0.}
    for eid, label, pos, size in [
        ("e:wall", "wall", [3., 0., 1.2], [.2, 4., 2.4]),
        ("e:cab", "sideboard", [-.15, 0., .4], [.7, 1., .8]),
        ("e:d", "drawer", [.3, 0., .55], [.46, .5, .18]),
    ]:
        estimator.tracks[eid] = Track(eid, {label: 5.}, np.array(pos), np.full(3, 1e-4),
                                      0., 1e-3, np.array(size), 10, 0., 0., existence=1.)
    scene = estimator.to_scene()
    planner = Esim(model)
    receipt = planner.predict(scene, "close", {"target": "e:d"})
    assert receipt["feasible"], receipt["issues"]
    receipt.update(maxRisk=.5, withinRiskLimit=receipt["risk"] <= .5)
    return planner, scene, receipt


def forecast(setup, *rows, **opts):
    return forecast_action(*setup, {"e:d": {"alternatives": [
        {"kind": kind, "track_id": "e:d", **fields} for kind, fields in rows
    ]}}, **opts)


def test_native_planner_position_alternative_changes_dock_without_touching_live_plan(drawer_plan):
    planner, scene, receipt = drawer_plan
    original_scene, original_receipt = scene.to_dict(), deepcopy(receipt)
    blockers = planner._blockers
    report = forecast(drawer_plan, ("position", {"center_m": [.3, .2, .55]}))
    assert report["status"] == "critical"
    assert report["checks"][0]["field"] == "center_m"
    assert report["variants"][0]["changes"]
    assert receipt == original_receipt and scene.to_dict() == original_scene
    assert planner._blockers is blockers
    assert planner.predict(scene, "close", receipt["params"])["id"] == "rcpt-2"


def test_small_pose_variation_preserves_fixed_action(drawer_plan):
    report = forecast(drawer_plan, ("position", {"center_m": [.3, .0001, .55]}))
    assert report["status"] == "stable" and report["tested"] == 1
    assert report["semanticGoalChecked"] is False


@pytest.mark.parametrize(("kind", "alternative"), [
    ("category", {"label": "wall", "size_m": [.46, .5, .18]}),
    ("identity", {"candidate_id": "e:wall"}),
])
def test_same_requested_target_on_other_categories_and_identities(drawer_plan, kind, alternative):
    report = forecast(drawer_plan, (kind, alternative))
    assert report["status"] == "critical"
    assert report["variants"][0]["feasible"] is False
    assert report["variants"][0]["changes"][0]["field"] == "feasible"
    assert drawer_plan[2]["params"] == {"target": "e:d"}


def test_partial_forecast_and_unavailable_identity_are_unknown(drawer_plan):
    stable = ("position", {"center_m": [.3, .0001, .55]})
    limited = forecast(drawer_plan, stable, stable, max_variants=1)
    assert limited["status"] == "unknown" and limited["tested"] == 1 and limited["available"] == 2
    missing = forecast(drawer_plan, ("identity", {"candidate_id": "gone"}))
    assert missing["status"] == "unknown" and missing["variants"][0]["unavailable"]


def test_extra_runtime_gates_require_nominal_parity(drawer_plan):
    drawer_plan[2]["plan"]["runtimeOnly"] = True
    result = forecast(drawer_plan, ("position", {"center_m": [.3, .2, .55]}))
    assert result["status"] == "unknown" and result["tested"] == 0
    assert "nominal" in result["reason"]


def test_splitting_a_straight_path_or_rounding_waypoints_stays_below_motion_tolerance():
    assert _path_delta([[0, 0], [1, 0]], [[0, 0], [.5, 0], [1, 0]]) == pytest.approx(0)
    assert _path_delta([[0, 0], [1, 0]], [[0, 0], [.5, .1], [1, 0]]) == pytest.approx(.1)


def test_observed_drawer_span_changes_handle_action_at_fixed_target(drawer_plan):
    nominal = ("nominal", {"size_m": [.46, .5, .18]})
    size = ("size", {"axis": "x", "size_m": [.70, .5, .18]})
    report = forecast(drawer_plan, nominal, size)
    assert report["status"] == "critical"
    assert report["checks"][0]["field"] == "size_m"
    assert report["variants"][0]["alternative"]["axis"] == "x"
    missing = forecast(drawer_plan, size)
    assert missing["status"] == "unknown" and missing["tested"] == 0
