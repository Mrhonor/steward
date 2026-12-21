import json

import pytest

from steward.ego.action_review import ActionReview


def pick(n, target="e:1", **overrides):
    return {"id": f"r{n}", "skill": "pick", "params": {"target": target},
            "feasible": True, "withinRiskLimit": True, **overrides}


def place(n, obj="e:1", xy=(0.35, 0.01)):
    return {"id": f"r{n}", "skill": "place", "params": {"on": "e:10"},
            "plan": {"object": obj, "spot": list(xy)}, "feasible": True}


def job(n, state="succeeded", **fields):
    return {"id": f"j{n}", "state": state, **fields}


def test_failed_action_and_contradiction_require_review_immediately():
    first = ActionReview()
    first.finished(pick(1), job(1, "failed", message="empty gripper"))
    assert first.pending["reason"] == "skill_failed"
    assert first.pending["detail"] == "empty gripper"
    assert first.pending["receipt"] == "r1" and first.pending["job"] == "j1"
    old_id = first.pending["id"]
    assert first.revision == 1
    first.resolve()
    assert first.pending is None and first.revision == 2
    first.resolve()
    first.finished(pick(1), job(1, "failed"))
    assert first.pending is None and first.revision == 2
    first.finished(place(2), job(2, postcondition={"passed": False}))
    assert first.pending["reason"] == "postcondition_contradicted"
    assert first.pending["id"] != old_id
    new_episode = ActionReview()
    new_episode.finished(pick(1), job(1, "failed"))
    assert new_episode.pending["id"] not in (old_id, first.pending["id"])


def test_native_outer_axis_correction_requires_review_without_certifying_directed_yaw():
    reviews = ActionReview()
    evidence = {"ok": None, "orientation": {"status": "axis_only", "axisDeltaDeg": 17.5}}
    evidence["correction"] = {
        "rotateByDeg": -17.5, "requires": "confirm identity and support",
        "steps": [{"skill": "pick", "target": "e:1"}, {"skill": "place", "on": "e:10"}],
    }
    reviews.finished(place(1), job(1, postcondition=evidence))
    assert reviews.pending["reason"] == "postcondition_contradicted"
    assert reviews.pending["attempts"] == ["j1"]
    assert "+17.5 deg (180 deg period)" in reviews.pending["detail"]
    assert "proposed rotation -17.5 deg" in reviews.pending["detail"]
    json.dumps(reviews.pending, allow_nan=False)


@pytest.mark.parametrize("correction", [None, {"rotateByDeg": -17.5, "steps": []},
    {"rotateByDeg": float("nan"), "steps": [{"skill": "pick"}]},
    {"rotateByDeg": float("inf"), "steps": [{"skill": "pick"}]}])
def test_single_axis_only_or_unusable_correction_is_no_immediate_discrepancy(correction):
    reviews = ActionReview()
    evidence = {"ok": None, "orientation": {"status": "axis_only", "axisDeltaDeg": 17.5},
                "correction": correction}
    reviews.finished(place(1), job(1, postcondition=evidence))
    assert reviews.pending is None
    reviews.finished(place(2), job(2, postcondition=evidence))
    assert reviews.pending["reason"] == "repeated_unverified_action"
    json.dumps(reviews.pending, allow_nan=False)


@pytest.mark.parametrize("rejection", [{"feasible": False}, {"withinRiskLimit": False}])
def test_repeated_rejected_plans_are_not_counted_by_feasible_predictions_or_receipt_polls(rejection):
    reviews = ActionReview()
    for n in range(8):
        reviews.prediction(pick(n))
    reviews.prediction(pick(8, **rejection))
    reviews.prediction(pick(8, **rejection))
    assert reviews.pending is None
    reviews.prediction(pick(9, **rejection))
    assert reviews.pending["reason"] == "repeated_rejected_prediction"
    assert reviews.pending["attempts"] == ["r8", "r9"]
    assert reviews.pending["job"] is None
    reviews.resolve()
    reviews.prediction(pick(10, **rejection))
    assert reviews.pending is None


def test_admissible_unchanged_goal_breaks_prediction_rejection_streak():
    reviews = ActionReview()
    for n, admitted in enumerate((False, True, False)):
        plan = {"target": "e:1"} if admitted else {}
        reviews.prediction(pick(n, feasible=admitted, plan=plan))
    assert reviews.pending is None


@pytest.mark.parametrize("unverified", [
    {"state": "stopped"},
    {"postcondition": {"ok": None, "status": "observed"}},
    {"posterior": {"observed": False}},
])
def test_unverified_retries_count_real_jobs_once_with_object_and_destination(unverified):
    reviews = ActionReview()
    reviews.finished(place(1), job(1, **unverified))
    reviews.finished(place(1), job(1, **unverified))
    reviews.finished(place(2, obj="e:2"), job(2, **unverified))
    reviews.finished(place(3, xy=(0.35, 0.065)), job(3, **unverified))
    assert reviews.pending is None
    for n in range(30):
        reviews.prediction(place(n))
    reviews.finished(place(4, xy=(0.35, 0.012)), job(4, **unverified))
    assert reviews.pending["attempts"] == ["j1", "j4"]
    assert reviews.pending["object"] == "e:1"
    assert reviews.pending["reason"] == "repeated_unverified_action"
    assert reviews.pending["spot"] == [0.35, 0.012]


def test_common_support_does_not_identify_load_or_landing_spot():
    reviews = ActionReview()
    for n in range(8):
        receipt = place(n)
        receipt["plan"] = {}
        reviews.prediction({**receipt, "feasible": False})
        reviews.finished(receipt, job(n, "stopped"))
    assert reviews.pending is None


def test_confirmed_success_clears_matching_history_only():
    reviews = ActionReview()
    reviews.finished(place(1), job(1, "stopped"))
    reviews.finished(place(2, "e:2"), job(2, "stopped"))
    reviews.finished(place(3), job(3, postcondition={"ok": True}))
    reviews.finished(place(4), job(4, "stopped"))
    assert reviews.pending is None
    reviews.finished(place(5, "e:2"), job(5, "stopped"))
    assert reviews.pending["attempts"] == ["j2", "j5"]


def test_both_histories_have_a_bounded_decision_window():
    reviews = ActionReview()
    for n in range(8):
        target = "e:1" if n in (0, 7) else f"e:{n+1}"
        receipt = pick(n, target, feasible=False)
        reviews.prediction(receipt)
        reviews.finished(receipt, job(n, "stopped"))
    assert reviews.pending is None


def test_running_and_optical_scan_ignored_but_navigation_failure_is_an_anomaly():
    reviews = ActionReview()
    reviews.finished(pick(1), job(1, "running"))
    reviews.finished(pick(2, skill="look_around"), job(2, "failed"))
    assert reviews.pending is None
    reviews.finished(pick(1, skill="navigate", params={"x": 0, "y": 1}), job(1, "failed"))
    assert reviews.pending["skill"] == "navigate"


def test_new_physical_anomaly_invalidates_review_and_preserves_initial_concern():
    reviews = ActionReview()
    reviews.finished(pick(1), job(1, "failed"))
    first = reviews.pending["id"]
    reviews.prediction(pick(2, withinRiskLimit=False))
    reviews.prediction(pick(3, withinRiskLimit=False))
    assert reviews.revision == 1
    reviews.finished(pick(4, skill="navigate"), job(4, "failed"))
    assert reviews.revision == 2 and reviews.pending["id"] == first
    assert reviews.pending["job"] == "j1"
    assert reviews.pending["latestAnomaly"]["job"] == "j4"
