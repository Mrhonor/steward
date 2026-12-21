"""Evidence checks on the exact sensor patch returned by an online Python cell."""
import numpy as np
import pytest

from steward.ego.review_evidence import validate_review


@pytest.fixture
def sample():
    return {
        "depth_mm": np.array([[912, 0, 40], [986, 100, 103]], dtype=np.uint16),
        "rgb": np.array([[[255, 0, 0], [2, 20, 30], [3, 21, 31]],
                         [[9, 9, 9], [4, 22, 32], [5, 23, 33]]], dtype=np.uint8),
    }


def review(**changes):
    return {"id": "review-3", "verdict": "confirmed", "finding": "Support edge remains visible",
            "roi": [1, 0, 3, 2], **changes}


TICKET = {"id": "review-3"}


@pytest.mark.parametrize("verdict", ["confirmed", "corrected", "inconclusive"])
def test_current_roi_with_valid_distance_and_rounded_color(sample, verdict):
    validate_review(review(verdict=verdict, depth_median_mm=100, rgb_mean=[4, 21, 32]), TICKET, sample)


def test_rgb_only_measurement_when_depth_is_missing(sample):
    validate_review(review(roi=[1, 0, 2, 1], rgb_mean=[2, 20, 30]), TICKET, sample)


@pytest.mark.parametrize("changes", [
    {"id": "old"}, {"id": None}, {"verdict": []}, {"verdict": "done"}, {"finding": " \n"},
    {"roi": [True, 0, 3, 2]}, {"roi": [1., 0, 3, 2]}, {"roi": [1, 3]},
    {"roi": [1, 0, 1, 2]}, {"roi": [-1, 0, 2, 1]}, {"roi": [1, 0, 3, 3]},
    {"roi": [1, 0, 2, 1]},  # No valid depth pixels.
    {"depth_median_mm": 0}, {"depth_median_mm": True}, {"depth_median_mm": 99.49},
    {"depth_median_mm": float("inf")}, {"depth_median_mm": 10**512},
    {"rgb_mean": [3.49, 21, 32], "depth_median_mm": 99},
    {"rgb_mean": [4, 20.99, 32]}, {"rgb_mean": [True, 21, 32]}, {"rgb_mean": [[4], [21], [32]]},
    {"rgb_mean": [4, float("nan"), 32]}, {"rgb_mean": [4, 21, 256]}, {"rgb_mean": "rgb"},
])
def test_invalid_result_never_clears_the_review(sample, changes):
    payload = review(depth_median_mm=100)
    payload.update(changes)
    with pytest.raises(ValueError):
        validate_review(payload, TICKET, sample)


@pytest.mark.parametrize("payload", [None, [], {"id": 3}, review(), review(verdict="inconclusive")])
def test_empty_evidence_and_invalid_root(sample, payload):
    with pytest.raises(ValueError):
        validate_review(payload, TICKET, sample)


def test_previous_frame_statistic_is_rejected_on_changed_sample(sample):
    payload = review(depth_median_mm=100)
    validate_review(payload, TICKET, sample)
    sample["depth_mm"][:, 1:] += 20
    with pytest.raises(ValueError, match="does not match"):
        validate_review(payload, TICKET, sample)
