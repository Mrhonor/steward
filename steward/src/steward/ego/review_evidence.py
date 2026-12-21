"""Verify a Python review's numerical evidence against the host's current RGB-D sample."""
from __future__ import annotations

import math

import numpy as np


def _finite_number(value):
    # The worker delivers JSON numbers. Booleans and numeric strings are not measurements.
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_review(review, ticket, sample):
    """Validate a review for the ticket captured with sample f0, or raise ValueError.

    The half-open pixel ROI [x0,y0,x1,y1] selects registered RGB and depth.
    depth_median_mm uses strictly positive depth pixels. rgb_mean uses all ROI
    pixels in channel order R,G,B. At least one statistic is required. Each
    supplied component must match within 0.5 raw units for integer rounding.
    The caller binds the ticket to the episode and capture, and decides whether
    the verdict permits further action. A matching statistic verifies pixels,
    not the agent's semantic interpretation of them.
    """
    if not isinstance(review, dict) or not isinstance(review.get("id"), str) or review["id"] != ticket["id"]:
        raise ValueError("review.id must match the active review ticket")
    if review.get("verdict") not in ("confirmed", "corrected", "inconclusive"):
        raise ValueError("review.verdict must be confirmed, corrected or inconclusive")
    if not isinstance(review.get("finding"), str) or not review["finding"].strip():
        raise ValueError("review.finding must describe the evidence used for the verdict")

    roi = review.get("roi")
    if not isinstance(roi, list) or len(roi) != 4 or any(type(v) is not int for v in roi):
        raise ValueError("review.roi must be four integer pixel coordinates [x0,y0,x1,y1]")
    depth = sample["depth_mm"]
    height, width = depth.shape
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("review.roi must be nonempty and inside the current f0 frame")

    if "depth_median_mm" not in review and "rgb_mean" not in review:
        raise ValueError("review needs depth_median_mm or rgb_mean computed in the f0 ROI")
    if "depth_median_mm" in review:
        reported = review["depth_median_mm"]
        patch = depth[y0:y1, x0:x1]
        valid = patch[patch > 0]
        if not _finite_number(reported) or reported <= 0 or not valid.size:
            raise ValueError("review.depth_median_mm needs positive depth samples and a positive finite median")
        if abs(reported - float(np.median(valid))) > 0.5:
            raise ValueError("review.depth_median_mm does not match the current f0 ROI")
    if "rgb_mean" in review:
        reported = review["rgb_mean"]
        if (not isinstance(reported, list) or len(reported) != 3
                or any(not _finite_number(v) or not 0 <= v <= 255 for v in reported)):
            raise ValueError("review.rgb_mean must contain three finite channel means in [0,255]")
        actual = sample["rgb"][y0:y1, x0:x1].mean(axis=(0, 1))
        if np.any(np.abs(np.asarray(reported) - actual) > 0.5):
            raise ValueError("review.rgb_mean does not match the current f0 ROI")
