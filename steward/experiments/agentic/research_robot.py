"""Allowlist same-frame proprioception and public Estimator readings for replay."""

import json
import math
import re


MAX_BYTES = 64 * 1024
MAX_OBJECT_BYTES = 256 * 1024


def _number(value):
    return type(value) in (int, float)  # bool is not an encoder reading


def _vector(length):
    return lambda v: isinstance(v, list) and len(v) == length and all(map(_number, v))


# Public encoders of the two Panda profiles and RoboTwin, including port aliases.
# A generic map of named numbers would also accept object IDs and task scores.
_JOINTS = {
    "lift", "reach", "wrist_yaw", "wrist_roll", "wrist_pitch", "mobilebase0_joint_torso_height",
    *(f"robot0_joint{i}" for i in range(1, 8)),
    *(f"gripper0_{side}finger_joint{i}" for side in ("", "right_") for i in (1, 2)),
    *(f"{arm}_joint{i}" for arm in ("fl", "fr") for i in range(1, 9)),
    *(f"{arm}_joint{i}" for arm in ("L", "R") for i in range(1, 7)),
}
_GRIP = {
    "state": lambda v: v in ("open", "closed", None),
    "holding": lambda v: v is None or isinstance(v, bool),
    "holdingHandle": lambda v: isinstance(v, bool),
    "fingerQpos": _vector(2),
    "openingM": _number,
    "value": _number,
    "driveValue": _number,
}
_TCP = {"p": _vector(3), "q": _vector(4)}
_SCHEMA = {
    "stamp": _number,
    "joints": dict.fromkeys(_JOINTS, _number),
    "grippers": dict.fromkeys(("gripper", "L_link6", "R_link6", "left", "right"), _GRIP),
    "odometry": {"x": _number, "y": _number, "yaw": _number, "sigma": {"pos": _number, "yaw": _number}},
    "tcp": _TCP,
    "tcp_left": _TCP,
    "tcp_right": _TCP,
    "jawAxisOdom": _vector(3),
}


def _track_id(value):
    return isinstance(value, str) and re.fullmatch(r"e:[0-9]{1,12}", value) is not None


def _category(value):
    # Only canonical category tokens. Never export labels, prompts, notes or free text.
    return (
        isinstance(value, str)
        and len(value) <= 48
        and re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+){0,5}", value) is not None
        and not re.search(
            r"(?:^|_)(?:secret|private|password|token|prompt|hidden|simulator|validation|"
            r"holdout|ground_truth|api_key|verifier_only|authorization)(?:_|$)", value
        )
    )


_COLORS = (
    None, "unknown", "clear", "red", "green", "blue", "yellow", "orange", "purple", "pink",
    "brown", "beige", "black", "white", "gray", "grey", "silver", "gold", "golden",
)
_OBJECT = {
    "id": _track_id,
    "category": _category,
    "categoryConfidence": _number,
    "position": _vector(3),
    "yawDeg": _number,
    "uncertaintyM": _number,
    "sizeM": _vector(3),
    "extentM": _vector(3),
    "topM": _number,
    "bottomM": _number,
    "rimM": _number,
    "interiorZM": _number,
    "color": lambda v: v in _COLORS,
    "existence": _number,
    "lastSeenAgoS": _number,
    "on": lambda v: v is None or _track_id(v),
}


def _select(data, schema):
    out = {}
    if isinstance(data, dict):
        for key, value in data.items():
            rule = schema.get(key)
            if isinstance(rule, dict):
                child = _select(value, rule)
                if child:
                    out[key] = child
            elif rule and rule(value):
                out[key] = value
    return out


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate robot_json field")
    return obj


def _check(value, depth=0):
    if depth > 8:
        raise ValueError("robot_json nesting limit exceeded")
    if isinstance(value, (list, dict)):
        for child in value.values() if isinstance(value, dict) else value:
            _check(child, depth + 1)
    elif _number(value) and not math.isfinite(value):
        raise ValueError("non-finite robot_json number")


def _packet(value, limit, name):
    try:
        if not isinstance(value, str) or len(value) > limit or len(value.encode("utf8")) > limit:
            raise ValueError("invalid packet size or type")
        data = json.loads(value, object_pairs_hook=_unique)
        _check(data)  # Reject invalid numbers and excessive nesting even in dropped fields.
    except (ValueError, RecursionError, OverflowError):
        raise ValueError(f"invalid {name}") from None
    return data


def _jaw_axis_matches(robot):
    """The single-arm packet reports rotation(tcp.q)[:, 0], in odometry coordinates."""
    q = robot.get("tcp", {}).get("q")
    if not q or "tcp_left" in robot or "tcp_right" in robot:
        return False
    norm = math.hypot(*q)
    if not math.isclose(norm, 1.0, rel_tol=1e-6):
        return False
    # Lite serializes [w, x, y, z]. Check the signed column actually sent,
    # even though grasp alignment treats opposite axes as equivalent.
    w, x, y, z = (v / norm for v in q)
    axis = (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
    return math.dist(axis, robot["jawAxisOdom"]) <= 1e-6


def sanitize_robot(value: str) -> dict:
    """Filter one packet in its original field order. Never derive missing fields."""
    robot = _select(_packet(value, MAX_BYTES, "robot_json"), _SCHEMA)
    if "jawAxisOdom" in robot and not _jaw_axis_matches(robot):
        del robot["jawAxisOdom"]
    if not robot:
        raise ValueError("missing public robot readings")
    return robot


def public_motion(value: str) -> dict:
    """A closed Lite skill's public outcome only. No account, ID, receipt or free text."""
    data = _packet(value, MAX_BYTES, "last_motion_json")
    if data == {}:
        return {}
    if (not isinstance(data, dict) or data.get("state") not in ("failed", "stopped", "succeeded")
            or data.get("skill") not in ("gripper", "move_tcp_delta", "base_delta", "move_arms")):
        raise ValueError("unknown motion")
    return {k:v for k,v in data.items() if k in ("state", "skill")}


def sanitize_objects(value: str) -> list[dict]:
    """Filter a native Estimator summary without dropping rows or changing track IDs."""
    rows = _packet(value, MAX_OBJECT_BYTES, "native_objects_json")
    if not isinstance(rows, list) or len(rows) > 512:
        raise ValueError("invalid native object list")
    objects = [_select(row, _OBJECT) for row in rows]
    ids = {row.get("id") for row in objects}
    if None in ids or len(ids) != len(rows):
        raise ValueError("missing or duplicate public track ID")
    return objects
