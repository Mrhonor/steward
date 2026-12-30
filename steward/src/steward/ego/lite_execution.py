"""Fixed measurement and decision checks for Universal Lite execution policies."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from steward.ego import lite_execution_policy as policy
from steward.ego.lite_port_motion import number, request, rotation, vector


def public_budget(clock):
    """Offer a filtered host snapshot. A selector cannot edit the clock or the receipt."""
    if not callable(clock):
        return None
    try:
        snapshot = clock()
        if type(snapshot) is not dict:
            return None
        used, limit, seconds = (snapshot[key] for key in ("physicsSteps", "horizonSteps", "remainingSeconds"))
        if (not all(type(v) is int and v >= 0 for v in (used, limit, seconds))
                or not limit or used > limit):
            return None
        if policy.report_budget(limit - used, limit, seconds) is True:
            return dict(physicsSteps=used, horizonSteps=limit, remainingSeconds=seconds)
    except Exception:
        # This is optional display data. Registration has already succeeded.
        return None
    return None


@dataclass(frozen=True)
class Gap:
    delta: tuple[float, float, float]
    angle: float
    base: bool
    grip: bool
    tool: str = "TCP"

    @property
    def distance(self):
        return math.hypot(*self.delta)

    def message(self):
        label = "base pivot" if self.base else self.tool
        xyz = ", ".join(f"{v:.1f}" for v in self.delta)
        return (f"Final {label} target minus measured xyz in odometry [{xyz}] mm, "
                f"orientation gap {self.angle:.1f} deg. Check actual poses and fresh RGB-D.")


def _tcp_gap(p, r, tcp, grip, tool="TCP"):
    q = vector(tcp["q"], 4)
    if not math.isclose(math.hypot(*q), 1., abs_tol=1e-5):
        return None
    delta = p - vector(tcp["p"])
    angle = Rotation.from_matrix(r.T @ rotation(q)).magnitude()
    gap = Gap(tuple(float(d) * 1000 for d in delta), math.degrees(angle), False, grip, tool)
    return gap if math.isfinite(gap.distance) and math.isfinite(gap.angle) else None


def measure(command, actual):
    """Compare a single absolute waypoint with its own sample, never an earlier target."""
    if not isinstance(command, dict) or not isinstance(actual, dict):
        return None
    axes = command.keys() - {"gripper"}
    try:
        if axes == {"tcp"}:
            target = command["tcp"]
            if not isinstance(target, list) or len(target) != 4 or not isinstance(target[0], list):
                return None
            p, r, _ = request(target, [])
            return _tcp_gap(p, r, actual["tcp"], "gripper" in command)
        elif axes == {"base"}:
            x, y, yaw = vector(command["base"])
            odom = actual["odometry"]
            delta = (x - number(odom["x"]), y - number(odom["y"]), 0.)
            angle = abs(math.remainder(yaw - number(odom["yaw"]), math.tau))
        else:
            return None
        gap = Gap(tuple(float(d) * 1000 for d in delta), math.degrees(angle),
                  "base" in command, "gripper" in command)
        return gap if math.isfinite(gap.distance) and math.isfinite(gap.angle) else None
    except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError, np.linalg.LinAlgError):
        return None


def gaps(command, actual, tcp_targets=None, *, require_feedback=False):
    """Require each complete target's measurement during execution only.

    Reporting can omit unknowns. A gripper, raw joints or position-only IK
    supplies no full pose target, so no orientation gap can be required.
    """
    if not isinstance(command, dict):
        return {}
    if "joints" not in command and not tcp_targets:
        gap = measure(command, actual)
        if require_feedback and gap is None and ("tcp" in command or "base" in command):
            axis = "tcp" if "tcp" in command else "base"
            raise ValueError(f"Missing or invalid {axis} feedback")
        return {"single": gap} if gap is not None else {}
    if not isinstance(tcp_targets, dict):
        return {}
    out = {}
    for key, side in (("tcp", None), ("tcp_left", "L"), ("tcp_right", "R")):
        target = tcp_targets.get(key)
        if not isinstance(target, dict) or "q" not in target:
            continue  # Position-only IK has no target angle.
        try:
            p, r, _ = request(target, [])
            grip = ("gripper" in command if side is None
                    else isinstance(command.get("gripper"), dict) and side in command["gripper"])
            gap = _tcp_gap(p, r, actual[key], grip, "TCP" if side is None else key)
        except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError, np.linalg.LinAlgError):
            gap = None
        if gap is not None:
            out[key] = gap
        elif require_feedback:
            raise ValueError(f"Missing or invalid {key} feedback")
    return out


def _decision(fn, gap, *context):
    answer = fn(gap.distance, gap.angle, *context, gap.base, gap.grip)
    if type(answer) is not bool:
        raise ValueError("Execution policy must return a boolean")
    return answer


def track(gap, previous, remaining, final):
    """Only stop or continue the already validated sequence. Never add or resend commands."""
    if gap is None:
        return
    if remaining:
        previous = previous or gap
        if _decision(policy.interrupt, gap, previous.distance, previous.angle, remaining):
            raise InterruptedError("Tracking interrupted. " + gap.message())
    elif not _decision(policy.reached, gap, final):
        raise InterruptedError("Waypoint not reached. " + gap.message())


def feedback(command, actual, fallback, tcp_targets=None):
    """An optional report must not break job finalization or change the outcome."""
    try:
        messages = [gap.message() for gap in gaps(command, actual, tcp_targets).values()
                    if _decision(policy.report, gap)]
        if messages:
            return " ".join(messages)
    except Exception:
        return fallback
    return fallback
