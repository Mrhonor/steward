"""Read-only local TCP fits from one admitted encoder sample and the public kinematics."""
import json
import math
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial.transform import Rotation

from steward.ego.lite_port_motion import base_pose, number, pose, request, vector


def _local_solver(rig, q, keys, start, bounds):
    """One linearization at the measured pose; each probe starts independently."""
    weight = .2 / math.sqrt(2)
    x = np.array([q[k] for k in keys])

    def at(dq):
        return rig.tip('tcp', q | dict(zip(keys, x + dq)))

    def residual(dq):
        # Relative motion in base coordinates. Weight small rotations like
        # 0.2 m/rad and weakly regularize redundant joint motion.
        delta = at(dq) - start
        return np.r_[delta[:3, 3], weight * delta[:3, :3].ravel(), .002 * dq]

    jac = np.array([residual(e * 1e-6) / 1e-6 for e in np.eye(len(keys))]).T

    def fit(offset, turn=None):
        goal = np.zeros(jac.shape[0])
        goal[:3] = offset
        orientation = start[:3, :3]
        if turn is not None:
            orientation = turn @ orientation
            goal[3:12] = weight * (orientation - start[:3, :3]).ravel()
        # Active-set seeds for turns can fall just outside a bound by roundoff.
        # Use an interior seed for turns; keep translation solves unchanged.
        seed = lsq_linear(jac, goal, bounds=bounds, method='bvls' if turn is None else 'trf')
        if not seed.success:
            return None
        sol = least_squares(lambda d: residual(d) - goal, seed.x, bounds=bounds,
                            max_nfev=30, gtol=2e-6, ftol=1e-5)
        if not sol.success or not np.all((bounds[0] <= sol.x) & (sol.x <= bounds[1])):
            return None
        # Recompute physical errors, not the weighted objective or its linearization.
        end = at(sol.x)
        mm = 1000 * np.linalg.norm(end[:3, 3] - start[:3, 3] - offset)
        angle = Rotation.from_matrix(end[:3, :3] @ orientation.T).magnitude()
        if not math.isfinite(mm) or not math.isfinite(angle):
            return None
        return float(mm), math.degrees(angle)

    return fit


def _shifts(fit):
    errors = {}
    for f, name in ((-1, 'back'), (0, ''), (1, 'forward')):
        for u, vert in ((-1, 'down'), (0, ''), (1, 'up')):
            if not (u or f):
                continue
            error = fit([.05 * f, 0., .05 * u])
            if error is None:
                return None
            direction = '_'.join(filter(None, (name, vert)))
            errors[direction] = [round(v, 1) for v in error]
    return errors


def _turns(fit, odom_from_base):
    """Compare signs before rounding. Report the full context, not a preferred move."""
    errors = {}
    contrast = False
    # Each row is an odometry unit axis expressed in base coordinates. Rotate
    # the TCP frame about its measured center.
    for name, axis in zip('XYZ', odom_from_base):
        pair = []
        for sign in (1, -1):
            turn = Rotation.from_rotvec(math.radians(15 * sign) * axis).as_matrix()
            error = fit([0., 0., 0.], turn)
            if error is None:
                return None
            pair.append(error)
        for (mm, deg), (_, opposite_deg) in (pair, reversed(pair)):
            if mm <= 5 and deg <= 3.75 and opposite_deg >= 7.5:
                contrast = True
        errors[name] = [[round(v, 1) for v in row] for row in pair]
    if contrast:
        return dict(fit_error_mm_deg=errors,
                    model='Rows [+15, -15] deg from measured TCP orientation about each odometry axis. '
                          'Errors at measured TCP under localWorkspace bounds. '
                          'Not wrist commands, global reach, clearance or predicted tracking.')


class _Chain(NamedTuple):
    q: dict
    keys: list
    start: np.ndarray
    base: np.ndarray
    x: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    margin: np.ndarray


def _measured_chain(rig, sample, *, near_only):
    """Validate a single synchronous arm, without assuming a particular goal."""
    if set(rig.tips) != {'tcp'} or len(rig.profile['arms']) != 1:
        return None
    s = json.loads(str(sample['robot_json']))
    stamp = np.asarray(sample['stamp'])
    if stamp.ndim or number(s['stamp']) != number(stamp.item()) or 'tcp_left' in s or 'tcp_right' in s:
        return None
    odom = {k: number(s['odometry'][k]) for k in ('x', 'y', 'yaw')}
    tcp = s['tcp']
    vector(tcp['p'])
    if not math.isclose(math.hypot(*vector(tcp['q'], 4)), 1., abs_tol=1e-5):
        return None

    # Rig permits sparse synthetic poses. Require *all* ancestors here, even
    # the prismatic axes held fixed during the fit. Do not clip measured q.
    q, keys = {}, []
    for link in rig.chain(rig.tips['tcp'][0]):
        for j in rig.links[link]['joints']:
            key = j['name']
            if key in q or j['type'] not in ('revolute', 'prismatic'):
                return None
            if not math.isclose(math.hypot(*vector(j['axis'])), 1., abs_tol=1e-5):
                return None
            q[key] = number(s['joints'][key])
            if j['type'] == 'revolute':
                vector(j['anchor'])
                keys.append(key)
    if not 1 <= len(keys) <= 8 or keys != rig.arm['chain']:
        return None
    x = np.array([q[k] for k in keys])
    lo, hi = np.array([vector(rig.arm['limits'][k], 2) for k in keys]).T
    margin = np.minimum(x - lo, hi - x)
    nearest = margin.min()
    if (hi <= lo).any() or nearest < -.05 - 1e-12 or (near_only and nearest > .02 + 1e-12):
        return None
    start = rig.tip('tcp', q)
    base = base_pose(odom)
    if not np.allclose(base @ start, pose(tcp), atol=1e-5, rtol=0):
        return None
    return _Chain(q, keys, start, base, x, lo, hi, margin)


def _estimate(rig, sample):
    chain = _measured_chain(rig, sample, near_only=True)
    if chain is None:
        return None
    q, keys, start, base, x, lo, hi, margin = chain
    i = np.argmin(margin)
    bounds = (np.maximum(-.30, lo - x), np.minimum(.30, hi - x))
    fit = _local_solver(rig, q, keys, start, bounds)
    errors = _shifts(fit)
    if errors is None:
        return None
    # A failed angular probe must not suppress a valid translation chart.
    try:
        turns = _turns(fit, base[:3, :3])
    except Exception:
        turns = None
    return dict(projection='Cartesian', joint=keys[i], limit='lower' if x[i] - lo[i] < hi[i] - x[i] else 'upper',
                nominal_margin_rad=float(f'{margin[i]:.5g}'), common_left_shift_mm=0.0,
                fit_error_mm_deg=errors,
                model='Hypothetical TCP shifts: 50 mm per named base axis. '
                      'Base/torso fixed; rotary changes <=0.30 rad within nominal limits (negative margin: '
                      'currently outside), prefer current orientation. Local fits, not commands, safety, '
                      'global reachability or predicted tracking.'), turns


def review(rig, sample, group):
    """Return local translations and optional turns for the Cartesian single-arm adapters."""
    if group not in ('libero', 'robocasa') or rig is None:
        return None
    try:
        return _estimate(rig, sample)
    except Exception:
        # Missing or inconsistent measurements cannot authorize a local fit.
        return None


def _candidate(item, chain, group, arm):
    """Use the motion adapter's orientation convention, then fit in base coordinates."""
    if not isinstance(item, dict) or set(item) not in (
        {'p', 'q'}, {'p', 'yaw_rad'}, {'p', 'approach', 'jaw_axis'}
    ):
        raise ValueError('expected position and explicit orientation')
    if 'q' in item and not math.isclose(math.hypot(*vector(item['q'], 4)), 1., abs_tol=1e-3):
        raise ValueError('expected a unit quaternion')
    base = chain.base
    rot = base[:3, :3]
    mobile = group == 'robocasa'
    p, orientation, yaw = request(
        item, [], group=group, base_yaw=math.atan2(rot[1, 0], rot[0, 0]) if mobile else 0.,
        ref_rot=rot @ chain.start[:3, :3] if mobile else None,
    )
    target = np.eye(4)
    target[:3, 3] = rot.T @ (p - base[:3, 3])
    if not np.all(np.abs(target[:3, 3]) <= 100):
        raise ValueError('expected metres')
    if orientation is not None:
        target[:3, :3] = rot.T @ orientation
    else:
        down = np.array(arm['tcp']['tool_down'], dtype=float)
        if (down.shape != (3, 3) or not np.allclose(down.T @ down, np.eye(3), atol=1e-6, rtol=0)
                or np.linalg.det(down) < .99999):
            raise ValueError('invalid vertical reference')
        # Only RoboCasa defines yaw relative to the mobile base.
        r = Rotation.from_euler('z', yaw).as_matrix()
        target[:3, :3] = (r if mobile else rot.T @ r) @ down
    return target


def _pose_fit(rig, chain, goal):
    x, lo, hi = chain.x, chain.lo, chain.hi

    def tip(y):
        return rig.tip('tcp', chain.q | dict(zip(chain.keys, y)))

    def residual(y):
        end = tip(y)
        turn = Rotation.from_matrix(end[:3, :3] @ goal[:3, :3].T).as_rotvec()
        # 0.2 m/rad; weak travel penalty to break ties in redundant solutions.
        return np.r_[end[:3, 3] - goal[:3, 3], .2 * turn, .001 * (y - x)]

    # Use nominal bounds, not the chart's local +-0.30 rad box. Clip only
    # the optimizer seed, never the sample used for FK or for travel.
    fits = []
    for seed in (np.clip(x, lo, hi), (lo + hi) / 2):
        sol = least_squares(residual, seed, bounds=(lo, hi), max_nfev=48, ftol=1e-6, gtol=2e-6)
        if not np.all((lo <= sol.x) & (sol.x <= hi)) or not math.isfinite(sol.cost):
            return None
        fits.append(sol)
    best = min(fits, key=lambda sol: sol.cost)
    # If the lower-cost start hit its evaluation cap, do not instead publish
    # a worse local minimum just because that run declared convergence.
    if not best.success:
        return None
    end = tip(best.x)
    angle = Rotation.from_matrix(end[:3, :3] @ goal[:3, :3].T).magnitude()
    if not np.isfinite(end).all() or not math.isfinite(angle):
        return None
    row = dict(request_mm=round(float(np.linalg.norm(end[:3, 3] - goal[:3, 3])) * 1000, 1),
               angle_deg=round(math.degrees(angle), 1),
               fit_margin_rad=round(float(np.minimum(best.x - lo, hi - best.x).min()), 4),
               max_joint_change_rad=round(float(abs(best.x - x).max()), 3),
               best_seed='current' if best is fits[0] else 'midrange')
    other = fits[1] if best is fits[0] else fits[0]
    if other.success:
        alt = tip(other.x)
        if not np.isfinite(alt).all():
            return None
        row['other_fit_mm_deg'] = [
            round(float(np.linalg.norm(alt[:3, 3] - goal[:3, 3])) * 1000, 1),
            round(math.degrees(Rotation.from_matrix(alt[:3, :3] @ goal[:3, :3].T).magnitude()), 1)]
    return row


def review_poses(rig, sample, group, items):
    """Compare independent user candidates, never generate or validate a waypoint."""
    if group not in ('libero', 'robocasa') or rig is None:
        return None
    if not isinstance(items, list) or not 1 <= len(items) <= 3:
        return None
    try:
        chain = _measured_chain(rig, sample, near_only=False)
        if chain is None:
            return None
        goals = [_candidate(item, chain, group, rig.arm) for item in items]
        rows = [_pose_fit(rig, chain, goal) for goal in goals]
        if not any(rows):
            return None
        model = ('Two local starts, fixed base/torso, nominal arm limits. Fit weight 0.2 m/rad. '
                 'Fits do not certify tracking, clearance or reachability. Missing fits = unknown.')
        return dict(projection='Cartesian', model=model, fits=rows)
    except Exception:
        # A bad optional query must not affect a committed perception result.
        return None
