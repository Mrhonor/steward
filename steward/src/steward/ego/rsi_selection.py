"""Explain an appearance veto without changing either selected surface or carry verdict."""
import numpy as np

from steward.ego.lite_port_motion import number, pose, vector
from steward.ego.rsi_carry import _patch


def _sliders(rig):
    """Only a fixed single tip sharing a support with two parallel sliders."""
    if set(rig.tips) != {'tcp'} or len(rig.profile['arms']) != 1:
        return None
    tip = rig.links[rig.tips['tcp'][0]]
    if tip['joints'] or not tip['parent']:
        return None
    pair = [name for name, link in rig.links.items()
            if link['parent'] == tip['parent'] and link['joints']]
    if len(pair) != 2:
        return None
    axes = []
    for name in pair:
        joint, = rig.links[name]['joints']
        if joint['type'] != 'prismatic':
            return None
        axes.append(rig.fixed[name][:3, :3] @ vector(joint['axis']))
    if not np.isclose(abs(axes[0] @ axes[1]), 1.):
        return None
    return pair


def _membership(rig, pair, robot, points):
    # Rig.fk accepts sparse synthetic poses. Never use its zero defaults on a measurement.
    odom = {k: number(robot['odometry'][k]) for k in ('x', 'y', 'yaw')}
    q = {}
    for name in rig.chain(rig.tips['tcp'][0]) + pair:
        for joint in rig.links[name]['joints']:
            key = joint['name']
            if (key in q or joint['type'] not in ('prismatic', 'revolute')
                    or not np.isclose(np.linalg.norm(vector(joint['axis'])), 1.)):
                raise ValueError('ambiguous kinematic chain')
            q[key] = number(robot['joints'][key])
    fingers = [q[rig.links[name]['joints'][0]['name']] for name in pair]
    encoders = vector(robot['grippers']['gripper']['fingerQpos'], 2)
    if not np.allclose(sorted(fingers), sorted(encoders), atol=1e-6, rtol=0):
        raise ValueError('inconsistent finger readings')
    if not np.allclose(rig.tip('tcp', q, odom), pose(robot['tcp']), atol=1e-5, rtol=0):
        raise ValueError('inconsistent TCP')

    # Union all visual boxes of each link. The two link volumes can overlap.
    code = np.zeros(len(points), dtype=np.uint8)
    for bit, name in enumerate(pair):
        link = rig.fk(name, q, odom)
        boxes = rig.links[name]['boxes']
        if not 1 <= len(boxes) <= 16:
            raise ValueError('unsupported link geometry')
        for box in boxes:
            size = np.array(vector(box['size']))
            if (size <= 0).any() or not np.isclose(np.linalg.norm(vector(box['q'], 4)), 1.):
                raise ValueError('invalid box')
            transform = link @ pose(box)
            local = (points - transform[:3, 3]) @ transform[:3, :3]
            if not np.isfinite(local).all():
                raise ValueError('invalid transform')
            code[(abs(local) <= size / 2).all(axis=1)] |= 1 << bit
    return code


def _region(rig, pair, frame, selection):
    # Use the same valid, deduplicated, at-most-512 samples as carryEvidence.
    t, p, r, points, colors, _, robot = _patch(frame, selection, 'tcp')
    holding = robot['grippers']['gripper']['holding']
    cam, k, depth = frame['T_odom_camera'], frame['K'], frame['depth_mm']
    if (type(holding) is not bool or t != number(robot['stamp']) or len(points) < 32
            or 'tcp_left' in robot or 'tcp_right' in robot):
        raise ValueError('unsupported sample')
    code = _membership(rig, pair, robot, points)
    pixels = (points - cam[:3, 3]) @ cam[:3, :3] @ k.T
    uv = np.rint(pixels[:, :2] / pixels[:, 2:]).astype(int)
    if (uv < 0).any() or (uv >= depth.shape[::-1]).any():
        raise ValueError('invalid projection')
    regions = {}
    for group, label in enumerate(('A_only', 'B_only', 'both'), 1):
        xy = uv[code == group]
        if len(xy):
            regions[label] = [len(xy), *xy.min(axis=0).tolist(), *xy.max(axis=0).tolist()]
    outside = colors[code == 0]
    stats = dict(holding=holding, sampled=len(points), inside=len(points) - len(outside),
                 outside=len(outside), regions=regions)
    return stats, t, p, r, points, colors, outside


def _change(a, b):
    return float(np.max(abs(np.median(a, axis=0) - np.median(b, axis=0))))


def review(rig, staged, sample, request, evidence):
    """Use only the reference and current frames admitted to this carry check."""
    try:
        if (evidence.get('evidence') != 'unknown' or evidence.get('reason') != 'appearance changed'
                or request[0] != 'tcp'):
            return None
        pair = _sliders(rig)
        if not pair:
            return None
        with np.load(staged / 'f1.npz', allow_pickle=False) as old:
            a, t0, p, r, points, ca, outside_a = _region(rig, pair, old, request[1])
        b, t1, h, s, _, cb, outside_b = _region(rig, pair, sample, request[2])
        if not a['holding'] or t1 <= t0 or not (a['regions'] or b['regions']):
            return None
        carried = (points - p) @ r @ s.T + h
        if np.median(np.linalg.norm(carried - points, axis=1)) < .012:
            return None
        out = dict(f1=a, f0=b, max_median_RGB_change=_change(ca, cb),
                   note='Selected samples inside sliding gripper link boxes A/B: disjoint groups '
                        '[count,uMin,vMin,uMax,vMax]. Coarse boxes can include payload; '
                        'not masks or proof of carry/drop. Same surface unverified. '
                        'Outside RGB needs 32 samples per frame.')
        if min(len(outside_a), len(outside_b)) >= 32:
            out['outside_max_median_RGB_change'] = _change(outside_a, outside_b)
        return out
    except Exception:
        # Optional context: never reject the worker result or alter the original evidence.
        return None
