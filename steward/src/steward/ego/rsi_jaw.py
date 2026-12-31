"""Wrist depth support at the open jaws, without identifying a surface as the payload."""
import json

import numpy as np

from steward.ego.lite_port_motion import number, pose, vector
from steward.ego.rsi_selection import _membership, _sliders
from steward.ego.rsi_slide import _View


def _half_width(rig, pair, robot, tcp):
    """Symmetric inner strip in mm. Use the nearer finger, even for asymmetric opens."""
    edges = []
    for name in pair:
        link = rig.links[name]
        local = np.linalg.inv(tcp) @ rig.fk(name, robot['joints'], robot['odometry'])
        axis = local[:3, :3] @ vector(link['joints'][0]['axis'])
        if not np.isclose(abs(axis[0]), 1.):
            return None
        # Conservative projections of visual boxes, not contact geometry.
        side = np.sign(local[0, 3])
        edge = np.inf
        for box in link['boxes']:
            transform = local @ pose(box)
            center = 1000 * transform[:3, 3]
            radius = abs(transform[:3, :3]) @ vector(box['size']) * 500
            if not (side * center[0] >= abs(local[0, 3]) * 1000
                    and center[2] - radius[2] <= 0 < center[2] + radius[2] <= 15
                    and abs(center[1]) + 8 <= radius[1]):
                return None
            edge = min(edge, side * center[0] - radius[0])
        if not 8 <= edge <= 60:
            return None
        edges.append(side * edge)
    left, right = sorted(edges)
    return int(min(-left, right)) if left < 0 < right else None


def _wrist(rig, sample, robot, view):
    camera = rig.cams[str(sample['camera'])]
    chain = rig.chain(rig.tips['tcp'][0])
    mount = camera['body']
    if mount not in chain or any(rig.links[k]['joints'] for k in chain[chain.index(mount)+1:]):
        return False
    # Same native forward/left/up -> OpenCV convention as public_frame.
    expected = rig.fk(mount, robot['joints'], robot['odometry']) @ pose(camera['mount'])
    expected[:3, :3] = expected[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    h, w = view.depth.shape
    f = h / (2 * np.tan(np.deg2rad(number(camera['fovy'])) / 2))
    k = [[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1]]
    return (np.allclose(view.transform, expected, rtol=0, atol=1e-5)
            and np.allclose(view.k, k, rtol=0, atol=1e-4))


def _rays(view, tcp, half):
    # Intersect each native pixel ray with virtual TCP planes. The depth return
    # can lie far outside the jaw opening; never turn it into a travel distance.
    local = np.linalg.inv(tcp) @ view.transform
    origin = 1000 * local[:3, 3]
    if local[2, 2] < .98 or not -200 < origin[2] < -30:
        return None
    h, w = view.depth.shape
    inv_k = np.linalg.inv(view.k)
    planes = [0, 15, 30]
    counts = np.zeros((len(planes), 4), dtype=np.int64)
    tip_depths = []
    x0, y0, x1, y1 = w, h, 0, 0
    # Evaluate every native pixel. Bound ray scratch space on high-resolution wrists.
    block_rows = max(1, 65536 // w)
    for start in range(0, h, block_rows):
        d = view.depth[start:start + block_rows]
        v, u = np.indices(d.shape)
        v += start
        ray = np.stack((u, v, np.ones_like(u)), axis=-1) @ inv_k.T @ local[:3, :3].T
        if not (ray[..., 2] > 0).all():
            return None
        valid = (d > 0) & (d < 65535)
        # Stabilize inclusive mm boundaries under changes of odometry frame.
        x, y, z = np.moveaxis(np.round(origin + ray * d[..., None], 6), -1, 0)
        # Near returns between planes can also occlude the pinch center.
        if (valid & (abs(x) <= half) & (abs(y) <= 8) & (z <= 18)).any():
            return None
        for i, plane in enumerate(planes):
            distance = (plane - origin[2]) / ray[..., 2]
            inside = ((abs(origin[0] + ray[..., 0] * distance) <= half)
                      & (abs(origin[1] + ray[..., 1] * distance) <= 8))
            if not inside.any():
                continue
            if ((start == 0 and inside[0].any()) or (start + len(d) == h and inside[-1].any())
                    or inside[:, [0, -1]].any()):
                return None
            dz = z[inside & valid] - plane
            past, nearer = int((dz > 3).sum()), int((dz < -3).sum())
            missing = int(inside.sum()) - len(dz)
            counts[i] += (past, len(dz) - past - nearer, nearer, missing)
            if plane == 0 and (missing or ((dz >= -25) & (dz <= 18)).any()):
                return None
            if plane == 15:
                # Require full support just past both finger boxes, across all blocks.
                if missing or past != len(dz):
                    return None
                tip_depths.append(z[inside])
                rows, cols = np.nonzero(inside)
                x0, y0 = min(x0, int(cols.min())), min(y0, start + int(rows.min()))
                x1, y1 = max(x1, int(cols.max())), max(y1, start + int(rows.max()))
    totals = counts.sum(axis=1)
    if (totals < 64).any() or counts[0, 0] < .4 * totals[0] or np.median(np.concatenate(tip_depths)) > 120:
        return None
    return dict(tcp_half_xy_mm=[half, 8], tcp_z_mm=planes, ray_counts=counts.tolist(),
                f0_wh=[w, h], z15_f0_xyxy_px=[x0, y0, x1, y1],
                note='No surface seen in the sampled pinch center. Closing now risks an empty '
                     'grasp; side contact still possible. TCP +Z along fingers; rows: [beyond, '
                     'within 3 mm, occluded, invalid]. Not clearance or target identity.')


def review(rig, sample):
    """Read only the successful cell's synchronized RGB-D and measured state."""
    try:
        pair = _sliders(rig)
        if not pair:
            return None
        robot = json.loads(str(sample['robot_json']))
        grip = robot['grippers']['gripper']
        if (grip['state'] != 'open' or grip['holding'] is not False
                or 'tcp_left' in robot or 'tcp_right' in robot
                or np.ndim(sample['stamp']) != 0
                or number(robot['stamp']) != number(np.asarray(sample['stamp']).item())
                or not np.isclose(np.linalg.norm(vector(robot['tcp']['q'], 4)), 1.)):
            return None
        # This also checks complete named joint readings, finger encoders and FK.
        center = np.array([vector(robot['tcp']['p'])])
        if _membership(rig, pair, robot, center).any():
            return None
        view = _View.read(sample)
        if not _wrist(rig, sample, robot, view):
            return None
        tcp = pose(robot['tcp'])
        half = _half_width(rig, pair, robot, tcp)
        if half is not None:
            return _rays(view, tcp, half)
    except Exception:
        # Optional geometry must not change the cell's result or its transaction.
        return None
