"""Read-only comparison of two user-selected visible patches, not object tracking."""
import json

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from steward.ego.rsi_slide import _View


def _patch(frame, selection, tool):
    robot = json.loads(str(frame['robot_json']))
    stamp = float(frame['stamp'])
    tcp = robot[tool]
    p, q = np.asarray(tcp['p'], float), np.asarray(tcp['q'], float)
    if (p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all()
            or not np.isclose(np.linalg.norm(q), 1.) or not np.isfinite(stamp)
            or not np.isclose(stamp, float(robot['stamp']), rtol=0, atol=1e-5)):
        raise ValueError('invalid pose')
    rotation = Rotation.from_quat(np.roll(q, -1)).as_matrix()
    view = _View.read(frame)
    depth = view.depth
    if type(selection) is int and selection > 0:
        mask = frame['sam_mask']
        if mask.shape != depth.shape:
            raise ValueError('mask and depth grids differ')
        indices = np.flatnonzero(mask == selection)
    elif (isinstance(selection, list) and len(selection) <= 512
          and all(type(i) is int and 0 <= i < depth.size for i in selection)):
        indices = np.unique(np.asarray(selection, dtype=int))
    else:
        raise ValueError('invalid selection')
    mm = depth.ravel()[indices]
    indices = indices[(mm > 0) & (mm < 65535)]
    count = len(indices)
    if count > 512:
        indices = indices[np.linspace(0, count - 1, 512, dtype=int)]
    points, colors = view.patch(indices)
    return stamp, p, rotation, points, colors, count, robot


def _free_fraction(predicted, frame):
    """Count only measured free space. Nearer surfaces may be occluders."""
    t, depth = frame['T_odom_camera'], frame['depth_mm']
    cam = (predicted - t[:3, 3]) @ t[:3, :3]
    cam = cam[cam[:, 2] > 0.001]
    uv = np.rint((cam @ frame['K'].T)[:, :2] / cam[:, 2:])
    inside = ((uv >= 0) & (uv < depth.shape[::-1])).all(axis=1)
    x, y = uv[inside].astype(int).T
    mm = depth[y, x]
    free = (mm < 65535) & (mm > cam[inside, 2] * 1000 + 6)
    return float(free.sum() / len(predicted))


def _error_mm(a, b):
    # Require support in both directions: a tiny surviving fragment isn't a match.
    return 1000 * max(np.median(cKDTree(a).query(b)[0]), np.median(cKDTree(b).query(a)[0]))


def compare(old, new, tool, before, after):
    grip = {'tcp': 'gripper', 'tcp_left': 'L_link6', 'tcp_right': 'R_link6'}[tool]
    t0, p, r, a, ca, na, robot = _patch(old, before, tool)
    t1, h, s, b, cb, nb, _ = _patch(new, after, tool)
    out = dict(evidence='unknown', tool=tool, dt_s=round(t1-t0, 4), valid=[na, nb])
    if t1 <= t0:
        return dict(out, reason='need newer sample')
    if robot['grippers'][grip].get('holding') is not True:
        return dict(out, reason='no reference grip')
    if min(na, nb) < 32:
        return dict(out, reason='too few target pixels')
    if np.percentile(np.linalg.norm(a-p, axis=1), 10) > .075:
        return dict(out, reason='reference away from tool')
    if np.max(abs(np.median(ca, axis=0)-np.median(cb, axis=0))) > 45:
        return dict(out, reason='appearance changed')

    carried = (a-p) @ r @ s.T + h
    # Point sets in odometry, rotating about the measured grasp center. A
    # different visible subset can move a median even on a stationary object.
    motion = np.median(np.linalg.norm(carried-a, axis=1))
    static = _error_mm(a, b)
    rigid = _error_mm(carried, b)
    free = _free_fraction(carried, new)
    out.update(tcp_delta_m=(h-p).round(4).tolist(),
               patch_median_delta_m=(np.median(b, axis=0)-np.median(a, axis=0)).round(4).tolist(),
               tcp_fit_mm=round(rigid, 2), static_fit_mm=round(static, 2),
               tcp_prediction_free_fraction=round(free, 3))
    if motion < .012:
        return dict(out, reason='small baseline')
    if rigid < 6 and static > rigid + 6 and free < .25:
        return dict(out, evidence='consistent_with_tcp')
    if static < 6 and rigid > static + 6 and free > .60:
        return dict(out, evidence='consistent_with_stationary')
    # Neither model fits when a patch moves but lags the tool. Only report
    # disagreement if the predicted surface is visibly in free space and a
    # translation explains the observed patch. This does not establish a drop.
    if free > .60 and min(rigid, static) > 10:
        shift = np.median(b, axis=0) - np.median(carried, axis=0)
        # This is a local test only. Arbitrary translations could match an
        # unrelated patch elsewhere in the scene, especially during handover.
        if np.linalg.norm(shift) > .04:
            return dict(out, reason='large offset; check correspondence')
        shifted = _error_mm(carried + shift, b)
        if shifted < 6 and shifted + 6 < min(rigid, static):
            return dict(out, evidence='inconsistent_with_rigid_tcp',
                        fit_offset_m=shift.round(4).tolist(), shifted_fit_mm=round(shifted, 2))
    return dict(out, reason='ambiguous or neither rigid model fits')


def review(staged, sample, request):
    """Only f1 and f0 already admitted to this cell, never supplied paths."""
    try:
        previous = staged / 'f1.npz'
        if not previous.is_file() or not isinstance(request, list) or len(request) != 3:
            return dict(evidence='unknown', reason='need previous and [tool, before, after]')
        with np.load(previous, allow_pickle=False) as old:
            return compare(old, sample, *request)
    except Exception:
        # Optional evidence must not reject a cell or affect its other results.
        return dict(evidence='unknown', reason='check frames, tool and target selections')
