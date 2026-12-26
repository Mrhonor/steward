"""Compare X5 measured joint states and both wrist views at matching recording indices."""
import numpy as np


SIDES = ("left", "right")
WRISTS = ("cam_left_wrist", "cam_right_wrist")
USD_FROM_OPTICAL = np.diag([1., -1., -1., 1.])
MOUNT_FROM_OPTICAL = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])


def _rigid(poses):
    rotation = poses[..., :3, :3]
    if (not np.isfinite(poses).all() or not np.allclose(poses[..., 3, :], [0, 0, 0, 1])
            or not np.allclose(rotation.swapaxes(-2, -1) @ rotation, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5)):
        raise ValueError("Expected finite right-handed rigid transforms")


def _pose_errors(reference, candidate):
    _rigid(reference)
    _rigid(candidate)
    translation = np.linalg.norm(reference[..., :3, 3] - candidate[..., :3, 3], axis=-1)
    a, b = reference[..., :3, :3], candidate[..., :3, :3]
    relative = a.swapaxes(-2, -1) @ b
    skew = relative - relative.swapaxes(-2, -1)
    sine = np.linalg.norm(skew[..., [2, 0, 1], [1, 2, 0]], axis=-1)
    angle = np.arctan2(sine, np.trace(relative, axis1=-2, axis2=-1) - 1)
    x, y = a[..., 2], b[..., 2]
    axis = np.arctan2(np.linalg.norm(np.cross(x, y), axis=-1), (x*y).sum(axis=-1))
    return translation*1000, np.degrees(angle), np.degrees(axis)


def _flanges(xyzq):
    """RoboDojo stores link6 in metres and wxyz quaternions."""
    q = xyzq[..., 3:]
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.allclose(norm, 1, atol=1e-5):
        raise ValueError("Expected unit flange quaternions")
    w, x, y, z = np.moveaxis(q/norm, -1, 0)
    zero = np.zeros_like(w)
    cross = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(*w.shape, 3, 3)
    result = np.tile(np.eye(4), (*w.shape, 1, 1))
    result[..., :3, :3] += 2 * (w[..., None, None]*cross + cross @ cross)
    result[..., :3, 3] = xyzq[..., :3]
    return result


def _fk(rig, arms):
    """Apply the same optical mounts as GarmentView to measured arm joints."""
    from steward.ego.lite_port_motion import pose

    names = [f"{s}_joint{i}" for s in "LR" for i in range(1, 7)]
    mounts = [(c["body"], pose(c["mount"]) @ MOUNT_FROM_OPTICAL)
              for c in (rig.cams[name] for name in WRISTS)]
    cameras, tools = [], []
    for row in arms:
        q = dict(zip(names, row.ravel(), strict=True))
        cameras.append([rig.fk(body, q) @ fixed for body, fixed in mounts])
        tools.append([rig.fk(side+"_link6", q) for side in "LR"])
    return np.array(cameras), np.array(tools)


def _summary(errors):
    values = np.abs(errors)
    return dict(mean=float(values.mean()), p95=float(np.percentile(values, 95)), max=float(values.max()),
                worst_frame=int(np.unravel_index(values.argmax(), values.shape)[0]))


def compare(h5, replay, *, rig=None, allow_prefix=False):
    """Return per-side and pooled absolute errors for paired states without time alignment."""
    if h5["additional_info/frequency"][()] != 25 or ("fps" in replay and replay["fps"] != 25):
        raise ValueError("Expected 25 Hz")
    measured = np.stack([h5[f"state/{s}_arm_joint_states"][:] for s in SIDES], axis=1)
    # RoboDojo returns camera-to-world. Change local USD axes (+Y up, -Z forward)
    # to optical axes (+Y down, +Z forward) without rotating the translation.
    ref = np.stack([h5[f"vision/{w}/extrinsic_matrix"][:] for w in WRISTS], axis=1) @ USD_FROM_OPTICAL
    total = len(measured)
    if (measured.shape != (total, 2, 6) or not np.isfinite(measured).all()
            or ref.shape != (total, 2, 4, 4)):
        raise ValueError("Expected synchronized X5 arm states and wrist transforms")
    source = next((key for key in ("joints", "positions") if key in replay), None)
    if source is None and "cameras" not in replay:
        raise ValueError("Expected replay joints or recorded optical poses")
    n = len(replay["cameras" if "cameras" in replay else source])
    if not 0 < n <= total or (n < total and not allow_prefix):
        raise ValueError("Expected the full recording or an explicitly allowed prefix")
    errors = {}
    if source:
        joints = np.asarray(replay[source], dtype=float)
        if joints.shape != (n, 16) or not np.isfinite(joints).all():
            raise ValueError("Expected one finite 16-joint X5 sample per frame")
        arms = joints.reshape(n, 2, 8)[..., :6]
        errors["arm_rad"] = arms - measured[:n]
    if "cameras" in replay:
        all_cameras = replay["cameras"]
        if all_cameras.shape != (n, 3, 4, 4):
            raise ValueError("Expected head, left wrist and right wrist optical poses")
        cameras = all_cameras[:, 1:]
        names, frames = replay["names"].tolist(), replay["frames"]
        if len(set(names)) != len(names) or frames.shape != (n, len(names), 4, 4):
            raise ValueError("Expected synchronized body frames with unique names")
        tools = frames[:, [names.index(side+"_link6") for side in "LR"]]
        camera_source = "cameras"
    else:
        if rig is None:
            from steward.ego.lite_port_motion import Rig
            rig = Rig("robodojo-arx-x5")
        cameras, tools = _fk(rig, arms)
        camera_source = f"Rig.fk({source})"
    if tools.shape != (n, 2, 4, 4):
        raise ValueError("Expected synchronized link6 poses")
    xyzq = np.stack([h5[f"state/{s}_ee_poses"][:] for s in SIDES], axis=1)
    if xyzq.shape != (total, 2, 7):
        raise ValueError("Expected an xyz and wxyz pose for each flange")
    errors["flange_mm"], errors["flange_deg"], _ = _pose_errors(_flanges(xyzq[:n]), tools)
    errors["camera_mm"], errors["camera_deg"], errors["optical_axis_deg"] = _pose_errors(ref[:n], cameras)
    stats = {tag: {key: _summary(value[:, idx]) for key, value in errors.items()}
             for tag, idx in (("left", 0), ("right", 1), ("pooled", slice(None)))}
    return dict(frames=n, reference_frames=total, complete=n == total, camera_source=camera_source,
                joint_source=source, **stats)
