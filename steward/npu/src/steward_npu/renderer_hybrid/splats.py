"""Pure-NumPy 3DGS PLY loading, rigid-body transforms and camera convention conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np

_PLY_SCALARS = {
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
    "uchar": "u1",
    "uint8": "u1",
    "char": "i1",
    "int8": "i1",
    "ushort": "u2",
    "uint16": "u2",
    "short": "i2",
    "int16": "i2",
    "uint": "u4",
    "uint32": "u4",
    "int": "i4",
    "int32": "i4",
}

_OPENCV_TO_VELD = np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)


def read_ply(path: Path) -> dict[str, np.ndarray]:
    """Read a binary little-endian Gaussian Splatting PLY file into float32 arrays.

    @param path Path to a binary little-endian ``.ply`` file.
    @returns Mapping from vertex property name to contiguous float32 1-D array.
    """
    with path.open("rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY")
        fmt = None
        count = 0
        props: list[tuple[str, str]] = []
        in_vertex = False
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: truncated header")
            tok = line.split()
            if not tok:
                continue
            if tok[0] == b"format":
                fmt = tok[1].decode()
            elif tok[0] == b"element":
                in_vertex = tok[1] == b"vertex"
                if in_vertex:
                    count = int(tok[2])
            elif tok[0] == b"property" and in_vertex:
                if tok[1] == b"list":
                    raise ValueError(f"{path}: list property in vertex")
                props.append((tok[2].decode(), _PLY_SCALARS[tok[1].decode()]))
            elif tok[0] == b"end_header":
                break
        if fmt != "binary_little_endian":
            raise ValueError(f"{path}: unsupported format {fmt}")
        dtype = np.dtype([(n, "<" + t) for n, t in props])
        raw = np.frombuffer(f.read(dtype.itemsize * count), dtype=dtype, count=count)
    return {n: np.ascontiguousarray(raw[n], dtype=np.float32) for n, _ in props}


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply wxyz quaternions ``a * b``.

    @param a Left wxyz quaternion array with trailing dimension 4.
    @param b Right wxyz quaternion array with trailing dimension 4.
    @returns Product wxyz quaternion array (float32).
    """
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    ).astype(np.float32)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-D vectors ``v`` by a single wxyz quaternion ``q``.

    @param q Single wxyz quaternion (4,).
    @param v Array of 3-D vectors (N, 3).
    @returns Rotated vectors (N, 3) as float32.
    """
    q = np.asarray(q, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-8)
    w, x, y, z = q
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    return (np.asarray(v, dtype=np.float32) @ r.T).astype(np.float32)


def ply_local_to_veld(v: dict[str, np.ndarray], *, max_points: int = 0) -> dict:
    """Convert raw PLY vertex arrays into object-local Gaussian parameters.

    @param v Dict returned by :func:`read_ply`.
    @param max_points Optional cap on Gaussians per object (opacity-weighted sampling when > 0).
    @returns Dict with ``xyz``, ``quats``, ``scales``, ``opacities``, ``colors``, ``sh_bands``.
    """
    n = v["x"].shape[0]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1)
    quats = np.stack([v[f"rot_{i}"] for i in range(4)], axis=1)
    quats /= np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8, None)
    scales = np.exp(np.clip(np.stack([v[f"scale_{i}"] for i in range(3)], axis=1), -20.0, 5.0))
    opacities = 1.0 / (1.0 + np.exp(-np.clip(v["opacity"], -20.0, 20.0)))
    dc = np.stack([v[f"f_dc_{i}"] for i in range(3)], axis=1)
    rest_keys = sorted(
        (k for k in v if k.startswith("f_rest_")), key=lambda k: int(k.split("_")[-1])
    )
    bands = len(rest_keys) // 3
    if bands:
        rest = np.stack([v[k] for k in rest_keys], axis=1).reshape(n, 3, bands).transpose(0, 2, 1)
    else:
        rest = np.zeros((n, 0, 3), np.float32)
    colors = np.concatenate([dc[:, None, :], rest], axis=1)
    local = {
        "xyz": xyz.astype(np.float32),
        "quats": quats.astype(np.float32),
        "scales": scales.astype(np.float32),
        "opacities": opacities[:, None].astype(np.float32),
        "colors": colors.astype(np.float32),
        "sh_bands": bands,
    }
    if max_points > 0 and n > max_points:
        rng = np.random.default_rng(0)
        weights = np.clip(local["opacities"].reshape(-1), 1e-4, None)
        weights /= weights.sum()
        idx = rng.choice(n, size=max_points, replace=False, p=weights)
        local = {
            k: (v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 else v)
            for k, v in local.items()
        }
    return local


def transform_to_world(
    points: dict,
    pose_p: np.ndarray,
    pose_q: np.ndarray,
    import_shift: np.ndarray,
) -> dict:
    """Transform object-local Gaussians to Steward world frame using body pose and import shift.

    @param points Local Gaussian dict from :func:`ply_local_to_veld`.
    @param pose_p World position (3,).
    @param pose_q World orientation wxyz quaternion (4,).
    @param import_shift Visual origin shift applied at import time (3,).
    @returns World-frame Gaussian dict with the same keys.
    """
    shift = np.asarray(import_shift, dtype=np.float32)
    p = np.asarray(pose_p, dtype=np.float32)
    q = np.asarray(pose_q, dtype=np.float32)
    local = points["xyz"] + shift
    xyz = quat_rotate(q, local) + p
    q_body = q[None, :]
    quats = quat_mul(np.broadcast_to(q_body, points["quats"].shape), points["quats"])
    quats /= np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8, None)
    return {
        "xyz": xyz,
        "quats": quats,
        "scales": points["scales"],
        "opacities": points["opacities"],
        "colors": points["colors"],
        "sh_bands": points["sh_bands"],
    }


def concat_gaussians(chunks: list[dict]) -> dict:
    """Concatenate multiple world-frame Gaussian dicts into one batch.

    @param chunks Non-empty list of world-frame Gaussian dicts.
    @returns Combined Gaussian dict with ``sh_bands`` set to the maximum across chunks.
    """
    if not chunks:
        raise ValueError("no gaussian chunks to concatenate")
    bands = max(int(c["sh_bands"]) for c in chunks)
    max_cols = 1 + bands
    colors = []
    for c in chunks:
        col = c["colors"]
        if col.shape[1] < max_cols:
            pad = np.zeros((col.shape[0], max_cols - col.shape[1], 3), dtype=np.float32)
            col = np.concatenate([col, pad], axis=1)
        colors.append(col)
    return {
        "xyz": np.concatenate([c["xyz"] for c in chunks], axis=0),
        "quats": np.concatenate([c["quats"] for c in chunks], axis=0),
        "scales": np.concatenate([c["scales"] for c in chunks], axis=0),
        "opacities": np.concatenate([c["opacities"] for c in chunks], axis=0),
        "colors": np.concatenate(colors, axis=0),
        "sh_bands": bands,
    }


def sh_degree_from_bands(bands: int) -> int:
    """Map non-DC SH band count (0, 3, 8, 15) to active SH degree (0..3).

    @param bands Number of non-DC spherical-harmonic bands.
    @returns Active SH degree accepted by ``gauss_splat.Rasterizer``.
    """
    return {0: 0, 3: 1, 8: 2, 15: 3}.get(int(bands), 0)


def opencv_to_veld_c2w(world_from_camera: np.ndarray) -> np.ndarray:
    """Convert an OpenCV world-from-camera matrix (right, -up, forward) to veld c2w (right, +up, forward).

    @param world_from_camera 4x4 OpenCV camera-to-world matrix from ``scene_export.camera_from_scene``.
    @returns 4x4 float32 camera-to-world matrix expected by ``gauss_splat.Rasterizer``.
    """
    return (np.asarray(world_from_camera, dtype=np.float32) @ _OPENCV_TO_VELD).astype(np.float32)
