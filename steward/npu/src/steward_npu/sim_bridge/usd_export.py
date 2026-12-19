"""Production OpenUSD -> ``SceneSnapshot`` / ``SceneCache`` exporter for Ascend NPU rendering.

Supports Isaac Sim / Omniverse USD stages (``.usd``, ``.usda``, ``.usdc``, ``.usdz``)
without importing ``torch`` and without importing ``pxr`` at module load time so
pure-Python geometry/material helpers can be tested on any host.

Handles real-world ``RoboDojo`` / Isaac Sim 5.1 edge cases:
  - Visibility (``UsdGeom.Imageable.ComputeVisibility()``) and non-render purposes
    (``guide``, ``proxy``) filtering.
  - Stage ``metersPerUnit`` scaling and full ``XformCache`` world transforms with
    polar/SVD rigid decomposition (unit orthonormal rotation ``R`` + translation ``t``
    in ``SceneSnapshot.poses()``, non-uniform scale/shear baked into entity-local
    ``V`` and inverse-transpose normals ``cn``).
  - Negative-determinant mirror transforms and ``leftHanded`` mesh orientation winding
    correction, plus ``doubleSided`` back-face emission.
  - Arbitrary n-gon fan triangulation preserving ``vertex``, ``faceVarying``,
    ``uniform``, and ``constant`` primvars (including indexed primvars).
  - Per-face ``UsdGeom.GeomSubset`` / ``UsdGeom.Subset`` (``familyName="materialBind"``)
    material binding propagation across triangulation.
  - Three USD shader families plus local ``.mdl`` defaults:
    ``OmniPBR.mdl``, ``gltf/pbr.mdl`` (splitting glTF ORM G=Roughness, B=Metallic),
    and ``UsdPreviewSurface`` (``UsdUVTexture`` + ``UsdTransform2d`` + ``UsdPrimvarReader_float2``).
  - Filesystem AND ``.usdz[...]`` embedded package texture loading, UV ``v``-flip,
    OpenGL/DirectX tangent-space normal convention alignment, and ``UsdLux`` lighting.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Sequence
import zipfile

import numpy as np

from .cache import GL_TO_CV, SceneCache
from .scene_spec import SceneSnapshot

_SUPPORTED_PURPOSES = ("default", "render", "")


# ---------------------------------------------------------------------------
# Host-safe pxr loader
# ---------------------------------------------------------------------------


def _require_pxr() -> tuple[Any, ...]:
    """Import Pixar USD modules lazily so pure-Python helpers work without pxr."""
    try:
        from pxr import Ar, Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pxr (OpenUSD Python bindings) is required to load USD stages. "
            "Run inside an OpenUSD / Isaac Sim environment."
        ) from exc
    return Ar, Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade


# ---------------------------------------------------------------------------
# Pure-Python / NumPy geometry, UV, normal, and texture helpers
# ---------------------------------------------------------------------------


def is_negative_determinant(linear_3x3: np.ndarray) -> bool:
    """Return True if a 3x3 linear matrix reverses spatial handedness."""
    return float(np.linalg.det(np.asarray(linear_3x3, dtype=np.float64)[:3, :3])) < 0.0


def decompose_rigid_and_scale(linear_3x3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose ``A = R @ S`` where ``R`` is proper SO(3) (``det(R) == +1``).

    ``R`` goes into ``SceneSnapshot.poses()`` quaternions while ``S`` (which carries
    non-uniform scale, shear, and any reflection) is baked into entity-local ``V``.
    """
    A = np.asarray(linear_3x3, dtype=np.float64)
    U, s, Vt = np.linalg.svd(A)
    if float(np.linalg.det(U @ Vt)) < 0.0:
        U[:, -1] *= -1.0
        s[-1] *= -1.0
    R = U @ Vt
    if float(np.linalg.det(R)) < 0.0:
        R[:, -1] *= -1.0
        s[-1] *= -1.0
    S = (Vt.T * s[None, :]) @ Vt
    return R, S


def rotation_matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to unit quaternion ``[qw, qx, qy, qz]``."""
    m = np.asarray(R, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-16)) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-16)) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-16)) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return (q / n) if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def cofactor_matrix_3x3(M: np.ndarray) -> np.ndarray:
    """Return the cofactor matrix ``det(M) * inv(M).T`` (safe for near-singular scale)."""
    m = np.asarray(M, dtype=np.float64)
    c00 = m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]
    c01 = -(m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
    c02 = m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]
    c10 = -(m[0, 1] * m[2, 2] - m[0, 2] * m[2, 1])
    c11 = m[0, 0] * m[2, 2] - m[0, 2] * m[2, 0]
    c12 = -(m[0, 0] * m[2, 1] - m[0, 1] * m[2, 0])
    c20 = m[0, 1] * m[1, 2] - m[0, 2] * m[1, 1]
    c21 = -(m[0, 0] * m[1, 2] - m[0, 2] * m[1, 0])
    c22 = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
    return np.array([[c00, c01, c02], [c10, c11, c12], [c20, c21, c22]], dtype=np.float64)


def transform_normals_linear(normals: np.ndarray, linear_3x3: np.ndarray) -> np.ndarray:
    """Transform normal vectors by the sign-preserving inverse-transpose of ``linear_3x3``."""
    n = np.asarray(normals, dtype=np.float64)
    if n.size == 0:
        return n.astype(np.float32)
    A = np.asarray(linear_3x3, dtype=np.float64)
    if not np.isfinite(A).all():
        return np.zeros_like(n, dtype=np.float32)
    scale = float(np.max(np.abs(A)))
    if scale <= 0.0 or not np.isfinite(scale):
        return np.zeros_like(n, dtype=np.float32)
    # Normalize matrix scale before det/inv/cofactor so tiny uniform scales stay unit-norm
    A_s = A / scale
    det = float(np.linalg.det(A_s))
    inv_t: np.ndarray | None = None
    if np.isfinite(det) and abs(det) > 1e-12:
        try:
            cand = np.linalg.inv(A_s).T
            if np.isfinite(cand).all():
                inv_t = cand
        except np.linalg.LinAlgError:
            inv_t = None
    if inv_t is None:
        cof = cofactor_matrix_3x3(A_s)
        # cofactor(A_s) = det(A_s) * inv(A_s).T; flip sign when det < 0 so orientation matches inv(A_s).T
        if np.isfinite(det) and det < 0.0:
            cof = -cof
        c_scale = float(np.max(np.abs(cof))) if cof.size else 0.0
        if c_scale > 0.0 and np.isfinite(c_scale):
            inv_t = cof / c_scale
        else:
            inv_t = np.eye(3, dtype=np.float64)
    out = n @ inv_t.T
    out = np.where(np.isfinite(out), out, 0.0)
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out = out / safe
    return out.astype(np.float32)


def _quad_convex_mask(quad_pts: np.ndarray) -> np.ndarray:
    """Return boolean mask of shape ``(N_q,)`` identifying strictly convex planar quads."""
    p0, p1, p2, p3 = quad_pts[:, 0], quad_pts[:, 1], quad_pts[:, 2], quad_pts[:, 3]
    n_vec = np.cross(p2 - p0, p3 - p1)
    n_norm2 = np.sum(n_vec * n_vec, axis=1)
    c0 = np.cross(p1 - p0, p3 - p0)
    c1 = np.cross(p2 - p1, p0 - p1)
    c2 = np.cross(p3 - p2, p1 - p2)
    c3 = np.cross(p0 - p3, p2 - p3)
    tol = 1e-12 * n_norm2
    return (
        (n_norm2 > 1e-24)
        & (np.sum(c0 * n_vec, axis=1) > tol)
        & (np.sum(c1 * n_vec, axis=1) > tol)
        & (np.sum(c2 * n_vec, axis=1) > tol)
        & (np.sum(c3 * n_vec, axis=1) > tol)
    )


def _triangulate_polygon_ear_clip(pts3d: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangulate a 3D simple (possibly concave) polygon via 2D Newell-plane ear clipping."""
    c = int(len(pts3d))
    if c <= 3:
        return [(0, 1, 2)] if c == 3 else []
    if not np.isfinite(pts3d).all():
        return [(0, k, k + 1) for k in range(1, c - 1)]

    nxt = np.roll(pts3d, -1, axis=0)
    nx = float(np.sum((pts3d[:, 1] - nxt[:, 1]) * (pts3d[:, 2] + nxt[:, 2])))
    ny = float(np.sum((pts3d[:, 2] - nxt[:, 2]) * (pts3d[:, 0] + nxt[:, 0])))
    nz = float(np.sum((pts3d[:, 0] - nxt[:, 0]) * (pts3d[:, 1] + nxt[:, 1])))
    n_vec = np.array([nx, ny, nz], dtype=np.float64)
    n_len = float(np.linalg.norm(n_vec))
    if n_len <= 1e-18:
        return [(0, k, k + 1) for k in range(1, c - 1)]
    n_unit = n_vec / n_len

    helper = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n_unit[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_axis = np.cross(helper, n_unit)
    u_norm = float(np.linalg.norm(u_axis))
    if u_norm <= 1e-18:
        return [(0, k, k + 1) for k in range(1, c - 1)]
    u_axis /= u_norm
    v_axis = np.cross(n_unit, u_axis)
    xy = np.stack((pts3d @ u_axis, pts3d @ v_axis), axis=1)

    scale = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), 1e-12)
    area_eps = 1e-12 * scale * scale
    pt_eps = 1e-12 * scale

    def _cross2(ia: int, ib: int, ic: int) -> float:
        ax, ay = float(xy[ia, 0]), float(xy[ia, 1])
        bx, by = float(xy[ib, 0]), float(xy[ib, 1])
        cx, cy = float(xy[ic, 0]), float(xy[ic, 1])
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    def _point_in_ear(ip: int, ia: int, ib: int, ic: int) -> bool:
        px, py = float(xy[ip, 0]), float(xy[ip, 1])
        for iv in (ia, ib, ic):
            if abs(px - float(xy[iv, 0])) <= pt_eps and abs(py - float(xy[iv, 1])) <= pt_eps:
                return False
        return (
            _cross2(ia, ib, ip) >= -area_eps
            and _cross2(ib, ic, ip) >= -area_eps
            and _cross2(ic, ia, ip) >= -area_eps
        )

    rem = list(range(c))
    tris: list[tuple[int, int, int]] = []
    while len(rem) > 3:
        m = len(rem)
        clipped = False
        for i in range(m):
            ia = rem[(i - 1) % m]
            ib = rem[i]
            ic = rem[(i + 1) % m]
            if _cross2(ia, ib, ic) <= area_eps:
                continue
            if any(_point_in_ear(ip, ia, ib, ic) for ip in rem if ip not in (ia, ib, ic)):
                continue
            tris.append((ia, ib, ic))
            rem.pop(i)
            clipped = True
            break
        if not clipped:
            # Allow collinear/nearly-zero-area boundary ears before giving up
            for i in range(m):
                ia = rem[(i - 1) % m]
                ib = rem[i]
                ic = rem[(i + 1) % m]
                if _cross2(ia, ib, ic) < -area_eps:
                    continue
                if any(_point_in_ear(ip, ia, ib, ic) for ip in rem if ip not in (ia, ib, ic)):
                    continue
                tris.append((ia, ib, ic))
                rem.pop(i)
                clipped = True
                break
        if not clipped:
            # Fallback fan for self-intersecting degenerate polygons so we never drop or loop
            v0 = rem[0]
            for k in range(1, m - 1):
                tris.append((v0, rem[k], rem[k + 1]))
            return tris
    if len(rem) == 3:
        tris.append((rem[0], rem[1], rem[2]))
    return tris


def fan_triangulate(
    face_vertex_counts: Sequence[int] | np.ndarray,
    face_vertex_indices: Sequence[int] | np.ndarray,
    *,
    flip_winding: bool = False,
    points: np.ndarray | None = None,
    hole_indices: Sequence[int] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate arbitrary polygon faces into triangles.

    Uses fast vectorized paths for pure triangles and strictly convex quads, and 2D
    Newell-plane ear-clipping for concave quads / n-gons when ``points`` is provided.
    Faces listed in ``hole_indices`` are skipped while preserving ``faceVarying`` slots.

    Returns ``(tri_vert_indices (N_tri, 3) int32, orig_face_idx (N_tri,) int64,
    tri_fv_slots (N_tri, 3) int64)``, where ``tri_fv_slots`` indexes directly into
    ``faceVarying`` arrays of length ``sum(face_vertex_counts)``.
    """
    counts = np.asarray(face_vertex_counts, dtype=np.int64).ravel()
    indices = np.asarray(face_vertex_indices, dtype=np.int64).ravel()
    if counts.size == 0 or indices.size == 0:
        return (
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 3), dtype=np.int64),
        )

    hole_set = (
        set(int(h) for h in np.asarray(hole_indices, dtype=np.int64).ravel().tolist())
        if hole_indices is not None and len(hole_indices) > 0
        else set()
    )
    pts_arr = np.asarray(points, dtype=np.float64) if points is not None else None

    # Fast vectorized path when the entire mesh is pure triangles (common in STL/CAD)
    if counts.min() == 3 and counts.max() == 3 and indices.size == counts.size * 3:
        n_tri = counts.size
        tri_v = indices.reshape(n_tri, 3)
        fv = np.arange(indices.size, dtype=np.int64).reshape(n_tri, 3)
        orig_f = np.arange(n_tri, dtype=np.int64)
        if hole_set:
            keep = np.asarray([f_i not in hole_set for f_i in range(n_tri)], dtype=bool)
            if not keep.any():
                return (
                    np.zeros((0, 3), dtype=np.int32),
                    np.zeros((0,), dtype=np.int64),
                    np.zeros((0, 3), dtype=np.int64),
                )
            tri_v = tri_v[keep]
            fv = fv[keep]
            orig_f = orig_f[keep]
        if flip_winding:
            tri_v = tri_v[:, [0, 2, 1]]
            fv = fv[:, [0, 2, 1]]
        return (
            np.ascontiguousarray(tri_v, dtype=np.int32),
            orig_f,
            np.ascontiguousarray(fv, dtype=np.int64),
        )

    # Fast vectorized path when the mesh is pure convex quads
    if counts.min() == 4 and counts.max() == 4 and indices.size == counts.size * 4:
        n_q = counts.size
        q_v = indices.reshape(n_q, 4)
        use_fast_quad = True
        if pts_arr is not None:
            valid_q = (q_v >= 0).all(axis=1) & (q_v < len(pts_arr)).all(axis=1)
            use_fast_quad = bool(
                valid_q.all() and np.isfinite(pts_arr[q_v]).all() and _quad_convex_mask(pts_arr[q_v]).all()
            )
        if use_fast_quad:
            q_fv = np.arange(indices.size, dtype=np.int64).reshape(n_q, 4)
            t0 = q_v[:, [0, 1, 2]]
            t1 = q_v[:, [0, 2, 3]]
            fv0 = q_fv[:, [0, 1, 2]]
            fv1 = q_fv[:, [0, 2, 3]]
            tri_v = np.stack((t0, t1), axis=1).reshape(n_q * 2, 3)
            fv = np.stack((fv0, fv1), axis=1).reshape(n_q * 2, 3)
            orig_f = np.repeat(np.arange(n_q, dtype=np.int64), 2)
            if hole_set:
                keep = np.asarray([f_i not in hole_set for f_i in orig_f.tolist()], dtype=bool)
                if not keep.any():
                    return (
                        np.zeros((0, 3), dtype=np.int32),
                        np.zeros((0,), dtype=np.int64),
                        np.zeros((0, 3), dtype=np.int64),
                    )
                tri_v = tri_v[keep]
                fv = fv[keep]
                orig_f = orig_f[keep]
            if flip_winding:
                tri_v = tri_v[:, [0, 2, 1]]
                fv = fv[:, [0, 2, 1]]
            return (
                np.ascontiguousarray(tri_v, dtype=np.int32),
                orig_f,
                np.ascontiguousarray(fv, dtype=np.int64),
            )

    tri_list: list[tuple[int, int, int]] = []
    fv_list: list[tuple[int, int, int]] = []
    face_list: list[int] = []
    cursor = 0
    n_idx = int(indices.size)
    n_pts = int(len(pts_arr)) if pts_arr is not None else 0
    for f_i, c_raw in enumerate(counts.tolist()):
        c = int(c_raw)
        if c < 0:
            continue
        if cursor + c > n_idx:
            break
        if f_i in hole_set:
            cursor += c
            continue
        if c == 3:
            v0, v1, v2 = int(indices[cursor]), int(indices[cursor + 1]), int(indices[cursor + 2])
            fv0, fv1, fv2 = cursor, cursor + 1, cursor + 2
            if flip_winding:
                tri_list.append((v0, v2, v1))
                fv_list.append((fv0, fv2, fv1))
            else:
                tri_list.append((v0, v1, v2))
                fv_list.append((fv0, fv1, fv2))
            face_list.append(f_i)
        elif c >= 4:
            face_v = indices[cursor : cursor + c]
            can_clip = (
                pts_arr is not None
                and bool((face_v >= 0).all() and (face_v < n_pts).all())
                and bool(np.isfinite(pts_arr[face_v]).all())
            )
            if c == 4 and can_clip and _quad_convex_mask(pts_arr[face_v][None])[0]:
                local_tris = [(0, 1, 2), (0, 2, 3)]
            elif can_clip:
                local_tris = _triangulate_polygon_ear_clip(pts_arr[face_v])
            else:
                local_tris = [(0, k, k + 1) for k in range(1, c - 1)]
            for ia, ib, ic in local_tris:
                va, vb, vc = int(face_v[ia]), int(face_v[ib]), int(face_v[ic])
                fva, fvb, fvc_slot = cursor + ia, cursor + ib, cursor + ic
                if flip_winding:
                    tri_list.append((va, vc, vb))
                    fv_list.append((fva, fvc_slot, fvb))
                else:
                    tri_list.append((va, vb, vc))
                    fv_list.append((fva, fvb, fvc_slot))
                face_list.append(f_i)
        cursor += c

    if not tri_list:
        return (
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 3), dtype=np.int64),
        )
    return (
        np.asarray(tri_list, dtype=np.int32),
        np.asarray(face_list, dtype=np.int64),
        np.asarray(fv_list, dtype=np.int64),
    )


def gather_triangle_attribute(
    values: np.ndarray,
    interpolation: str,
    tri_vert_indices: np.ndarray,
    orig_face_idx: np.ndarray,
    tri_fv_slots: np.ndarray,
    *,
    num_vertices: int,
    num_faces: int,
    num_face_verts: int,
    indices: np.ndarray | None = None,
) -> np.ndarray | None:
    """Resolve a USD primvar/attribute of any interpolation to per-triangle-corner ``(N_tri, 3, D)``."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_tri = int(len(tri_vert_indices))
    if n_tri == 0 or arr.shape[0] == 0:
        return None
    if indices is not None:
        idx_arr = np.asarray(indices, dtype=np.int64).ravel()
        if idx_arr.size == 0:
            return None
        if int(idx_arr.min()) < 0 or int(idx_arr.max()) >= arr.shape[0]:
            return None
        arr = arr[idx_arr]
    if arr.shape[0] == 0:
        return None
    interp = str(interpolation or "constant").lower()
    if interp == "vertex" or (interp == "varying" and arr.shape[0] == num_vertices):
        if int(tri_vert_indices.min()) < 0 or int(tri_vert_indices.max()) >= arr.shape[0]:
            return None
        return np.ascontiguousarray(arr[tri_vert_indices], dtype=np.float32)
    if interp == "facevarying":
        if int(tri_fv_slots.min()) < 0 or int(tri_fv_slots.max()) >= arr.shape[0]:
            return None
        return np.ascontiguousarray(arr[tri_fv_slots], dtype=np.float32)
    if interp == "uniform":
        if int(orig_face_idx.min()) < 0 or int(orig_face_idx.max()) >= arr.shape[0]:
            return None
        per_face = arr[orig_face_idx]
        return np.ascontiguousarray(np.repeat(per_face[:, None, :], 3, axis=1), dtype=np.float32)
    if interp == "constant":
        row = arr[0]
        return np.broadcast_to(row[None, None, :], (n_tri, 3, row.shape[0])).copy()
    # Heuristic fallback if interpolation token was custom/unspecified
    if arr.shape[0] == num_face_verts and int(tri_fv_slots.min()) >= 0 and int(tri_fv_slots.max()) < arr.shape[0]:
        return np.ascontiguousarray(arr[tri_fv_slots], dtype=np.float32)
    if arr.shape[0] == num_vertices and int(tri_vert_indices.min()) >= 0 and int(tri_vert_indices.max()) < arr.shape[0]:
        return np.ascontiguousarray(arr[tri_vert_indices], dtype=np.float32)
    if arr.shape[0] == num_faces and int(orig_face_idx.min()) >= 0 and int(orig_face_idx.max()) < arr.shape[0]:
        return np.ascontiguousarray(np.repeat(arr[orig_face_idx][:, None, :], 3, axis=1), dtype=np.float32)
    return None


def compute_corner_normals(
    verts_local: np.ndarray,
    tri_vert_indices: np.ndarray,
    authored_normals: np.ndarray | None = None,
    authored_interp: str | None = None,
    authored_indices: np.ndarray | None = None,
    orig_face_idx: np.ndarray | None = None,
    tri_fv_slots: np.ndarray | None = None,
    normal_linear_3x3: np.ndarray | None = None,
    *,
    num_vertices: int = 0,
    num_faces: int = 0,
    num_face_verts: int = 0,
) -> np.ndarray:
    """Compute unit entity-local per-corner normals ``(N_tri, 3, 3)`` float32."""
    n_tri = int(len(tri_vert_indices))
    if n_tri == 0:
        return np.zeros((0, 3, 3), dtype=np.float32)

    tri_pts = verts_local[tri_vert_indices]  # (N_tri, 3, 3)
    e1 = tri_pts[:, 1] - tri_pts[:, 0]
    e2 = tri_pts[:, 2] - tri_pts[:, 0]
    fnrm = np.cross(e1.astype(np.float64), e2.astype(np.float64))
    fn_len = np.linalg.norm(fnrm, axis=1, keepdims=True)
    fnrm = np.where(fn_len > 1e-12, fnrm / np.where(fn_len > 1e-12, fn_len, 1.0), np.array([0.0, 0.0, 1.0]))
    flat_cn = np.repeat(fnrm[:, None, :].astype(np.float32), 3, axis=1)

    if authored_normals is None or len(authored_normals) == 0:
        return flat_cn

    if orig_face_idx is None:
        orig_face_idx = np.arange(n_tri, dtype=np.int64)
    if tri_fv_slots is None:
        tri_fv_slots = np.arange(n_tri * 3, dtype=np.int64).reshape(n_tri, 3)

    cn = gather_triangle_attribute(
        authored_normals,
        authored_interp or "vertex",
        tri_vert_indices,
        orig_face_idx,
        tri_fv_slots,
        num_vertices=num_vertices or len(verts_local),
        num_faces=num_faces or n_tri,
        num_face_verts=num_face_verts or (n_tri * 3),
        indices=authored_indices,
    )
    if cn is None or cn.shape != (n_tri, 3, 3):
        return flat_cn

    if normal_linear_3x3 is not None:
        cn = transform_normals_linear(cn.reshape(-1, 3), normal_linear_3x3).reshape(n_tri, 3, 3)
    lengths = np.linalg.norm(cn, axis=2, keepdims=True)
    valid = np.isfinite(cn).all(axis=2, keepdims=True) & (lengths > 1e-6)
    cn = np.where(valid, cn / np.where(valid, lengths, 1.0), flat_cn)
    return np.ascontiguousarray(cn, dtype=np.float32)


def apply_uv_transform(
    uv: np.ndarray,
    *,
    scale: tuple[float, float] = (1.0, 1.0),
    rotate_deg: float = 0.0,
    translate: tuple[float, float] = (0.0, 0.0),
    flip_v: bool = True,
) -> np.ndarray:
    """Apply 2D UV scale -> rotation (deg) -> translation, then optional OpenGL/USD v-flip.

    Follows ``UsdTransform2d`` / ``OmniPBR`` UV coordinates (bottom-left ``(0, 0)``) and
    converts to top-left row-0 image coordinates via ``v -> 1.0 - v`` when ``flip_v=True``.
    """
    arr = np.asarray(uv, dtype=np.float64).copy()
    if arr.size == 0:
        return arr.astype(np.float32)
    sx, sy = float(scale[0]), float(scale[1])
    tx, ty = float(translate[0]), float(translate[1])
    u = arr[..., 0] * sx
    v = arr[..., 1] * sy
    if abs(float(rotate_deg)) > 1e-9:
        rad = math.radians(float(rotate_deg))
        c, s = math.cos(rad), math.sin(rad)
        u, v = u * c - v * s, u * s + v * c
    u = u + tx
    v = v + ty
    if flip_v:
        v = 1.0 - v
    arr[..., 0] = u
    arr[..., 1] = v
    return np.ascontiguousarray(arr, dtype=np.float32)


def split_orm_channels(
    orm_img_u8: np.ndarray,
    *,
    roughness_factor: float = 1.0,
    metallic_factor: float = 1.0,
    ao_channel: int = 0,
    roughness_channel: int = 1,
    metallic_channel: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a glTF / OmniPBR ORM image into linear single-channel ``(ao, rough, metal)``.

    Standard glTF ``metallicRoughnessTexture`` and OmniPBR ``ORM_texture`` pack:
      - ``R (0)`` = Occlusion (AO)
      - ``G (1)`` = Roughness
      - ``B (2)`` = Metallic
    Each returned array has shape ``(H, W, 1)`` uint8.
    """
    arr = np.asarray(orm_img_u8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected (H, W, >=3) ORM image, got {arr.shape}")

    def _chan(idx: int, scale: float) -> np.ndarray:
        ch = arr[..., idx].astype(np.float32)
        if abs(float(scale) - 1.0) > 1e-6:
            ch = np.clip(ch * float(scale), 0.0, 255.0)
        return np.ascontiguousarray(np.rint(ch).astype(np.uint8)[..., None])

    return (
        _chan(ao_channel, 1.0),
        _chan(roughness_channel, roughness_factor),
        _chan(metallic_channel, metallic_factor),
    )


def extract_single_channel(img_u8: np.ndarray, channel: int = 0, scale: float = 1.0) -> np.ndarray:
    """Extract one channel ``(H, W, 1)`` uint8 from an image array."""
    arr = np.asarray(img_u8)
    ch_req = int(channel)
    if arr.ndim == 2:
        ch = np.full(arr.shape, 255, dtype=np.uint8) if ch_req == 3 else arr
    elif arr.ndim == 3:
        if ch_req == 3 and arr.shape[2] < 4:
            # Never substitute blue for missing alpha on RGB images
            ch = np.full(arr.shape[:2], 255, dtype=np.uint8)
        else:
            ch_idx = min(max(ch_req, 0), arr.shape[2] - 1)
            ch = arr[..., ch_idx]
    else:
        raise ValueError(f"Unsupported image shape {arr.shape}")
    if abs(float(scale) - 1.0) > 1e-6:
        ch = np.clip(np.rint(ch.astype(np.float32) * float(scale)), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(ch[..., None], dtype=np.uint8)


def srgb_u8_to_linear(img_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB ``[0..255]`` to float32 linear ``[0..1]``."""
    x = np.asarray(img_u8, dtype=np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb_u8(img_lin: np.ndarray) -> np.ndarray:
    """Convert float32 linear ``[0..1]`` to uint8 sRGB ``[0..255]``."""
    x = np.clip(np.asarray(img_lin, dtype=np.float32), 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, x * 12.92, 1.055 * (np.maximum(x, 1e-12) ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def tint_texture_u8(
    img_u8: np.ndarray,
    *,
    is_srgb: bool,
    tint_rgb: Sequence[float] = (1.0, 1.0, 1.0),
    brightness: float = 1.0,
    add: float = 0.0,
    desaturation: float = 0.0,
) -> np.ndarray:
    """Apply OmniPBR ``diffuse_tint`` / ``albedo_brightness`` / ``albedo_add`` into texture pixels."""
    t = np.asarray(tint_rgb, dtype=np.float32)[:3]
    if (
        np.allclose(t, 1.0, atol=1e-4)
        and abs(float(brightness) - 1.0) < 1e-4
        and abs(float(add)) < 1e-4
        and abs(float(desaturation)) < 1e-4
    ):
        return np.ascontiguousarray(img_u8, dtype=np.uint8)
    arr = np.asarray(img_u8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    arr = arr[..., :3]
    lin = srgb_u8_to_linear(arr) if is_srgb else (arr.astype(np.float32) / 255.0)
    if float(desaturation) > 1e-5:
        d = min(max(float(desaturation), 0.0), 1.0)
        lum = 0.2126 * lin[..., 0:1] + 0.7152 * lin[..., 1:2] + 0.0722 * lin[..., 2:3]
        lin = lin * (1.0 - d) + lum * d
    lin = np.clip(lin * (t[None, None, :] * float(brightness)) + float(add), 0.0, 1.0)
    return linear_to_srgb_u8(lin) if is_srgb else np.clip(np.rint(lin * 255.0), 0.0, 255.0).astype(np.uint8)


def convert_opengl_normal_to_shader_u8(
    img_u8: np.ndarray,
    *,
    is_directx: bool = False,
    flip_v: bool = True,
) -> np.ndarray:
    """Align tangent-space normal map Y sign with UV ``v`` orientation.

    Because ``DeferredPBRShader`` evaluates ``v=0`` at image row 0 (top-left), flipping
    USD/OpenGL ``v`` to ``1 - v`` (``flip_v=True``) reverses the screen/world bitangent
    direction ``dP/dv`` so it points downward (+row): OpenGL normal maps (+Y up) invert
    G -> ``255 - G`` while DirectX normal maps (+Y down) stay untouched. When ``flip_v=False``,
    the bitangent direction matches OpenGL (+Y up) and DirectX maps invert instead.
    """
    arr = np.asarray(img_u8, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    arr = np.ascontiguousarray(arr[..., :3], dtype=np.uint8).copy()
    if bool(flip_v) ^ bool(is_directx):
        arr[..., 1] = 255 - arr[..., 1]
    return arr


def split_usdz_package_path(asset_path: str) -> tuple[str, str] | None:
    """Parse ``'/path/to/object.usdz[SubUSDs/tex.png]'`` -> ``(archive, inner_path)``."""
    if "[" in asset_path and asset_path.endswith("]"):
        idx = asset_path.rfind("[")
        archive = asset_path[:idx]
        inner = asset_path[idx + 1 : -1].replace("\\", "/").lstrip("/")
        while inner.startswith("./"):
            inner = inner[2:]
        if archive and inner:
            return archive, inner
    return None


def resize_image_max(img_u8: np.ndarray, max_size: int | None) -> np.ndarray:
    """Downsample ``(H, W, C)`` uint8 image proportionally if ``max(H, W) > max_size``."""
    if not max_size or max_size <= 0:
        return np.ascontiguousarray(img_u8, dtype=np.uint8)
    h, w = img_u8.shape[:2]
    if max(h, w) <= max_size:
        return np.ascontiguousarray(img_u8, dtype=np.uint8)
    from PIL import Image

    scale = float(max_size) / float(max(h, w))
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    single = img_u8.ndim == 3 and img_u8.shape[2] == 1
    pil = Image.fromarray(img_u8[..., 0] if single else img_u8)
    pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
    out = np.asarray(pil, dtype=np.uint8)
    if single:
        out = out[..., None]
    return np.ascontiguousarray(out, dtype=np.uint8)


def load_image_from_bytes(
    raw_bytes: bytes,
    *,
    max_size: int | None = None,
    preserve_alpha: bool = False,
) -> np.ndarray:
    """Decode PNG/JPG/etc. bytes via PIL into ``(H, W, C)`` uint8 (RGB, L, or RGBA)."""
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as im:
        if preserve_alpha:
            arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        elif im.mode in ("L", "1"):
            arr = np.asarray(im.convert("L"), dtype=np.uint8)[..., None]
        else:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return resize_image_max(arr, max_size)


def _strip_mdl_comments(text: str) -> str:
    """Strip ``//`` and ``/* ... */`` comments while preserving ``//`` inside quoted strings."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    quote_ch = ""
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == quote_ch:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            quote_ch = ch
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2 if i + 1 < n else (n - i)
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_mdl_material_defaults(mdl_path: str | Path) -> dict[str, Any]:
    """Extract parameter defaults from simple OmniPBR-wrapper ``.mdl`` files on disk.

    Handles wrapper files like ``Mahogany_Planks.mdl`` that bind ``::OmniPBR::OmniPBR(...)``
    as well as texture references such as ``tex_srgb_wood_color: texture_2d("./fineline_diff.jpg", ...)``.
    """
    p = Path(mdl_path)
    if not p.is_file():
        return {}
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}
    text_clean = _strip_mdl_comments(text)

    out: dict[str, Any] = {}
    mdl_dir = p.parent

    def _resolve_rel(rel: str) -> str:
        rel_clean = rel.strip()
        if not rel_clean:
            return ""
        if "://" in rel_clean:
            return rel_clean
        cand = (mdl_dir / rel_clean).resolve()
        return str(cand) if cand.is_file() else str(mdl_dir / rel_clean)

    # Parse `param: texture_2d("./file.png", ...)`
    for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*texture_2d\(\s*\"([^\"]*)\"", text_clean):
        key, tex_rel = m.group(1), m.group(2)
        if tex_rel:
            out[key] = _resolve_rel(tex_rel)

    # Parse `param: color(r, g, b)` or `color(v)`
    for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*color\(\s*([^)]+)\)", text_clean):
        key = m.group(1)
        nums = [float(x.rstrip("fF")) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?[fF]?", m.group(2))]
        if len(nums) == 1:
            out[key] = [nums[0], nums[0], nums[0]]
        elif len(nums) >= 3:
            out[key] = nums[:3]

    # Parse `param: float2(x, y)` or `float2(v)`
    for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*float2\(\s*([^)]+)\)", text_clean):
        key = m.group(1)
        nums = [float(x.rstrip("fF")) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?[fF]?", m.group(2))]
        if len(nums) == 1:
            out[key] = [nums[0], nums[0]]
        elif len(nums) >= 2:
            out[key] = nums[:2]

    # Parse scalar `param: 0.5f` / `true` / `false`
    for m in re.finditer(
        r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(true|false|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?[fF]?)\s*[,)]",
        text_clean,
    ):
        key, raw_val = m.group(1), m.group(2)
        if key in out:
            continue
        if raw_val in ("true", "false"):
            out[key] = raw_val == "true"
        else:
            out[key] = float(raw_val.rstrip("fF"))

    # Normalize custom Wood_Tiles_Fineline-style texture parameter names if no OmniPBR diffuse_texture
    if "diffuse_texture" not in out:
        for k, v in list(out.items()):
            lk = k.lower()
            if isinstance(v, str) and v and ("color" in lk or "diff" in lk or "albedo" in lk):
                out.setdefault("diffuse_texture", v)
                break
    return out


def read_radiance_hdr_mean_linear_bytes(raw: bytes, max_rows: int = 256) -> list[float] | None:
    """Decode Radiance ``.hdr`` (RGBE / RLE-RGBE) bytes and return mean linear RGB."""
    if not raw.startswith(b"#?RADIANCE") and not raw.startswith(b"#?RGBE"):
        return None
    pos = raw.find(b"\n\n")
    if pos < 0:
        return None
    pos += 2
    nl = raw.find(b"\n", pos)
    if nl < 0:
        return None
    res_line = raw[pos:nl].decode("ascii", errors="ignore").strip()
    m = re.match(r"[-+]Y\s+(\d+)\s+[-+]X\s+(\d+)", res_line)
    if not m:
        return None
    height, width = int(m.group(1)), int(m.group(2))
    if height <= 0 or width <= 0:
        return None
    data = memoryview(raw)[nl + 1 :]
    if width < 8 or width > 0x7FFF:
        # Uncompressed RGBE
        expected_bytes = height * width * 4
        if len(data) < expected_bytes:
            return None
        rgbe = np.frombuffer(data[:expected_bytes], dtype=np.uint8).reshape(height * width, 4)
    else:
        rows = []
        idx = 0
        total = len(data)
        stride_row = max(1, height // max(1, max_rows))
        for y in range(height):
            if idx + 4 > total:
                return None
            b0, b1, b2, b3 = data[idx], data[idx + 1], data[idx + 2], data[idx + 3]
            if b0 != 2 or b1 != 2 or (b2 & 0x80):
                return None
            scan_w = (b2 << 8) | b3
            if scan_w != width:
                return None
            idx += 4
            scan = np.empty((4, width), dtype=np.uint8)
            for ch in range(4):
                x = 0
                while x < width:
                    if idx >= total:
                        return None
                    code = data[idx]
                    idx += 1
                    if code > 128:
                        count = code - 128
                        if count == 0 or idx >= total or x + count > width:
                            return None
                        scan[ch, x : x + count] = data[idx]
                        idx += 1
                        x += count
                    else:
                        count = code
                        if count == 0 or idx + count > total or x + count > width:
                            return None
                        scan[ch, x : x + count] = np.frombuffer(data[idx : idx + count], dtype=np.uint8)
                        idx += count
                        x += count
                if x != width:
                    return None
            if y % stride_row == 0:
                rows.append(scan.T)
        if not rows:
            return None
        rgbe = np.concatenate(rows, axis=0)
    rgb = np.zeros((len(rgbe), 3), dtype=np.float64)
    nz = rgbe[:, 3] > 0
    if np.any(nz):
        exp = np.ldexp(np.ones(int(np.sum(nz)), dtype=np.float64), rgbe[nz, 3].astype(np.int32) - (128 + 8))
        rgb[nz] = (rgbe[nz, :3].astype(np.float64) + 0.5) * exp[:, None]
    mean_rgb = np.mean(rgb, axis=0)
    # Clamp HDR sun spikes into soft diffuse hemisphere irradiance scale
    return [float(np.clip(c, 0.0, 5.0)) for c in mean_rgb]


def read_radiance_hdr_mean_linear(hdr_path: str | Path, max_rows: int = 256) -> list[float] | None:
    """Decode a Radiance ``.hdr`` (RGBE / RLE-RGBE) file (including ``.usdz[...]``) to mean linear RGB."""
    path_str = str(hdr_path)
    pkg = split_usdz_package_path(path_str)
    if pkg is not None:
        archive, inner = pkg
        if not os.path.isfile(archive):
            return None
        try:
            with zipfile.ZipFile(archive, "r") as zf:
                raw = zf.read(inner)
        except Exception:
            return None
        return read_radiance_hdr_mean_linear_bytes(raw, max_rows=max_rows)
    p = Path(path_str)
    if not p.is_file():
        return None
    try:
        raw = p.read_bytes()
    except OSError:
        return None
    return read_radiance_hdr_mean_linear_bytes(raw, max_rows=max_rows)


# ---------------------------------------------------------------------------
# Internal Material Specification & Texture Cache
# ---------------------------------------------------------------------------


@dataclass
class _MaterialSpec:
    base_rgba: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1.0)
    roughness: float = 0.5
    metallic: float = 0.0
    specular: float = 0.5
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tb: int = -1
    tr: int = -1
    tm: int = -1
    tn: int = -1
    te: int = -1
    uv_primvar: str = "st"
    uv_scale: tuple[float, float] = (1.0, 1.0)
    uv_rotate_deg: float = 0.0
    uv_translate: tuple[float, float] = (0.0, 0.0)


def _is_directx_normal_path(resolved_path: str) -> bool:
    """Detect DirectX tangent-space normal maps on filesystem or ``.usdz[...]`` member names."""
    pkg = split_usdz_package_path(resolved_path)
    target = pkg[1] if pkg is not None else resolved_path
    low_full = resolved_path.lower()
    low_target = target.lower()
    name_low = Path(low_target).name
    stem_low = Path(low_target).stem
    return (
        "directx" in low_full
        or "directx" in low_target
        or stem_low.endswith("_dx")
        or "_dx." in name_low
    )


class _TextureBank:
    """Deduplicating texture loader supporting filesystem paths and ``.usdz[...]`` assets."""

    def __init__(self, *, max_tex_size: int | None = 1024, notes: list[str] | None = None) -> None:
        self.max_tex_size = max_tex_size
        self.notes = notes if notes is not None else []
        self.textures: list[tuple[np.ndarray, str | None, bool, int]] = []
        self._raw_cache: dict[tuple[str, bool], np.ndarray | None] = {}
        self._slot_cache: dict[tuple[Any, ...], int] = {}
        self._zip_cache: dict[str, zipfile.ZipFile] = {}

    def close(self) -> None:
        for zf in self._zip_cache.values():
            try:
                zf.close()
            except Exception:
                pass
        self._zip_cache.clear()

    def _read_raw_bytes(self, resolved_path: str, Ar: Any) -> bytes | None:
        pkg = split_usdz_package_path(resolved_path)
        if pkg is not None:
            archive, inner = pkg
            if os.path.isfile(archive):
                try:
                    zf = self._zip_cache.get(archive)
                    if zf is None:
                        zf = zipfile.ZipFile(archive, "r")
                        self._zip_cache[archive] = zf
                    return zf.read(inner)
                except Exception as exc:
                    self.notes.append(f"failed reading usdz texture {resolved_path}: {exc!r}")
                    return None
        if os.path.isfile(resolved_path):
            try:
                return Path(resolved_path).read_bytes()
            except OSError as exc:
                self.notes.append(f"failed reading texture {resolved_path}: {exc!r}")
                return None
        # Fallback to Ar.Resolver.OpenAsset when available on other USD builds
        if Ar is not None:
            try:
                resolver = Ar.GetResolver()
                if hasattr(resolver, "OpenAsset"):
                    asset = resolver.OpenAsset(resolved_path)
                    if asset is not None:
                        return bytes(asset.GetBuffer())
            except Exception:
                pass
        self.notes.append(f"missing texture asset: {resolved_path}")
        return None

    def _load_raw_image(self, resolved_path: str, Ar: Any, *, preserve_alpha: bool = False) -> np.ndarray | None:
        cache_k = (resolved_path, bool(preserve_alpha))
        if cache_k in self._raw_cache:
            return self._raw_cache[cache_k]
        raw = self._read_raw_bytes(resolved_path, Ar)
        if raw is None:
            self._raw_cache[cache_k] = None
            return None
        try:
            img = load_image_from_bytes(raw, max_size=self.max_tex_size, preserve_alpha=preserve_alpha)
        except Exception as exc:
            self.notes.append(f"failed decoding texture {resolved_path}: {exc!r}")
            img = None
        self._raw_cache[cache_k] = img
        return img

    def add_color_texture(
        self,
        resolved_path: str | None,
        Ar: Any,
        *,
        is_srgb: bool = True,
        tint_rgb: Sequence[float] = (1.0, 1.0, 1.0),
        brightness: float = 1.0,
        add: float = 0.0,
        desaturation: float = 0.0,
        mips: int = 4,
    ) -> int:
        if not resolved_path:
            return -1
        key = (
            "color",
            resolved_path,
            bool(is_srgb),
            tuple(round(float(x), 4) for x in tint_rgb[:3]),
            round(float(brightness), 4),
            round(float(add), 4),
            round(float(desaturation), 4),
        )
        if key in self._slot_cache:
            return self._slot_cache[key]
        raw_img = self._load_raw_image(resolved_path, Ar, preserve_alpha=False)
        if raw_img is None:
            return -1
        img = tint_texture_u8(
            raw_img,
            is_srgb=is_srgb,
            tint_rgb=tint_rgb,
            brightness=brightness,
            add=add,
            desaturation=desaturation,
        )
        slot = len(self.textures)
        self.textures.append((img, resolved_path, bool(is_srgb), int(mips)))
        self._slot_cache[key] = slot
        return slot

    def add_scalar_channel_texture(
        self,
        resolved_path: str | None,
        Ar: Any,
        *,
        channel: int = 0,
        scale: float = 1.0,
        tag: str = "scalar",
    ) -> int:
        if not resolved_path:
            return -1
        ch_i = int(channel)
        key = (tag, resolved_path, ch_i, round(float(scale), 4))
        if key in self._slot_cache:
            return self._slot_cache[key]
        raw_img = self._load_raw_image(resolved_path, Ar, preserve_alpha=(ch_i == 3))
        if raw_img is None:
            return -1
        img = extract_single_channel(raw_img, channel=ch_i, scale=scale)
        slot = len(self.textures)
        self.textures.append((img, f"{resolved_path}#ch{ch_i}", False, 1))
        self._slot_cache[key] = slot
        return slot

    def add_orm_split(
        self,
        resolved_path: str | None,
        Ar: Any,
        *,
        roughness_factor: float = 1.0,
        metallic_factor: float = 1.0,
    ) -> tuple[int, int]:
        """Return ``(tr_idx, tm_idx)`` splitting G=Roughness and B=Metallic into separate linear textures."""
        if not resolved_path:
            return -1, -1
        key_r = ("orm_r", resolved_path, round(float(roughness_factor), 4))
        key_m = ("orm_m", resolved_path, round(float(metallic_factor), 4))
        if key_r in self._slot_cache and key_m in self._slot_cache:
            return self._slot_cache[key_r], self._slot_cache[key_m]
        raw_img = self._load_raw_image(resolved_path, Ar, preserve_alpha=False)
        if raw_img is None:
            return -1, -1
        if raw_img.ndim != 3 or raw_img.shape[2] < 3:
            # Grayscale fallback if a roughness/metallic map wasn't actually 3-channel ORM
            tr_idx = self.add_scalar_channel_texture(resolved_path, Ar, channel=0, scale=roughness_factor, tag="orm_g")
            return tr_idx, -1
        _ao, rough_u8, metal_u8 = split_orm_channels(
            raw_img, roughness_factor=roughness_factor, metallic_factor=metallic_factor
        )
        if key_r not in self._slot_cache:
            self._slot_cache[key_r] = len(self.textures)
            self.textures.append((rough_u8, f"{resolved_path}#G_rough", False, 1))
        if key_m not in self._slot_cache:
            self._slot_cache[key_m] = len(self.textures)
            self.textures.append((metal_u8, f"{resolved_path}#B_metal", False, 1))
        return self._slot_cache[key_r], self._slot_cache[key_m]

    def add_normal_texture(self, resolved_path: str | None, Ar: Any, *, flip_v: bool = True) -> int:
        if not resolved_path:
            return -1
        is_dx = _is_directx_normal_path(resolved_path)
        key = ("normal", resolved_path, bool(is_dx), bool(flip_v))
        if key in self._slot_cache:
            return self._slot_cache[key]
        raw_img = self._load_raw_image(resolved_path, Ar, preserve_alpha=False)
        if raw_img is None:
            return -1
        img = convert_opengl_normal_to_shader_u8(raw_img, is_directx=is_dx, flip_v=flip_v)
        slot = len(self.textures)
        self.textures.append((img, resolved_path, False, 1))
        self._slot_cache[key] = slot
        return slot


# ---------------------------------------------------------------------------
# USD Material / Shader Resolution
# ---------------------------------------------------------------------------


def _asset_to_str(val: Any, stage_dir: Path | None, Ar: Any) -> str | None:
    if val is None:
        return None
    resolved = getattr(val, "resolvedPath", None) or ""
    raw_path = getattr(val, "path", None) or str(val)
    cand = str(resolved or raw_path).strip()
    if not cand:
        return None
    # Handle relative path fallback if USD resolvedPath is empty
    if not os.path.isabs(cand) and "[" not in cand and stage_dir is not None:
        joined = (stage_dir / cand).resolve()
        if joined.exists():
            return str(joined)
    if "[" in cand:
        archive, inner = split_usdz_package_path(cand) or ("", "")
        if archive and not os.path.isabs(archive) and stage_dir is not None:
            joined = (stage_dir / archive).resolve()
            if joined.exists():
                return f"{joined}[{inner}]"
    if Ar is not None and not os.path.exists(cand) and "[" not in cand:
        try:
            r = str(Ar.GetResolver().Resolve(cand))
            if r:
                return r
        except Exception:
            pass
    return cand


def _vec3_from_val(val: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if val is None:
        return default
    try:
        return (float(val[0]), float(val[1]), float(val[2]))
    except Exception:
        return default


def _vec2_from_val(val: Any, default: tuple[float, float]) -> tuple[float, float]:
    if val is None:
        return default
    try:
        return (float(val[0]), float(val[1]))
    except Exception:
        try:
            s = float(val)
            return (s, s)
        except Exception:
            return default


def _float_from_val(val: Any, default: float) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except Exception:
        return default


def _bool_from_val(val: Any, default: bool) -> bool:
    if val is None:
        return default
    return bool(val)


def _connected_source(inp: Any) -> tuple[Any, str] | None:
    try:
        sources = inp.GetConnectedSources()
    except Exception:
        return None
    if not sources:
        return None
    conns = sources[0] if sources[0] else (sources[1] if len(sources) > 1 and sources[1] else None)
    if not conns:
        return None
    conn = conns[0]
    src = getattr(conn, "source", None)
    if src is None and isinstance(conn, (tuple, list)) and len(conn) >= 2:
        src, sname = conn[0], str(conn[1])
    else:
        sname = str(getattr(conn, "sourceName", ""))
    return (src, sname) if src is not None and src.GetPrim().IsValid() else None


def _trace_uv_chain(
    tex_shader: Any,
    UsdShade: Any,
) -> tuple[str, tuple[float, float], float, tuple[float, float]]:
    """Trace ``UsdUVTexture.inputs:st`` -> optional ``UsdTransform2d`` -> ``UsdPrimvarReader_float2``."""
    primvar = "st"
    scale = (1.0, 1.0)
    rot = 0.0
    trans = (0.0, 0.0)
    st_inp = tex_shader.GetInput("st")
    if not st_inp:
        return primvar, scale, rot, trans
    conn = _connected_source(st_inp)
    if conn is None:
        return primvar, scale, rot, trans
    src, _ = conn
    src_sh = UsdShade.Shader(src.GetPrim()) if src else None
    if not src_sh:
        return primvar, scale, rot, trans
    sid = str(src_sh.GetShaderId() or "")
    if sid == "UsdTransform2d":
        sc_inp = src_sh.GetInput("scale")
        rot_inp = src_sh.GetInput("rotation")
        tr_inp = src_sh.GetInput("translation")
        if sc_inp and sc_inp.Get() is not None:
            scale = _vec2_from_val(sc_inp.Get(), scale)
        if rot_inp and rot_inp.Get() is not None:
            rot = _float_from_val(rot_inp.Get(), rot)
        if tr_inp and tr_inp.Get() is not None:
            trans = _vec2_from_val(tr_inp.Get(), trans)
        in_inp = src_sh.GetInput("in")
        conn2 = _connected_source(in_inp) if in_inp else None
        if conn2 is not None:
            src_sh = UsdShade.Shader(conn2[0].GetPrim())
            sid = str(src_sh.GetShaderId() or "")
    if "PrimvarReader" in sid or src_sh.GetInput("varname"):
        vn_inp = src_sh.GetInput("varname")
        if vn_inp and vn_inp.Get() is not None:
            primvar = str(vn_inp.Get())
    return primvar, scale, rot, trans


def _channel_from_output(out_name: str) -> int:
    name = out_name.lower().split(":")[-1]
    return {"r": 0, "g": 1, "b": 2, "a": 3}.get(name, 0)


def _find_surface_shader(mat_prim: Any, UsdShade: Any) -> Any | None:
    mat = UsdShade.Material(mat_prim)
    for render_ctx in (UsdShade.Tokens.universalRenderContext, "mdl", ""):
        try:
            surf = mat.ComputeSurfaceSource(render_ctx) if render_ctx else mat.ComputeSurfaceSource()
            if surf and surf[0] and surf[0].GetPrim().IsValid():
                return surf[0]
        except Exception:
            pass
    for out_name in ("surface", "mdl:surface"):
        out = mat.GetOutput(out_name)
        if out:
            conn = _connected_source(out)
            if conn is not None:
                return UsdShade.Shader(conn[0].GetPrim())
    for ch in mat_prim.GetChildren():
        if ch.IsA(UsdShade.Shader):
            return UsdShade.Shader(ch)
    return None


def _tex_scalar_scale(tex_shader: Any, channel: int) -> float:
    sc_inp = tex_shader.GetInput("scale")
    if sc_inp is None or sc_inp.Get() is None:
        return 1.0
    sv = sc_inp.Get()
    try:
        return float(sv[min(max(int(channel), 0), len(sv) - 1)])
    except Exception:
        return _float_from_val(sv, 1.0)


def _resolve_material(
    mat_prim: Any,
    tex_bank: _TextureBank,
    stage_dir: Path | None,
    Ar: Any,
    UsdShade: Any,
    *,
    flip_v: bool = True,
) -> _MaterialSpec:
    if mat_prim is None or not mat_prim.IsValid():
        return _MaterialSpec()
    shader = _find_surface_shader(mat_prim, UsdShade)
    if shader is None:
        return _MaterialSpec()

    prim = shader.GetPrim()
    sid = str(shader.GetShaderId() or "")
    mdl_src = ""
    if prim.HasAttribute("info:mdl:sourceAsset"):
        mdl_src = _asset_to_str(prim.GetAttribute("info:mdl:sourceAsset").Get(), stage_dir, Ar) or ""
    if not mdl_src:
        try:
            sa = shader.GetSourceAsset("mdl") or shader.GetSourceAsset()
            mdl_src = _asset_to_str(sa, stage_dir, Ar) or ""
        except Exception:
            mdl_src = ""
    mdl_sub = ""
    if prim.HasAttribute("info:mdl:sourceAsset:subIdentifier"):
        mdl_sub = str(prim.GetAttribute("info:mdl:sourceAsset:subIdentifier").Get() or "")
    elif hasattr(shader, "GetSourceAssetSubIdentifier"):
        mdl_sub = str(shader.GetSourceAssetSubIdentifier("mdl") or shader.GetSourceAssetSubIdentifier() or "")

    inputs: dict[str, Any] = {inp.GetBaseName(): inp for inp in shader.GetInputs()}

    def _get(name: str, default: Any = None) -> Any:
        inp = inputs.get(name)
        if inp is None:
            return default
        val = inp.Get()
        return default if val is None else val

    # 1. UsdPreviewSurface
    if sid == "UsdPreviewSurface":
        spec = _MaterialSpec()
        diff_inp = inputs.get("diffuseColor")
        if diff_inp and _connected_source(diff_inp) is not None:
            t_src, _ = _connected_source(diff_inp)
            t_sh = UsdShade.Shader(t_src.GetPrim())
            file_inp = t_sh.GetInput("file")
            f_path = _asset_to_str(file_inp.Get() if file_inp else None, stage_dir, Ar)
            cs_inp = t_sh.GetInput("sourceColorSpace")
            cs = str(cs_inp.Get() or "auto").lower() if cs_inp else "auto"
            is_srgb = cs not in ("raw", "linear")
            tint = (1.0, 1.0, 1.0)
            sc_inp = t_sh.GetInput("scale")
            if sc_inp and sc_inp.Get() is not None:
                sv = sc_inp.Get()
                try:
                    tint = (float(sv[0]), float(sv[1]), float(sv[2]))
                except Exception:
                    s_val = _float_from_val(sv, 1.0)
                    tint = (s_val, s_val, s_val)
            spec.tb = tex_bank.add_color_texture(f_path, Ar, is_srgb=is_srgb, tint_rgb=tint, mips=4)
            spec.uv_primvar, spec.uv_scale, spec.uv_rotate_deg, spec.uv_translate = _trace_uv_chain(t_sh, UsdShade)
            if spec.tb >= 0:
                spec.base_rgba = (1.0, 1.0, 1.0, _float_from_val(_get("opacity"), 1.0))
            else:
                rgb = _vec3_from_val(_get("diffuseColor"), (0.5, 0.5, 0.5))
                spec.base_rgba = (rgb[0], rgb[1], rgb[2], _float_from_val(_get("opacity"), 1.0))
        else:
            rgb = _vec3_from_val(_get("diffuseColor"), (0.5, 0.5, 0.5))
            spec.base_rgba = (rgb[0], rgb[1], rgb[2], _float_from_val(_get("opacity"), 1.0))

        uv_set_from_diff = spec.tb >= 0

        rough_inp = inputs.get("roughness")
        if rough_inp and _connected_source(rough_inp) is not None:
            t_src, out_name = _connected_source(rough_inp)
            t_sh = UsdShade.Shader(t_src.GetPrim())
            f_path = _asset_to_str(t_sh.GetInput("file").Get() if t_sh.GetInput("file") else None, stage_dir, Ar)
            r_ch = _channel_from_output(out_name)
            spec.tr = tex_bank.add_scalar_channel_texture(
                f_path, Ar, channel=r_ch, scale=_tex_scalar_scale(t_sh, r_ch), tag="usd_rough"
            )
            if spec.tr >= 0:
                if not uv_set_from_diff:
                    spec.uv_primvar, spec.uv_scale, spec.uv_rotate_deg, spec.uv_translate = _trace_uv_chain(t_sh, UsdShade)
                    uv_set_from_diff = True
                spec.roughness = 1.0
            else:
                spec.roughness = _float_from_val(_get("roughness"), 0.5)
        else:
            spec.roughness = _float_from_val(_get("roughness"), 0.5)

        metal_inp = inputs.get("metallic")
        if metal_inp and _connected_source(metal_inp) is not None:
            t_src, out_name = _connected_source(metal_inp)
            t_sh = UsdShade.Shader(t_src.GetPrim())
            f_path = _asset_to_str(t_sh.GetInput("file").Get() if t_sh.GetInput("file") else None, stage_dir, Ar)
            m_ch = _channel_from_output(out_name)
            spec.tm = tex_bank.add_scalar_channel_texture(
                f_path, Ar, channel=m_ch, scale=_tex_scalar_scale(t_sh, m_ch), tag="usd_metal"
            )
            if spec.tm >= 0:
                if not uv_set_from_diff:
                    spec.uv_primvar, spec.uv_scale, spec.uv_rotate_deg, spec.uv_translate = _trace_uv_chain(t_sh, UsdShade)
                    uv_set_from_diff = True
                spec.metallic = 1.0
            else:
                spec.metallic = _float_from_val(_get("metallic"), 0.0)
        else:
            spec.metallic = _float_from_val(_get("metallic"), 0.0)

        norm_inp = inputs.get("normal")
        if norm_inp and _connected_source(norm_inp) is not None:
            t_src, _ = _connected_source(norm_inp)
            t_sh = UsdShade.Shader(t_src.GetPrim())
            f_path = _asset_to_str(t_sh.GetInput("file").Get() if t_sh.GetInput("file") else None, stage_dir, Ar)
            spec.tn = tex_bank.add_normal_texture(f_path, Ar, flip_v=flip_v)
            if spec.tn >= 0 and not uv_set_from_diff:
                spec.uv_primvar, spec.uv_scale, spec.uv_rotate_deg, spec.uv_translate = _trace_uv_chain(t_sh, UsdShade)
                uv_set_from_diff = True

        emis_inp = inputs.get("emissiveColor")
        if emis_inp and _connected_source(emis_inp) is not None:
            t_src, _ = _connected_source(emis_inp)
            t_sh = UsdShade.Shader(t_src.GetPrim())
            f_path = _asset_to_str(t_sh.GetInput("file").Get() if t_sh.GetInput("file") else None, stage_dir, Ar)
            cs_inp = t_sh.GetInput("sourceColorSpace")
            cs = str(cs_inp.Get() or "auto").lower() if cs_inp else "auto"
            is_srgb = cs not in ("raw", "linear")
            tint = (1.0, 1.0, 1.0)
            sc_inp = t_sh.GetInput("scale")
            if sc_inp and sc_inp.Get() is not None:
                sv = sc_inp.Get()
                try:
                    tint = (float(sv[0]), float(sv[1]), float(sv[2]))
                except Exception:
                    s_val = _float_from_val(sv, 1.0)
                    tint = (s_val, s_val, s_val)
            spec.te = tex_bank.add_color_texture(f_path, Ar, is_srgb=is_srgb, tint_rgb=tint, mips=1)
            if spec.te >= 0 and not uv_set_from_diff:
                spec.uv_primvar, spec.uv_scale, spec.uv_rotate_deg, spec.uv_translate = _trace_uv_chain(t_sh, UsdShade)
                uv_set_from_diff = True
            if spec.te < 0:
                spec.emissive = _vec3_from_val(_get("emissiveColor"), (0.0, 0.0, 0.0))
        else:
            spec.emissive = _vec3_from_val(_get("emissiveColor"), (0.0, 0.0, 0.0))

        if inputs.get("specularColor") and _get("specularColor") is not None:
            sc_v = _vec3_from_val(_get("specularColor"), (0.5, 0.5, 0.5))
            spec.specular = float(np.clip(sum(sc_v) / 3.0, 0.0, 1.0))
        else:
            spec.specular = _float_from_val(_get("specular"), 0.5)
        return spec

    # 2. gltf/pbr.mdl
    if "gltf" in mdl_src.lower() or "gltf" in mdl_sub.lower():
        spec = _MaterialSpec()
        bcf = _vec3_from_val(_get("base_color_factor"), (1.0, 1.0, 1.0))
        alpha = _float_from_val(_get("base_alpha"), 1.0)
        spec.base_rgba = (bcf[0], bcf[1], bcf[2], alpha)
        spec.roughness = _float_from_val(_get("roughness_factor"), 1.0)
        spec.metallic = _float_from_val(_get("metallic_factor"), 1.0)
        spec.specular = _float_from_val(_get("specular_factor"), 0.5)

        b_path = _asset_to_str(_get("base_color_texture"), stage_dir, Ar)
        if b_path:
            spec.tb = tex_bank.add_color_texture(b_path, Ar, is_srgb=True, tint_rgb=bcf, mips=4)

        orm_path = _asset_to_str(_get("metallic_roughness_texture"), stage_dir, Ar)
        if orm_path:
            # CRITICAL: glTF ORM packs G=Roughness, B=Metallic
            tr_idx, tm_idx = tex_bank.add_orm_split(
                orm_path, Ar, roughness_factor=spec.roughness, metallic_factor=spec.metallic
            )
            spec.tr = tr_idx
            spec.tm = tm_idx

        n_path = _asset_to_str(_get("normal_texture"), stage_dir, Ar)
        if n_path:
            spec.tn = tex_bank.add_normal_texture(n_path, Ar, flip_v=flip_v)

        e_factor = _vec3_from_val(_get("emissive_factor"), (0.0, 0.0, 0.0))
        e_str = _float_from_val(_get("emissive_strength"), 1.0)
        if e_str > 10.0:
            e_str = min(e_str / 10000.0, 2.0)
        e_path = _asset_to_str(_get("emissive_texture"), stage_dir, Ar)
        if e_path:
            spec.te = tex_bank.add_color_texture(e_path, Ar, is_srgb=True, tint_rgb=e_factor, brightness=e_str, mips=1)
        else:
            spec.emissive = (e_factor[0] * e_str, e_factor[1] * e_str, e_factor[2] * e_str)
        return spec

    # 3. OmniGlass.mdl
    if "omniglass" in mdl_src.lower() or "omniglass" in mdl_sub.lower():
        col = _vec3_from_val(_get("glass_color"), (0.2, 0.25, 0.28))
        return _MaterialSpec(base_rgba=(col[0], col[1], col[2], 0.35), roughness=0.05, metallic=0.0, specular=0.8)

    # 4. OmniPBR.mdl and local .mdl wrappers (e.g., Mahogany_Planks.mdl, Wood_Tiles_Fineline.mdl)
    mdl_defaults: dict[str, Any] = {}
    if mdl_src and os.path.isfile(mdl_src):
        mdl_defaults = parse_mdl_material_defaults(mdl_src)

    def _get_omni(name: str, fallback: Any = None) -> Any:
        val = _get(name, None)
        if val is not None:
            return val
        if name in mdl_defaults:
            return mdl_defaults[name]
        return fallback

    spec = _MaterialSpec()
    diff_c = _vec3_from_val(_get_omni("diffuse_color_constant"), (1.0, 1.0, 1.0))
    tint = _vec3_from_val(_get_omni("diffuse_tint"), (1.0, 1.0, 1.0))
    bright = _float_from_val(_get_omni("albedo_brightness"), 1.0)
    add = _float_from_val(_get_omni("albedo_add"), 0.0)
    desat = _float_from_val(_get_omni("albedo_desaturation"), 0.0)
    opacity = (
        _float_from_val(_get_omni("opacity_constant"), 1.0)
        if _bool_from_val(_get_omni("enable_opacity"), False)
        else 1.0
    )

    # Heuristic fallback for external cloud MDL presets (Aluminum_Anodized, Plastic_ABS, etc.)
    if not mdl_defaults and "omnipbr" not in mdl_src.lower() and "omnipbr" not in mdl_sub.lower():
        sub_l = (mdl_sub or mdl_src).lower()
        if "aluminum" in sub_l or "metal" in sub_l or "steel" in sub_l:
            diff_c = _vec3_from_val(_get("diffuse_color_constant"), (0.65, 0.67, 0.70))
            spec.metallic = _float_from_val(_get("metallic_constant"), 0.85)
            spec.roughness = _float_from_val(_get("reflection_roughness_constant"), 0.28)
        elif "plastic" in sub_l:
            diff_c = _vec3_from_val(_get("diffuse_color_constant"), (0.12, 0.12, 0.13))
            spec.roughness = _float_from_val(_get("reflection_roughness_constant"), 0.35)

    b_lin = tuple(
        float(np.clip(diff_c[i] * tint[i] * bright + add, 0.0, 1.0)) for i in range(3)
    )
    spec.base_rgba = (b_lin[0], b_lin[1], b_lin[2], opacity)
    spec.roughness = _float_from_val(_get_omni("reflection_roughness_constant"), spec.roughness)
    spec.metallic = _float_from_val(_get_omni("metallic_constant"), spec.metallic)
    spec.specular = _float_from_val(_get_omni("specular_level"), 0.5)

    diff_tex = _asset_to_str(_get_omni("diffuse_texture"), stage_dir, Ar)
    if diff_tex:
        spec.tb = tex_bank.add_color_texture(
            diff_tex, Ar, is_srgb=True, tint_rgb=tint, brightness=bright, add=add, desaturation=desat, mips=4
        )

    use_orm = _bool_from_val(_get_omni("enable_ORM_texture"), False)
    orm_tex = _asset_to_str(_get_omni("ORM_texture"), stage_dir, Ar) if use_orm else None
    if orm_tex:
        tr_idx, tm_idx = tex_bank.add_orm_split(orm_tex, Ar)
        spec.tr, spec.tm = tr_idx, tm_idx
    else:
        r_infl = _float_from_val(_get_omni("reflection_roughness_texture_influence"), 1.0)
        r_tex = _asset_to_str(
            _get_omni("reflection_roughness_texture") or _get_omni("reflectionroughness_texture"),
            stage_dir,
            Ar,
        )
        if r_tex and r_infl > 0.0:
            spec.tr = tex_bank.add_scalar_channel_texture(r_tex, Ar, channel=0, tag="omni_rough")

        m_infl = _float_from_val(_get_omni("metallic_texture_influence"), 1.0)
        m_tex = _asset_to_str(_get_omni("metallic_texture"), stage_dir, Ar)
        if m_tex and m_infl > 0.0:
            spec.tm = tex_bank.add_scalar_channel_texture(m_tex, Ar, channel=0, tag="omni_metal")

    n_tex = _asset_to_str(_get_omni("normalmap_texture"), stage_dir, Ar)
    if n_tex:
        spec.tn = tex_bank.add_normal_texture(n_tex, Ar, flip_v=flip_v)

    if _bool_from_val(_get_omni("enable_emission"), False):
        ec = _vec3_from_val(_get_omni("emissive_color"), (1.0, 1.0, 1.0))
        ei = _float_from_val(_get_omni("emissive_intensity"), 1.0)
        e_scale = ei if ei <= 10.0 else min(ei / 10000.0, 2.0)
        e_tex = _asset_to_str(_get_omni("emissive_color_texture") or _get_omni("emissive_mask_texture"), stage_dir, Ar)
        if e_tex:
            spec.te = tex_bank.add_color_texture(e_tex, Ar, is_srgb=True, tint_rgb=ec, brightness=e_scale, mips=1)
        else:
            spec.emissive = (ec[0] * e_scale, ec[1] * e_scale, ec[2] * e_scale)

    spec.uv_scale = _vec2_from_val(_get_omni("texture_scale"), (1.0, 1.0))
    spec.uv_rotate_deg = _float_from_val(_get_omni("texture_rotate"), 0.0)
    spec.uv_translate = _vec2_from_val(_get_omni("texture_translate"), (0.0, 0.0))
    return spec


# ---------------------------------------------------------------------------
# USD Light Extraction
# ---------------------------------------------------------------------------


def _light_attr(prim: Any, name: str, default: Any = None) -> Any:
    for attr_name in (f"inputs:{name}", name):
        if prim.HasAttribute(attr_name):
            val = prim.GetAttribute(attr_name).Get()
            if val is not None:
                return val
    return default


def _extract_lights(
    stage: Any,
    meters_per_unit: float,
    stage_dir: Path | None,
    Ar: Any,
    Usd: Any,
    UsdGeom: Any,
    UsdLux: Any,
    *,
    xform_cache: Any,
    light_scale: float | None = None,
    shadow_directional_from_rect: bool = False,
    notes: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[float]]:
    lights: list[dict[str, Any]] = []
    ambient = [0.0, 0.0, 0.0]
    has_dome = False
    has_dir = False

    traverse_pred = Usd.TraverseInstanceProxies() if hasattr(Usd, "TraverseInstanceProxies") else None
    prims_iter = stage.Traverse(traverse_pred) if traverse_pred is not None else stage.Traverse()
    for prim in prims_iter:
        tname = prim.GetTypeName()
        if "Light" not in tname:
            continue
        img = UsdGeom.Imageable(prim)
        if img and str(img.ComputeVisibility()) == str(UsdGeom.Tokens.invisible):
            continue

        gf_m = xform_cache.GetLocalToWorldTransform(prim)
        M_row = np.array([[gf_m[r][c] for c in range(4)] for r in range(4)], dtype=np.float64)
        if not np.isfinite(M_row).all():
            if notes is not None:
                notes.append(f"skipped light with non-finite transform: {prim.GetPath()}")
            continue
        A = M_row[:3, :3].T
        pos_w = (M_row[3, :3] * meters_per_unit).tolist()
        col = _vec3_from_val(_light_attr(prim, "color"), (1.0, 1.0, 1.0))
        intensity = _float_from_val(_light_attr(prim, "intensity"), 1.0)
        exposure = _float_from_val(_light_attr(prim, "exposure"), 0.0)
        eff = intensity * (2.0 ** exposure)
        if not math.isfinite(eff) or not all(math.isfinite(c) for c in col):
            if notes is not None:
                notes.append(f"skipped light with non-finite color/intensity: {prim.GetPath()}")
            continue

        if tname == "DomeLight" or (hasattr(UsdLux, "DomeLight") and prim.IsA(UsdLux.DomeLight)):
            has_dome = True
            if eff <= 0.0:
                continue
            tex_asset = _asset_to_str(_light_attr(prim, "texture:file"), stage_dir, Ar)
            dome_rgb: list[float] | None = None
            if tex_asset:
                dome_rgb = read_radiance_hdr_mean_linear(tex_asset)
                if dome_rgb is None:
                    raw_img_bytes: bytes | None = None
                    pkg = split_usdz_package_path(tex_asset)
                    if pkg is not None and os.path.isfile(pkg[0]):
                        try:
                            with zipfile.ZipFile(pkg[0], "r") as zf:
                                raw_img_bytes = zf.read(pkg[1])
                        except Exception:
                            raw_img_bytes = None
                    elif os.path.isfile(tex_asset):
                        try:
                            raw_img_bytes = Path(tex_asset).read_bytes()
                        except OSError:
                            raw_img_bytes = None
                    if raw_img_bytes is not None:
                        try:
                            img_u8 = load_image_from_bytes(raw_img_bytes, max_size=64)
                            dome_rgb = np.mean(srgb_u8_to_linear(img_u8), axis=(0, 1)).tolist()
                        except Exception:
                            dome_rgb = None
            if dome_rgb is not None:
                # Calibrate physical dome intensity (often 1000.0 in Isaac Sim) to DeferredPBRShader ambient
                scale = (eff / 1000.0) if eff > 20.0 else eff
                amb_cand = [float(np.clip(dome_rgb[i] * col[i] * scale * 0.90, 0.0, 0.75)) for i in range(3)]
            elif tex_asset:
                scale = (eff / 1000.0) if eff > 20.0 else eff
                amb_cand = [float(np.clip(col[i] * scale * 0.55, 0.0, 0.75)) for i in range(3)]
            else:
                scale = (eff / 1000.0) if eff > 20.0 else eff
                amb_cand = [float(np.clip(col[i] * scale, 0.0, 1.0)) for i in range(3)]
            ambient = [max(ambient[i], amb_cand[i]) for i in range(3)]
            continue

        # Local -Z light forward axis transformed to world
        dir_vec = A @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        dn = float(np.linalg.norm(dir_vec))
        dir_unit = (dir_vec / dn).tolist() if dn > 1e-12 else [0.0, 0.0, -1.0]

        if tname == "DistantLight" or (hasattr(UsdLux, "DistantLight") and prim.IsA(UsdLux.DistantLight)):
            has_dir = True
            if light_scale is not None:
                e_scale = eff * float(light_scale)
            else:
                e_scale = (eff / 1000.0) if eff > 20.0 else eff
            lights.append({
                "type": "RenderDirectionalLightComponent",
                "color": [float(col[i] * e_scale) for i in range(3)],
                "direction_world": [float(x) for x in dir_unit],
                "position_world": [float(x) for x in pos_w],
                "shadow": True,
                "shadow_half_size": 2.0,
            })
        elif tname in ("SphereLight", "DiskLight", "RectLight", "CylinderLight"):
            if light_scale is not None:
                e_scale = eff * float(light_scale)
            elif eff > 20.0:
                # Normalize physical nit/lumen USD lights into SAPIEN point-light radiant intensity
                sx = float(np.linalg.norm(A[:, 0]))
                sy = float(np.linalg.norm(A[:, 1]))
                if tname == "RectLight":
                    w = _float_from_val(_light_attr(prim, "width"), 1.0) * sx * meters_per_unit
                    h = _float_from_val(_light_attr(prim, "height"), 1.0) * sy * meters_per_unit
                    area = max(w * h, 0.05)
                else:
                    r = _float_from_val(_light_attr(prim, "radius"), 0.5) * max(sx, sy) * meters_per_unit
                    area = max(math.pi * r * r, 0.05)
                e_scale = float(np.clip(eff * area / 4500.0, 0.5, 10.0))
            else:
                e_scale = eff
            lights.append({
                "type": "RenderPointLightComponent",
                "color": [float(col[i] * e_scale) for i in range(3)],
                "direction_world": [float(x) for x in dir_unit],
                "position_world": [float(x) for x in pos_w],
                "shadow": False,
                "shadow_half_size": 0.0,
            })
            if shadow_directional_from_rect and tname == "RectLight" and not has_dir:
                has_dir = True
                lights.append({
                    "type": "RenderDirectionalLightComponent",
                    "color": [float(col[i] * min(e_scale * 0.45, 2.2)) for i in range(3)],
                    "direction_world": [float(x) for x in dir_unit],
                    "position_world": [float(x) for x in pos_w],
                    "shadow": True,
                    "shadow_half_size": 2.0,
                })

    if not lights and not has_dome:
        ambient = [0.45, 0.45, 0.45]
    return lights, ambient


# ---------------------------------------------------------------------------
# Mesh Extraction & Stage -> SceneSnapshot
# ---------------------------------------------------------------------------


def _bound_material_prim(prim: Any, UsdShade: Any) -> Any | None:
    try:
        mat, _rel = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if mat and mat.GetPrim().IsValid():
            return mat.GetPrim()
    except Exception:
        pass
    cur = prim
    stage = prim.GetStage()
    while cur and cur.IsValid() and cur.GetPath() != "/":
        rel = cur.GetRelationship("material:binding")
        if rel:
            targs = rel.GetTargets()
            if targs:
                cand = stage.GetPrimAtPath(targs[0])
                if cand and cand.IsValid():
                    return cand
        cur = cur.GetParent()
    return None


def _entity_root_for_mesh(mesh_prim: Any) -> tuple[str, str]:
    """Identify logical owning actor/link prim name and kind for a USD mesh."""
    parts = [p for p in str(mesh_prim.GetPath()).split("/") if p]
    kind = "actor"
    for idx, seg in enumerate(parts):
        if seg in ("visual", "visuals"):
            kind = "link" if any("robot" in s.lower() or "link" in s.lower() for s in parts[:idx]) else "actor"
            if idx >= 1:
                return "/" + "/".join(parts[:idx]), kind
    if len(parts) >= 2:
        return "/" + "/".join(parts[:-1]), kind
    return str(mesh_prim.GetPath()), kind


def export_usd_to_snapshot(
    usd_path_or_stage: str | Path | Any,
    *,
    near: float = 0.01,
    max_tex_size: int | None = 1024,
    flip_v: bool = True,
    entity_mode: str = "mesh",
    light_scale: float | None = None,
    shadow_directional_from_rect: bool = False,
    skip_transparent: bool = True,
    skip_path_substrings: tuple[str, ...] = (),
) -> SceneSnapshot:
    """Export an OpenUSD file path or live ``pxr.Usd.Stage`` to a ``SceneSnapshot``.

    Parameters
    ----------
    entity_mode:
        ``"mesh"`` creates one entity per visible renderable mesh (with proper SO(3) rigid
        pose ``R, t`` in ``poses()`` and non-uniform scale/shear baked into ``V``).
        ``"actor"`` groups sibling visual meshes under their logical actor/link prim.
        ``"world"`` bakes full world transforms into ``V`` with identity entity poses.
    """
    if entity_mode not in ("mesh", "actor", "world"):
        raise ValueError(f"Unsupported entity_mode={entity_mode!r}; expected 'mesh', 'actor', or 'world'")

    Ar, _Gf, _Sdf, Usd, UsdGeom, UsdLux, UsdShade = _require_pxr()
    SubsetCls = getattr(UsdGeom, "GeomSubset", None) or getattr(UsdGeom, "Subset", None)

    if isinstance(usd_path_or_stage, (str, Path)):
        usd_path = Path(usd_path_or_stage).resolve()
        if not usd_path.is_file():
            raise FileNotFoundError(f"USD stage file not found: {usd_path}")
        stage = Usd.Stage.Open(str(usd_path))
        stage_dir: Path | None = usd_path.parent
    else:
        stage = usd_path_or_stage
        root_layer = stage.GetRootLayer()
        rp = getattr(root_layer, "realPath", "") if root_layer else ""
        stage_dir = Path(rp).parent if rp else None

    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usd_path_or_stage!r}")

    mpu_raw = UsdGeom.GetStageMetersPerUnit(stage)
    meters_per_unit = 1.0 if mpu_raw is None else float(mpu_raw)
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0.0:
        raise ValueError(f"Invalid stage metersPerUnit: {meters_per_unit!r}")
    up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Z")
    notes: list[str] = [f"upAxis={up_axis}", f"metersPerUnit={meters_per_unit}"]

    tex_bank = _TextureBank(max_tex_size=max_tex_size, notes=notes)
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    mat_cache: dict[str, _MaterialSpec] = {}

    def _get_mat_spec(mat_prim: Any) -> _MaterialSpec:
        if mat_prim is None or not mat_prim.IsValid():
            return _MaterialSpec()
        key = str(mat_prim.GetPath())
        if key not in mat_cache:
            mat_cache[key] = _resolve_material(mat_prim, tex_bank, stage_dir, Ar, UsdShade, flip_v=flip_v)
        return mat_cache[key]

    try:
        # Collect visible, render-purpose meshes grouped by entity
        grouped: dict[str, list[tuple[Any, str]]] = {}
        entity_order: list[str] = []
        entity_kind: dict[str, str] = {}

        traverse_pred = Usd.TraverseInstanceProxies() if hasattr(Usd, "TraverseInstanceProxies") else None
        mesh_prims_iter = stage.Traverse(traverse_pred) if traverse_pred is not None else stage.Traverse()
        for prim in mesh_prims_iter:
            if not prim.IsA(UsdGeom.Mesh):
                continue
            path_str = str(prim.GetPath())
            if skip_path_substrings and any(sub in path_str for sub in skip_path_substrings):
                continue
            img = UsdGeom.Imageable(prim)
            if str(img.ComputeVisibility()) == str(UsdGeom.Tokens.invisible):
                continue
            purpose = str(img.ComputePurpose() or "default").lower()
            if purpose not in _SUPPORTED_PURPOSES:
                continue
            if entity_mode == "actor":
                ent_key, kind = _entity_root_for_mesh(prim)
            else:
                ent_key = path_str
                kind = "link" if "/robot" in path_str.lower() or "/link" in path_str.lower() else "actor"
            if ent_key not in grouped:
                grouped[ent_key] = []
                entity_order.append(ent_key)
                entity_kind[ent_key] = kind
            grouped[ent_key].append((prim, path_str))

        V_parts: list[np.ndarray] = []
        F_parts: list[np.ndarray] = []
        vobj_parts: list[np.ndarray] = []
        tobj_parts: list[np.ndarray] = []
        base_parts: list[np.ndarray] = []
        uv_parts: list[np.ndarray] = []
        cn_parts: list[np.ndarray] = []
        tb_parts: list[np.ndarray] = []
        tr_parts: list[np.ndarray] = []
        tm_parts: list[np.ndarray] = []
        tn_parts: list[np.ndarray] = []
        te_parts: list[np.ndarray] = []
        rough_parts: list[np.ndarray] = []
        metal_parts: list[np.ndarray] = []
        spec_parts: list[np.ndarray] = []
        emis_parts: list[np.ndarray] = []

        entities: list[dict[str, Any]] = []
        entity_poses: list[np.ndarray] = []
        nv_total = 0

        for ent_key in entity_order:
            mesh_items = grouped[ent_key]
            # Determine entity world rigid pose (R_ent, t_ent) in meters
            if entity_mode == "world":
                R_ent = np.eye(3, dtype=np.float64)
                t_ent = np.zeros(3, dtype=np.float64)
            else:
                rep_prim = stage.GetPrimAtPath(ent_key) if entity_mode == "actor" else mesh_items[0][0]
                if rep_prim is None or not rep_prim.IsValid():
                    rep_prim = mesh_items[0][0]
                gf_ent = xform_cache.GetLocalToWorldTransform(rep_prim)
                M_ent_row = np.array([[gf_ent[r][c] for c in range(4)] for r in range(4)], dtype=np.float64)
                if not np.isfinite(M_ent_row).all():
                    notes.append(f"skipped entity with non-finite transform: {ent_key}")
                    continue
                R_ent, _ = decompose_rigid_and_scale(M_ent_row[:3, :3].T * meters_per_unit)
                t_ent = M_ent_row[3, :3] * meters_per_unit
                if not (np.isfinite(R_ent).all() and np.isfinite(t_ent).all()):
                    notes.append(f"skipped entity with non-finite decomposed pose: {ent_key}")
                    continue

            ent_idx = len(entities)
            ent_tris = 0

            for prim, path_str in mesh_items:
                mesh = UsdGeom.Mesh(prim)
                pts_raw = mesh.GetPointsAttr().Get()
                fvc_raw = mesh.GetFaceVertexCountsAttr().Get()
                fvi_raw = mesh.GetFaceVertexIndicesAttr().Get()
                if pts_raw is None or fvc_raw is None or fvi_raw is None or len(pts_raw) == 0 or len(fvi_raw) == 0:
                    continue

                pts = np.asarray(pts_raw, dtype=np.float64)
                if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
                    notes.append(f"skipped mesh with non-finite points: {path_str}")
                    continue
                fvc = np.asarray(fvc_raw, dtype=np.int64)
                fvi = np.asarray(fvi_raw, dtype=np.int64)
                n_verts = int(len(pts))
                n_faces = int(len(fvc))
                n_fv = int(len(fvi))

                gf_m = xform_cache.GetLocalToWorldTransform(prim)
                M_row = np.array([[gf_m[r][c] for c in range(4)] for r in range(4)], dtype=np.float64)
                if not np.isfinite(M_row).all():
                    notes.append(f"skipped mesh with non-finite transform: {path_str}")
                    continue
                A_world_m = M_row[:3, :3].T * meters_per_unit
                t_world_m = M_row[3, :3] * meters_per_unit

                # Transform mesh points into entity-local frame: p_ent = R_ent^T @ (p_world - t_ent)
                L_ent = R_ent.T @ A_world_m
                t_loc = R_ent.T @ (t_world_m - t_ent)
                verts_local = (pts @ L_ent.T + t_loc).astype(np.float32)
                if not np.isfinite(verts_local).all():
                    notes.append(f"skipped mesh with non-finite transformed vertices: {path_str}")
                    continue

                orient = str(mesh.GetOrientationAttr().Get() or "rightHanded")
                flip_winding = (orient == "leftHanded") ^ is_negative_determinant(L_ent)

                hole_attr = mesh.GetHoleIndicesAttr() if hasattr(mesh, "GetHoleIndicesAttr") else None
                hole_indices = hole_attr.Get() if hole_attr is not None else None
                tri_f, orig_face_idx, tri_fv_slots = fan_triangulate(
                    fvc,
                    fvi,
                    flip_winding=flip_winding,
                    points=pts,
                    hole_indices=hole_indices,
                )
                if len(tri_f) > 0:
                    valid_tri = (tri_f >= 0).all(axis=1) & (tri_f < n_verts).all(axis=1)
                    if not valid_tri.all():
                        notes.append(f"filtered {int((~valid_tri).sum())} out-of-range triangles on {path_str}")
                        tri_f = np.ascontiguousarray(tri_f[valid_tri], dtype=np.int32)
                        orig_face_idx = np.ascontiguousarray(orig_face_idx[valid_tri], dtype=np.int64)
                        tri_fv_slots = np.ascontiguousarray(tri_fv_slots[valid_tri], dtype=np.int64)
                n_tri = int(len(tri_f))
                if n_tri == 0:
                    continue

                # Material binding: mesh default + per-face GeomSubset overrides
                default_mat_prim = _bound_material_prim(prim, UsdShade)
                default_spec = _get_mat_spec(default_mat_prim)

                face_specs: list[_MaterialSpec] = [default_spec] * n_faces
                face_bound_by_subset = [False] * n_faces
                has_subsets = False
                if SubsetCls is not None:
                    try:
                        subsets = SubsetCls.GetAllGeomSubsets(mesh)
                    except Exception:
                        subsets = []
                    for sub in subsets:
                        elem_attr = sub.GetElementTypeAttr() if hasattr(sub, "GetElementTypeAttr") else None
                        elem_type = str(elem_attr.Get() if elem_attr else "face") or "face"
                        if elem_type != "face":
                            continue
                        fam = str(sub.GetFamilyNameAttr().Get() or "")
                        if fam and fam != "materialBind":
                            continue
                        sub_idx_raw = sub.GetIndicesAttr().Get()
                        if sub_idx_raw is None or len(sub_idx_raw) == 0:
                            continue
                        sub_mat_prim = _bound_material_prim(sub.GetPrim(), UsdShade)
                        if sub_mat_prim is None:
                            continue
                        if default_mat_prim is not None and str(sub_mat_prim.GetPath()) == str(default_mat_prim.GetPath()):
                            continue
                        sub_spec = _get_mat_spec(sub_mat_prim)
                        has_subsets = True
                        for fi in np.asarray(sub_idx_raw, dtype=np.int64):
                            if 0 <= fi < n_faces:
                                face_specs[int(fi)] = sub_spec
                                face_bound_by_subset[int(fi)] = True

                # displayColor fallback for faces with neither mesh-level nor subset material binding
                pva = UsdGeom.PrimvarsAPI(prim)
                def _get_primvar(pv_name: str) -> Any:
                    if hasattr(pva, "FindPrimvarWithInheritance"):
                        pv = pva.FindPrimvarWithInheritance(pv_name)
                        if pv and pv.HasAuthoredValue():
                            return pv
                    return pva.GetPrimvar(pv_name)

                if default_mat_prim is None:
                    dc_pv = _get_primvar("displayColor")
                    if dc_pv and dc_pv.HasAuthoredValue():
                        dc_vals = dc_pv.Get()
                        if dc_vals is not None and len(dc_vals) > 0:
                            dc_arr = np.asarray(dc_vals, dtype=np.float32)
                            dc_cn = gather_triangle_attribute(
                                dc_arr,
                                str(dc_pv.GetInterpolation()),
                                tri_f,
                                orig_face_idx,
                                tri_fv_slots,
                                num_vertices=n_verts,
                                num_faces=n_faces,
                                num_face_verts=n_fv,
                                indices=np.asarray(dc_pv.GetIndices(), dtype=np.int64) if dc_pv.IsIndexed() else None,
                            )
                            if dc_cn is not None:
                                default_base_per_tri = np.concatenate(
                                    (dc_cn.mean(axis=1), np.ones((n_tri, 1), dtype=np.float32)), axis=1
                                )
                            else:
                                default_base_per_tri = None
                        else:
                            default_base_per_tri = None
                    else:
                        default_base_per_tri = None
                else:
                    default_base_per_tri = None

                # Build per-triangle material arrays (fast path when uniform across mesh)
                tri_specs: list[_MaterialSpec] = []
                if not has_subsets:
                    if default_base_per_tri is not None:
                        tri_base = default_base_per_tri
                    else:
                        tri_base = np.repeat(np.array([default_spec.base_rgba], dtype=np.float32), n_tri, axis=0)
                    tri_tb = np.full(n_tri, default_spec.tb, dtype=np.int16)
                    tri_tr = np.full(n_tri, default_spec.tr, dtype=np.int16)
                    tri_tm = np.full(n_tri, default_spec.tm, dtype=np.int16)
                    tri_tn = np.full(n_tri, default_spec.tn, dtype=np.int16)
                    tri_te = np.full(n_tri, default_spec.te, dtype=np.int16)
                    tri_rough = np.full(n_tri, default_spec.roughness, dtype=np.float32)
                    tri_metal = np.full(n_tri, default_spec.metallic, dtype=np.float32)
                    tri_spec = np.full(n_tri, default_spec.specular, dtype=np.float32)
                    tri_emis = np.repeat(np.array([default_spec.emissive], dtype=np.float32), n_tri, axis=0)
                    primary_spec = default_spec
                else:
                    orig_f_list = orig_face_idx.tolist()
                    tri_specs = [face_specs[int(fi)] for fi in orig_f_list]
                    tri_base = np.asarray([s.base_rgba for s in tri_specs], dtype=np.float32)
                    if default_base_per_tri is not None:
                        unbound_mask = np.asarray([not face_bound_by_subset[int(fi)] for fi in orig_f_list], dtype=bool)
                        if unbound_mask.any():
                            tri_base[unbound_mask] = default_base_per_tri[unbound_mask]
                    tri_tb = np.asarray([s.tb for s in tri_specs], dtype=np.int16)
                    tri_tr = np.asarray([s.tr for s in tri_specs], dtype=np.int16)
                    tri_tm = np.asarray([s.tm for s in tri_specs], dtype=np.int16)
                    tri_tn = np.asarray([s.tn for s in tri_specs], dtype=np.int16)
                    tri_te = np.asarray([s.te for s in tri_specs], dtype=np.int16)
                    tri_rough = np.asarray([s.roughness for s in tri_specs], dtype=np.float32)
                    tri_metal = np.asarray([s.metallic for s in tri_specs], dtype=np.float32)
                    tri_spec = np.asarray([s.specular for s in tri_specs], dtype=np.float32)
                    tri_emis = np.asarray([s.emissive for s in tri_specs], dtype=np.float32)
                    primary_spec = next((s for s in tri_specs if s.tb >= 0 or s.uv_primvar != "st"), default_spec)

                # Filter out transparent triangles per-face so mixed opaque+glass subsets never leak glass tris
                if skip_transparent:
                    opaque_mask = tri_base[:, 3] >= 0.5
                    if not opaque_mask.any():
                        notes.append(f"skipped transparent mesh: {path_str}")
                        continue
                    if not opaque_mask.all():
                        notes.append(f"filtered {int((~opaque_mask).sum())} transparent triangles on {path_str}")
                        tri_f = np.ascontiguousarray(tri_f[opaque_mask], dtype=np.int32)
                        orig_face_idx = np.ascontiguousarray(orig_face_idx[opaque_mask], dtype=np.int64)
                        tri_fv_slots = np.ascontiguousarray(tri_fv_slots[opaque_mask], dtype=np.int64)
                        tri_base = np.ascontiguousarray(tri_base[opaque_mask], dtype=np.float32)
                        tri_tb = np.ascontiguousarray(tri_tb[opaque_mask], dtype=np.int16)
                        tri_tr = np.ascontiguousarray(tri_tr[opaque_mask], dtype=np.int16)
                        tri_tm = np.ascontiguousarray(tri_tm[opaque_mask], dtype=np.int16)
                        tri_tn = np.ascontiguousarray(tri_tn[opaque_mask], dtype=np.int16)
                        tri_te = np.ascontiguousarray(tri_te[opaque_mask], dtype=np.int16)
                        tri_rough = np.ascontiguousarray(tri_rough[opaque_mask], dtype=np.float32)
                        tri_metal = np.ascontiguousarray(tri_metal[opaque_mask], dtype=np.float32)
                        tri_spec = np.ascontiguousarray(tri_spec[opaque_mask], dtype=np.float32)
                        tri_emis = np.ascontiguousarray(tri_emis[opaque_mask], dtype=np.float32)
                        if has_subsets:
                            tri_specs = [s for s, keep in zip(tri_specs, opaque_mask.tolist()) if keep]
                            primary_spec = next((s for s in tri_specs if s.tb >= 0 or s.uv_primvar != "st"), default_spec)
                        n_tri = int(len(tri_f))

                # UV primvar lookup (prefers each material's requested varname, then 'st', 'uv', 'st0', 'UVMap')
                def _gather_uv_for_name(uv_name: str) -> np.ndarray | None:
                    uv_pv = _get_primvar(uv_name)
                    if not uv_pv or not uv_pv.HasAuthoredValue():
                        return None
                    uv_raw = uv_pv.Get()
                    if uv_raw is None or len(uv_raw) == 0:
                        return None
                    uv_idx = np.asarray(uv_pv.GetIndices(), dtype=np.int64) if uv_pv.IsIndexed() else None
                    return gather_triangle_attribute(
                        np.asarray(uv_raw, dtype=np.float32)[..., :2],
                        str(uv_pv.GetInterpolation()),
                        tri_f,
                        orig_face_idx,
                        tri_fv_slots,
                        num_vertices=n_verts,
                        num_faces=n_faces,
                        num_face_verts=n_fv,
                        indices=uv_idx,
                    )

                uv_cache_raw: dict[str, np.ndarray] = {}

                def _resolve_raw_uv(preferred: str) -> np.ndarray | None:
                    for cand in (preferred, "st", "uv", "st0", "UVMap"):
                        if not cand:
                            continue
                        if cand in uv_cache_raw:
                            return uv_cache_raw[cand]
                        g = _gather_uv_for_name(cand)
                        if g is not None:
                            uv_cache_raw[cand] = g
                            return g
                    return None

                tri_uv = np.zeros((n_tri, 3, 2), dtype=np.float32)
                if not has_subsets:
                    raw_uv = _resolve_raw_uv(primary_spec.uv_primvar)
                    if raw_uv is not None:
                        tri_uv = apply_uv_transform(
                            raw_uv,
                            scale=primary_spec.uv_scale,
                            rotate_deg=primary_spec.uv_rotate_deg,
                            translate=primary_spec.uv_translate,
                            flip_v=flip_v,
                        )
                else:
                    uv_groups: dict[tuple[Any, ...], list[int]] = {}
                    for t_i, s in enumerate(tri_specs):
                        uk = (s.uv_primvar, s.uv_scale, s.uv_rotate_deg, s.uv_translate)
                        uv_groups.setdefault(uk, []).append(t_i)
                    for (pv_name, sc_uv, rot_uv, tr_uv), t_idxs in uv_groups.items():
                        raw_uv = _resolve_raw_uv(pv_name)
                        if raw_uv is not None:
                            idx_np = np.asarray(t_idxs, dtype=np.int64)
                            tri_uv[idx_np] = apply_uv_transform(
                                raw_uv[idx_np],
                                scale=sc_uv,
                                rotate_deg=rot_uv,
                                translate=tr_uv,
                                flip_v=flip_v,
                            )

                # Normals (primvars:normals or Mesh.normals, transformed via inverse-transpose of L_ent)
                nrm_raw = None
                nrm_interp = None
                nrm_idx = None
                nrm_pv = _get_primvar("normals")
                if nrm_pv and nrm_pv.HasAuthoredValue():
                    nrm_raw = nrm_pv.Get()
                    nrm_interp = str(nrm_pv.GetInterpolation())
                    nrm_idx = np.asarray(nrm_pv.GetIndices(), dtype=np.int64) if nrm_pv.IsIndexed() else None
                else:
                    nrm_attr = mesh.GetNormalsAttr()
                    if nrm_attr and nrm_attr.HasAuthoredValue():
                        nrm_raw = nrm_attr.Get()
                        nrm_interp = str(mesh.GetNormalsInterpolation())

                tri_cn = compute_corner_normals(
                    verts_local,
                    tri_f,
                    authored_normals=np.asarray(nrm_raw, dtype=np.float32) if nrm_raw is not None else None,
                    authored_interp=nrm_interp,
                    authored_indices=nrm_idx,
                    orig_face_idx=orig_face_idx,
                    tri_fv_slots=tri_fv_slots,
                    normal_linear_3x3=L_ent,
                    num_vertices=n_verts,
                    num_faces=n_faces,
                    num_face_verts=n_fv,
                )

                # Emit back-facing copy if mesh is marked doubleSided=True
                if bool(mesh.GetDoubleSidedAttr().Get()):
                    tri_f_back = tri_f[:, [0, 2, 1]]
                    tri_uv_back = tri_uv[:, [0, 2, 1], :]
                    tri_cn_back = -tri_cn[:, [0, 2, 1], :]
                    tri_f = np.concatenate((tri_f, tri_f_back), axis=0)
                    tri_uv = np.concatenate((tri_uv, tri_uv_back), axis=0)
                    tri_cn = np.concatenate((tri_cn, tri_cn_back), axis=0)
                    tri_base = np.concatenate((tri_base, tri_base), axis=0)
                    tri_tb = np.concatenate((tri_tb, tri_tb), axis=0)
                    tri_tr = np.concatenate((tri_tr, tri_tr), axis=0)
                    tri_tm = np.concatenate((tri_tm, tri_tm), axis=0)
                    tri_tn = np.concatenate((tri_tn, tri_tn), axis=0)
                    tri_te = np.concatenate((tri_te, tri_te), axis=0)
                    tri_rough = np.concatenate((tri_rough, tri_rough), axis=0)
                    tri_metal = np.concatenate((tri_metal, tri_metal), axis=0)
                    tri_spec = np.concatenate((tri_spec, tri_spec), axis=0)
                    tri_emis = np.concatenate((tri_emis, tri_emis), axis=0)
                    n_tri *= 2

                V_parts.append(verts_local)
                F_parts.append(tri_f + nv_total)
                nv_total += n_verts
                vobj_parts.append(np.full(n_verts, ent_idx, dtype=np.int32))
                tobj_parts.append(np.full(n_tri, ent_idx, dtype=np.int32))
                base_parts.append(tri_base)
                uv_parts.append(tri_uv)
                cn_parts.append(tri_cn)
                tb_parts.append(tri_tb)
                tr_parts.append(tri_tr)
                tm_parts.append(tri_tm)
                tn_parts.append(tri_tn)
                te_parts.append(tri_te)
                rough_parts.append(tri_rough)
                metal_parts.append(tri_metal)
                spec_parts.append(tri_spec)
                emis_parts.append(tri_emis)
                ent_tris += n_tri

            if ent_tris > 0:
                entities.append({
                    "name": ent_key,
                    "kind": entity_kind[ent_key],
                    "sim_id": ent_idx,
                    "tris": int(ent_tris),
                    "vis_types": ["UsdGeomMesh"],
                })
                q_wxyz = rotation_matrix_to_quat_wxyz(R_ent)
                entity_poses.append(np.concatenate((t_ent, q_wxyz)).astype(np.float64))

        if entities:
            V_all = np.ascontiguousarray(np.concatenate(V_parts, axis=0), dtype=np.float32)
            F_all = np.ascontiguousarray(np.concatenate(F_parts, axis=0), dtype=np.int32)
            vobj_all = np.ascontiguousarray(np.concatenate(vobj_parts, axis=0), dtype=np.int32)
            tobj_all = np.ascontiguousarray(np.concatenate(tobj_parts, axis=0), dtype=np.int32)
            base_all = np.ascontiguousarray(np.concatenate(base_parts, axis=0), dtype=np.float32)
            uv_all = np.ascontiguousarray(np.concatenate(uv_parts, axis=0), dtype=np.float32)
            cn_all = np.ascontiguousarray(np.concatenate(cn_parts, axis=0), dtype=np.float32)
            tb_all = np.ascontiguousarray(np.concatenate(tb_parts, axis=0), dtype=np.int16)
            tr_all = np.ascontiguousarray(np.concatenate(tr_parts, axis=0), dtype=np.int16)
            tm_all = np.ascontiguousarray(np.concatenate(tm_parts, axis=0), dtype=np.int16)
            tn_all = np.ascontiguousarray(np.concatenate(tn_parts, axis=0), dtype=np.int16)
            te_all = np.ascontiguousarray(np.concatenate(te_parts, axis=0), dtype=np.int16)
            rough_all = np.ascontiguousarray(np.concatenate(rough_parts, axis=0), dtype=np.float32)
            metal_all = np.ascontiguousarray(np.concatenate(metal_parts, axis=0), dtype=np.float32)
            spec_all = np.ascontiguousarray(np.concatenate(spec_parts, axis=0), dtype=np.float32)
            emis_all = np.ascontiguousarray(np.concatenate(emis_parts, axis=0), dtype=np.float32)
            poses_arr = np.ascontiguousarray(np.stack(entity_poses, axis=0), dtype=np.float64)
        else:
            V_all = np.zeros((0, 3), dtype=np.float32)
            F_all = np.zeros((0, 3), dtype=np.int32)
            vobj_all = np.zeros((0,), dtype=np.int32)
            tobj_all = np.zeros((0,), dtype=np.int32)
            base_all = np.zeros((0, 4), dtype=np.float32)
            uv_all = np.zeros((0, 3, 2), dtype=np.float32)
            cn_all = np.zeros((0, 3, 3), dtype=np.float32)
            tb_all = np.zeros((0,), dtype=np.int16)
            tr_all = np.zeros((0,), dtype=np.int16)
            tm_all = np.zeros((0,), dtype=np.int16)
            tn_all = np.zeros((0,), dtype=np.int16)
            te_all = np.zeros((0,), dtype=np.int16)
            rough_all = np.zeros((0,), dtype=np.float32)
            metal_all = np.zeros((0,), dtype=np.float32)
            spec_all = np.zeros((0,), dtype=np.float32)
            emis_all = np.zeros((0, 3), dtype=np.float32)
            poses_arr = np.zeros((0, 7), dtype=np.float64)

        lights, ambient = _extract_lights(
            stage,
            meters_per_unit,
            stage_dir,
            Ar,
            Usd,
            UsdGeom,
            UsdLux,
            xform_cache=xform_cache,
            light_scale=light_scale,
            shadow_directional_from_rect=shadow_directional_from_rect,
            notes=notes,
        )

        snapshot = SceneSnapshot(
            entities=entities,
            V=V_all,
            F=F_all,
            vobj=vobj_all,
            tri_obj=tobj_all,
            base=base_all,
            uv=uv_all,
            cn=cn_all,
            tb=tb_all,
            tr=tr_all,
            tm=tm_all,
            tn=tn_all,
            te=te_all,
            rough=rough_all,
            metal=metal_all,
            spec=spec_all,
            emis=emis_all,
            textures=tex_bank.textures,
            lights=lights,
            ambient=ambient,
            near=float(near),
            notes=notes,
            pose_provider=lambda p=poses_arr: p,
        )
        snapshot.validate()
        return snapshot
    finally:
        tex_bank.close()


# ---------------------------------------------------------------------------
# Pack / SceneCache Export & Camera Helpers
# ---------------------------------------------------------------------------


def select_camera_intrinsics(cam_entry: dict[str, Any], prefer: str = "auto") -> np.ndarray:
    """Select 3x3 pinhole intrinsics from a ``cameras.json`` entry.

    In Isaac Sim 5.1 ``isaac_bench.py`` snapshots, ``K_cfg`` (and
    ``frame_last_vision_*_intrinsic_matrix.npy``) match the actual square-pixel
    projection rendered by RTX, whereas ``K_cam`` on ``cam_head`` can have a
    non-square ``fy`` from USD sensor aperture defaults.
    """
    key = ("K_cfg" if "K_cfg" in cam_entry else "K_cam") if prefer == "auto" else prefer
    if key not in ("K_cfg", "K_cam") or key not in cam_entry:
        raise ValueError(f"Camera lacks requested intrinsics {key!r}")
    K = np.asarray(cam_entry[key], dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError(f"{key} must be a finite 3x3 matrix with positive focal lengths")
    return K


def select_camera_extrinsics_cv(cam_entry: dict[str, Any]) -> np.ndarray:
    """Return the OpenCV camera-to-world matrix in metres (+X right, +Y down, +Z forward)."""
    key = "Twc_ros" if "Twc_ros" in cam_entry else "Twc_usd"
    T = np.asarray(cam_entry.get(key), dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(f"{key} must be a finite 4x4 camera-to-world matrix")
    return T if key == "Twc_ros" else T @ GL_TO_CV


def validate_pack_name(name: str) -> None:
    """Keep each task, episode and camera identifier inside its output directory."""
    if not name or name in (".", "..") or any(c in name for c in ("/", "\\", ":", "\x00")):
        raise ValueError(f"Invalid pack name {name!r}")


def load_cameras(path: Path) -> dict[str, dict[str, Any]]:
    """Read a nonempty camera map and validate file names and image dimensions."""
    cams = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cams, dict) or not cams:
        raise ValueError(f"Expected a nonempty camera map in {path}")
    for name, entry in cams.items():
        validate_pack_name(name)
        res = entry.get("resolution", [320, 240]) if isinstance(entry, dict) else None
        if not isinstance(res, list) or len(res) != 2 or not all(type(n) is int and n > 0 for n in res):
            raise ValueError(f"Invalid camera resolution for {name!r} in {path}")
    return cams


def write_episode_pack(
    snapshot: SceneSnapshot,
    out_dir: str | Path,
    *,
    task: str = "usd_scene",
    name: str = "ep0",
    cam_name: str = "cam_head",
    width: int = 320,
    height: int = 240,
    K: np.ndarray | None = None,
    cam2world_cv: np.ndarray | None = None,
    use_scene_cache: bool = False,
) -> tuple[Path, Path, str]:
    """Write a ``SceneSnapshot`` into a ``SapienEpisode`` + ``DeferredPBRShader`` pack."""
    for identifier in (task, name, cam_name):
        validate_pack_name(identifier)
    snapshot.validate()
    if K is None:
        K = np.array([[float(width), 0.0, width * 0.5], [0.0, float(width), height * 0.5], [0.0, 0.0, 1.0]], np.float64)
    if cam2world_cv is None:
        cam2world_cv = np.eye(4, dtype=np.float64)

    out_root = Path(out_dir)
    if use_scene_cache:
        cache = SceneCache(out_root)
        pairs, scenes, ep_id, _key, _hit = cache.get_or_write(
            snapshot,
            task=task,
            name=name,
            cam_name=cam_name,
            width=int(width),
            height=int(height),
            K=np.asarray(K, dtype=np.float64),
            cam2world_cv=np.asarray(cam2world_cv, dtype=np.float64),
            include_lit=True,
        )
        return pairs, scenes, ep_id

    pairs = out_root / "pairs"
    scenes = out_root / "scenes"
    ep_id = f"{task}/{name}"
    ep_dir = pairs / ep_id
    sc_dir = scenes / task
    ep_dir.mkdir(parents=True, exist_ok=True)
    sc_dir.mkdir(parents=True, exist_ok=True)

    pid_tid = f"{os.getpid()}_{threading.get_ident()}"

    def _atomic_savez(dest: Path, **arrays: Any) -> None:
        tmp = dest.with_name(f".{dest.stem}_{pid_tid}.npz")
        try:
            np.savez(tmp, **arrays)
            os.replace(tmp, dest)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    def _atomic_save_npy(dest: Path, arr: np.ndarray) -> None:
        tmp = dest.with_name(f".{dest.stem}_{pid_tid}.npy")
        try:
            np.save(tmp, arr)
            os.replace(tmp, dest)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    def _atomic_write_text(dest: Path, text: str) -> None:
        tmp = dest.with_name(f".{dest.name}.{pid_tid}.tmp")
        try:
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, dest)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    _atomic_savez(
        ep_dir / "pack.npz",
        V=snapshot.V.astype(np.float32, copy=False),
        F=snapshot.F.astype(np.int32, copy=False),
        vobj=snapshot.vobj.astype(np.int32, copy=False),
        tri_obj=snapshot.tri_obj.astype(np.int32, copy=False),
        tri_albedo=snapshot.base[:, :3].astype(np.float32, copy=False),
        obj_inst=np.arange(len(snapshot.entities), dtype=np.int32),
        near=np.float64(snapshot.near),
    )
    _atomic_save_npy(ep_dir / "ent_pose.npy", snapshot.poses()[None].astype(np.float32))

    tex_dict = {f"tex_{i}": img for i, (img, _fn, _srgb, _mips) in enumerate(snapshot.textures)}
    _atomic_savez(sc_dir / "template.npz", base=snapshot.base, uv=snapshot.uv, tb=snapshot.tb, **tex_dict)
    _atomic_savez(
        sc_dir / "lit_extra.npz",
        cn=snapshot.cn,
        tr=snapshot.tr,
        tm=snapshot.tm,
        tn=snapshot.tn,
        te=snapshot.te,
        rough=snapshot.rough,
        metal=snapshot.metal,
        spec=snapshot.spec,
        emis=snapshot.emis,
    )
    tri0 = np.cumsum([0] + [int(e["tris"]) for e in snapshot.entities])[:-1]
    tmpl = {
        "task": task,
        "entities": [
            {"name": e["name"], "tris": int(e["tris"]), "tri0": int(t0)}
            for e, t0 in zip(snapshot.entities, tri0)
        ],
        "textures": [
            {"srgb": bool(srgb), "mips": int(mips), "file": fn, "shape": list(img.shape)}
            for img, fn, srgb, mips in snapshot.textures
        ],
    }
    _atomic_write_text(sc_dir / "template.json", json.dumps(tmpl))
    _atomic_write_text(
        sc_dir / "lights.json",
        json.dumps({"lights": snapshot.lights, "ambient": snapshot.ambient}),
    )

    K_arr = np.asarray(K, dtype=np.float64)
    c2w_gl = np.asarray(cam2world_cv, dtype=np.float64) @ GL_TO_CV
    meta = {
        "format": "bench_pairs-maniskill3-1",
        "task": task,
        "name": name,
        "num_frames": 1,
        "entities": snapshot.entities,
        "cam": {"name": cam_name, "width": int(width), "height": int(height), "K": K_arr.tolist(), "near": snapshot.near},
        "frames": [{"cam2world_gl": c2w_gl.tolist(), "K": K_arr.tolist()}],
        "tris": int(len(snapshot.F)),
        "verts": int(len(snapshot.V)),
        "notes": snapshot.notes,
    }
    _atomic_write_text(ep_dir / "meta.json", json.dumps(meta))
    return pairs, scenes, ep_id


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export OpenUSD stage to Ascend SceneSnapshot / SceneCache pack")
    parser.add_argument("--usd", required=True, help="Path to .usd/.usda/.usdc/.usdz stage file")
    parser.add_argument("--out-pack-dir", required=True, help="Output pack root directory (writes pairs/ & scenes/)")
    parser.add_argument("--cameras-json", default=None, help="Optional cameras.json from Isaac Sim snapshot")
    parser.add_argument("--camera-name", default=None, help="Primary camera key in cameras.json (defaults to cam_head or the first entry)")
    parser.add_argument("--intrinsics-source", choices=("auto", "K_cfg", "K_cam"), default="auto")
    parser.add_argument("--task", default="stack_bowls")
    parser.add_argument("--episode", default="ep0")
    parser.add_argument("--near", type=float, default=0.01)
    parser.add_argument("--max-tex-size", type=int, default=1024, help="Downsample textures above this side (0=native)")
    parser.add_argument("--entity-mode", choices=("mesh", "actor", "world"), default="mesh")
    parser.add_argument("--no-v-flip", action="store_true", help="Disable OpenGL/USD v -> 1 - v flip")
    parser.add_argument("--light-scale", type=float, default=None)
    parser.add_argument("--shadow-dir-from-rect", action="store_true", help="Synthesize shadow-casting directional light from RectLight")
    parser.add_argument("--keep-transparent", action="store_true", help="Keep OmniGlass / low-opacity meshes in opaque rasterizer")
    parser.add_argument("--scene-cache", action="store_true", help="Nest under content-addressed SceneCache hash")
    args = parser.parse_args(argv)

    max_tex = None if args.max_tex_size <= 0 else int(args.max_tex_size)
    snapshot = export_usd_to_snapshot(
        args.usd,
        near=args.near,
        max_tex_size=max_tex,
        flip_v=not args.no_v_flip,
        entity_mode=args.entity_mode,
        light_scale=args.light_scale,
        shadow_directional_from_rect=args.shadow_dir_from_rect,
        skip_transparent=not args.keep_transparent,
    )

    cam_name = args.camera_name or "cam_head"
    width, height = 320, 240
    K = None
    twc = None
    cams_copied: dict[str, Any] = {}
    if args.cameras_json:
        cams_copied = load_cameras(Path(args.cameras_json))
        if args.camera_name is None and cam_name not in cams_copied:
            cam_name = next(iter(cams_copied))
        if cam_name not in cams_copied:
            raise ValueError(f"Unknown camera {cam_name!r} in {args.cameras_json}")
        c = cams_copied[cam_name]
        width, height = c.get("resolution", [320, 240])
        K = select_camera_intrinsics(c, prefer=args.intrinsics_source)
        twc = select_camera_extrinsics_cv(c)
        clip = c.get("clipping_range")
        if clip and float(clip[0]) > 0.0:
            snapshot.near = max(1e-4, float(clip[0]))

    pairs, scenes, ep_id = write_episode_pack(
        snapshot,
        args.out_pack_dir,
        task=args.task,
        name=args.episode,
        cam_name=cam_name,
        width=width,
        height=height,
        K=K,
        cam2world_cv=twc,
        use_scene_cache=args.scene_cache,
    )
    out_root = Path(args.out_pack_dir)
    if cams_copied:
        (out_root / "cameras.json").write_text(json.dumps(cams_copied, indent=2), encoding="utf-8")
    summary = {
        "usd": str(Path(args.usd).resolve()),
        "pairs_root": pairs.relative_to(out_root).as_posix(),
        "scenes_root": scenes.relative_to(out_root).as_posix(),
        "episode_id": ep_id,
        "entities": len(snapshot.entities),
        "vertices": int(len(snapshot.V)),
        "triangles": int(len(snapshot.F)),
        "textures": len(snapshot.textures),
        "lights": len(snapshot.lights),
        "ambient": snapshot.ambient,
        "near": snapshot.near,
        "notes_count": len(snapshot.notes),
    }
    (out_root / "pack_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
