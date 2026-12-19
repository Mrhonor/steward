"""Depth projection, linear depth calibration, and mesh + 3DGS compositing."""

from __future__ import annotations

import numpy as np


def depth_from_means(
    xyz: np.ndarray,
    c2w_veld: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    alpha: np.ndarray,
    *,
    fill_iters: int = 6,
) -> np.ndarray:
    """Compute nearest Gaussian-mean depth in metres, aligned with flipped RGB output.

    @param xyz World-frame Gaussian centers (N, 3).
    @param c2w_veld 4x4 veld camera-to-world matrix (right, +up, forward).
    @param fx Horizontal focal length in pixels.
    @param fy Vertical focal length in pixels.
    @param cx Principal point x in pixels.
    @param cy Principal point y in pixels.
    @param width Image width in pixels.
    @param height Image height in pixels.
    @param alpha 2-D or 3-D alpha buffer from 3DGS rasterization (already vertically flipped).
    @param fill_iters Number of 8-neighbour dilation passes to fill holes inside opaque silhouettes.
    @returns Float32 depth map (height, width) in metres; 0 where no opaque Gaussian covers the pixel.
    """
    a = alpha[..., 0] if alpha.ndim == 3 else alpha
    if len(xyz) == 0:
        return np.zeros((height, width), dtype=np.float32)
    w2c = np.linalg.inv(np.asarray(c2w_veld, dtype=np.float64))
    pts = np.concatenate([np.asarray(xyz, dtype=np.float64), np.ones((len(xyz), 1))], axis=1)
    cam = (w2c @ pts.T).T
    z = cam[:, 2]
    keep = z > 1e-3
    cam, z = cam[keep], z[keep]
    u = (fx * (cam[:, 0] / z) + cx).astype(np.int32)
    v = height - 1 - (fy * (cam[:, 1] / z) + cy).astype(np.int32)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z = u[inside], v[inside], z[inside]
    depth = np.full((height, width), np.inf, dtype=np.float32)
    order = np.argsort(-z)
    depth[v[order], u[order]] = z[order].astype(np.float32)
    opaque = a > 0.05
    mask_fin = np.isfinite(depth)
    filled = np.where(mask_fin, depth, 0.0)
    missing = opaque & ~mask_fin
    for _ in range(fill_iters):
        if not missing.any():
            break
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            src = np.roll(np.roll(filled, dy, 0), dx, 1)
            src_m = np.roll(np.roll(mask_fin, dy, 0), dx, 1)
            take = missing & src_m & (src > 0)
            filled = np.where(take, src, filled)
            mask_fin = mask_fin | take
            missing = opaque & ~mask_fin
    return np.where(filled > 0, filled, 0.0).astype(np.float32)


def calibrate_depth(
    mesh_depth: np.ndarray,
    gs_depth: np.ndarray,
    alpha: np.ndarray,
    alpha_thr: float = 0.08,
) -> dict:
    """Fit ``mesh_depth ≈ scale * gs_depth + bias`` on co-visible opaque pixels.

    @param mesh_depth Float32 mesh depth map in metres.
    @param gs_depth Float32 3DGS depth map in metres.
    @param alpha 3DGS alpha map.
    @param alpha_thr Minimum alpha to treat a pixel as covered by 3DGS.
    @returns Calibration report dict with ``n``, ``scale``, ``bias``, ``rmse_before``, ``rmse_after``.
    """
    a = alpha[..., 0] if alpha.ndim == 3 else alpha
    sel = (
        (a > alpha_thr)
        & (gs_depth > 0.2)
        & (gs_depth < 20.0)
        & np.isfinite(mesh_depth)
        & (mesh_depth > 0.2)
        & (mesh_depth < 20.0)
    )
    report: dict = {
        "n": int(sel.sum()),
        "scale": 1.0,
        "bias": 0.0,
        "rmse_before": None,
        "rmse_after": None,
    }
    if report["n"] < 32:
        return report
    g = gs_depth[sel].astype(np.float64)
    m = mesh_depth[sel].astype(np.float64)
    report["rmse_before"] = float(np.sqrt(np.mean((g - m) ** 2)))
    scale, bias = np.linalg.lstsq(np.stack([g, np.ones_like(g)], axis=1), m, rcond=None)[0]
    if not (0.5 < scale < 2.0) or abs(bias) > 2.0:
        scale, bias = 1.0, 0.0
    aligned = scale * g + bias
    report.update(
        scale=float(scale),
        bias=float(bias),
        rmse_after=float(np.sqrt(np.mean((aligned - m) ** 2))),
    )
    return report


def composite_hybrid(
    mesh_rgb: np.ndarray,
    mesh_depth: np.ndarray,
    gs_rgb: np.ndarray,
    gs_alpha: np.ndarray,
    gs_depth: np.ndarray | None,
    *,
    alpha_thr: float = 0.08,
    depth_eps: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Alpha-over 3DGS onto mesh RGB, dropping 3DGS where mesh is clearly closer.

    @param mesh_rgb Uint8 mesh RGB image (H, W, 3).
    @param mesh_depth Float32 mesh depth map (H, W) in metres.
    @param gs_rgb Float32 3DGS RGB image in [0, 1] (H, W, 3).
    @param gs_alpha Float32 3DGS alpha map in [0, 1] (H, W) or (H, W, 1).
    @param gs_depth Optional calibrated float32 3DGS depth map (H, W); ``None`` disables z-test.
    @param alpha_thr Minimum alpha to composite a 3DGS pixel.
    @param depth_eps Depth margin in metres; mesh occludes 3DGS only when ``mesh_depth + depth_eps < gs_depth``.
    @returns Tuple ``(hybrid_rgb_uint8, mask_float32)``.
    """
    mesh = mesh_rgb.astype(np.float32) / 255.0
    a = np.clip(gs_alpha.astype(np.float32), 0.0, 1.0)
    if a.ndim == 3:
        a = a[..., 0]
    use = a > alpha_thr
    if gs_depth is not None:
        md = mesh_depth.astype(np.float32)
        gd = gs_depth.astype(np.float32)
        mesh_ok = np.isfinite(md) & (md > 1e-4) & (md < 50.0)
        gs_ok = np.isfinite(gd) & (gd > 1e-4) & (gd < 50.0)
        occluded = mesh_ok & gs_ok & (md + depth_eps < gd)
        use = use & ~occluded
    weight = np.where(use, np.clip(a * 1.2, 0.0, 1.0), 0.0)[..., None]
    out = mesh * (1.0 - weight) + np.clip(gs_rgb.astype(np.float32), 0.0, 1.0) * weight
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8), use.astype(np.float32)
