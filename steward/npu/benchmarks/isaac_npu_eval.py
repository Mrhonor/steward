"""End-to-end Isaac Sim 5.1 (OpenUSD) -> Ascend 910B3 rendering, latency, and RTX parity harness.

Loads an exported ``SceneSnapshot`` / ``SceneCache`` episode pack (``pairs/`` & ``scenes/``),
drives Ascend 910B3 ``Renderer`` (T2 ``npu_tex`` and T3 ``tex_lit`` with ``shadows=False``
and ``shadows=True``), benchmarks multi-camera batched render latency (``3x320x240`` and
``3x640x480``), saves rendered RGB/depth ``.npy`` outputs (and optional side-by-side PNGs),
and computes full visual + depth + silhouette parity against RTX 3090 ground truth.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

import numpy as np

# Ensure sibling benchmarks/ (compare_reports.py) and steward/npu/src are importable.
_BENCH_DIR = Path(__file__).resolve().parent
_NPU_ROOT = _BENCH_DIR.parent
_NPU_SRC = _NPU_ROOT / "src"
for _p in (str(_BENCH_DIR), str(_NPU_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from compare_reports import compute_depth_metrics, compute_rgb_metrics  # noqa: E402
from steward_npu.sim_bridge.usd_export import (  # noqa: E402
    load_cameras,
    select_camera_extrinsics_cv,
    select_camera_intrinsics,
)


def summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    """Compute count, mean, median, p90, min, max in milliseconds."""
    if not samples_ms:
        return {"count": 0, "mean_ms": 0.0, "median_ms": 0.0, "p90_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(float(x) for x in samples_ms)
    n = len(ordered)
    p90_idx = min(n - 1, int(math.ceil(0.90 * n)) - 1)
    return {
        "count": n,
        "mean_ms": round(statistics.fmean(ordered), 3),
        "median_ms": round(statistics.median(ordered), 3),
        "p90_ms": round(ordered[p90_idx], 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
    }


def resolve_pack_paths(
    pack_dir: Path,
    *,
    task: str | None = None,
    episode: str | None = None,
) -> tuple[Path, Path, str]:
    """Locate ``(pairs_root, scenes_root, episode_id)`` inside a direct pack or SceneCache root."""

    def _resolve_manifest_path(raw: str) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else (pack_dir / p).resolve()

    def _find_in_base(base: Path) -> tuple[Path, Path, str] | None:
        pairs = base / "pairs"
        scenes = base / "scenes"
        if not pairs.is_dir() or not scenes.is_dir():
            return None
        matches: list[str] = []
        for meta_p in sorted(pairs.glob("*/*/meta.json")):
            cand_task = meta_p.parent.parent.name
            cand_ep = meta_p.parent.name
            if task is not None and cand_task != task:
                continue
            if episode is not None and cand_ep != episode:
                continue
            matches.append(f"{cand_task}/{cand_ep}")
        if not matches:
            return None
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous episodes matching task={task!r}, episode={episode!r} under {base}: "
                f"{matches}; pass --task and --episode."
            )
        return pairs, scenes, matches[0]

    manifest_p = pack_dir / "pack_manifest.json"
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        pr = _resolve_manifest_path(str(manifest["pairs_root"]))
        sr = _resolve_manifest_path(str(manifest["scenes_root"]))
        ep_id = str(manifest["episode_id"])
        m_task, _, m_ep = ep_id.partition("/")
        manifest_matches_req = (task is None or task == m_task) and (episode is None or episode == m_ep)
        if manifest_matches_req and pr.is_dir() and sr.is_dir() and (pr / ep_id / "meta.json").is_file():
            return pr, sr, ep_id
        if pr.is_dir() and sr.is_dir():
            # Explicit --task/--episode requested against manifest's pack roots: search strictly
            sub_matches = []
            for meta_p in sorted(pr.glob("*/*/meta.json")):
                cand_task, cand_ep = meta_p.parent.parent.name, meta_p.parent.name
                if (task is None or cand_task == task) and (episode is None or cand_ep == episode):
                    sub_matches.append(f"{cand_task}/{cand_ep}")
            if len(sub_matches) == 1:
                return pr, sr, sub_matches[0]
            if len(sub_matches) > 1:
                raise ValueError(
                    f"Ambiguous episodes matching task={task!r}, episode={episode!r} under {pr}: "
                    f"{sub_matches}; pass --task and --episode."
                )

    direct = _find_in_base(pack_dir)
    if direct is not None:
        return direct

    nested_matches: list[tuple[Path, Path, str]] = []
    for child in sorted(pack_dir.iterdir()):
        if child.is_dir():
            nested = _find_in_base(child)
            if nested is not None:
                nested_matches.append(nested)
    if len(nested_matches) == 1:
        return nested_matches[0]
    if len(nested_matches) > 1:
        found_ids = [m[2] for m in nested_matches]
        raise ValueError(
            f"Ambiguous nested packs matching task={task!r}, episode={episode!r} under {pack_dir}: "
            f"{found_ids}; pass a more specific --pack-dir or --task/--episode."
        )
    raise FileNotFoundError(
        f"No valid pairs/ + scenes/ episode matching task={task!r}, episode={episode!r} under {pack_dir}"
    )


def _load_camera_views(
    cameras_json_path: Path,
    gt_dir: Path | None,
    *,
    intrinsics_source: str = "auto",
    cull: float = 1.0,
    default_near: float = 0.01,
) -> tuple[list[dict[str, Any]], int, int]:
    """Load camera views (K, Twc_cv, W, H, near) from ``cameras.json`` and optional GT npy."""
    cams_data = load_cameras(cameras_json_path)
    specs: list[dict[str, Any]] = []
    for cname, entry in cams_data.items():
        res = entry.get("resolution") or [320, 240]
        w, h = int(res[0]), int(res[1])
        K_mat = None
        if intrinsics_source == "auto" and gt_dir is not None:
            k_npy = gt_dir / f"frame_last_vision_{cname}_intrinsic_matrix.npy"
            if k_npy.is_file():
                K_mat = select_camera_intrinsics({"K_cfg": np.load(k_npy)})
        if K_mat is None:
            K_mat = select_camera_intrinsics(entry, prefer=intrinsics_source)
        Twc = select_camera_extrinsics_cv(entry)
        clip = entry.get("clipping_range")
        near = max(1e-4, float(clip[0])) if clip and float(clip[0]) > 0.0 else float(default_near)
        specs.append({
            "name": cname,
            "width": w,
            "height": h,
            "K": (float(K_mat[0, 0]), float(K_mat[1, 1]), float(K_mat[0, 2]), float(K_mat[1, 2])),
            "Twc": Twc,
            "cull": float(cull),
            "near": near,
        })
    if not specs:
        raise ValueError(f"No cameras found in {cameras_json_path}")
    return specs, specs[0]["width"], specs[0]["height"]


def _load_gt_arrays(gt_dir: Path, cam_name: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    rgb = depth = None
    for cand in (
        gt_dir / f"frame_last_vision_{cam_name}_color.npy",
        gt_dir / f"frame_last_{cam_name}_rgb.npy",
    ):
        if cand.is_file():
            rgb = np.ascontiguousarray(np.load(cand)[..., :3], dtype=np.uint8)
            break
    for cand in (
        gt_dir / f"frame_last_vision_{cam_name}_depth.npy",
        gt_dir / f"frame_last_{cam_name}_depth_m.npy",
    ):
        if cand.is_file():
            depth = np.ascontiguousarray(np.load(cand), dtype=np.float32)
            break
    if depth is not None and depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    return rgb, depth


def compute_foreground_iou(ref_depth_m: np.ndarray, test_depth_m: np.ndarray, max_fg_m: float = 1.8) -> float:
    """Silhouette IoU restricted to foreground depths (< ``max_fg_m``, e.g. robot/bowls/table)."""
    a = np.asarray(ref_depth_m, dtype=np.float32)
    b = np.asarray(test_depth_m, dtype=np.float32)
    fg_a = np.isfinite(a) & (a > 0.01) & (a < max_fg_m)
    fg_b = np.isfinite(b) & (b > 0.01) & (b < max_fg_m)
    union = fg_a | fg_b
    if not np.any(union):
        return 1.0
    return round(float(np.sum(fg_a & fg_b) / np.sum(union)), 4)


def _save_sbs_png(out_path: Path, ref_rgb: np.ndarray, test_rgb: np.ndarray) -> None:
    try:
        from PIL import Image
    except ImportError:
        return
    h = ref_rgb.shape[0]
    gap = np.full((h, 6, 3), 255, dtype=np.uint8)
    strip = np.concatenate((ref_rgb, gap, test_rgb), axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(out_path)


def evaluate_snapshot_parity(
    rendered_frames: dict[str, tuple[np.ndarray, np.ndarray]],
    gt_dir: Path,
    snap_out: Path,
    *,
    save_sbs: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compare rendered ``{cam: (rgb, depth_m)}`` against GT, enforcing shapes and non-empty depth overlap."""
    parity: dict[str, Any] = {}
    psnrs: list[float] = []
    maes_mm: list[float] = []
    maxs_mm: list[float] = []
    ious: list[float] = []
    fg_ious: list[float] = []
    reference_map = gt_dir / "cameras.json"
    missing_views = sorted(load_cameras(reference_map).keys() - rendered_frames.keys()) if reference_map.is_file() else []
    parity_valid = bool(rendered_frames) and not missing_views
    missing_gt_cameras: list[str] = []
    invalid_depth_cameras: list[str] = []
    saw_depth_gt = False

    for cname, (rgb, dep) in rendered_frames.items():
        ref_rgb, ref_dep = _load_gt_arrays(gt_dir, cname)
        cam_par: dict[str, Any] = {}
        if ref_rgb is None:
            parity_valid = False
            missing_gt_cameras.append(f"{cname}:rgb")
        else:
            if ref_rgb.shape != rgb.shape:
                raise ValueError(
                    f"GT RGB shape mismatch for camera {cname!r}: ref {ref_rgb.shape} vs rendered {rgb.shape}"
                )
            rgb_m = compute_rgb_metrics(ref_rgb, rgb)
            cam_par["rgb"] = rgb_m
            psnrs.append(rgb_m["psnr_db"])
            if save_sbs:
                _save_sbs_png(snap_out / f"sbs_{cname}.png", ref_rgb, rgb)

        if ref_dep is None:
            parity_valid = False
            missing_gt_cameras.append(f"{cname}:depth")
        else:
            if ref_dep.shape != dep.shape:
                raise ValueError(
                    f"GT depth shape mismatch for camera {cname!r}: ref {ref_dep.shape} vs rendered {dep.shape}"
                )
            saw_depth_gt = True
            dep_m = compute_depth_metrics(ref_dep, dep)
            dep_m["fg_silhouette_iou"] = compute_foreground_iou(ref_dep, dep)
            cam_par["depth"] = dep_m
            ious.append(dep_m["hit_mask_iou"])
            fg_ious.append(dep_m["fg_silhouette_iou"])
            if dep_m.get("valid", True) and dep_m["mae_mm"] is not None:
                maes_mm.append(float(dep_m["mae_mm"]))
                maxs_mm.append(float(dep_m["max_mm"]))
            else:
                parity_valid = False
                invalid_depth_cameras.append(cname)
        parity[cname] = cam_par

    summary_parity: dict[str, Any] = {
        "parity_valid": parity_valid,
        "evaluated_cameras": len(rendered_frames),
        "valid_depth_cameras": len(maes_mm),
    }
    if missing_views:
        summary_parity["missing_rendered_cameras"] = missing_views
    if missing_gt_cameras:
        summary_parity["missing_gt_cameras"] = missing_gt_cameras
    if invalid_depth_cameras:
        summary_parity["invalid_depth_cameras"] = invalid_depth_cameras
    if psnrs:
        summary_parity["mean_psnr_db"] = round(sum(psnrs) / len(psnrs), 2)
    if maes_mm:
        summary_parity["mean_depth_mae_mm"] = round(sum(maes_mm) / len(maes_mm), 3)
        summary_parity["worst_depth_max_mm"] = round(max(maxs_mm), 3)
    elif saw_depth_gt:
        summary_parity["mean_depth_mae_mm"] = None
        summary_parity["worst_depth_max_mm"] = None
    if ious:
        summary_parity["mean_silhouette_iou"] = round(sum(ious) / len(ious), 4)
        summary_parity["mean_fg_silhouette_iou"] = round(sum(fg_ious) / len(fg_ious), 4)
    return parity, summary_parity


def evaluate_mode(
    *,
    mode_label: str,
    render_mode: str,
    shadows: bool,
    renderer: Any,
    lit_shader: Any | None,
    poses_mat: np.ndarray,
    cam_specs: list[dict[str, Any]],
    res_label: str,
    gt_dir: Path | None,
    out_dir: Path,
    warmup: int,
    steps: int,
    shadow_size: int,
    shadow_bias: float,
    shadow_strength: float,
    shadow_half_extent: float,
    save_sbs: bool,
) -> dict[str, Any]:
    import torch
    from proxy2real_render.ascrip_kernels.layout import BATCH_MAX_VIEWS
    from proxy2real_render.scene import CameraView, Frame
    from steward_npu.sim_bridge import DeferredPBRShader, build_directional_shadow_camera

    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if steps <= 0:
        raise ValueError(f"steps must be > 0, got {steps}")
    if not cam_specs:
        raise ValueError("cam_specs must not be empty")

    int32_max = np.iinfo(np.int32).max
    if res_label != "mixed" and any(f"{c['width']}x{c['height']}" != res_label for c in cam_specs):
        raise ValueError(f"Camera resolution does not match {res_label}")

    # Group cameras by (H, W) because one ACLNN batch renders a single resolution
    by_size: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for c in cam_specs:
        hw = (int(c["height"]), int(c["width"]))
        by_size.setdefault(hw, []).append(c)

    shadow_dir_vec = None
    shadow_light_idx = -1
    if shadows and lit_shader is not None and shadow_size >= 3:
        s_idx = lit_shader.primary_shadow_light_idx
        if (
            0 <= s_idx < lit_shader.num_lights
            and lit_shader.lights[s_idx][0] == "dir"
            and lit_shader.primary_shadow_dir_world is not None
        ):
            shadow_dir_vec = lit_shader.primary_shadow_dir_world
            shadow_light_idx = s_idx
        else:
            print(
                "[isaac_npu_eval] warning: shadows=True requested but scene has no directional light; "
                "re-export USD with --shadow-dir-from-rect to enable directional shadow casting.",
                flush=True,
            )

    def _run_one_frame(step_idx: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        with torch.no_grad():
            shadow_map = None
            light_vp = None
            if shadows and lit_shader is not None and shadow_dir_vec is not None and shadow_size >= 3:
                focus_pts = [
                    np.asarray(c["Twc"], dtype=np.float64)[:3, 3] + 0.7 * np.asarray(c["Twc"], dtype=np.float64)[:3, 2]
                    for c in cam_specs
                ]
                scene_center = np.mean(focus_pts, axis=0) if focus_pts else np.zeros(3, dtype=np.float64)
                twc_l, k_l, near_l, light_vp = build_directional_shadow_camera(
                    shadow_dir_vec,
                    scene_center,
                    half_extent=shadow_half_extent,
                    shadow_size=shadow_size,
                )
                s_view = CameraView(
                    "__shadow_dir0__", k_l, twc_l, shadow_size, shadow_size, cull=0.0, near=near_l, cull_exempt=True
                )
                s_img = renderer.render_shadow(renderer.prepare_views(Frame(step_idx, poses_mat, (s_view,))))
                shadow_map = DeferredPBRShader.depth_bits_to_float(s_img.depth_raw_bits)

            for (h, w), group_specs in by_size.items():
                for i in range(0, len(group_specs), BATCH_MAX_VIEWS):
                    chunk = group_specs[i : i + BATCH_MAX_VIEWS]
                    cviews = tuple(
                        CameraView(c["name"], c["K"], c["Twc"], h, w, cull=c["cull"], near=c["near"])
                        for c in chunk
                    )
                    images = renderer.render(
                        renderer.prepare_views(Frame(step_idx, poses_mat, cviews)),
                        skip_color=(lit_shader is not None),
                    )
                    if lit_shader is not None:
                        zbuf_b = torch.stack([im.depth_raw_bits for im in images], dim=0)
                        tid_b = torch.stack([im.triangle_raw for im in images], dim=0)
                        twc_b = np.stack([np.asarray(c["Twc"], dtype=np.float32) for c in chunk])
                        k_b = tuple(c["K"] for c in chunk)
                        lit_rgb, lit_dep = lit_shader.shade_batch(
                            zbuf_b,
                            tid_b,
                            poses_mat,
                            twc_b,
                            k_b,
                            h,
                            w,
                            shadow_map=shadow_map,
                            light_vp=light_vp,
                            shadow_light_idx=shadow_light_idx if shadow_map is not None else -1,
                            shadow_bias=shadow_bias,
                            shadow_strength=shadow_strength,
                        )
                        renderer.synchronize()
                        for vi, c in enumerate(chunk):
                            out[c["name"]] = (
                                lit_rgb[vi].cpu().numpy().reshape(h, w, 3),
                                lit_dep[vi].cpu().numpy().reshape(h, w),
                            )
                    else:
                        depths = [
                            torch.where(
                                im.triangle_raw != int32_max,
                                DeferredPBRShader.depth_bits_to_float(im.depth_raw_bits),
                                torch.zeros((h, w), device=im.rgb.device, dtype=torch.float32),
                            )
                            for im in images
                        ]
                        renderer.synchronize()
                        for c, im, dep in zip(chunk, images, depths, strict=True):
                            out[c["name"]] = (
                                im.rgb.cpu().numpy().reshape(h, w, 3),
                                dep.cpu().numpy().reshape(h, w),
                            )
        return out

    # Warmup (honors warmup == 0)
    last_frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for w_i in range(warmup):
        last_frames = _run_one_frame(w_i)

    # Timed multi-camera frames
    lat_ms: list[float] = []
    for s_i in range(steps):
        renderer.synchronize()
        t0 = time.perf_counter()
        last_frames = _run_one_frame(s_i)
        renderer.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    # Save rendered arrays (canonical frame_last_<cam>_* + symlink <cam>_*) + compute parity
    snap_out = out_dir / "renders" / res_label / mode_label
    snap_out.mkdir(parents=True, exist_ok=True)
    for cname, (rgb, dep) in last_frames.items():
        rgb_path = snap_out / f"frame_last_{cname}_rgb.npy"
        dep_path = snap_out / f"frame_last_{cname}_depth_m.npy"
        np.save(rgb_path, np.ascontiguousarray(rgb, dtype=np.uint8))
        np.save(dep_path, np.ascontiguousarray(dep, dtype=np.float32))
        for legacy_name, target_name in (
            (f"{cname}_rgb.npy", rgb_path.name),
            (f"{cname}_depth_m.npy", dep_path.name),
        ):
            legacy_p = snap_out / legacy_name
            if not legacy_p.exists() and not legacy_p.is_symlink():
                try:
                    os.symlink(target_name, legacy_p)
                except OSError:
                    pass

    parity: dict[str, Any] = {}
    summary_parity: dict[str, Any] = {}
    if gt_dir is not None:
        parity, summary_parity = evaluate_snapshot_parity(
            last_frames, gt_dir, snap_out, save_sbs=save_sbs
        )

    lat_sum = summarize_ms(lat_ms)
    fps = round(1000.0 / lat_sum["median_ms"], 2) if lat_sum["median_ms"] > 0 else 0.0
    fps_mean = round(1000.0 / lat_sum["mean_ms"], 2) if lat_sum["mean_ms"] > 0 else 0.0
    fps_p90 = round(1000.0 / lat_sum["p90_ms"], 2) if lat_sum["p90_ms"] > 0 else 0.0
    return {
        "mode": mode_label,
        "render_mode": render_mode,
        "using_ascendc": bool(lit_shader.using_ascendc) if lit_shader is not None else False,
        "shadows": bool(shadows),
        "shadows_requested": bool(shadows),
        "resolution": res_label,
        "num_views": len(cam_specs),
        "shadow_active": bool(shadows and shadow_dir_vec is not None and shadow_light_idx >= 0 and shadow_size >= 3),
        "latency": lat_sum,
        "latency_ms": lat_ms,
        "reference_supplied": gt_dir is not None,
        "fps_median": fps,
        "fps_mean": fps_mean,
        "fps_p90": fps_p90,
        "parity_summary": summary_parity,
        "parity_per_camera": parity,
    }


def _default_vendor() -> Path:
    env_v = os.environ.get("STEWARD_NPU_TEX_VENDOR")
    if env_v and Path(env_v).is_dir():
        return Path(env_v)
    from steward_npu.renderer_tex import paths

    cand = paths.vendor_dir()
    if (cand / "op_api" / "lib" / "libcust_opapi.so").is_file():
        return cand
    stock = (
        Path(__file__).resolve().parents[1]
        / "ascendsim"
        / "common"
        / "npu_ascriptor_t2"
        / "build"
        / "custom_op"
        / "vendors"
        / "customize"
    )
    if stock.is_dir():
        return stock
    return cand


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ascend 910B3 Isaac Sim 5.1 USD render & RTX parity benchmark")
    parser.add_argument("--pack-dir", required=True, help="Exported USD pack or SceneCache root directory")
    parser.add_argument("--task", default=None)
    parser.add_argument("--episode", default=None)
    parser.add_argument("--gt-320", default=None, help="320x240 RTX snapshot dir (cameras.json + frame_last_*.npy)")
    parser.add_argument("--gt-640", default=None, help="640x480 RTX snapshot dir (cameras.json + frame_last_*.npy)")
    parser.add_argument("--gt-dir", default=None, help="Single RTX snapshot dir if not using --gt-320/--gt-640")
    parser.add_argument("--cameras-json", default=None, help="Optional cameras.json override when --gt-dir not set")
    parser.add_argument("--out-dir", required=True, help="Output directory for JSON report and rendered .npy/.pngs")
    parser.add_argument("--vendor", default=None, help="Compiled Ascend T2 custom_op vendor dir")
    parser.add_argument("--npu-device", type=int, default=int(os.environ.get("NPU_DEVICE", "1")))
    parser.add_argument("--modes", default="npu_tex,tex_lit_noshadow,tex_lit_shadow")
    parser.add_argument("--intrinsics-source", choices=("auto", "K_cfg", "K_cam"), default="auto")
    parser.add_argument("--cull", type=float, default=0.0, help="Backface cull (0.0 matches Isaac Sim RTX two-sided default)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--shadow-size", type=int, default=1024)
    parser.add_argument("--shadow-bias", type=float, default=0.008)
    parser.add_argument("--shadow-strength", type=float, default=1.0)
    parser.add_argument("--shadow-half-extent", type=float, default=2.0)
    parser.add_argument("--save-sbs", action="store_true", help="Save side-by-side RTX vs Ascend PNG comparisons")
    args = parser.parse_args(argv)
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if args.steps <= 0:
        raise ValueError(f"--steps must be > 0, got {args.steps}")

    mode_list = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not mode_list or set(mode_list) - {"npu_tex", "tex_lit", "tex_lit_noshadow", "tex_lit_shadow"}:
        parser.error("Expected npu_tex, tex_lit, tex_lit_noshadow or tex_lit_shadow")
    if (args.gt_320 or args.gt_640) and (args.cameras_json or args.gt_dir):
        parser.error("Use --gt-320/--gt-640 separately from --cameras-json/--gt-dir")

    # Pin visible Ascend card BEFORE importing torch/torch_npu (Renderer uses logical npu:0)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.npu_device)
    os.environ["NPU_DEVICE"] = str(args.npu_device)

    from steward_npu.renderer_tex import paths

    t2_src = str(paths.t2_source_dir())
    if t2_src not in sys.path:
        sys.path.insert(0, t2_src)

    import torch
    import torch_npu  # noqa: F401
    from proxy2real_render.loaders.sapien import Episode as SapienEpisode
    from proxy2real_render.pipeline import Renderer
    from proxy2real_render.scene import pose7_to_mat
    from steward_npu.sim_bridge import DeferredPBRShader

    torch.npu.set_device(0)

    pack_dir = Path(args.pack_dir)
    pairs_root, scenes_root, episode_id = resolve_pack_paths(pack_dir, task=args.task, episode=args.episode)
    vendor = Path(args.vendor) if args.vendor else _default_vendor()
    if not (vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
        raise RuntimeError(f"Compiled Ascend operators not found in {vendor}")

    episode = SapienEpisode(pairs_root, scenes_root, episode_id, benchmark="maniskill3")
    poses_mat = pose7_to_mat(np.asarray(episode.poses[0], dtype=np.float64), normalize=False)

    eval_sets: list[tuple[str, Path, Path | None]] = []
    if args.gt_320:
        g320 = Path(args.gt_320)
        eval_sets.append(("320x240", g320 / "cameras.json", g320))
    if args.gt_640:
        g640 = Path(args.gt_640)
        eval_sets.append(("640x480", g640 / "cameras.json", g640))
    if not eval_sets:
        gt_d = Path(args.gt_dir) if args.gt_dir else None
        cam_j = Path(args.cameras_json) if args.cameras_json else (
            (gt_d / "cameras.json") if gt_d and (gt_d / "cameras.json").is_file() else (pack_dir / "cameras.json")
        )
        specs0, w0, h0 = _load_camera_views(
            cam_j, gt_d, intrinsics_source=args.intrinsics_source, cull=args.cull, default_near=getattr(episode, "near", 0.01)
        )
        res_set = {(c["width"], c["height"]) for c in specs0}
        res_lbl = f"{w0}x{h0}" if len(res_set) == 1 else "mixed"
        eval_sets.append((res_lbl, cam_j, gt_d))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    t_init_map: dict[str, float] = {}

    # Reuse one Renderer per underlying mode (npu_tex vs tex_lit) across resolutions & shadow toggles
    need_npu_tex = "npu_tex" in mode_list
    need_tex_lit = any(m != "npu_tex" for m in mode_list)

    if need_npu_tex:
        r_tex = None
        exc_active = False
        try:
            t0 = time.perf_counter()
            r_tex = Renderer(episode, vendor, geometry_only=False)
            r_tex.synchronize()
            t_init_map["npu_tex"] = round(time.perf_counter() - t0, 3)
            for res_label, cam_j, gt_d in eval_sets:
                cam_specs, _, _ = _load_camera_views(
                    cam_j, gt_d, intrinsics_source=args.intrinsics_source, cull=args.cull, default_near=getattr(episode, "near", 0.01)
                )
                res = evaluate_mode(
                    mode_label="npu_tex",
                    render_mode="npu_tex",
                    shadows=False,
                    renderer=r_tex,
                    lit_shader=None,
                    poses_mat=poses_mat,
                    cam_specs=cam_specs,
                    res_label=res_label,
                    gt_dir=gt_d,
                    out_dir=out_dir,
                    warmup=args.warmup,
                    steps=args.steps,
                    shadow_size=args.shadow_size,
                    shadow_bias=args.shadow_bias,
                    shadow_strength=args.shadow_strength,
                    shadow_half_extent=args.shadow_half_extent,
                    save_sbs=args.save_sbs,
                )
                res["init_s"] = t_init_map["npu_tex"]
                results.append(res)
                print(
                    f"[isaac_npu_eval] mode=npu_tex res={res_label} "
                    f"med={res['latency']['median_ms']}ms ({res['fps_median']} FPS) "
                    f"parity={res['parity_summary']}",
                    flush=True,
                )
        except BaseException:
            exc_active = True
            raise
        finally:
            if r_tex is not None:
                try:
                    r_tex.close()
                except Exception:
                    if not exc_active:
                        raise
            del r_tex
            try:
                torch.npu.empty_cache()
            except Exception:
                pass

    if need_tex_lit:
        r_lit = None
        lit_shader = None
        exc_active = False
        try:
            t0 = time.perf_counter()
            r_lit = Renderer(episode, vendor, geometry_only=True)
            lit_shader = DeferredPBRShader(
                None,
                episode.scene.parent,
                torch.device("npu:0"),
                shared_geometry=r_lit.scene,
                vendor=vendor,
                cann_path=r_lit.cann_path,
            )
            r_lit.synchronize()
            t_init_map["tex_lit"] = round(time.perf_counter() - t0, 3)
            for mode_label in mode_list:
                if mode_label == "npu_tex":
                    continue
                if mode_label in ("tex_lit", "tex_lit_noshadow"):
                    shadows = False
                elif mode_label == "tex_lit_shadow":
                    shadows = True
                else:
                    raise ValueError(f"Unknown mode {mode_label!r}")
                for res_label, cam_j, gt_d in eval_sets:
                    cam_specs, _, _ = _load_camera_views(
                        cam_j, gt_d, intrinsics_source=args.intrinsics_source, cull=args.cull, default_near=getattr(episode, "near", 0.01)
                    )
                    res = evaluate_mode(
                        mode_label=mode_label,
                        render_mode="tex_lit",
                        shadows=shadows,
                        renderer=r_lit,
                        lit_shader=lit_shader,
                        poses_mat=poses_mat,
                        cam_specs=cam_specs,
                        res_label=res_label,
                        gt_dir=gt_d,
                        out_dir=out_dir,
                        warmup=args.warmup,
                        steps=args.steps,
                        shadow_size=args.shadow_size,
                        shadow_bias=args.shadow_bias,
                        shadow_strength=args.shadow_strength,
                        shadow_half_extent=args.shadow_half_extent,
                        save_sbs=args.save_sbs,
                    )
                    res["init_s"] = t_init_map["tex_lit"]
                    results.append(res)
                    print(
                        f"[isaac_npu_eval] mode={mode_label} res={res_label} shadows={shadows} "
                        f"med={res['latency']['median_ms']}ms ({res['fps_median']} FPS) "
                        f"parity={res['parity_summary']}",
                        flush=True,
                    )
        except BaseException:
            exc_active = True
            raise
        finally:
            close_err: Exception | None = None
            if lit_shader is not None:
                try:
                    lit_shader.close()
                except Exception as exc:
                    close_err = exc
            if r_lit is not None:
                try:
                    r_lit.close()
                except Exception as exc:
                    if close_err is None:
                        close_err = exc
            del lit_shader, r_lit
            try:
                torch.npu.empty_cache()
            except Exception:
                pass
            if close_err is not None and not exc_active:
                raise close_err

    npu_dev_name = None
    try:
        if hasattr(torch.npu, "get_device_name"):
            npu_dev_name = str(torch.npu.get_device_name(0))
    except Exception:
        npu_dev_name = None

    meta_j = json.loads((pairs_root / episode_id / "meta.json").read_text(encoding="utf-8"))
    tmpl_j = json.loads((scenes_root / meta_j["task"] / "template.json").read_text(encoding="utf-8"))
    lights_j = json.loads((scenes_root / meta_j["task"] / "lights.json").read_text(encoding="utf-8"))
    report = {
        "benchmark": "isaac_sim_5.1_ascend_910b3",
        "hardware": {
            "hostname": platform.node(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
            "npu_device": int(args.npu_device),
            "npu_device_name": npu_dev_name,
            "torch_version": torch.__version__,
        },
        "pack_dir": str(pack_dir),
        "episode_id": episode_id,
        "vendor": str(vendor),
        "scene_stats": {
            "entities": len(episode.entities),
            "triangles": int(meta_j.get("tris", 0)),
            "vertices": int(meta_j.get("verts", 0)),
            "textures": len(tmpl_j.get("textures", [])),
            "lights": len(lights_j.get("lights", [])),
            "ambient": lights_j.get("ambient", []),
        },
        "init_s": t_init_map,
        "results": results,
    }
    rep_path = out_dir / "isaac_npu_eval.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[isaac_npu_eval] saved report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
