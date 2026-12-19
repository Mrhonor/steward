"""Compare cross-machine benchmark JSONs and RGB/Depth/Silhouette/Physics parity snapshots."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def compute_rgb_metrics(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> dict[str, float]:
    a = np.asarray(ref_rgb, dtype=np.float32)
    b = np.asarray(test_rgb, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"RGB shape mismatch: {a.shape} vs {b.shape}")
    diff = np.abs(a - b)
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse < 1e-12 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))
    pix_max = np.max(diff, axis=-1) if diff.ndim == 3 else diff
    return {
        "psnr_db": round(psnr, 2),
        "l1_mae": round(float(np.mean(diff)), 3),
        "max_abs": round(float(np.max(diff)), 1),
        "pct_gt10": round(float(np.mean(pix_max > 10.0) * 100.0), 2),
    }


def compute_depth_metrics(ref_depth_m: np.ndarray, test_depth_m: np.ndarray) -> dict[str, Any]:
    a = np.asarray(ref_depth_m, dtype=np.float32)
    b = np.asarray(test_depth_m, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Depth shape mismatch: {a.shape} vs {b.shape}")
    ref_hit = np.isfinite(a) & (a > 0.01)
    test_hit = np.isfinite(b) & (b > 0.01)
    both = ref_hit & test_hit
    union = ref_hit | test_hit
    iou = float(np.sum(both) / np.sum(union)) if np.any(union) else 1.0
    ref_only = float(np.mean(ref_hit & ~test_hit) * 100.0)
    test_only = float(np.mean(test_hit & ~ref_hit) * 100.0)
    if not np.any(both):
        return {
            "valid": False,
            "valid_ratio": 0.0,
            "hit_mask_iou": round(iou, 4),
            "ref_only_hit_pct": round(ref_only, 3),
            "test_only_hit_pct": round(test_only, 3),
            "mae_mm": None,
            "p95_mm": None,
            "p99_mm": None,
            "max_mm": None,
        }
    err_mm = np.abs(a[both] - b[both]) * 1000.0
    return {
        "valid": True,
        "valid_ratio": round(float(np.mean(both)), 4),
        "hit_mask_iou": round(iou, 4),
        "ref_only_hit_pct": round(ref_only, 3),
        "test_only_hit_pct": round(test_only, 3),
        "mae_mm": round(float(np.mean(err_mm)), 3),
        "p95_mm": round(float(np.percentile(err_mm, 95)), 3),
        "p99_mm": round(float(np.percentile(err_mm, 99)), 3),
        "max_mm": round(float(np.max(err_mm)), 3),
    }


compare_depth = compute_depth_metrics


def _quat_angle_rad(q1: np.ndarray, q2: np.ndarray) -> float | None:
    q1_a = np.asarray(q1, dtype=np.float64).ravel()
    q2_a = np.asarray(q2, dtype=np.float64).ravel()
    if q1_a.size != 4 or q2_a.size != 4:
        return None
    if not (np.isfinite(q1_a).all() and np.isfinite(q2_a).all()):
        return None
    n1 = float(np.linalg.norm(q1_a))
    n2 = float(np.linalg.norm(q2_a))
    if n1 < 1e-12 or n2 < 1e-12:
        return None
    dot = abs(float(np.dot(q1_a / n1, q2_a / n2)))
    return float(2.0 * math.acos(min(1.0, max(-1.0, dot))))


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float | None:
    rad = _quat_angle_rad(q1, q2)
    return None if rad is None else float(math.degrees(rad))


def compute_physics_drift(ref_state: dict[str, Any], test_state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    valid = True
    invalid_reasons: list[str] = []
    all_rot_mrad: list[float] = []
    invalid_quat_seen = False

    for phase in ("init", "final"):
        in_ref = phase in ref_state
        in_test = phase in test_state
        if not in_ref and not in_test:
            continue
        if not in_ref or not in_test:
            valid = False
            invalid_reasons.append(f"missing_phase:{phase}")
            continue
        r = ref_state[phase] or {}
        t = test_state[phase] or {}

        rq = np.asarray(list(r.get("left_q", [])) + list(r.get("right_q", [])), dtype=np.float64)
        tq = np.asarray(list(t.get("left_q", [])) + list(t.get("right_q", [])), dtype=np.float64)
        if rq.shape != tq.shape:
            valid = False
            invalid_reasons.append(f"{phase}_joint_shape_mismatch")
            out[f"{phase}_max_joint_mrad"] = None
        elif rq.size:
            if not (np.isfinite(rq).all() and np.isfinite(tq).all()):
                valid = False
                invalid_reasons.append(f"{phase}_nonfinite_joints")
                out[f"{phase}_max_joint_mrad"] = None
            else:
                out[f"{phase}_max_joint_mrad"] = round(float(np.max(np.abs(rq - tq)) * 1000.0), 4)

        ra = r.get("actors", {}) or {}
        ta = t.get("actors", {}) or {}
        ref_keys = set(ra)
        test_keys = set(ta)
        missing_actors = sorted(ref_keys - test_keys)
        extra_actors = sorted(test_keys - ref_keys)
        common = sorted(ref_keys & test_keys)
        if missing_actors:
            valid = False
            out[f"{phase}_missing_actors"] = missing_actors
            invalid_reasons.append(f"{phase}_missing_actors:{len(missing_actors)}")
        if extra_actors:
            valid = False
            out[f"{phase}_extra_actors"] = extra_actors
            invalid_reasons.append(f"{phase}_extra_actors:{len(extra_actors)}")
        if ref_keys or test_keys:
            out[f"{phase}_actor_coverage"] = round(len(common) / len(ref_keys), 4) if ref_keys else 0.0

        pos_errs: list[float] = []
        rot_errs_deg: list[float] = []
        rot_errs_mrad: list[float] = []
        phase_bad_pos = False
        phase_bad_quat = False
        for k in common:
            rv = np.asarray(ra[k], dtype=np.float64)
            tv = np.asarray(ta[k], dtype=np.float64)
            if rv.size < 3 or tv.size < 3 or not (np.isfinite(rv[:3]).all() and np.isfinite(tv[:3]).all()):
                valid = False
                phase_bad_pos = True
                invalid_reasons.append(f"{phase}_invalid_pos:{k}")
            else:
                pos_errs.append(float(np.linalg.norm(rv[:3] - tv[:3]) * 1000.0))

            if len(rv) >= 7 and len(tv) >= 7:
                ang_rad = _quat_angle_rad(rv[3:7], tv[3:7])
                if ang_rad is None:
                    valid = False
                    phase_bad_quat = True
                    invalid_quat_seen = True
                    invalid_reasons.append(f"{phase}_invalid_quat:{k}")
                else:
                    rot_errs_deg.append(math.degrees(ang_rad))
                    rot_errs_mrad.append(ang_rad * 1000.0)
            elif len(rv) >= 7 or len(tv) >= 7:
                valid = False
                phase_bad_quat = True
                invalid_quat_seen = True
                invalid_reasons.append(f"{phase}_quat_length_mismatch:{k}")

        if phase_bad_pos:
            out[f"{phase}_max_actor_pos_mm"] = None
            out[f"{phase}_mean_actor_pos_mm"] = None
        elif pos_errs:
            out[f"{phase}_max_actor_pos_mm"] = round(max(pos_errs), 4)
            out[f"{phase}_mean_actor_pos_mm"] = round(sum(pos_errs) / len(pos_errs), 4)

        if phase_bad_quat:
            out[f"{phase}_max_actor_rot_deg"] = None
            out[f"{phase}_max_actor_rot_mrad"] = None
        elif rot_errs_deg:
            out[f"{phase}_max_actor_rot_deg"] = round(max(rot_errs_deg), 4)
            out[f"{phase}_max_actor_rot_mrad"] = round(max(rot_errs_mrad), 4)
            all_rot_mrad.extend(rot_errs_mrad)

        re = r.get("endpose", {}) or {}
        te = t.get("endpose", {}) or {}
        ep_errs: list[float] = []
        ep_bad = False
        for side in ("left", "right"):
            if side in re and side in te:
                ev_r = np.asarray(re[side][:3], dtype=np.float64)
                ev_t = np.asarray(te[side][:3], dtype=np.float64)
                if ev_r.size < 3 or ev_t.size < 3 or not (np.isfinite(ev_r).all() and np.isfinite(ev_t).all()):
                    valid = False
                    ep_bad = True
                    invalid_reasons.append(f"{phase}_invalid_endpose:{side}")
                else:
                    ep_errs.append(float(np.linalg.norm(ev_r - ev_t) * 1000.0))
            elif side in re or side in te:
                valid = False
                ep_bad = True
                invalid_reasons.append(f"{phase}_missing_endpose:{side}")
        if ep_bad:
            out[f"{phase}_max_endpose_mm"] = None
        elif ep_errs:
            out[f"{phase}_max_endpose_mm"] = round(max(ep_errs), 4)

    out["valid"] = bool(valid)
    out["max_rot_mrad"] = None if (invalid_quat_seen or not all_rot_mrad) else round(max(all_rot_mrad), 4)
    out["invalid_reasons"] = invalid_reasons
    return out


compare_physics = compute_physics_drift


def _find_snapshot_file(snap_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        cand = snap_dir / name
        if cand.is_file():
            return cand
    return None


def _discover_snapshot_cameras(ref_dir: Path, test_dir: Path) -> tuple[str, ...]:
    cams: list[str] = []
    seen: set[str] = set()
    for d in (ref_dir, test_dir):
        cam_j = d / "cameras.json"
        if cam_j.is_file():
            try:
                for cname in json.loads(cam_j.read_text(encoding="utf-8")).keys():
                    if cname not in seen:
                        seen.add(cname)
                        cams.append(cname)
            except Exception:
                pass
    for d in (ref_dir, test_dir):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*_rgb.npy")):
            stem = p.name[: -len("_rgb.npy")]
            for prefix in ("frame0_", "frame_last_"):
                if stem.startswith(prefix):
                    stem = stem[len(prefix) :]
                    break
            if stem and stem not in seen:
                seen.add(stem)
                cams.append(stem)
        for p in sorted(d.glob("frame_last_vision_*_color.npy")):
            stem = p.name[len("frame_last_vision_") : -len("_color.npy")]
            if stem and stem not in seen:
                seen.add(stem)
                cams.append(stem)
    if cams:
        return tuple(cams)
    return ("head_camera", "left_camera", "right_camera", "cam_head", "cam_left_wrist", "cam_right_wrist")


def compare_snapshot_dirs(
    ref_dir: Path,
    test_dir: Path,
    cameras: tuple[str, ...] | None = None,
    frames: tuple[str, ...] = ("frame0", "frame_last"),
) -> dict[str, Any]:
    cam_list = tuple(cameras) if cameras is not None else _discover_snapshot_cameras(ref_dir, test_dir)
    by_frame: dict[str, dict[str, Any]] = {}
    expected_cams: set[str] = set(cameras) if cameras is not None else set()
    matched_cams: set[str] = set()
    missing_cams: set[str] = set()
    invalid_depth_cams: set[str] = set()

    for tag in frames:
        f_vis: dict[str, Any] = {}
        for cid in cam_list:
            rgb_cands = (
                (f"{tag}_{cid}_rgb.npy", f"frame_last_vision_{cid}_color.npy", f"{cid}_rgb.npy")
                if tag == "frame_last"
                else (f"{tag}_{cid}_rgb.npy",)
            )
            dep_cands = (
                (f"{tag}_{cid}_depth_m.npy", f"frame_last_vision_{cid}_depth.npy", f"{cid}_depth_m.npy")
                if tag == "frame_last"
                else (f"{tag}_{cid}_depth_m.npy",)
            )
            rr = _find_snapshot_file(ref_dir, rgb_cands)
            tr = _find_snapshot_file(test_dir, rgb_cands)
            rd = _find_snapshot_file(ref_dir, dep_cands)
            td = _find_snapshot_file(test_dir, dep_cands)
            if rr is not None or rd is not None:
                expected_cams.add(cid)
            if rr is not None and tr is not None:
                entry: dict[str, Any] = {"rgb": compute_rgb_metrics(np.load(rr), np.load(tr))}
                if rd is not None and td is not None:
                    dep_m = compute_depth_metrics(np.load(rd), np.load(td))
                    entry["depth"] = dep_m
                    if not dep_m.get("valid", True):
                        invalid_depth_cams.add(f"{tag}:{cid}")
                elif rd is not None or td is not None:
                    missing_cams.add(f"{tag}:{cid}:depth")
                f_vis[cid] = entry
                matched_cams.add(cid)
            elif rr is not None or tr is not None:
                missing_cams.add(f"{tag}:{cid}:rgb")
        if f_vis:
            by_frame[tag] = f_vis

    if cameras is not None:
        for cid in cameras:
            if cid not in matched_cams:
                missing_cams.add(cid)

    physics: dict[str, Any] = {}
    rp = ref_dir / "physics_state.json"
    tp = test_dir / "physics_state.json"
    if rp.is_file() and tp.is_file():
        ref_state, test_state = json.loads(rp.read_text()), json.loads(tp.read_text())
        physics = compute_physics_drift(ref_state, test_state)
        for field in ("task", "task_config", "seed", "cameras", "camera_type", "physics_steps", "steps", "action_steps"):
            if ref_state.get(field) != test_state.get(field):
                physics["valid"] = False
                physics.setdefault("invalid_reasons", []).append(f"mismatch_{field}")
    elif rp.is_file() or tp.is_file():
        physics = {"valid": False, "invalid_reasons": ["missing_physics_state_json"]}

    parity_valid = bool(
        by_frame
        and not missing_cams
        and not invalid_depth_cams
        and (not physics or physics.get("valid", True))
    )
    return {
        "parity_valid": parity_valid,
        "camera_coverage": {
            "expected": sorted(expected_cams),
            "matched": sorted(matched_cams),
            "missing": sorted(missing_cams),
            "invalid_depth": sorted(invalid_depth_cams),
        },
        "visual": by_frame.get("frame0", by_frame.get("frame_last", {})),
        "frames": by_frame,
        "physics": physics,
    }


def _host_label(hw: dict[str, Any]) -> str:
    dev = (
        hw.get("cuda_device_name")
        or hw.get("gpu_name")
        or hw.get("npu_device_name")
        or (f"Ascend:{hw.get('npu_device')}" if hw.get("npu_device") is not None else hw.get("arch", "?"))
    )
    return f"{hw.get('hostname', '?')} ({dev})"


def format_markdown_table(reports: list[dict[str, Any]]) -> str:
    lines = [
        "| Benchmark | Host / Device | Renderer | Task | Setup (s) | Init (s) | Phys (ms) | Capture (ms) | Total Obs Med/Mean/P90 (ms) | Obs FPS (Med) | TakeAction (ms) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rep in reports:
        bench = rep.get("benchmark")
        host = _host_label(rep.get("hardware", {}))
        if bench == "isaac_sim_5.1_robodojo":
            o = rep["total_obs"]
            lines.append(
                f"| Isaac Sim 5.1 | {host} | RTX Headless | `{rep['task_name']}` | "
                f"{rep['app_boot_s']} | {rep['scene_init_s']} | {rep['physics_step']['median_ms']} | "
                f"{rep['render_for_capture']['median_ms']}+{rep['get_obs']['median_ms']} | "
                f"{o['median_ms']}/{o['mean_ms']}/{o['p90_ms']} | **{rep['obs_fps_median']}** | — |"
            )
        elif bench == "robotwin_2.0":
            for r in rep.get("results", []):
                o = r["total_obs"]
                lines.append(
                    f"| RoboTwin 2.0 | {host} | `{r['renderer']}` | `{r['task']}` | "
                    f"{r['setup_scene_s']} | {r['renderer_init_s']} | {r['physics_step']['median_ms']} | "
                    f"{r['render_capture']['median_ms']} | "
                    f"{o['median_ms']}/{o['mean_ms']}/{o['p90_ms']} | **{r['obs_fps_median']}** | {r['take_action']['median_ms']} |"
                )
        elif bench == "isaac_sim_5.1_ascend_910b3":
            ep_id = rep.get("episode_id", "?")
            init_map = rep.get("init_s", {})
            for r in rep.get("results", []):
                lat = r["latency"]
                init_val = r.get("init_s", init_map.get(r.get("render_mode", ""), "—"))
                lines.append(
                    f"| OpenUSD offline (Ascend) | {host} | `{r['mode']}` | `{ep_id} ({r.get('resolution', '?')})` | "
                    f"— | {init_val} | — | {lat['median_ms']} | "
                    f"{lat['median_ms']}/{lat['mean_ms']}/{lat['p90_ms']} | **{r['fps_median']}** | — |"
                )
        elif bench == "arx_x5_kunpeng_ascend_closed_loop":
            for idx, r in enumerate(rep.get("results", [])):
                tot = r["closed_loop_total"]
                task_lbl = f"arx_x5 ({r.get('resolution', '?')})"
                if len(rep.get("results", [])) > 1:
                    task_lbl = f"arx_x5#w{idx} ({r.get('resolution', '?')})"
                lines.append(
                    f"| Kunpeng+Ascend X5 | {host} | `{r['mode']}` | `{task_lbl}` | "
                    f"{r.get('scene_init_s', '—')} | {r.get('renderer_init_s', '—')} | "
                    f"{r['physics_step']['median_ms']} | {r['closed_loop_render']['median_ms']} | "
                    f"{tot['median_ms']}/{tot['mean_ms']}/{tot['p90_ms']} | **{r['closed_loop_fps_median']}** | — |"
                )
        else:
            raise ValueError(f"Unsupported benchmark schema: {bench!r}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate cross-machine RoboTwin and synthetic dual-arm benchmark reports")
    parser.add_argument("--reports", nargs="+", required=True, help="JSON report files from robotwin_bench / kunpeng_phys_bench")
    parser.add_argument("--ref-snapshot", default=None)
    parser.add_argument("--test-snapshots", nargs="*", default=[])
    parser.add_argument("--out-md", default=None)
    args = parser.parse_args()

    loaded = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.reports]
    md_parts = ["## Performance Summary\n", format_markdown_table(loaded)]

    if args.ref_snapshot and args.test_snapshots:
        md_parts.append("\n## Visual, Silhouette & Physics Parity\n")
        ref_dir = Path(args.ref_snapshot)
        for cand in args.test_snapshots:
            res = compare_snapshot_dirs(ref_dir, Path(cand))
            md_parts.append(f"### `{Path(cand).name}` vs `{ref_dir.name}`\n```json\n{json.dumps(res, indent=2)}\n```")

    text = "\n".join(md_parts) + "\n"
    if args.out_md:
        Path(args.out_md).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
