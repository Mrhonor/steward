"""Isaac Sim 5.1 / Isaac Lab (RoboDojo arx_x5) GPU baseline benchmark.

Measures Kit app startup, USD scene reset, PhysX GPU stepping, and headless
multi-camera RTX rendering latency on NVIDIA GPUs for direct architectural
comparison against RoboTwin 2.0 (SAPIEN 3 / PhysX 5) on GPU and Ascend NPU.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import threading
import time
from typing import Any


def summarize_ms(samples_ms: list[float]) -> dict[str, float]:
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


def _export_stage(stage: Any, destination: Path) -> None:
    """Only publish camera metadata for a successfully flattened scene."""
    if stage is None or not stage.Export(str(destination)) or not destination.is_file():
        raise RuntimeError(f"Failed to export the active USD stage to {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Isaac Sim 5.1 GPU baseline benchmark (RoboDojo arx_x5)")
    parser.add_argument(
        "--agentic-root",
        default=os.environ.get("STEWARD_AGENTIC_ROOT"),
        help="Root directory containing repos/RoboDojo (or set STEWARD_AGENTIC_ROOT)",
    )
    parser.add_argument(
        "--robodojo-root",
        default=os.environ.get("ROBODOJO_ROOT"),
        help="Direct path to RoboDojo checkout (overrides <agentic-root>/repos/RoboDojo)",
    )
    parser.add_argument("--task-name", default="stack_bowls")
    parser.add_argument("--env-cfg-type", default="arx_x5")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--physics-steps", type=int, default=50)
    parser.add_argument("--render-steps", type=int, default=30)
    parser.add_argument("--resolution", default=None, help="Optional WxH override (e.g. 320x240 or 640x480)")
    parser.add_argument("--save-snapshot", default=None, help="Directory to export RGB/depth/camera/USD snapshot")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if args.physics_steps < 0:
        raise ValueError(f"--physics-steps must be >= 0, got {args.physics_steps}")
    if args.render_steps <= 0:
        raise ValueError(f"--render-steps must be > 0, got {args.render_steps}")

    # Resolve user paths BEFORE chdir(rd_root)
    out_p = Path(args.out).resolve()
    snap_dir_abs = Path(args.save_snapshot).resolve() if args.save_snapshot else None

    t_start = time.perf_counter()
    root = str(Path(args.agentic_root).resolve()) if args.agentic_root else None
    rd_root_raw = args.robodojo_root or (f"{root}/repos/RoboDojo" if root else None)
    if not rd_root_raw or not Path(rd_root_raw).is_dir():
        raise FileNotFoundError(
            "Provide --robodojo-root (or --agentic-root / STEWARD_AGENTIC_ROOT / ROBODOJO_ROOT) "
            f"pointing to a valid RoboDojo checkout (got {rd_root_raw!r})"
        )
    rd_root = str(Path(rd_root_raw).resolve())
    os.chdir(rd_root)
    if rd_root not in sys.path:
        sys.path.insert(0, rd_root)
    extras = [f"{rd_root}/XPolicyLab"]
    if root:
        extras.append(f"{root}/eval")
    for extra in extras:
        if Path(extra).is_dir() and extra not in sys.path:
            sys.path.append(extra)

    from isaaclab.app import AppLauncher

    app_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(app_parser)
    app_args = app_parser.parse_args(["--headless", "--enable_cameras"])

    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    add_zero_delay_kit_args(app_args)

    t_app0 = time.perf_counter()
    app_launcher = AppLauncher(app_args)
    simulation_app = app_launcher.app
    app_boot_s = time.perf_counter() - t_app0

    env_box: list[Any] = [None]
    exc_active = False
    try:
        _run_isaac_session(args, simulation_app, app_boot_s, t_start, out_p, snap_dir_abs, env_box)
    except BaseException:
        exc_active = True
        raise
    finally:
        env_obj = env_box[0]
        def _teardown() -> None:
            try:
                if env_obj is not None:
                    env_obj.close()
            finally:
                simulation_app.close()

        # Bounded graceful Kit app teardown (env.close / Omniverse shutdown threads can hang indefinitely)
        close_err: list[BaseException] = []
        def _teardown_guarded() -> None:
            try:
                _teardown()
            except BaseException as exc:
                close_err.append(exc)

        t_close = threading.Thread(target=_teardown_guarded, daemon=True)
        t_close.start()
        t_close.join(timeout=10.0)
        sys.stdout.flush()
        sys.stderr.flush()
        if t_close.is_alive():
            if exc_active:
                import traceback
                traceback.print_exc()
            print("Isaac Sim shutdown exceeded 10 seconds", file=sys.stderr, flush=True)
            os._exit(1)
        if close_err and not exc_active:
            raise close_err[0]


def _run_isaac_session(
    args: argparse.Namespace,
    simulation_app: Any,
    app_boot_s: float,
    t_start: float,
    out_p: Path,
    snap_dir_abs: Path | None,
    env_box: list[Any],
) -> None:
    import numpy as np
    from omegaconf import OmegaConf
    import torch
    import isaacsim

    has_cuda = bool(torch.cuda.is_available())
    cuda_count = int(torch.cuda.device_count()) if has_cuda else 0
    if has_cuda:
        if args.device_id < 0 or args.device_id >= cuda_count:
            raise ValueError(f"--device-id {args.device_id} out of range (cuda device_count={cuda_count})")
        dev_idx = int(args.device_id)
        torch.cuda.set_device(dev_idx)
    else:
        dev_idx = 0

    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    from env.camera_manager import camera_manager as cam_mgr_mod
    from env.observation_manager.obs_manager import ObsManager
    from env.seed_manager.seed_manager import SeedManager
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    if args.resolution:
        w_str, h_str = args.resolution.lower().split("x", 1)
        res_override = (int(w_str), int(h_str))
        for _k, _v in cam_mgr_mod.REAL_MAP.items():
            if isinstance(_v, dict) and "resolution" in _v:
                _v["resolution"] = res_override

    task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    benchmark_path = os.path.join(ROOT_DIR, "task", BENCHMARK)

    t_scene0 = time.perf_counter()
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, args.env_cfg_type + ".yml"))
    eval_cfg.update(
        task_name=args.task_name,
        num_envs=1,
        device_id=args.device_id,
        eval_batch=False,
        policy_name="A6V2",
        config_name=args.env_cfg_type,
        additional_info="isaac51_bench",
        seed=0,
        physx_monitor_enabled=False,
    )
    env_cfg = OmegaConf.create({
        "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
        "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
        "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
        "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
        "task_env": load_yaml(task_registry.task_config_path(os.path.join(benchmark_path, "config"), args.task_name)),
        "eval_cfg": eval_cfg,
        "deploy_cfg": {"policy_name": "A6V2"},
    })
    OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, eval_num = process_config(env_cfg, task_name=args.task_name)
    eval_cfg["eval_num"] = min(1, int(eval_num))
    OmegaConf.update(env_cfg, "camera.default_frequency", eval_cfg["observation"].get("collect_freq", 0), force_add=True)
    OmegaConf.update(env_cfg, "sim.seed", [0], force_add=True)

    if snap_dir_abs is not None:
        OmegaConf.update(env_cfg, "eval_cfg.observation.vision.depth", True, force_add=True)
        OmegaConf.update(env_cfg, "eval_cfg.observation.vision.intrinsic_matrix", True, force_add=True)
        OmegaConf.update(env_cfg, "eval_cfg.observation.vision.extrinsic_matrix", True, force_add=True)
        if hasattr(env_cfg, "camera") and hasattr(env_cfg.camera, "annotator"):
            for cname in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                if cname in env_cfg.camera.annotator:
                    OmegaConf.update(
                        env_cfg,
                        f"camera.annotator.{cname}.distance_to_image_plane_capture",
                        {"type": "distance_to_image_plane", "device": "cpu"},
                        force_add=True,
                    )

    task_name, task_class = task_registry.load_task_class(args.task_name)
    env = task_class(env_cfg, simulation_app)
    env_box[0] = env
    env.scene_manager.layout_manager.replay = True
    seed_mgr = SeedManager(env_cfg.eval_cfg)
    seed_mgr.init_eval()
    seeds = seed_mgr.get_seeds(max_count=1)
    seed0 = int(seeds[0]) if seeds else 0
    env.scene_manager.layout_manager.set_saved_layout(0, seed_mgr.get_seed_scene_info(seed0))
    env.reset(seed=[seed0])
    env.scene_manager.apply_saved_poses(env_idx_list=[0])
    if hasattr(env, "robot_manager"):
        try:
            env.robot_manager.set_origin_endpose()
            env.robot_manager.set_robot_init_state()
        except Exception:
            pass

    obs_cfg = deepcopy(env_cfg.eval_cfg.get("observation", {}))
    obs_cfg["save_dir"] = str(Path(tempfile.gettempdir()) / "isaac51_bench_obs")
    obs_mgr = ObsManager(
        obs_config=obs_cfg,
        num_envs=1,
        dt=env.dt,
        task_name=task_name,
        description_cfg=env_cfg.eval_cfg.get("description", {}),
        seeds_per_env=env.env_seed_list,
    )
    obs_mgr.initialize(env)
    obs_mgr.reset()
    scene_init_s = time.perf_counter() - t_scene0

    # Warmup
    for _ in range(args.warmup):
        env.sim_step()
        obs_mgr.render_for_capture()
        _ = obs_mgr.get_obs(env_idx_list=[0])

    # Pure physics stepping
    phys_ms: list[float] = []
    for _ in range(args.physics_steps):
        if has_cuda:
            torch.cuda.synchronize(dev_idx)
        t0 = time.perf_counter()
        env.sim_step()
        if has_cuda:
            torch.cuda.synchronize(dev_idx)
        phys_ms.append((time.perf_counter() - t0) * 1000.0)

    # Render + observation capture per frame (after 1 physics step)
    ren_ms: list[float] = []
    get_obs_ms: list[float] = []
    total_obs_ms: list[float] = []
    closed_loop_ms: list[float] = []
    obs_sample = None
    for idx in range(args.render_steps):
        if has_cuda:
            torch.cuda.synchronize(dev_idx)
        t_step0 = time.perf_counter()
        env.sim_step()
        if has_cuda:
            torch.cuda.synchronize(dev_idx)
        t0 = time.perf_counter()
        obs_mgr.render_for_capture()
        if has_cuda:
            torch.cuda.synchronize(dev_idx)
        t1 = time.perf_counter()
        obs_sample = obs_mgr.get_obs(env_idx_list=[0])[0]
        if has_cuda:
            torch.cuda.synchronize(dev_idx)
        t2 = time.perf_counter()
        ren_ms.append((t1 - t0) * 1000.0)
        get_obs_ms.append((t2 - t1) * 1000.0)
        total_obs_ms.append((t2 - t0) * 1000.0)
        closed_loop_ms.append((t2 - t_step0) * 1000.0)

    cam_shapes = {}
    def _walk(d, prefix=""):
        if isinstance(d, dict):
            for k, v in d.items():
                _walk(v, f"{prefix}{k}." if prefix else f"{k}.")
        elif isinstance(d, np.ndarray) and d.ndim >= 2:
            if d.ndim == 3 and d.shape[-1] in (3, 4):
                cam_shapes[prefix.rstrip(".")] = list(d.shape)
            elif "depth" in prefix.lower():
                cam_shapes[prefix.rstrip(".")] = list(d.shape)

    _walk(obs_sample)

    saved_snap_path = None
    if snap_dir_abs is not None:
        if obs_sample is None:
            raise RuntimeError("Isaac Sim returned no observation for the requested snapshot")
        snap_dir = snap_dir_abs
        snap_dir.mkdir(parents=True, exist_ok=True)
        if any(snap_dir.glob("frame_last_*.npy")) or (snap_dir / "cameras.json").exists():
            raise FileExistsError(f"Use a fresh snapshot directory to avoid mixing reference frames: {snap_dir}")
        saved_snap_path = str(snap_dir)

        # Save RGB & depth arrays from obs_sample
        def _save_arrays(d, prefix=""):
            if isinstance(d, dict):
                for k, v in d.items():
                    _save_arrays(v, f"{prefix}{k}_" if prefix else f"{k}_")
            elif isinstance(d, np.ndarray) and d.ndim >= 2:
                stem = prefix.rstrip("_")
                if d.ndim == 3 and d.shape[-1] in (3, 4):
                    np.save(snap_dir / f"frame_last_{stem}.npy", np.ascontiguousarray(d[..., :3], dtype=np.uint8))
                elif "matrix" in stem.lower():
                    np.save(snap_dir / f"frame_last_{stem}.npy", np.ascontiguousarray(d, dtype=np.float64))
                elif "depth" in stem.lower() or d.ndim == 2:
                    np.save(snap_dir / f"frame_last_{stem}.npy", np.ascontiguousarray(d, dtype=np.float32))

        _save_arrays(obs_sample)

        # Export exact camera intrinsics, OpenCV/USD extrinsics, and depth directly from Isaac Camera objects
        cams_meta: dict[str, dict] = {}
        cam_mgr = getattr(env, "camera_manager", None)
        if cam_mgr is not None and cam_mgr.cameras and cam_mgr.camera_names:
            for cid, (cname, cam_obj) in enumerate(zip(cam_mgr.camera_names[0], cam_mgr.cameras[0], strict=True)):
                entry: dict[str, object] = {"prim_path": str(cam_obj.prim_path)}
                try:
                    K_cam = np.asarray(cam_obj.get_intrinsics_matrix(), dtype=np.float64)
                    entry["K_cam"] = K_cam.tolist()
                except Exception:
                    pass
                try:
                    K_cfg = np.asarray(cam_mgr.get_camera_intrinsics(cid, 0), dtype=np.float64)
                    entry["K_cfg"] = K_cfg.tolist()
                except Exception:
                    pass
                for axes_name in ("ros", "usd"):
                    try:
                        pos_c, quat_c = cam_obj.get_world_pose(camera_axes=axes_name)
                        pos_c = np.asarray(pos_c, dtype=np.float64).reshape(3)
                        w, x, y, z = [float(v) for v in np.asarray(quat_c).reshape(4)]
                        R = np.array(
                            [
                                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                            ],
                            dtype=np.float64,
                        )
                        T = np.eye(4, dtype=np.float64)
                        T[:3, :3] = R
                        T[:3, 3] = pos_c
                        entry[f"Twc_{axes_name}"] = T.tolist()
                    except Exception:
                        pass
                try:
                    res = cam_obj.get_resolution()
                    entry["resolution"] = [int(res[0]), int(res[1])]
                except Exception:
                    pass
                try:
                    clip = cam_obj.get_clipping_range()
                    entry["clipping_range"] = [float(clip[0]), float(clip[1])]
                except Exception:
                    pass
                if not ({"K_cam", "K_cfg"} & entry.keys() and {"Twc_ros", "Twc_usd"} & entry.keys() and "resolution" in entry):
                    raise RuntimeError(f"Missing camera calibration or resolution for {cname!r}")
                for channel, fetch, suffix in (
                    ("color", cam_obj.get_rgba, "rgb"),
                    ("depth", cam_obj.get_depth, "depth_m"),
                ):
                    observed = snap_dir / f"frame_last_vision_{cname}_{channel}.npy"
                    if not observed.is_file():
                        pixels = fetch()
                        if pixels is None:
                            raise RuntimeError(f"No {channel} data for {cname!r}")
                        data = np.asarray(pixels)
                        if channel == "color":
                            data = np.ascontiguousarray(data[..., :3], dtype=np.uint8)
                        else:
                            data = np.ascontiguousarray(data, dtype=np.float32)
                        np.save(snap_dir / f"frame_last_{cname}_{suffix}.npy", data)
                    entry[f"{channel}_saved"] = True
                cams_meta[cname] = entry
        if not cams_meta:
            raise RuntimeError("Isaac Sim returned no cameras for the requested snapshot")
        from isaacsim.core.utils.stage import get_current_stage

        _export_stage(get_current_stage(), snap_dir / "scene_flat.usdc")
        (snap_dir / "cameras.json").write_text(json.dumps(cams_meta, indent=2), encoding="utf-8")

    obs_sum = summarize_ms(total_obs_ms)
    loop_sum = summarize_ms(closed_loop_ms)
    fps = round(1000.0 / obs_sum["median_ms"], 2) if obs_sum["median_ms"] > 0 else 0.0
    fps_mean = round(1000.0 / obs_sum["mean_ms"], 2) if obs_sum["mean_ms"] > 0 else 0.0
    fps_p90 = round(1000.0 / obs_sum["p90_ms"], 2) if obs_sum["p90_ms"] > 0 else 0.0
    active_cuda_dev = int(torch.cuda.current_device()) if has_cuda else None
    vram_mb = round(torch.cuda.max_memory_allocated(dev_idx) / (1024 * 1024), 1) if has_cuda else 0.0

    report = {
        "benchmark": "isaac_sim_5.1_robodojo",
        "hardware": {
            "hostname": platform.node(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
            "isaacsim_version": getattr(isaacsim, "__version__", "5.1.0"),
            "device_id": int(dev_idx),
            "requested_device_id": int(args.device_id),
            "active_cuda_device": active_cuda_dev,
            "gpu_name": torch.cuda.get_device_name(dev_idx) if has_cuda else "none",
            "torch_max_vram_mb": vram_mb,
        },
        "task_name": task_name,
        "robot_cfg": args.env_cfg_type,
        "resolution_override": args.resolution,
        "depth_enabled": bool(snap_dir_abs is not None),
        "depth_unit": "m",
        "warmup": int(args.warmup),
        "physics_steps": int(args.physics_steps),
        "render_steps": int(args.render_steps),
        "seed": seed0,
        "sim_dt_s": float(env.dt),
        "cameras": cam_shapes,
        "snapshot_dir": saved_snap_path,
        "app_boot_s": round(app_boot_s, 3),
        "scene_init_s": round(scene_init_s, 3),
        "physics_step": summarize_ms(phys_ms),
        "render_for_capture": summarize_ms(ren_ms),
        "get_obs": summarize_ms(get_obs_ms),
        "total_obs": obs_sum,
        "closed_loop_total": loop_sum,
        "obs_fps_median": fps,
        "obs_fps_mean": fps_mean,
        "obs_fps_p90": fps_p90,
        "closed_loop_fps_median": round(1000.0 / loop_sum["median_ms"], 2) if loop_sum["median_ms"] > 0 else 0.0,
        "wall_s": round(time.perf_counter() - t_start, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[isaac_sim_5.1] {task_name}: boot={report['app_boot_s']}s init={report['scene_init_s']}s "
        f"phys={report['physics_step']['median_ms']}ms render={report['render_for_capture']['median_ms']}ms "
        f"get_obs={report['get_obs']['median_ms']}ms total_obs={obs_sum['median_ms']}ms ({fps} FPS)",
        flush=True,
    )


if __name__ == "__main__":
    main()
