"""Optional hardware comparison: native MuJoCo vs the T2 texture backend.

Builds a Steward scenario, poses the robot joints along a short deterministic trajectory and
renders every robot camera (RGB + depth + segmentation, as WorldSim does) with each backend
on the same states. Writes a JSON report and native | backend side-by-side PNGs.

usage: compare_renderer_tex.py --scene toy|kitchen|cobot --out DIR [--frames N]
       [--backends native,npu_tex]
Requires NPU_DEVICE for the NPU backend.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scene", choices=["toy", "kitchen", "cobot", "open-objects"], required=True)
parser.add_argument("--import-root", type=Path, default=None,
                    help="open-objects: data root holding the assets imported by assets/open-objects/import.sh")
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--frames", type=int, default=20)
parser.add_argument("--backends", default="native,npu_tex")
parser.add_argument("--appearance", default=None, help="passed to WorldSim when set (e.g. textured)")
parser.add_argument("--tag", default="", help="suffix for output file names")
args = parser.parse_args()
if args.scene == "toy":
    os.environ["STEWARD_ASSEMBLY_PROFILE"] = "toy"

import mujoco
import numpy as np
from steward import assembly_profile
from steward.authoring import service as authoring
from steward.world.camera_optics import clip_planes
from steward.world.sim import WorldSim

assembly_profile.apply_defaults()
NATIVE = mujoco.Renderer


OPEN_OBJECTS = ["libero-white-bowl", "libero-akita-black-bowl", "libero-plate", "libero-porcelain-mug",
                "libero-wooden-tray", "robocasa-kettle", "robocasa-pot", "robocasa-tray", "robocasa-tupperware",
                "robocasa-basket"]
TABLE_CAMERA = {"name": "table_view", "pos": [1.55, -2.05, 1.35], "target": [0.6, -1.0, 0.8], "fovy": 40}
# The Steward robot camera sizes (head, wide, hand), rendered from one fixed camera over the table.
TABLE_SIZES = ((2560, 1920), (480, 360), (848, 480))


def build_open_objects():
    """Kitchen room + dining table + the ten imported textured objects, textured appearance."""
    from types import SimpleNamespace
    from steward.assets.library import instantiate
    from steward.math3d import quat_from_yaw
    from steward.scene.mjcf import build_mjcf
    from steward.scene.schema import SceneState, SpatialLayers, pose

    svc = authoring.AuthoringService(args.import_root)
    for name, (generator, params) in {"kitchen-room": ("building", {"width": 6.0, "depth": 5.0}),
                                      "dining-table": ("dining_table", {})}.items():
        try:
            svc.library.get(name)
        except Exception:
            created = svc.create_asset(generator=generator, params=params)
            svc.library.publish(name, created["template"], meta={"generator": generator, "params": params},
                                validation=created["validation"])
    placements = [("w:room", "kitchen-room", (0.0, 0.0, 0.0)), ("w:table-1", "dining-table", (0.6, -0.9, 0.0))]
    placements += [(f"w:obj-{i}", name, (0.15 + 0.22 * (i % 5), -1.15 + 0.32 * (i // 5), 0.75))
                   for i, name in enumerate(OPEN_OBJECTS)]
    scene = SceneState(mode="world", layers=SpatialLayers(regions=[]))
    for eid, asset, (x, y, z) in placements:
        record = svc.library.get(asset)
        scene.entities.append(instantiate(record["template"], eid, pose([x, y, z], quat_from_yaw(0.0)),
                                          asset={"id": asset, "version": record["version"]}))
    built = build_mjcf(scene, extra_cameras=[TABLE_CAMERA], appearance="textured")
    model = built.compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = 2560, 1920
    data = mujoco.MjData(model)
    built.apply_initial(model, data)
    mujoco.mj_forward(model, data)
    return SimpleNamespace(model=model, data=data, _shade=lambda renderer: None)


def build(root):
    svc = authoring.AuthoringService(str(root))
    name = {"toy": ("build_toy_assembly", "toy-assembly"), "kitchen": ("build_default_kitchen", "phase0-kitchen"),
            "cobot": ("build_cobot_kitchen", "cobot-kitchen")}[args.scene]
    getattr(authoring, name[0])(svc)
    return authoring.AuthoringService(str(root)).load_scenario(name[1])["sceneState"]


def states(sim, frames):
    """Robot joint configurations: hinge/slide joints swept by small deterministic sinusoids."""
    model, data = sim.model, sim.data
    base = data.qpos.copy()
    joints = [j for j in range(model.njnt) if int(model.jnt_type[j]) in (2, 3)]
    out = []
    for i in range(frames):
        q = base.copy()
        for k, j in enumerate(joints):
            adr = int(model.jnt_qposadr[j])
            low, high = model.jnt_range[j] if model.jnt_limited[j] else (-0.3, 0.3)
            span = 0.15 * float(high - low)
            q[adr] = np.clip(base[adr] + span * np.sin(0.4 * i + k), low, high)
        out.append(q)
    return out


def render_all(sim, cls, qs, cameras):
    model, data = sim.model, sim.data
    renderers, frames, timing, breakdown = {}, [], {c["key"]: [] for c in cameras}, {}
    for q in qs:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        frame = {}
        for cam in cameras:
            key = (cam["width"], cam["height"])
            begin = time.perf_counter()
            if key not in renderers:
                renderers[key] = cls(model, cam["height"], cam["width"])
            renderer = renderers[key]
            with clip_planes(model, cam["sensor"]):
                renderer.update_scene(data, camera=cam["mj_camera"])
                sim._shade(renderer)
                rgb = renderer.render().copy()
                renderer.enable_depth_rendering(); depth = renderer.render().copy(); renderer.disable_depth_rendering()
                renderer.enable_segmentation_rendering(); seg = renderer.render().copy(); renderer.disable_segmentation_rendering()
            timing[cam["key"]].append(time.perf_counter() - begin)
            if getattr(renderer, "last_timing", None) is not None:
                breakdown.setdefault(cam["key"], []).append(renderer.last_timing)
            frame[cam["key"]] = (rgb, depth, seg)
        frames.append(frame)
    for renderer in renderers.values():
        renderer.close()
    return frames, timing, breakdown


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    extra = {"appearance": args.appearance} if args.appearance else {}
    cameras = []
    if args.scene == "open-objects":
        sim = build_open_objects()
        cameras = [dict(key=f"table|{w}x{h}", sensor={"id": f"table_{w}x{h}"}, mj_camera=TABLE_CAMERA["name"],
                        width=w, height=h) for w, h in TABLE_SIZES]
        robots = []
    else:
        sim = WorldSim(build(args.out / "data_root"), seed=0, freeze_idle=True, **extra)
        sim.step(50)
        robots = list(sim.robots)
    for rid in robots:
        for sensor in sim.robot_cameras(rid):
            cameras.append(dict(key=f"{rid}|{sensor['id']}", sensor=sensor, mj_camera=sim.robot_camera_name(rid, sensor["id"]),
                                width=sensor["intrinsics"]["width"], height=sensor["intrinsics"]["height"]))
    qs = states(sim, args.frames)
    model = sim.model
    report = {"scene": args.scene, "appearance": args.appearance, "frames": args.frames,
              "model": {"ngeom": int(model.ngeom), "nmesh": int(model.nmesh), "ntex": int(model.ntex),
                        "geom_types": {int(t): int((model.geom_type == t).sum()) for t in np.unique(model.geom_type)}}, "setup_s": time.perf_counter() - t0, "backends": {}}
    results = {}
    for backend in args.backends.split(","):
        if backend == "native":
            cls = NATIVE
        elif backend == "npu_tex":
            from steward_npu.renderer_tex.tex_renderer import TexNpuRenderer as cls
        else:
            raise SystemExit(f"unknown backend {backend}")
        begin = time.perf_counter()
        try:
            frames, timing, breakdown = render_all(sim, cls, qs, cameras)
        except Exception as error:  # e.g. a backend that rejects this scene's geometry
            import traceback
            traceback.print_exc()
            report["backends"][backend] = {"error": f"{type(error).__name__}: {error}"[:2000]}
            print(backend, "ERROR", report["backends"][backend]["error"], flush=True)
            continue
        total = time.perf_counter() - begin
        results[backend] = frames
        np.savez_compressed(args.out / f"last_frame_{args.scene}{args.tag}_{backend}.npz",
                            **{f"{k}/{n}": a for k, v in frames[-1].items() for n, a in zip(("rgb", "depth", "seg"), v)})
        report["backends"][backend] = {
            "total_s": total,
            "cameras": {k: {"first_s": v[0], "warm_median_s": float(np.median(v[1:])) if len(v) > 1 else None,
                            "warm_mean_s": float(np.mean(v[1:])) if len(v) > 1 else None} for k, v in timing.items()},
            "adapter_timing_first_last": {k: [v[0], v[-1]] for k, v in breakdown.items()}}
        print(backend, json.dumps(report["backends"][backend], default=str), flush=True)
    if "native" in results:
        from PIL import Image
        for backend, frames in results.items():
            if backend == "native":
                continue
            stats = {}
            for cam in cameras:
                key = cam["key"]
                p, dz, ids, hits = [], [], [], []
                for nf, bf in zip(results["native"], frames):
                    (nr, nd, ns), (br, bd, bs) = nf[key], bf[key]
                    p.append(psnr(nr, br))
                    both = (ns[..., 0] >= 0) & (bs[..., 0] >= 0)
                    hits.append(float(((ns[..., 0] >= 0) == (bs[..., 0] >= 0)).mean()))
                    if both.any():
                        dz.append(float(np.median(np.abs(nd - bd)[both])))
                        ids.append(float((ns[both] == bs[both]).all(axis=-1).mean()))
                stats[key] = {"psnr_rgb_mean": float(np.mean(p)), "hit_agree_mean": float(np.mean(hits)),
                              "depth_absdiff_median_m": float(np.median(dz)) if dz else None,
                              "seg_agree_on_both_mean": float(np.mean(ids)) if ids else None}
                last = len(frames) - 1
                native_rgb = results["native"][last][key][0]
                gap = np.full((native_rgb.shape[0], max(8, native_rgb.shape[1] // 100), 3), 255, np.uint8)
                strip = np.concatenate([native_rgb, gap, frames[last][key][0]], axis=1)
                image = Image.fromarray(strip)
                if image.width > 1280:
                    image = image.resize((1280, int(image.height * 1280 / image.width)), Image.BILINEAR)
                image.save(args.out / f"sbs_{args.scene}{args.tag}_{backend}_{cam['sensor']['id']}.png")
            report["backends"][backend]["vs_native"] = stats
    (args.out / f"compare_{args.scene}{args.tag}.json").write_text(json.dumps(report, indent=1, default=str))
    print("COMPARE_OK", args.out / f"compare_{args.scene}{args.tag}.json")


if __name__ == "__main__":
    main()
