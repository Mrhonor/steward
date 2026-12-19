"""Prepare a static three-camera example from the repository's AgileX robot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def prepare_fixture(asset: Path, out_dir: Path) -> None:
    """Compose the robot with one directional light and export square-pixel camera calibration."""
    from pxr import Gf, Usd, UsdGeom, UsdLux

    asset = asset.resolve(strict=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths.append(str(asset))
    # Match the conversion units in steward/assets/agilex/runtime/report.json.
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    light = UsdLux.DistantLight.Define(stage, "/KeyLight")
    light.CreateIntensityAttr(1200.0)
    light.CreateAngleAttr(0.5)
    light.AddRotateXYZOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(24, -32, 25))

    cameras = {}
    transforms = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Camera):
            continue
        path = str(prim.GetPath())
        if "top_camera_link" in path:
            name = "head"
        elif "/fr/" in path:
            name = "wrist_right"
        else:
            name = "wrist_left"
        if name in cameras:
            raise ValueError(f"Ambiguous camera {name!r} at {path}")
        cam = UsdGeom.Camera(prim)
        focal = 320 * cam.GetFocalLengthAttr().Get() / cam.GetHorizontalApertureAttr().Get()
        cameras[name] = {
            "resolution": [320, 240],
            "K_cam": [[focal, 0, 160], [0, focal, 120], [0, 0, 1]],
            "Twc_usd": np.asarray(transforms.GetLocalToWorldTransform(prim)).T.tolist(),
            "clipping_range": list(cam.GetClippingRangeAttr().Get()),
        }
    if set(cameras) != {"head", "wrist_left", "wrist_right"}:
        raise ValueError(f"Expected head and two wrist cameras in {asset}")
    if not stage.GetRootLayer().Export(str(out_dir / "agilex.usda")):
        raise RuntimeError(f"Cannot export AgileX layer to {out_dir}")
    (out_dir / "cameras.json").write_text(json.dumps(cameras, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=Path(__file__).resolve().parents[2] / "assets/agilex/robot.usd")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare_fixture(args.asset, args.out_dir)
