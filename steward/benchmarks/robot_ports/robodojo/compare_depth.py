"""Measure optical depth and wrist motion against the two pinned RoboDojo X5 recordings.

Provide the official depth HDF5 and the original replay output folder. For
stack_blocks also pass the matching frozen --poses and choose --backend.
Only a contiguous run from reset with three complete views is comparable.
"""
import argparse
import csv
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

import camera_check
import compare_demo_views as stack
import replay_fold as fold


def garment_pixels(jpeg):
    """Estimate the blue shirt and nearby white trim in the recorded head image."""
    import cv2

    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (480, 640, 3):
        raise ValueError("Expected a 640x480 head JPEG")
    crop = np.s_[135:384, 145:498]
    b, g, r = cv2.split(image[crop].astype(np.int16))
    blue = (b-r >= 28) & (g-r >= 12) & (b >= 142) & (b >= g)
    light = (b >= 202) & (g >= 187) & (b-r >= 5) & (g-r >= -2) & (b >= g-4)
    near = cv2.dilate(blue.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    selected = (blue | (light & (near != 0))).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(selected)
    result = np.zeros(image.shape[:2], dtype=bool)
    result[crop] = np.isin(labels, np.flatnonzero(stats[1:, 4] >= 200)+1)
    return result


class DepthErrors:
    """Accumulate pixel counts and integer absolute errors, without averaging frame means."""

    def __init__(self):
        self.pairs = self.common = self.union = self.signed = 0
        self.histogram = np.zeros(65536, dtype=np.int64)

    def add(self, reference, actual, region=None):
        """Exclude missing and saturated rays. Reject a view with no joint hit."""
        if any(array is None or array.dtype != np.uint16 or array.shape != (480, 640)
               for array in (reference, actual)):
            raise ValueError("Expected two 640x480 uint16 optical depths in millimetres")
        a = (reference != 0) & (reference != 65535)
        b = (actual != 0) & (actual != 65535)
        if region is not None:
            a &= region
            b &= region
        common = a & b
        delta = actual[common].astype(np.int32) - reference[common]
        if not delta.size:
            raise ValueError("No valid depth overlap")
        error = np.abs(delta)
        union = int(np.count_nonzero(a | b))
        self.pairs += 1
        self.common += delta.size
        self.union += union
        self.signed += int(delta.sum())
        hist = np.bincount(error)
        self.histogram[:len(hist)] += hist
        return dict(mae_mm=float(error.mean()), bias_mm=float(delta.mean()),
                    within_5mm=float((error <= 5).mean()), hits=delta.size, union=union)

    def summary(self):
        if not self.pairs:
            raise ValueError("No paired depth frames")
        counts = self.histogram.cumsum()
        return dict(pairs=self.pairs, hits=self.common, union=self.union,
                    hit_iou=self.common/self.union, mae_mm=float(self.histogram @ np.arange(65536))/self.common,
                    bias_mm=self.signed/self.common, p95_mm=int(counts.searchsorted(.95*self.common)),
                    within_1mm=int(counts[1])/self.common, within_5mm=int(counts[5])/self.common)


def measure(h5, folder, frames, *, garment):
    """Match the JPEG saved by each render before using the recording's depth."""
    import cv2

    if not frames or list(frames) != list(range(len(frames))):
        raise ValueError("Expected a contiguous sequence starting at reset")
    errors = {name: DepthErrors() for name in stack.CAMERAS}
    pooled, shirt = DepthErrors(), DepthErrors()
    rows = []
    for t in frames:
        for name, camera in errors.items():
            stream = h5["vision/"+name]
            stem = f"{name}_{t}"
            jpeg = bytes(stream["colors"][t])
            if (folder/"reference"/(stem+".jpg")).read_bytes() != jpeg:
                raise ValueError(f"Reference RGB does not match the depth recording for {stem}")
            path = folder/"candidate"/(stem+"_mm.png") if garment else folder/"depth_mm"/(stem+".png")
            actual = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            reference = stream["approximate_depths"][t]
            row = camera.add(reference, actual)
            pooled.add(reference, actual)
            rows.append(dict(frame=t, camera=name, **row))
            if garment and name == "cam_head":
                roi = shirt.add(reference, actual, garment_pixels(jpeg))
                rows.append(dict(frame=t, camera="head_shirt_estimate", **roi))
    depths = dict(overall=pooled.summary(), cameras={name: item.summary() for name, item in errors.items()})
    if garment:
        depths["head_shirt_estimate"] = shirt.summary()
    return depths, rows


def stack_motion(poses):
    """Use only verified transforms. The public archive has no measured joint arrays."""
    frames, cameras = stack.read_poses(poses)
    return dict(frames=frames, cameras=cameras, names=np.asarray(stack.NAMES))


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(demo, run, poses, backend):
    """Use the identity of the recording and replay to select a paired experiment."""
    import h5py

    raw = (run/"report.json").read_bytes()
    report = json.loads(raw)
    digest = file_digest(demo)
    garment = digest == fold.DEPTH_SHA256
    if garment:
        if poses is not None or backend != "npu" or report["demo_sha256"] not in (fold.DEMO_SHA256, digest):
            raise ValueError("Expected a fold_clothes NPU replay and its own trajectory")
        folder, frames = run, report["samples"]
        if frames != list(range(report["transitions"]+1)):
            raise ValueError("Run replay_fold.py with --all-frames")
        trajectory = np.load(run/"trajectory.npz", allow_pickle=False)
    elif digest == stack.DEPTH_SHA256:
        if (poses is None or report["demo_sha256"] not in (stack.DEMO_SHA256, digest)
                or report["transforms_sha256"] != stack.POSE_SHA256
                or report["cameras_sha256"] != stack.CAMERA_SHA256):
            raise ValueError("Expected the synchronized stack_blocks poses and replay")
        trajectory = nullcontext(stack_motion(poses))
        folder, frames = run/backend, list(range(stack.STEPS))
        if set(report[backend]["frames"]) != {str(t) for t in frames}:
            raise ValueError("Run compare_demo_views.py for all frames")
    else:
        raise ValueError("Expected the pinned fold_clothes or stack_blocks depth recording")
    with trajectory as data, h5py.File(demo, "r") as h5:
        motion = camera_check.compare(h5, data, allow_prefix=garment)
        if motion["frames"] != len(frames):
            raise ValueError("Different trajectory and RGB-D lengths")
        depth, rows = measure(h5, folder, frames, garment=garment)
    return dict(depth_sha256=digest, replay_demo_sha256=report["demo_sha256"], backend=backend,
                replay_report_sha256=hashlib.sha256(raw).hexdigest(),
                trajectory_sha256=file_digest(run/"trajectory.npz" if garment else poses),
                motion=motion, depth=depth), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("demo", "run", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--backend", choices=("npu", "cpu"), default="npu")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    report, rows = compare(args.demo, args.run, args.poses, args.backend)
    args.out.mkdir(parents=True)
    with (args.out/"depth.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.out/"report.json").write_text(result+"\n", encoding="utf8")
    print(json.dumps(report["depth"]["overall"]))


if __name__ == "__main__":
    main()
