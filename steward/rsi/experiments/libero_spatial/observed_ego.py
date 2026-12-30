"""Record the code actually started and count wrist-view merges from the pick executor."""

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

from steward.ego import universal_runtime, vlm_grounder

from steward import cli

output = Path(os.environ["RSI_RECEIPT"])
modules = (universal_runtime, vlm_grounder)
counts = {"wrist_merge_completed": 0, "placement_claims": 0}
place = universal_runtime.NativeEgoRuntime._execute_place
start = cli._start_ego
merge = universal_runtime.NativeEgoRuntime._merge_camera_detections


def record():
    data = {
        "modules": {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules},
        **counts,
    }
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(output)


def observed_merge(self, *args, **kwargs):
    result = merge(self, *args, **kwargs)
    if sys._getframe(1).f_code is universal_runtime.NativeEgoRuntime._execute_pick.__code__:
        counts["wrist_merge_completed"] += 1
        record()
    return result


def observed_place(self, job, plan):
    try:
        return place(self, job, plan)
    finally:
        post = getattr(job, "postcondition", None) or {}
        if post.get("placementVerified") is True or post.get("on_target") is True:
            counts["placement_claims"] += 1
            record()


def observed_start(*args, **kwargs):
    runtime, api = start(*args, **kwargs)
    if not isinstance(runtime, universal_runtime.NativeEgoRuntime):
        raise TypeError("Expected universal Ego")
    record()
    return runtime, api


universal_runtime.NativeEgoRuntime._merge_camera_detections = observed_merge
universal_runtime.NativeEgoRuntime._execute_place = observed_place
cli._start_ego = observed_start
runpy.run_path(os.environ["RSI_EGO_BOOT"], run_name="__main__")
