"""Compare the host and device constraint paths under one mild arm command."""
import csv
import os
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from check_dynamics import action_dict
from cpu import Cpu
from dojo_contact import GRASP_TASKS
from npu_constraints import NpuConstraints
from npu_tasks import TASKS, _device
from port import Rig, layout_file


class Trial(Cpu):
    def physics_tick(self):
        self.solver.step(self.data)

    def refresh(self):
        self.solver.refresh(self.data)


def compare(profile, assets, task, device):
    args = profile, assets, task, layout_file(assets, task, 0, 0)
    backend = Trial(*args)
    solver = backend.solver = NpuConstraints(backend.model, device, pads=backend.goal.task in GRASP_TASKS)
    reference = Cpu(*args)
    reference.model.opt.cone = mj.mjtCone.mjCONE_PYRAMIDAL
    q = list(backend.state().values())
    action = np.array([*q[:6], 1., *q[8:14], 1.])
    error = []
    elapsed = 0.
    for i in range(25):
        action[0] = q[0] + .08 * np.sin((i+1)*2*np.pi/25)
        action[7] = q[8] - .08 * np.sin((i+1)*2*np.pi/25)
        target = action_dict(action)
        start = time.perf_counter()
        backend.step(target)
        elapsed += time.perf_counter()-start
        reference.step(target)
        a, b = backend.data, reference.data
        if a.warning.number.any() or b.warning.number.any() or not np.isfinite(a.qvel).all():
            raise RuntimeError(f"Invalid dynamics at {task}/{i}")
        delta = (a.qpos[:16]-b.qpos[:16]).reshape(2, 8)
        moving = backend.model.jnt_type == mj.mjtJoint.mjJNT_FREE
        centers = backend.model.jnt_bodyid[moving]
        drift = np.linalg.norm(a.xpos[centers]-b.xpos[centers], axis=-1)
        error.append((np.max(abs(delta[:, :6])), np.max(abs(delta[:, 6:]))*1000, drift.max(initial=0.)*1000))
        if backend.done or reference.done:
            break
    if solver.ticks != len(error)*10:
        raise RuntimeError(f"Incomplete device solve for {task}")
    return [task, len(error), solver.ticks, solver.rows, solver.capped, *[f"{x:.9f}" for x in np.max(error, axis=0)],
            f"{elapsed:.5f}"]


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    device = _device(0)
    profile = Rig("robodojo-arx-x5").profile
    assets = Path(os.environ["ROBODOJO_ASSETS"])
    with args.out.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("task", "controls", "ticks", "constraint_rows", "sweep_limit_ticks",
                         "peak_arm_rad", "peak_finger_mm", "peak_free_body_mm", "device_loop_s"))
        for task in sorted(TASKS):
            writer.writerow(compare(profile, assets, task, device))
            stream.flush()


if __name__ == "__main__":
    main()
