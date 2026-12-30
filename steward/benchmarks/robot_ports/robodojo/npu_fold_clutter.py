"""One-way X5 contacts with distractors alongside the deformable garment solve."""
import numpy as np

from cpu import scene
from npu_constraints import NpuConstraints
from steward.ego.lite_port_motion import rigid


class FoldClutter:
    """Drive the other rigid items from the garment solver's measured arm motion."""

    def __init__(self, profile, assets, layout, device):
        import mujoco as mj

        self.model, (items, _, _) = scene(profile, assets, dict(layout, Garment={}), False, "fold_clothes")
        self.names = [key for key, item in items.items() if item.clutter]
        self.solver = NpuConstraints(self.model, device)
        self.data = mj.MjData(self.model)
        self.joints = [self.model.actuator(i).name for i in range(self.model.nu)]
        self.previous = np.array([profile["arms"][0]["home"][name] for name in self.joints])
        self.data.qpos[:len(self.joints)] = self.data.ctrl[:] = self.previous
        self.solver.refresh(self.data)

    def advance(self, joints):
        end = np.array([joints[name] for name in self.joints])
        delta = (end - self.previous) / 10
        for tick in range(10):
            self.data.qpos[:len(end)] = self.previous + tick * delta
            self.data.qvel[:len(end)] = delta / self.model.opt.timestep
            self.data.ctrl[:] = self.previous + (tick + 1) * delta
            self.solver.step(self.data)
        self.previous = end
        self.solver.refresh(self.data)

    def frames(self):
        return {key: rigid(self.data.body(key).xpos, self.data.body(key).xmat.reshape(3, 3))
                for key in self.names}
