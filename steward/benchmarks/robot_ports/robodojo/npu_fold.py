"""Kit-free X5 fold_clothes episode with separate rigid and deformable AscendC passes."""
import json

import numpy as np

from dojo_tasks import TASKS
from fold_goal import FoldGoal
from npu_cloth import NpuCloth
from npu_dynamics import NpuWorld
from npu_garment import GarmentView
from physx_stack import StackScene, load_arms, matrix
from steward.ego.lite_port_motion import Rig


class NpuFold(StackScene):
    """Exchange X5 pad motion and garment contact loads on the NPU every 4 ms."""

    def __init__(self, profile, assets, task, path, *, device, compress_table=False):
        layout = json.loads(path.read_bytes())
        if (set(layout["Garment"]) != {"Top_Long"} or len(layout["Garment"]["Top_Long"]) != 1
                or any(task != "fold_clothes_random" or obj.get("type") != "cluttered"
                       for entries in layout.get("Rigid", {}).values() for obj in entries)):
            raise ValueError("Expected one Top_Long and only layout clutter for the random variant")
        self.clutter = None
        self.limit, self.instruction = TASKS["fold_clothes"]
        self.configure(profile)
        self.goal = FoldGoal(assets, layout)
        self.world = NpuWorld(device, garment=True, compress_table=compress_table)
        try:
            table = layout["Table"]
            self.world.box("table", table["default_pos"] + table["default_ori"],
                           np.array(table["scale"])/2, [0.]*3, 0.)
            load_arms(self.world, profile, assets)
            stand, = layout["Geometry"]["camera_stand"]
            self.stand = matrix(stand["default_pos"] + stand["default_ori"])
            if layout.get("Rigid"):
                from npu_fold_clutter import FoldClutter
                self.clutter = FoldClutter(profile, assets, layout, self.world.device)
            self.refresh()
            self.home = {s: self.frames[s+"_link6"] for s in "LR"}
            self.view = GarmentView(assets, layout, Rig("robodojo-arx-x5"), self.world.device)
            self.cloth = NpuCloth(self.view.mesh, layout, self.world.device, pads=self.world.pads,
                                  hulls=self.world.finger_meshes, compress_table=compress_table)
            self.world.cloth = self.cloth
            self.cloth.settle()
            self.view.update(self.vertices, self.state())
        except BaseException:
            self.close()
            raise

    @property
    def vertices(self):
        return self.cloth.vertices

    def body_frames(self):
        frames = self.world.frames()
        if self.clutter is not None:
            frames.update(self.clutter.frames())
        return frames

    def capture(self, name, spec):
        if self.clutter is not None:
            self.view.frames.update(self.clutter.frames())
        return self.view.render(name, K=spec["K"], world_from_optical=self.camera(name))

    def step(self, action):
        self.drive(action)
        q = self.state()
        if self.clutter is not None:
            self.clutter.advance(q)
            self.refresh()
        self.view.update(self.vertices, q)
        self.success = self.goal.update(self.vertices, q, [self.at_origin(s) for s in "LR"])

    @property
    def done(self):
        return self.goal.violation or super().done

    def close(self):
        try:
            if hasattr(self, "view"):
                self.view.close()
        finally:
            if hasattr(self, "cloth"):
                self.cloth.close()
            self.world.close()
