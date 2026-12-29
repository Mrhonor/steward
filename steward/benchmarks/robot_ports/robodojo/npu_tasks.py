"""Hybrid X5 development tasks with MuJoCo scene geometry and Ascend constraints and RGB-D."""
from cpu import Cpu
from dojo_contact import GRASP_TASKS, camera_case, round_barrel, smooth_shell
from dojo_tasks import CONFIGS, object_records


TASKS = frozenset(CONFIGS) - {"stack_blocks", "stack_blocks_by_language", "fold_clothes", "fold_clothes_random"}


def _device(index):
    if index != 0:
        raise ValueError("Pin the physical card with ASCEND_RT_VISIBLE_DEVICES and select logical device 0")
    import torch
    import torch_npu  # Registers the Ascend device and stream API.

    if not torch.npu.is_available():
        raise RuntimeError("The hybrid X5 backend requires an Ascend card")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    return device


class NpuTasks(Cpu):
    """Share the CPU task evaluator, controls and scene model, including articulated proxies."""

    renderer = "ascend-t2-mujoco-pgs"

    def __init__(self, profile, assets, task, layout, device=0, *, conveyor_mode="surface"):
        if task not in TASKS:
            raise ValueError(f"Unsupported hybrid X5 task {task}")
        if conveyor_mode != "surface" and (conveyor_mode != "graph" or "conveyor" not in task):
            raise ValueError("Graph drive requires an X5 conveyor task")
        device = _device(device)
        from npu_constraints import NpuConstraints
        from npu_scene import NpuScene

        super().__init__(profile, assets, task, layout, defer_conveyor=True)
        if task == "imitate_sorting_sequence" and not self.goal.recorded_order:
            raise FileNotFoundError("Install the RoboDojo Traj file for this sorting layout")
        # The round barrel uses the ordinary pressure limit, even on a full pinch.
        full_grip = {self.model.body(k).id for k, item in self.goal.items.items()
                     if (item.category == "pen" and not round_barrel(item))
                     or (item.category == "watch" and item.index == 2)}
        elastic = {self.model.body(k).id for k, item in self.goal.items.items()
                   if item.category in {"oil_pen", "cup"}}
        cups = {self.model.body(k).id for k, item in self.goal.items.items()
                if item.category == "cup" and item.index == 6}
        cases = {self.model.body(k).id for k, item in self.goal.items.items() if camera_case(item)}
        shells = {self.model.body(k).id for k, item in self.goal.items.items() if smooth_shell(item)}
        self.solver = NpuConstraints(self.model, device, pads=self.goal.task in GRASP_TASKS,
                                     elastic=elastic, full_grip=full_grip, thin_walls=cups,
                                     cone_only=cases, smooth_shells=shells)
        self.conveyor = None
        if "conveyor" in self.goal.items:
            from dojo_conveyor import settle, speeds
            from physx_stack import stage_for

            item = self.goal.items["conveyor"]
            path = assets / "Object/RoboDojo/Dynamic/conveyor" / f"{item.index:05d}" / "object.usdz"
            initial, graph = speeds(stage_for(path))
            settle(self.model, self.data, initial, self.physics_tick)
            self.goal.record_heights(self.data)
            self.goal.belt_speed = initial if conveyor_mode == "surface" else graph
            self.conveyor = dict(mode=conveyor_mode, reset=self.solver.evidence(),
                                 initial_speed_local=initial, speed_local=self.goal.belt_speed,
                                 velocity_world=(item.rotation[:, 0] * self.goal.belt_speed).tolist())
        self.view = NpuScene(self.model, self.data, profile, assets, task, layout, device)

    @property
    def frames(self):
        return self.view.frames(self.data)

    def populate_stage(self, scene, assets, layout):
        """Track the live X5 links and object roots. Articulated submeshes move in the renderer."""
        from pxr import Gf, UsdGeom

        frames = self.frames
        for side in "LR":
            arm = scene.reference(side, assets / "Robots/x5/ARX.usd")
            for name in frames:
                if name.startswith(side+"_"):
                    scene.ops[name] = UsdGeom.Xformable(arm.GetChild(name[2:])).MakeMatrixXform()
        for i, (name, obj, folder) in enumerate(object_records(assets, layout, include_stand=True)):
            file = "object.usd" if folder.parent.name in {"camera_stand", "photo"} else "object.usdz"
            # Keep the authored USD scale and transform precision on the child.
            prim = UsdGeom.Xform.Define(scene.stage, f"/World/object_{i}")
            prim.GetPrim().SetDisplayName(name)
            scene.reference(f"object_{i}/asset", folder / file)
            scene.ops[name] = prim.MakeMatrixXform()
            prim.AddScaleOp().Set(Gf.Vec3f(*obj["scale"]))
        if layout.get("Table"):
            cube = UsdGeom.Cube.Define(scene.stage, "/World/table")
            cube.GetSizeAttr().Set(1.)
            scene.ops["table"] = cube.MakeMatrixXform()
            cube.AddScaleOp().Set(Gf.Vec3f(*layout["Table"]["scale"]))

    def contacts(self):
        model = self.model
        return [[model.body(model.geom(i).bodyid[0]).name for i in c.geom] for c in self.data.contact]

    def physics_tick(self):
        self.solver.step(self.data)

    def refresh(self):
        self.solver.refresh(self.data)

    def capture(self, name, spec):
        return self.view.capture(self.data, name, spec, self.camera(name))

    def evidence(self):
        view = self.view.evidence()
        evidence = self.solver.evidence()
        if self.conveyor:
            for field in ("physics_steps", "constraint_rows", "solver_sweeps", "sweep_limit_ticks"):
                evidence[field] -= self.conveyor["reset"][field]
            evidence["conveyor"] = self.conveyor
        return dict(evidence, hybrid=True, render_device=view["device"],
                    render_frames=view["frames"], view=view)

    def close(self):
        if self.view is not None:
            self.view.close()
            self.view = None
