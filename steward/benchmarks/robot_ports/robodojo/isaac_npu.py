"""Kit-free X5 control and RGB-D on a single visible Ascend 910B."""
from functools import partial

from isaac_cpu import KitFree
from npu_dynamics import NpuWorld
from physx_stack import StackScene


class NpuStack(StackScene):
    def __init__(self, profile, assets, task, layout, *, device):
        from npu_view import NpuView

        def make_view(meshes, assets, saved):
            return NpuView(meshes, assets, saved, self.world.device)

        super().__init__(profile, assets, task, layout, partial(NpuWorld, device), make_view)

    def body_frames(self):
        return self.world.frames()

    def close(self):
        try:
            if hasattr(self, "view"):
                self.view.close()
        finally:
            self.world.close()


class IsaacNpu(KitFree):
    renderer = "ascend-t2-isaac-npu"

    def __init__(self, profile, assets, task, path, device=0, *, compress_table=False, conveyor_mode="surface"):
        if conveyor_mode != "surface" and "conveyor" not in task:
            raise ValueError("Graph drive requires an X5 conveyor task")
        if compress_table and task not in {"fold_clothes", "fold_clothes_random"}:
            raise ValueError("Table-layer compression requires fold_clothes")
        factory = NpuStack
        if task in {"fold_clothes", "fold_clothes_random"}:
            from npu_fold import NpuFold
            factory = partial(NpuFold, compress_table=True) if compress_table else NpuFold
        elif task not in {"stack_blocks", "stack_blocks_by_language"}:
            from npu_tasks import NpuTasks
            factory = partial(NpuTasks, conveyor_mode=conveyor_mode)
            self.renderer = NpuTasks.renderer
        super().__init__(profile, assets, task, path, "StewardNPU", partial(factory, device=device))

    def cloth_grasps(self):
        """Report actual attached particles by hand, or no override for the rigid solver."""
        if hasattr(self.engine, "cloth"):
            return dict(zip("LR", self.engine.cloth.counts, strict=True))
        return None

    def contacts(self):
        """Rigid contact pairs, or compliant grasp attachments for the garment pilot."""
        if hasattr(self.engine, "cloth"):
            return self.engine.cloth.attachments()
        if hasattr(self.engine, "solver"):
            return self.engine.contacts()
        return self.engine.world.contacts()

    def evidence(self):
        if hasattr(self.engine, "solver"):
            return self.engine.evidence()
        world = self.engine.world
        view = self.engine.view.evidence()
        result = dict(physics_device=str(world.device), render_device=view["device"],
                      physics_steps=int(world.host[0]), render_frames=view["frames"],
                      solver="ascendc-x5-impulses", kernel_sha256=world.digest, view=view)
        if hasattr(self.engine, "cloth"):
            result.update(solver="ascendc-x5-garment", cloth=self.engine.cloth.evidence())
            if getattr(self.engine, "clutter", None) is not None:
                result["clutter"] = self.engine.clutter.solver.evidence()
        return result
