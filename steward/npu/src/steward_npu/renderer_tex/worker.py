"""NPU side: resident T2 render worker (one card, one process).

Protocol on stdin/stdout, one pickled dict of plain Python values per message (``protocol.py``):
  {"op": "ping"}                                        -> {"ok", "timing"}  (answered once imports are done)
  {"op": "load", "key", "pack", "texpack", "entities"}  -> {"ok", "timing"}
  {"op": "render", "key", "poses", "intrinsics", "world_from_camera", "near", "far",
   "width", "height", "cull", "shm"}                    -> {"ok", "timing"}
Rendered RGB (uint8 HxWx3), depth (float32 HxW, metres, far plane where nothing is hit)
and the MuJoCo segmentation (int32 HxWx2: objid, objtype; -1 background) are written
into the caller-owned shared-memory block ``shm``.
"""

import os
import sys
import time
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from steward_npu.renderer_tex import paths, protocol
from steward_npu.renderer_tex.codes import segmentation_tables


def _attach(name, cache):
    block = cache.get(name)
    if block is None:
        block = shared_memory.SharedMemory(name=name)
        try:  # the client owns and unlinks the block
            resource_tracker.unregister(block._name, "shared_memory")
        except Exception:
            pass
        cache[name] = block
    return block


def memory_fraction():
    """Card memory fraction for the worker: ``STEWARD_NPU_TEX_MEMORY_FRACTION``, default 0.4."""
    fraction = float(os.environ.get("STEWARD_NPU_TEX_MEMORY_FRACTION", "0.4"))
    if not 0 < fraction <= 1:
        raise ValueError(f"STEWARD_NPU_TEX_MEMORY_FRACTION must be in (0, 1], got {fraction}")
    return fraction


def pin_memory_fraction(npu, fraction, device=0):
    """Set ``fraction`` on ``device`` and make later ``set_per_process_memory_fraction`` calls keep it.

    Large textured scenes may need more than the standalone renderer's default budget.
    ``npu`` is the ``torch.npu`` module.
    """
    setter = npu.set_per_process_memory_fraction
    setter(fraction, device)

    def keep(_requested, target=None):
        setter(fraction, device if target is None else target)

    npu.set_per_process_memory_fraction = keep


def batch_budget_bytes(npu, fraction):
    """Limit MuJoCo batch preflight to the worker quota and any smaller explicit HBM cap."""
    quota = int(npu.get_device_properties(0).total_memory * fraction)
    cap = os.environ.get("STEWARD_NPU_HBM_BUDGET_MB")
    if cap is None:
        return quota
    if int(cap) <= 0:
        raise ValueError("STEWARD_NPU_HBM_BUDGET_MB must be positive")
    return min(quota, int(cap) * 1024**2)


def main():
    started = time.perf_counter()
    sys.path.insert(0, str(paths.t2_source_dir()))
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    fraction = memory_fraction()
    pin_memory_fraction(torch.npu, fraction)
    budget = batch_budget_bytes(torch.npu, fraction)
    from proxy2real_render.pipeline import Renderer
    from proxy2real_render.scene import CameraView, Frame, pose7_to_mat

    vendor = paths.vendor_dir()
    if not (vendor / "op_api" / "lib" / "libcust_opapi.so").is_file():
        raise RuntimeError(f"Compiled Ascriptor operators not found in {vendor}")
    imported = time.perf_counter() - started
    scenes, blocks = {}, {}
    stdin, stdout = sys.stdin.buffer, PROTOCOL
    while True:
        try:
            message = protocol.receive(stdin)
        except EOFError:
            return
        try:
            begin = time.perf_counter()
            if message["op"] == "ping":
                reply = {"ok": True, "timing": {"worker_import_s": imported}}
            elif message["op"] == "load":
                if message["key"] not in scenes:
                    shim = SimpleNamespace(benchmark="steward", hbm_budget_bytes=budget,
                                           geometry=Path(message["pack"]),
                                           scene=Path(message["texpack"]), texture_store=None,
                                           poses=np.zeros((1, int(message["entities"]), 7)))
                    renderer = Renderer(shim, vendor)
                    with np.load(message["pack"]) as pack:
                        table = segmentation_tables(pack["tri_geom"])
                    # last row (-1, -1) is the background: a clamped miss id gathers to it on device
                    code = torch.tensor(table, device="npu:0")
                    torch.npu.synchronize()
                    scenes[message["key"]] = (renderer, code)
                reply = {"ok": True, "timing": {"load_s": time.perf_counter() - begin, "worker_import_s": imported}}
            elif message["op"] == "render":
                renderer, code = scenes[message["key"]]
                height, width = int(message["height"]), int(message["width"])
                view = CameraView("cam", tuple(float(x) for x in message["intrinsics"]),
                                  np.asarray(message["world_from_camera"], np.float64), height, width,
                                  cull=float(message.get("cull", 1.0)), near=float(message["near"]))
                poses = pose7_to_mat(np.asarray(message["poses"], np.float64), normalize=True)
                with torch.no_grad():
                    image = renderer.render(renderer.prepare_views(Frame(0, poses, (view,))))[0]
                    triangle = image.triangle_raw.reshape(height, width).long()
                    index = torch.clamp(triangle, max=code.shape[0] - 1)
                    ids = code[index]  # (H, W, 2) objid, objtype
                    depth = image.depth_raw_bits.reshape(height, width).to(torch.int32).view(torch.float32)
                    depth = torch.where(ids[..., 1] == -1, torch.full_like(depth, float(message["far"])), depth)
                    renderer.synchronize()
                    device_s = time.perf_counter() - begin
                    block = _attach(message["shm"], blocks)
                    pixels = height * width
                    torch.from_numpy(np.ndarray((height, width, 3), np.uint8, block.buf, 0)).copy_(
                        image.rgb.reshape(height, width, 3))
                    torch.from_numpy(np.ndarray((height, width), np.float32, block.buf, pixels * 3)).copy_(depth)
                    torch.from_numpy(np.ndarray((height, width, 2), np.int32, block.buf, pixels * 7)).copy_(ids)
                readback_s = time.perf_counter() - begin - device_s
                reply = {"ok": True, "timing": {"device_s": device_s, "readback_s": readback_s,
                                                "worker_s": time.perf_counter() - begin}}
            else:
                raise ValueError(f"Unknown request {message.get('op')!r}")
        except Exception as error:  # report to the client; keep serving other scenes
            import traceback

            traceback.print_exc()
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"[:3000]}
        protocol.send(stdout, reply)


if __name__ == "__main__":
    PROTOCOL = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # library prints go to stderr, never into the protocol stream
    main()
