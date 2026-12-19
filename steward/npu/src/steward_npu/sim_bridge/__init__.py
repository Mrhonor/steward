"""High-performance Ascend NPU simulation & rendering bridge (`steward_npu.sim_bridge`).

Host-safe lazy exports: importing ``SceneCache``, ``ShmFrameBuffer``, or
``SceneSnapshot`` in the simulator host process never imports ``torch``;
``DeferredPBRShader`` is loaded lazily on first access inside the NPU worker.
"""
from __future__ import annotations

from .cache import SceneCache, compute_fast_sapien_key, compute_scene_fingerprint
from .scene_spec import SceneSnapshot
from .shm_ipc import ShmFrameBuffer, ShmWriterCache

__all__ = [
    "DeferredPBRShader",
    "SceneCache",
    "SceneSnapshot",
    "ShmFrameBuffer",
    "ShmWriterCache",
    "build_directional_shadow_camera",
    "compute_fast_sapien_key",
    "compute_scene_fingerprint",
    "export_usd_to_snapshot",
    "write_episode_pack",
]


def __getattr__(name: str):
    if name in ("DeferredPBRShader", "build_directional_shadow_camera"):
        from . import pbr_shader

        return getattr(pbr_shader, name)
    if name in ("export_usd_to_snapshot", "write_episode_pack"):
        from . import usd_export

        return getattr(usd_export, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
