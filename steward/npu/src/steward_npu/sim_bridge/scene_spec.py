"""Simulator-agnostic scene snapshot schema for Ascend NPU rendering (SAPIEN 3 / USD / Isaac).

Any physics/simulation front-end (SAPIEN 3 / RoboTwin 2.0, Isaac Sim / OpenUSD,
MuJoCo / ManiSkill) produces a ``SceneSnapshot`` once per static scene topology,
which feeds directly into ``SceneCache``, Ascend C T2 visibility rasterization,
and ``DeferredPBRShader`` with zero simulator-specific coupling.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class SceneSnapshot:
    """Normalized static geometry, PBR materials, textures, and lighting for NPU rendering.

    All array layouts match ``SceneCache`` and ``DeferredPBRShader`` directly:
      - ``V``: ``(N_v, 3)`` float32 entity-local vertex coordinates
      - ``F``: ``(N_f, 3)`` int32 triangle vertex indices
      - ``vobj``: ``(N_v,)`` int32 owning entity index per vertex
      - ``tri_obj``: ``(N_f,)`` int32 owning entity index per triangle
      - ``base``: ``(N_f, 4)`` float32 RGBA base color factor per triangle
      - ``uv``: ``(N_f, 3, 2)`` float32 per-corner texture UVs
      - ``cn``: ``(N_f, 3, 3)`` float32 per-corner entity-local normals
      - ``tb, tr, tm, tn, te``: ``(N_f,)`` int16 texture indices (-1 if untextured)
      - ``rough, metal, spec``: ``(N_f,)`` float32 PBR scalar factors
      - ``emis``: ``(N_f, 3)`` float32 linear emission RGB
      - ``textures``: list of ``(img_u8_hwc, filename_or_None, is_srgb, mipmap_levels)``
      - ``lights``: list of dicts ``{type, color, direction_world, position_world}``
      - ``ambient``: 3-element linear RGB ambient light
    """

    entities: list[dict[str, Any]]
    V: np.ndarray
    F: np.ndarray
    vobj: np.ndarray
    tri_obj: np.ndarray
    base: np.ndarray
    uv: np.ndarray
    cn: np.ndarray
    tb: np.ndarray
    tr: np.ndarray
    tm: np.ndarray
    tn: np.ndarray
    te: np.ndarray
    rough: np.ndarray
    metal: np.ndarray
    spec: np.ndarray
    emis: np.ndarray
    textures: list[tuple[np.ndarray, str | None, bool, int]] = field(default_factory=list)
    lights: list[dict[str, Any]] = field(default_factory=list)
    ambient: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    near: float = 0.01
    notes: list[str] = field(default_factory=list)
    pose_provider: Callable[[], np.ndarray] | None = None

    def poses(self) -> np.ndarray:
        """Return ``(K_ent, 7)`` float64 world poses ``[x, y, z, qw, qx, qy, qz]``."""
        if self.pose_provider is not None:
            return np.asarray(self.pose_provider(), dtype=np.float64)
        n = len(self.entities)
        out = np.zeros((n, 7), dtype=np.float64)
        out[:, 3] = 1.0  # identity quaternion (w=1)
        return out

    def validate(self) -> None:
        """Verify shape and index consistency across geometry and material tables."""
        nv = int(len(self.V))
        nf = int(len(self.F))
        ne = int(len(self.entities))
        if self.V.ndim != 2 or self.V.shape[1] != 3:
            raise ValueError(f"Expected V shape (N_v, 3), got {self.V.shape}")
        if self.F.ndim != 2 or self.F.shape[1] != 3:
            raise ValueError(f"Expected F shape (N_f, 3), got {self.F.shape}")
        if self.vobj.shape != (nv,) or self.tri_obj.shape != (nf,):
            raise ValueError("vobj/tri_obj lengths must match V/F")
        if any(a.dtype.kind not in "iu" for a in (self.F, self.vobj, self.tri_obj)):
            raise ValueError("F, vobj and tri_obj must contain integer indices")
        if nv > 0 and (int(self.vobj.min()) < 0 or int(self.vobj.max()) >= ne):
            raise ValueError("vobj entity indices out of range")
        if nf > 0 and (int(self.F.min()) < 0 or int(self.F.max()) >= nv):
            raise ValueError("Triangle vertex indices out of range")
        if nf > 0 and (int(self.tri_obj.min()) < 0 or int(self.tri_obj.max()) >= ne):
            raise ValueError("tri_obj entity indices out of range")
        if np.any(self.vobj[self.F] != self.tri_obj[:, None]):
            raise ValueError("Each triangle vertex must belong to the triangle's entity")
        if sum(int(e.get("tris", 0)) for e in self.entities) != nf:
            raise ValueError("Sum of entity triangle counts does not match len(F)")
        if self.uv.shape != (nf, 3, 2) or self.cn.shape != (nf, 3, 3):
            raise ValueError(f"Unexpected uv/cn shapes: {self.uv.shape}, {self.cn.shape}")
        if self.base.shape != (nf, 4):
            raise ValueError(f"Expected base shape (N_f, 4), got {self.base.shape}")
        for attr in ("V", "uv", "cn", "base"):
            if not np.isfinite(getattr(self, attr)).all():
                raise ValueError(f"{attr} must contain only finite values")
        for attr in ("tb", "tr", "tm", "tn", "te", "rough", "metal", "spec"):
            arr = getattr(self, attr)
            if arr.shape != (nf,):
                raise ValueError(f"Expected {attr} shape ({nf},), got {arr.shape}")
            if attr in ("tb", "tr", "tm", "tn", "te") and (
                arr.dtype.kind not in "iu" or not ((arr >= -1) & (arr < len(self.textures))).all()
            ):
                raise ValueError(f"{attr} texture indices out of range")
        if self.emis.shape != (nf, 3):
            raise ValueError(f"Expected emis shape ({nf}, 3), got {self.emis.shape}")
        poses = self.poses()
        if poses.shape != (ne, 7) or not np.isfinite(poses).all():
            raise ValueError(f"Expected finite entity poses with shape ({ne}, 7)")
