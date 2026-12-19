"""Resolve MuJoCo body -> 3DGS PLY bindings and hide bound geoms during mesh rendering."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Iterator

import mujoco
import numpy as np

HIDDEN_GEOM_GROUP = 5


@dataclass(frozen=True)
class BodyBinding:
    """Association between one MuJoCo body and one local 3DGS ``.ply`` asset."""

    body_id: int
    body_name: str
    ply: Path
    import_shift: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _body_name_map(model: mujoco.MjModel) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for bid in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if name:
            mapping[name] = bid
    return mapping


def _find_body_id(name_map: dict[str, int], target: str) -> int | None:
    if target in name_map:
        return name_map[target]
    # Steward compiles entity bodies as "<entity_id>/<link>" (commonly "<entity_id>/body") or "<entity_id>::<link>".
    if f"{target}/body" in name_map:
        return name_map[f"{target}/body"]
    for prefix in (f"{target}/", f"{target}::"):
        for name, bid in name_map.items():
            if name.startswith(prefix):
                return bid
    return None


def _asset_candidates(asset_id: str) -> list[str]:
    raw = str(asset_id)
    out: list[str] = []
    for name in (raw, raw.replace("-", "_"), raw.replace("_", "-")):
        if name not in out:
            out.append(name)
    return out


def _open_objects_root() -> Path:
    env = os.environ.get("STEWARD_OPEN_OBJECTS_DIR")
    if env:
        return Path(env)
    # steward/npu/src/steward_npu/renderer_hybrid/bindings.py -> steward/assets/open-objects
    return Path(__file__).resolve().parents[4] / "assets" / "open-objects"


def _resolve_ply_for_asset(asset_id: str, oo_root: Path) -> Path | None:
    raw = str(asset_id)
    if raw.startswith(("eg_", "eg-")):
        roots = [oo_root / "embodiedgen" / "objects", oo_root / "discoverse" / "objects", oo_root / "objects"]
    else:
        roots = [oo_root / "discoverse" / "objects", oo_root / "embodiedgen" / "objects", oo_root / "objects"]
    for root in roots:
        if not root.is_dir():
            continue
        for cand in _asset_candidates(raw):
            ply = root / cand / "gaussians.ply"
            if ply.is_file():
                return ply
    return None


def _import_shift_from_root(data_root: Path | None, asset_id: str) -> tuple[float, float, float]:
    if data_root is None:
        return (0.0, 0.0, 0.0)
    for cand in _asset_candidates(asset_id):
        template = data_root / "imports" / cand / "template.json"
        if not template.is_file():
            continue
        payload = json.loads(template.read_text(encoding="utf-8"))
        visual = payload["body"]["links"][0]["geometry"]["visual"][0]
        p = visual["pose"]["p"]
        return (round(float(p[0]), 6), round(float(p[1]), 6), round(float(p[2]), 6))
    return (0.0, 0.0, 0.0)


def bindings_from_manifest(model: mujoco.MjModel, manifest_path: Path) -> list[BodyBinding]:
    """Load explicit ``body -> ply`` bindings from a JSON manifest file.

    Manifest schema: a list of objects (or ``{"bindings": [...]}``), each with ``body`` (or
    ``entity``), ``ply``, and optional ``import_shift`` (3-float list).

    @param model Compiled MuJoCo model.
    @param manifest_path Path to JSON manifest file.
    @returns Matched bindings present in ``model``.
    """
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = payload.get("bindings", payload) if isinstance(payload, dict) else payload
    name_map = _body_name_map(model)
    base_dir = manifest_path.resolve().parent
    out: list[BodyBinding] = []
    for row in rows:
        target = row.get("body") or row.get("entity")
        ply_raw = row.get("ply")
        if not target or not ply_raw:
            continue
        bid = _find_body_id(name_map, str(target))
        if bid is None:
            continue
        ply = Path(ply_raw)
        if not ply.is_absolute():
            ply = (base_dir / ply).resolve()
        if not ply.is_file():
            raise FileNotFoundError(f"3DGS PLY not found for body {target!r}: {ply}")
        shift = row.get("import_shift") or (0.0, 0.0, 0.0)
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or str(target)
        out.append(
            BodyBinding(
                body_id=bid,
                body_name=body_name,
                ply=ply,
                import_shift=(float(shift[0]), float(shift[1]), float(shift[2])),
            )
        )
    return out


def bindings_from_scene(
    model: mujoco.MjModel,
    scene_path: Path,
    *,
    data_root: Path | None = None,
    oo_root: Path | None = None,
) -> list[BodyBinding]:
    """Derive 3DGS bindings from a Steward scene JSON and open-objects assets directory.

    @param model Compiled MuJoCo model.
    @param scene_path Path to Steward scene JSON.
    @param data_root Optional Steward data root for reading ``imports/<asset>/template.json``.
    @param oo_root Optional open-objects directory; defaults to ``steward/assets/open-objects``.
    @returns Matched bindings present in ``model``.
    """
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    name_map = _body_name_map(model)
    assets_root = oo_root or _open_objects_root()
    out: list[BodyBinding] = []
    for entity in scene.get("entities", []):
        eid = entity.get("id")
        asset = entity.get("asset")
        asset_id = asset.get("id") if isinstance(asset, dict) else asset
        if not eid or not asset_id:
            continue
        bid = _find_body_id(name_map, str(eid))
        if bid is None:
            continue
        ply = _resolve_ply_for_asset(str(asset_id), assets_root)
        if ply is None:
            continue
        shift = _import_shift_from_root(data_root, str(asset_id))
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or str(eid)
        out.append(BodyBinding(body_id=bid, body_name=body_name, ply=ply, import_shift=shift))
    return out


def resolve_bindings(model: mujoco.MjModel) -> list[BodyBinding]:
    """Resolve 3DGS bindings for ``model`` from environment configuration.

    Checks ``STEWARD_HYBRID_MANIFEST`` first, then ``STEWARD_HYBRID_SCENE`` (with optional
    ``STEWARD_HYBRID_ROOT``). Returns an empty list when neither is set.

    @param model Compiled MuJoCo model.
    @returns List of matched :class:`BodyBinding` instances.
    """
    manifest = os.environ.get("STEWARD_HYBRID_MANIFEST")
    if manifest:
        return bindings_from_manifest(model, Path(manifest))
    scene = os.environ.get("STEWARD_HYBRID_SCENE")
    if scene:
        root_env = os.environ.get("STEWARD_HYBRID_ROOT")
        data_root = Path(root_env) if root_env else None
        return bindings_from_scene(model, Path(scene), data_root=data_root)
    return []


def bindings_key(bindings: list[BodyBinding]) -> str:
    """Compute a stable cache key for a set of resolved 3DGS bindings.

    @param bindings Resolved body bindings.
    @returns 16-char hex digest.
    """
    digest = hashlib.sha256()
    for b in bindings:
        stat = b.ply.stat()
        digest.update(f"{b.body_id}|{b.body_name}|{b.ply}|{stat.st_size}|{stat.st_mtime_ns}|{b.import_shift}\n".encode())
    return digest.hexdigest()[:16]


def binding_poses(data: mujoco.MjData, bindings: list[BodyBinding]) -> np.ndarray:
    """Extract current world poses (N, 7) as ``xyz + wxyz`` for all bound bodies.

    @param data Live MuJoCo data.
    @param bindings Resolved body bindings.
    @returns Float64 array of shape ``(len(bindings), 7)``.
    """
    if not bindings:
        return np.zeros((0, 7), dtype=np.float64)
    ids = np.array([b.body_id for b in bindings], dtype=np.int64)
    return np.concatenate([data.xpos[ids], data.xquat[ids]], axis=1)


def _subtree_body_ids(model: mujoco.MjModel, root_ids: set[int]) -> set[int]:
    result = set(root_ids)
    changed = True
    while changed:
        changed = False
        for bid in range(model.nbody):
            if bid not in result and int(model.body_parentid[bid]) in result:
                result.add(bid)
                changed = True
    return result


@contextmanager
def hide_bound_geoms(model: mujoco.MjModel, bindings: list[BodyBinding]) -> Iterator[None]:
    """Temporarily move geoms belonging to 3DGS-bound bodies to ``HIDDEN_GEOM_GROUP``.

    Restores the original ``model.geom_group`` on exit so physics and segmentation stay intact.

    @param model Live MuJoCo model.
    @param bindings Resolved 3DGS body bindings.
    @returns Context manager yielding ``None``.
    """
    if not bindings:
        yield
        return
    body_ids = _subtree_body_ids(model, {b.body_id for b in bindings})
    saved: list[tuple[int, int]] = []
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) in body_ids:
            saved.append((gid, int(model.geom_group[gid])))
            model.geom_group[gid] = HIDDEN_GEOM_GROUP
    try:
        yield
    finally:
        for gid, group in saved:
            model.geom_group[gid] = group
