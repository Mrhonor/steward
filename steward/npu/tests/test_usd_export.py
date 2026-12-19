"""Concise unit and integration tests for `steward_npu.sim_bridge.usd_export`."""
from __future__ import annotations

import importlib.util
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from steward_npu.sim_bridge.scene_spec import SceneSnapshot
from steward_npu.sim_bridge.usd_export import (
    apply_uv_transform,
    compute_corner_normals,
    convert_opengl_normal_to_shader_u8,
    decompose_rigid_and_scale,
    export_usd_to_snapshot,
    fan_triangulate,
    gather_triangle_attribute,
    is_negative_determinant,
    linear_to_srgb_u8,
    parse_mdl_material_defaults,
    rotation_matrix_to_quat_wxyz,
    select_camera_extrinsics_cv,
    select_camera_intrinsics,
    split_orm_channels,
    split_usdz_package_path,
    srgb_u8_to_linear,
    tint_texture_u8,
    transform_normals_linear,
    write_episode_pack,
)

HAS_PXR = importlib.util.find_spec("pxr") is not None and importlib.util.find_spec("pxr.Usd") is not None


def _png_bytes(arr_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_u8).save(buf, format="PNG")
    return buf.getvalue()


def test_triangulation_attribute_gather_and_transform_helpers() -> None:
    counts = np.array([2, 3, 5], dtype=np.int64)
    indices = np.array([0, 1, 0, 1, 2, 10, 11, 12, 13, 14], dtype=np.int64)
    tris, orig_f, fv_slots = fan_triangulate(counts, indices, flip_winding=False)
    assert tris.tolist() == [[0, 1, 2], [10, 11, 12], [10, 12, 13], [10, 13, 14]]
    assert orig_f.tolist() == [1, 2, 2, 2]
    assert fv_slots.tolist() == [[2, 3, 4], [5, 6, 7], [5, 7, 8], [5, 8, 9]]

    q_tris, q_orig, q_fv = fan_triangulate([4], [0, 1, 2, 3], flip_winding=True)
    v_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    out_v = gather_triangle_attribute(
        v_uv, "vertex", q_tris, q_orig, q_fv, num_vertices=4, num_faces=1, num_face_verts=4
    )
    assert out_v is not None and np.allclose(out_v[0], [[0, 0], [1, 1], [1, 0]])
    out_idx = gather_triangle_attribute(
        v_uv, "faceVarying", q_tris, q_orig, q_fv, num_vertices=4, num_faces=1, num_face_verts=4,
        indices=np.array([3, 2, 1, 0], dtype=np.int64),
    )
    assert out_idx is not None and np.allclose(out_idx[0], [[0, 1], [1, 0], [1, 1]])

    c, s = math.cos(0.45), math.sin(0.45)
    A = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([-2.0, 0.5, 3.0])
    assert is_negative_determinant(A)
    R, S = decompose_rigid_and_scale(A)
    assert float(np.linalg.det(R)) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(R @ S, A, atol=1e-6)
    assert float(np.linalg.norm(rotation_matrix_to_quat_wxyz(R))) == pytest.approx(1.0, abs=1e-6)

    n_out = transform_normals_linear(np.array([[1.0, 1.0, 0.0]], np.float32), np.diag([2.0, 0.5, 1.0]))
    exp_n = np.array([[0.5, 2.0, 0.0]], np.float32)
    assert np.allclose(n_out, exp_n / np.linalg.norm(exp_n), atol=1e-5)
    cn = compute_corner_normals(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), np.array([[0, 1, 2]], np.int32))
    assert np.allclose(cn, [[[0, 0, 1], [0, 0, 1], [0, 0, 1]]], atol=1e-6)

    uv = np.array([[[0.5, 0.25]]], dtype=np.float32)
    assert np.allclose(
        apply_uv_transform(uv, scale=(2.0, 4.0), rotate_deg=90.0, translate=(0.5, -0.25), flip_v=True),
        [[[-0.5, 0.25]]],
        atol=1e-5,
    )


def test_orm_normal_mdl_tint_and_camera_helpers(tmp_path: Path) -> None:
    orm = np.zeros((4, 4, 3), dtype=np.uint8)
    orm[..., 0], orm[..., 1], orm[..., 2] = 240, 180, 40
    ao, rough, metal = split_orm_channels(orm, roughness_factor=0.5, metallic_factor=1.0)
    assert (int(ao[0, 0, 0]), int(rough[0, 0, 0]), int(metal[0, 0, 0])) == (240, 90, 40)

    gl_norm = np.array([[[128, 200, 255]]], dtype=np.uint8)
    assert convert_opengl_normal_to_shader_u8(gl_norm, is_directx=False)[0, 0].tolist() == [128, 55, 255]
    assert convert_opengl_normal_to_shader_u8(gl_norm, is_directx=True)[0, 0].tolist() == [128, 200, 255]
    assert split_usdz_package_path("/a/b/obj.usdz[SubUSDs/tex.png]") == ("/a/b/obj.usdz", "SubUSDs/tex.png")
    assert split_usdz_package_path("/a/b/plain.png") is None

    tinted = tint_texture_u8(np.full((2, 2, 3), 255, dtype=np.uint8), is_srgb=True, tint_rgb=(0.5, 0.25, 0.0), brightness=1.0)
    assert np.allclose(srgb_u8_to_linear(tinted)[0, 0], [0.5, 0.25, 0.0], atol=0.02)
    assert np.array_equal(linear_to_srgb_u8(np.array([[[0.0, 1.0, 0.0]]])), np.array([[[0, 255, 0]]], dtype=np.uint8))

    (tmp_path / "base.png").write_bytes(_png_bytes(np.full((4, 4, 3), 200, dtype=np.uint8)))
    mdl_p = tmp_path / "TestMat.mdl"
    mdl_p.write_text(
        'export material TestMat(*) = ::OmniPBR::OmniPBR(\n'
        '    diffuse_texture: texture_2d("./base.png", ::tex::gamma_srgb),\n'
        '    diffuse_tint: color(0.25, 0.5, 0.75),\n'
        '    reflection_roughness_constant: 0.42f\n'
        ');\n',
        encoding="utf-8",
    )
    parsed = parse_mdl_material_defaults(mdl_p)
    assert parsed["diffuse_texture"] == str((tmp_path / "base.png").resolve())
    assert parsed["diffuse_tint"] == [0.25, 0.5, 0.75]
    assert parsed["reflection_roughness_constant"] == pytest.approx(0.42)

    cam = {
        "K_cam": [[144.0, 0, 160], [0, 168.0, 120], [0, 0, 1]],
        "K_cfg": [[144.0, 0, 160], [0, 144.0, 120], [0, 0, 1]],
        "Twc_usd": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1.5], [0, 0, 0, 1]],
    }
    assert select_camera_intrinsics(cam, "auto")[1, 1] == 144.0
    assert select_camera_intrinsics(cam, "K_cam")[1, 1] == 168.0
    assert np.allclose(np.diag(select_camera_extrinsics_cv(cam)), [1, -1, -1, 1])


def test_write_episode_pack_atomic_output(tmp_path: Path) -> None:
    tex = np.full((8, 8, 3), [200, 100, 50], dtype=np.uint8)
    snap = SceneSnapshot(
        entities=[{"name": "tri0", "tris": 1, "kind": "actor", "sim_id": 0, "vis_types": ["UsdGeomMesh"]}],
        V=np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]], np.float32),
        F=np.array([[0, 1, 2]], np.int32),
        vobj=np.array([0, 0, 0], np.int32),
        tri_obj=np.array([0], np.int32),
        base=np.array([[1.0, 1.0, 1.0, 1.0]], np.float32),
        uv=np.array([[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]], np.float32),
        cn=np.broadcast_to(np.array([[[0.0, 0.0, 1.0]]], np.float32), (1, 3, 3)).copy(),
        tb=np.array([0], np.int16),
        tr=np.array([-1], np.int16),
        tm=np.array([-1], np.int16),
        tn=np.array([-1], np.int16),
        te=np.array([-1], np.int16),
        rough=np.array([0.4], np.float32),
        metal=np.array([0.0], np.float32),
        spec=np.array([0.5], np.float32),
        emis=np.zeros((1, 3), np.float32),
        textures=[(tex, None, True, 2)],
        lights=[{
            "type": "RenderDirectionalLightComponent",
            "color": [1.5, 1.5, 1.5],
            "direction_world": [0.0, 0.0, -1.0],
            "position_world": [0.0, 0.0, 0.0],
        }],
        ambient=[0.2, 0.2, 0.2],
    )
    pairs, scenes, ep_id = write_episode_pack(snap, tmp_path / "direct_pack", task="t_usd", name="ep0")
    for p in (
        pairs / ep_id / "pack.npz",
        pairs / ep_id / "ent_pose.npy",
        pairs / ep_id / "meta.json",
        scenes / "t_usd" / "template.npz",
        scenes / "t_usd" / "lit_extra.npz",
        scenes / "t_usd" / "lights.json",
    ):
        assert p.is_file()

    c_pairs, c_scenes, c_ep = write_episode_pack(snap, tmp_path / "sc_cache", task="t_usd", name="ep0", use_scene_cache=True)
    assert (c_pairs / c_ep / "meta.json").is_file()
    assert (c_scenes / "t_usd" / "template.json").is_file()

    if importlib.util.find_spec("torch") is not None:
        import torch
        from steward_npu.sim_bridge import DeferredPBRShader

        shader = DeferredPBRShader(pairs / ep_id / "pack.npz", scenes / "t_usd", device="cpu")
        Twc = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
        Twc[2, 3] = 1.5
        rgb, dep = shader.shade(
            torch.full((8, 8), 1.5, dtype=torch.float32),
            torch.zeros((8, 8), dtype=torch.int32),
            torch.ones((8, 8), dtype=torch.bool),
            np.eye(4, dtype=np.float32)[None],
            Twc,
            (16.0, 16.0, 4.0, 4.0),
            8,
            8,
        )
        assert float(rgb[..., 0].float().mean()) > float(rgb[..., 2].float().mean()) + 40.0
        assert float(dep.mean()) == pytest.approx(1.5, abs=1e-5)


@pytest.mark.skipif(not HAS_PXR, reason="pxr (OpenUSD) is not installed")
def test_pxr_usda_end_to_end_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    usda = """#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 0.01
)
def Xform "World"
{
    def Scope "Looks"
    {
        def Material "RedMat"
        {
            token outputs:surface.connect = </World/Looks/RedMat/Shader.outputs:surface>
            def Shader "Shader"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.9, 0.1, 0.1)
                float inputs:roughness = 0.3
            }
        }
        def Material "BlueMat"
        {
            token outputs:surface.connect = </World/Looks/BlueMat/Shader.outputs:surface>
            def Shader "Shader"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.1, 0.2, 0.95)
                float inputs:roughness = 0.6
            }
        }
    }
    def Mesh "HiddenMesh"
    {
        token visibility = "invisible"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (100, 0, 0), (0, 100, 0)]
    }
    def Mesh "SubsetMesh" (prepend apiSchemas = ["MaterialBindingAPI"])
    {
        uniform token orientation = "leftHanded"
        float3 xformOp:scale = (-2, 1, 1)
        float3 xformOp:translate = (100, 200, 50)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        int[] faceVertexCounts = [4, 5]
        int[] faceVertexIndices = [0, 1, 2, 3,  0, 1, 4, 5, 3]
        point3f[] points = [(0,0,0), (10,0,0), (10,10,0), (0,10,0), (15,5,0), (5,15,0)]
        rel material:binding = </World/Looks/RedMat>
        def GeomSubset "BlueFaces" (prepend apiSchemas = ["MaterialBindingAPI"])
        {
            uniform token familyName = "materialBind"
            int[] indices = [1]
            rel material:binding = </World/Looks/BlueMat>
        }
    }
}
"""
    usd_file = tmp_path / "subset_test.usda"
    usd_file.write_text(usda, encoding="utf-8")
    snap = export_usd_to_snapshot(usd_file, flip_v=True)
    snap.validate()
    assert len(snap.entities) == 1 and len(snap.F) == 5
    assert np.allclose(snap.base[0:2, :3], [0.9, 0.1, 0.1], atol=1e-5)
    assert np.allclose(snap.base[2:5, :3], [0.1, 0.2, 0.95], atol=1e-5)
    assert np.allclose(snap.poses()[0, :3], [1.0, 2.0, 0.5], atol=1e-5)

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from isaac_bench import _export_stage
    from isaac_npu_eval import resolve_pack_paths
    from pxr import Usd
    from steward_npu.sim_bridge.usd_export import main

    monkeypatch.chdir(tmp_path)
    flat = tmp_path / "scene_flat.usdc"
    _export_stage(Usd.Stage.Open(str(usd_file)), flat)
    cams = {"head": {"K_cam": np.eye(3).tolist(), "Twc_usd": np.eye(4).tolist()}}
    Path("cameras.json").write_text(json.dumps(cams), encoding="utf-8")
    args = ["--usd", str(flat), "--cameras-json", "cameras.json", "--task", "robot"]
    with pytest.raises(ValueError, match="Unknown camera"):
        main(args + ["--out-pack-dir", "bad", "--camera-name", "missing"])
    for mode, options in (("direct", []), ("cached", ["--scene-cache"])):
        main(args + ["--out-pack-dir", mode, *options])
        moved = Path(mode).rename(tmp_path / f"moved-{mode}")
        manifest = json.loads((moved / "pack_manifest.json").read_text(encoding="utf-8"))
        pairs, scenes, episode = resolve_pack_paths(moved)
        assert pairs == moved / manifest["pairs_root"]
        assert scenes == moved / manifest["scenes_root"]
        assert (pairs / episode / "meta.json").is_file()
        assert (scenes / "robot" / "template.json").is_file()
        assert json.loads((moved / "cameras.json").read_text(encoding="utf-8")) == cams


def test_camera_calibration_and_file_names(tmp_path: Path) -> None:
    from steward_npu.sim_bridge.usd_export import load_cameras

    with pytest.raises(ValueError, match="K_cfg"):
        select_camera_intrinsics({"K_cam": np.eye(3)}, prefer="K_cfg")
    with pytest.raises(ValueError, match="positive focal"):
        select_camera_intrinsics({"K_cfg": np.zeros((3, 3))})
    with pytest.raises(ValueError, match="4x4"):
        select_camera_extrinsics_cv({"Twc_ros": np.eye(3)})
    path = tmp_path / "cameras.json"
    for cams in ({}, {"../escape": {}}, {"head": {"resolution": [320, 0]}}):
        path.write_text(json.dumps(cams), encoding="utf-8")
        with pytest.raises(ValueError):
            load_cameras(path)


def test_isaac_snapshot_requires_exported_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from isaac_bench import _export_stage

    class FailedStage:
        def Export(self, path: str) -> bool:
            return False

    for stage in (None, FailedStage()):
        with pytest.raises(RuntimeError, match="USD stage"):
            _export_stage(stage, tmp_path / "scene.usdc")


def test_reference_compares_complete_views_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from isaac_npu_eval import evaluate_snapshot_parity

    rgb = np.zeros((4, 5, 3), dtype=np.uint8)
    depth = np.ones((4, 5), dtype=np.float32)
    frames = {"head": (rgb, depth)}
    np.save(tmp_path / "frame_last_head_rgb.npy", rgb)
    _, summary = evaluate_snapshot_parity(frames, tmp_path, tmp_path)
    assert not summary["parity_valid"] and summary["missing_gt_cameras"] == ["head:depth"]
    ref = tmp_path / "frame_last_vision_head_depth.npy"
    np.save(ref, depth[..., None])
    _, summary = evaluate_snapshot_parity(frames, tmp_path, tmp_path)
    assert summary["parity_valid"] and summary["mean_depth_mae_mm"] == 0.0
    meta = tmp_path / "cameras.json"
    meta.write_text(json.dumps({"head": {}, "wrist": {}}), encoding="utf-8")
    _, summary = evaluate_snapshot_parity(frames, tmp_path, tmp_path)
    assert not summary["parity_valid"] and summary["missing_rendered_cameras"] == ["wrist"]
    np.save(ref, depth[:2])
    with pytest.raises(ValueError, match="depth shape mismatch"):
        evaluate_snapshot_parity(frames, tmp_path, tmp_path)
