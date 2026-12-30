"""Depth, clipping, face identity and corner indexing on the optional CPU renderer."""
import numpy as np
import pytest


def test_camera_depth_and_near_plane_clipping():
    raster = pytest.importorskip("_dojo_raster").raster
    vertices = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]*2, "f")
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[:, 2, 3] = [2., 1.]
    ends = np.array([[3, 1], [6, 2]], np.int32)
    faces = np.arange(6, dtype=np.int32).reshape(2, 3)

    def frame():
        return raster(vertices, faces, poses, ends, (4., 4., 4.5, 4.5), 9, 9)

    depth, ids = frame()
    assert depth[4, 4] == 1 and ids[4, 4] == 1
    assert depth[-1, 0] == 0 and ids[-1, 0] == -1
    vertices[5, 2] = -1.2
    depth, ids = frame()
    assert .005 <= depth[4, 4] < 1 and ids[4, 4] == 1
    poses[1, 2, 3] = -1.
    depth, ids = frame()
    assert depth[4, 4] == 2 and ids[4, 4] == 0
    faces[1, 0] = 9
    with pytest.raises(ValueError, match="Invalid face"):
        frame()


def test_polygon_corners_preserve_uv_seams():
    pytest.importorskip("pxr")
    from usd_scene import triangulate

    corners = triangulate(np.array([3, 4, 5]))
    assert corners.tolist() == [[0, 1, 2], [3, 4, 5], [3, 5, 6], [7, 8, 9], [7, 9, 10], [7, 10, 11]]
    with pytest.raises(ValueError, match="three corners"):
        triangulate(np.array([2]))


@pytest.mark.parametrize("name,interpolation", [("uv", "vertex"), ("st", "faceVarying")])
def test_base_color_map_uses_the_mesh_texture_coordinates(name, interpolation, monkeypatch):
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom
    import usd_scene

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, "/root/visual/model")
    mesh.CreatePointsAttr([(0., 0., 0.), (1., 0., 0.), (0., 1., 0.)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([2, 0, 1])
    mapping = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(name, Sdf.ValueTypeNames.TexCoord2fArray, interpolation)
    mapping.Set([(0., 0.), (1., 0.), (0., 1.)])
    if interpolation == "faceVarying":
        mapping.SetIndices([2, 0, 1])
    pixels = np.array([[[10, 30, 140], [255, 180, 60]]], dtype=np.uint8)
    monkeypatch.setattr(usd_scene, "stage_for", lambda path: stage)
    monkeypatch.setattr(usd_scene, "material", lambda owner: ((1., 1., 1.), pixels))
    part, = usd_scene.load_parts("model.usdz", (1., 1., 1.)).values()
    np.testing.assert_array_equal(part.texture, pixels)
    np.testing.assert_allclose(part.uv, [[[0., 1.], [0., 0.], [1., 0.]]])


def test_table_contact_fades_when_the_object_is_lifted():
    pytest.importorskip("pxr")
    pytest.importorskip("cv2")
    from physx_surface import contact_map

    depth = np.zeros((81, 81), dtype="f")
    assert np.all(contact_map(depth, 128) == 1)
    strength = []
    for distance in (4., 4.03, 4.12, 4.4):
        depth[35:46, 35:46] = distance
        strength.append(contact_map(depth, 128)[40, 40])
    assert 0 < strength[0] < strength[1] < strength[2] < strength[3] == 1
