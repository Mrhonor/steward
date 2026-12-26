"""Garment topology, contact and end-to-end Kit-free X5 checks."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from npu_cloth import CAPACITY, SPRINGS, NpuCloth, coefficients, topology


def test_welded_edge_has_two_triangles_and_one_cross_spring():
    # A duplicate vertex on the diagonal marks a texture seam.
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 0]])
    x, ids, model = topology(p, np.array([[0, 1, 2], [1, 3, 4]]))
    np.testing.assert_array_equal(x[ids], p)
    assert ids[2] == ids[4] and len(x) == 4
    assert model[:, -1].sum() == pytest.approx(1.)
    assert model[ids[2], -1] == pytest.approx(1./3)
    incidents = model[:, 2+2*SPRINGS:-1]
    assert incidents[:, 0].sum() == 6
    assert set(incidents[ids[0], 1:3]) == {ids[1], ids[2]}
    # Only the diagonal has a second face. Its opposite corner is id 3.
    ring = model[:, 3+4*SPRINGS:-1].reshape(len(x), SPRINGS, 4)
    np.testing.assert_allclose(ring[ids[0], 0], [ids[0], ids[3], ids[2], .5])
    np.testing.assert_allclose(ring[ids[1], :2, 3], [.5, .5])
    assert model[:, 0].sum() == 10
    assert model[:, 1].sum() == 12
    a, b = model[ids[[0, 3]]]
    assert (a[0], a[1], a[6], b[6]) == (2, 3, ids[3], ids[0])
    assert a[7] == pytest.approx(np.sqrt(2))


@pytest.mark.parametrize("face", [[0, 1, 3], [-1, 1, 2], [0, 1, 1], [1., 0., 2.]])
def test_invalid_topology_never_reaches_the_device(face):
    with pytest.raises(ValueError):
        topology(np.eye(3), np.array([face]))


def test_particle_capacity_is_checked_after_welding():
    points = np.arange((CAPACITY+1)*3).reshape(-1, 3)
    with pytest.raises(ValueError, match="maximum"):
        topology(points, np.array([[0, 1, 2]]))


def test_valence_cannot_overflow_device_rows():
    points = np.arange(32*3).reshape(-1, 3)
    with pytest.raises(ValueError, match="spring count"):
        topology(points, np.array([[0, i, i+1] for i in range(1, 31)]))


def test_repeated_triangles_cannot_overflow_incident_face_slots():
    with pytest.raises(ValueError, match="incident cloth triangles"):
        topology(np.eye(3), np.tile([0, 1, 2], (SPRINGS+1, 1)))


def inputs():
    cloth = dict(self_collision=True, particle_mass=.01, stretch_stiffness=1.e8,
                 bend_stiffness=5000., spring_damping=10.)
    system = dict(global_self_collision_enabled=True, solver_position_iteration_count=32,
                  rest_offset=.004, solid_rest_offset=.0025, max_velocity=5.)
    material = dict(damping=.05, gravity_scale=2., friction=.5, particle_friction_scale=.6)
    physics = dict(garment_config=cloth, particle_system=system, particle_material=material)
    return dict(Garment=dict(Top_Long=[dict(physics=physics)]),
                Table=dict(default_ori=[1., 0., 0., 0.], default_pos=[0., 0., .715], scale=[1., 1., .1]))


def test_layout_sets_contact_gap_gravity_and_compliance():
    layout = inputs()
    params = coefficients(layout)
    np.testing.assert_allclose(params[[0, 1, 2, 6, 7, 9, 10]], [.002, 19.62, .769, .005, .3, .000025, .5])
    layout["Table"]["default_ori"] = [0, 1, 0, 0]
    with pytest.raises(ValueError, match="horizontal"):
        coefficients(layout)


@pytest.mark.parametrize("rest", [.0024, .0025, .017, .020])
def test_clamped_contact_width_must_fit_the_closing_threshold(rest):
    layout = inputs()
    layout["Garment"]["Top_Long"][0]["physics"]["particle_system"]["rest_offset"] = rest
    with pytest.raises(ValueError, match="rest offset"):
        coefficients(layout, [.0005, .0015, .15, 0., .007, .009, .0015])


def test_flange_pad_boxes_keep_individual_inner_offsets_and_reject_rotated_slides():
    from npu_dynamics import pad_geometry

    params = np.zeros((8, 37))
    params[-2:, 3:12] = np.eye(3).ravel()
    params[-2:, :3] = [[.085, .021, 0.], [.085, -.022, 0.]]
    params[-2:, 24:27] = [[.065, -.019, 0.], [.065, .019, 0.]]
    params[-2:, 27:30] = [.007, .0015, .009]
    params[-2:, 34] = 1
    pads = pad_geometry(params)
    np.testing.assert_allclose(pads, [.0005, .0015, .15, 0., .007, .009, .0015])
    coeff = coefficients(inputs(), pads)
    assert coeff[13] == pytest.approx(.004) and coeff[14] > 0
    assert coeff[22] == pytest.approx(5000.)
    np.testing.assert_allclose(coeff[15:22], pads)
    with pytest.raises(ValueError, match="X5 pad values"):
        coefficients(inputs(), pads[:-1])
    params[-1, 3] = -1
    with pytest.raises(ValueError, match="X5 pads"):
        pad_geometry(params)


def test_x5_rejects_a_half_precision_trace_before_launch():
    from types import SimpleNamespace
    from npu_dynamics import NpuWorld

    torch = pytest.importorskip("torch")
    world = NpuWorld.__new__(NpuWorld)
    world.device = torch.device("cpu")
    world.model = torch.zeros(1408, dtype=torch.float32)
    world.state = torch.zeros(416, dtype=torch.float32)
    world.trace = torch.zeros((4, 2, 16), dtype=torch.float16)
    world.cloth = SimpleNamespace(feedback=torch.zeros(40, 16), params=torch.zeros(23))
    with pytest.raises(RuntimeError, match="float32 dynamics buffers"):
        world.step(np.zeros(16))


def test_partial_interval_cannot_publish_a_cloth_state():
    torch = pytest.importorskip("torch")
    cloth = NpuCloth.__new__(NpuCloth)
    cloth.stride = 32
    cloth.steps = 0
    cloth.feedback = torch.zeros((40, 16))
    cloth.feedback[:, 2] = 20
    cloth.feedback[-1, 2] = 19
    cloth.data = torch.zeros(27*32)
    with pytest.raises(RuntimeError, match="Incomplete"):
        cloth.readback()
    assert cloth.data is None and cloth.feedback is None and cloth.steps == 0


device = pytest.mark.skipif(os.getenv("STEWARD_TEST_ISAAC_NPU") != "1", reason="requires one Ascend 910B")


@device
def test_free_fall_uses_gravity_and_a_missed_grasp_stays_empty():
    from types import SimpleNamespace
    import torch
    import torch_npu

    torch.npu.set_device(0)
    initial = np.array([[0., 0., 1.], [.01, 0., 1.], [0., .01, 1.]], np.float32)
    mesh = SimpleNamespace(vertices=initial, faces=np.array([[0, 1, 2]]))
    cloth = NpuCloth(mesh, inputs(), torch.device("npu:0"))
    try:
        pose = torch.zeros((21, 2, 16), device=cloth.device, dtype=torch.float32)
        pose[:, :, 3:12] = torch.eye(3, device=cloth.device, dtype=torch.float32).reshape(9)
        pose[0, :, 12:15] = .044
        pose[:, :, 15] = 1
        cloth.advance(pose)
        assert cloth.attachments() == []
        v, z = 0., 1.
        for _ in range(20):
            v -= 19.62*.002
            z += v*.002
            v *= np.exp(-.002*2.55)
        np.testing.assert_allclose(cloth.vertices[:, 2], z, atol=1.e-5)
        cloth.settle()
        np.testing.assert_allclose(cloth.vertices[:, 2], .769, atol=1.e-5)
        with pytest.raises(ValueError, match="control interval"):
            cloth.advance(pose[:-1])
    finally:
        cloth.close()


@device
def test_asymmetric_pad_travel_keeps_the_contact_centered():
    from types import SimpleNamespace
    import torch
    import torch_npu

    torch.npu.set_device(0)
    # At capture the inner walls are -14 mm and +24 mm from the flange.
    initial = np.array([[.145, .005, 1.], [.155, .005, 1.], [.15, .005, 1.01]], np.float32)
    mesh = SimpleNamespace(vertices=initial, faces=np.array([[0, 1, 2]]))
    pads = [.001, .001, .15, .005, .008, .01, .0015]
    layout = inputs()
    layout["Garment"]["Top_Long"][0]["physics"]["particle_material"]["gravity_scale"] = 0.
    cloth = NpuCloth(mesh, layout, torch.device("npu:0"), pads=pads)
    try:
        pose = torch.zeros((21, 2, 16), device=cloth.device, dtype=torch.float32)
        pose[:, 0, 2] = 1.
        pose[:, 0, 3:12] = torch.eye(3, device=cloth.device, dtype=torch.float32).reshape(9)
        pose[:, 0, 12:15] = .016
        pose[0, 0, 12:15] = torch.tensor([.018, .023, .013], device=cloth.device)
        pose[:, 0, 15] = 1
        cloth.advance(pose)
        assert cloth.counts == [3, 0]
        offsets = cloth.data[12*cloth.stride:16*cloth.stride].reshape(-1, 4)[:3, 1]
        np.testing.assert_allclose(offsets.cpu().numpy(), 0., atol=1.e-6)
        np.testing.assert_allclose(cloth.vertices[:, 1], 0., atol=1.e-5)
    finally:
        cloth.close()


@device
def test_fold_scene_updates_usd_sensor_and_device_record(tmp_path):
    from isaac_npu import IsaacNpu
    from port import Rig, Port, layout_file

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    profile = Rig("robodojo-arx-x5").profile
    path = layout_file(assets, "fold_clothes", 0, 0)
    app = IsaacNpu(profile, assets, "fold_clothes", path)
    try:
        port = Port(app, profile, tmp_path, "fold_clothes", 0, 0)
        stage = app.application.context.get_stage()
        assert not stage.GetPrimAtPath("/World/block_0")
        points = stage.GetPrimAtPath("/World/target/mesh").GetAttribute("points")
        before = np.asarray(points.Get()).copy()
        np.testing.assert_array_equal(before, app.engine.vertices)
        assert not app.contacts() and not app.done and app.limit == 500
        assert app.evidence()["cloth"]["microsteps"] == 400
        port.command({"joints": {"L_joint1": -.02}})
        assert not np.array_equal(before, app.engine.vertices)
        np.testing.assert_array_equal(points.Get(), app.engine.vertices)
        for rgb, mm in port.capture().values():
            assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8 and np.ptp(rgb) > 0
            assert mm.shape == (480, 640) and mm.dtype == np.uint16 and mm.max() > 0
        record = json.loads((tmp_path / "eval.json").read_bytes())
        assert not record["official"] and not record["success"] and not record["leaderboard_eligible"]
        evidence = record["evidence"]
        assert evidence == app.evidence()
        assert evidence["physics_device"] == evidence["render_device"] == evidence["cloth"]["device"] == "npu:0"
        assert evidence["physics_steps"] == 10 and evidence["cloth"]["microsteps"] == 420
        assert evidence["render_frames"] == 3 and evidence["view"]["garment_updates"] == 2
    finally:
        app.close()
    assert not app.application.is_running()


@device
def test_cloth_between_the_left_pads_resists_closure_then_releases():
    from types import SimpleNamespace
    from npu_dynamics import NpuWorld
    from physx_stack import load_arms
    from port import Rig

    assets = Path(os.environ["ROBODOJO_ASSETS"])
    world = NpuWorld(garment=True)
    cloth = None
    try:
        world.box("table", [0., 0., .715, 1., 0., 0., 0.], [.5, .5, .05], [0.]*3, 0.)
        load_arms(world, Rig("robodojo-arx-x5").profile, assets)
        t = world.frames()["L_link6"]
        local = np.array([[.145, 0., -.005], [.155, 0., -.005], [.15, 0., .005]])
        patch = SimpleNamespace(vertices=local @ t[:3, :3].T + t[:3, 3], faces=np.array([[0, 1, 2]]))
        layout = inputs()
        layout["Garment"]["Top_Long"][0]["physics"]["particle_material"]["gravity_scale"] = 0.
        cloth = NpuCloth(patch, layout, world.device, pads=world.pads)
        world.cloth = cloth
        target = np.zeros(16)
        target[[6, 7, 14, 15]] = .002
        for _ in range(15):
            world.step(target)
        assert cloth.counts == [3, 0]
        q = world.positions()
        offset = sum(world.pads[:2])
        assert sum(q[14:])+offset < sum(q[6:8])+offset < .008
        target[[6, 7, 14, 15]] = -.01
        for _ in range(15):
            world.step(target)
        assert cloth.counts == [3, 0]
        q = world.positions()
        # The two wall rest offsets overlap by at most one particle diameter.
        gap = sum(q[6:8])+sum(world.pads[:2])
        assert gap == pytest.approx(2*.004-.005, abs=1.e-5)
        assert sum(q[14:]) < 1.e-5
        # The drive opens beyond one unloaded layer while remaining below
        # the original capture width. A squeezed patch must detach here.
        target[6:8] = .011
        for _ in range(8):
            world.step(target)
        assert .008 < sum(world.positions()[6:8])+offset < .034
        assert cloth.counts == [0, 0]
        target[6:8] = .044
        for _ in range(8):
            world.step(target)
        assert cloth.counts == [0, 0] and sum(world.positions()[6:8]) > .034
    finally:
        if cloth is not None:
            cloth.close()
        world.close()
