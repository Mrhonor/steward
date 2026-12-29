"""Renderer choices shared by benchmark and RSI launchers."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from steward.render_policy import configure

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(("group", "version", "name"), [
    ("libero", "t2", "npu_tex"), ("libero", "t3", "tex_lit"), ("robotwin", "t3", "t3_pre93"),
    ("robotwin", "tex_lit", "tex_lit"), ("robocasa", "t4", "t4"), ("calvin", "auto", "native"),
])
def test_pinned_version_does_not_enable_fallback(group, version, name):
    env = dict(NPU_DEVICE="0", STEWARD_RENDER_FALLBACK="cpu")
    assert configure(group, version, env, ROOT) == env["STEWARD_BENCH_RENDERER"] == name
    assert "STEWARD_RENDER_FALLBACK" not in env
    if version in ("t2", "t3", "t4"):
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0"


@pytest.mark.parametrize(("options", "env", "expected"), [
    ([], None, "auto"),
    ([], "t3", "t3"),
    (["--renderer", "t4"], "t3", "t4"),
])
def test_downloaded_benchmark_uses_prepared_root_and_requested_renderer(tmp_path, monkeypatch, options, env, expected):
    from steward import benchmark
    from steward.cli import main

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    cache = SimpleNamespace(pins={"groups": {}}, prepare=lambda name: prepared)
    monkeypatch.setattr(benchmark, "_catalog", lambda args: (tmp_path, {"libero": {}}, cache))
    monkeypatch.setattr(benchmark, "_missing", lambda root, spec: [])
    run = Mock(return_value=0)
    monkeypatch.setattr(benchmark, "_run_one", run)
    if env is None:
        monkeypatch.delenv("STEWARD_BENCH_RENDERER", raising=False)
    else:
        monkeypatch.setenv("STEWARD_BENCH_RENDERER", env)
    assert main(["--root", str(tmp_path), "up", "--scenario", "bench:libero", "--bench-mode", "serve", *options]) == 0
    run.assert_called_once()
    assert run.call_args.args[1] == prepared
    assert run.call_args.args[-1]["renderer"] == expected


def test_missing_device_warns_only_in_auto(monkeypatch):
    monkeypatch.delenv("NPU_DEVICE", raising=False)
    with pytest.warns(RuntimeWarning, match="NPU_DEVICE"):
        assert configure("libero", "auto", {}, ROOT) == "native"
    with pytest.raises(ValueError, match="NPU_DEVICE"):
        configure("libero", "t4", {}, ROOT)
    with pytest.raises(ValueError, match="instance IDs"):
        configure("steward_bot", "t3", {"NPU_DEVICE": "1"}, ROOT)


def test_auto_robotwin_pins_lavapipe_before_import(tmp_path):
    icd = tmp_path / "lvp.json"
    env = dict(NPU_DEVICE="1", STEWARD_LAVAPIPE_ICD=str(icd))
    icd.write_text('{"ICD":{"library_path":"libvulkan_lvp.so"}}')
    assert configure("robotwin", "auto", env, ROOT) == "t4"
    assert env["VK_DRIVER_FILES"] == env["VK_ICD_FILENAMES"] == str(icd)
    assert env["STEWARD_RENDER_FALLBACK"] == "cpu"


@pytest.mark.skipif(sys.platform != "linux", reason="OSMesa is a Linux backend")
def test_auto_recovers_live_rgbd_once_and_pinned_failure_propagates(monkeypatch, tmp_path):
    marker = tmp_path / "renderer-failure.txt"
    monkeypatch.setenv("STEWARD_RENDER_FAILURE_FILE", str(marker))
    import mujoco

    monkeypatch.syspath_prepend(str(ROOT / "steward/benchmarks/robot_ports"))
    import renderer_factory as rf

    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><camera name="cam" pos="0 0 1"/><geom type="sphere" size=".2"/></worldbody></mujoco>')
    port = SimpleNamespace(m=model, d=mujoco.MjData(model), cameras={"cam": (64, 64)}, steps=0)
    mujoco.mj_forward(model, port.d)
    env = dict(NPU_DEVICE="0")
    assert configure("libero", "auto", env, ROOT) == "t4"
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    broken = Mock(info={"mode": "t4", "captures": 3})
    broken.render.side_effect = RuntimeError("device lost")
    monkeypatch.setattr(rf, "_accelerated", Mock(return_value=broken))
    port.renderer = rf.load_mujoco_renderer(port, hide_groups=())
    with pytest.warns(RuntimeWarning, match="switching to CPU"):
        rgb, depth = rf.render_step_camera(port, "cam")
    try:
        assert rgb.shape == (64, 64, 3) and rgb.std() > 0
        assert depth[32, 32] == pytest.approx(.8, abs=.01)
        assert rf.effective_renderer(port) == "cpu" and port.renderer.info["t4_captures"] == 3
        np.testing.assert_array_equal(rf.render_step_camera(port, "cam")[1], depth)
        assert marker.read_text().strip() == "RuntimeError"
        broken.close.assert_called_once()
        broken.render.assert_called_once()
    finally:
        port.renderer.close()
    monkeypatch.delenv("STEWARD_RENDER_FALLBACK")
    with pytest.raises(RuntimeError, match="device lost"):
        rf.load_mujoco_renderer(port).render("cam", 64, 64)


def test_world_retries_same_camera_and_restores_depth_mode(tmp_path, monkeypatch):
    from steward.world.rendering import _AutoCamera

    marker = tmp_path / "renderer-failure.txt"
    monkeypatch.setenv("STEWARD_RENDER_FAILURE_FILE", str(marker))
    t4, cpu = Mock(), Mock()
    t4.scene.flags = np.ones(10)
    cpu.scene.flags = np.zeros(10)
    t4.render.side_effect = RuntimeError("worker exited")
    camera = _AutoCamera(t4, lambda: cpu)
    data = object()
    camera.update_scene(data, camera="top")
    camera.enable_depth_rendering()
    with pytest.warns(RuntimeWarning, match="switching to CPU"):
        assert camera.render() is cpu.render.return_value
    cpu.update_scene.assert_called_once_with(data, camera="top")
    cpu.enable_depth_rendering.assert_called_once()
    assert marker.read_text() == "RuntimeError"
    assert cpu.scene.flags.all()
    t4.close.assert_called_once()
    cpu.render.side_effect = RuntimeError("CPU failed")
    with pytest.raises(RuntimeError, match="CPU failed"):
        camera.render()


def test_robotwin_recovers_one_capture_and_marks_the_report(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "steward/benchmarks/robot_ports"))
    import robotwin_port as rt

    marker = tmp_path / "renderer-failure.txt"
    monkeypatch.setenv("STEWARD_RENDER_FAILURE_FILE", str(marker))
    port = object.__new__(rt.RoboTwinPort)
    port.steps = port.n_commands = 0
    port.renderer_mode = "t4"
    port.env, port.camera_ids = object(), ["head"]
    port._cap_key, port.save_frames, port.out = None, False, str(tmp_path)
    camera = port.cams = Mock(captures=3)
    camera.capture.side_effect = RuntimeError("worker exited")
    cpu = Mock(info={"renderer": "native SAPIEN 3"})
    monkeypatch.setattr(rt, "OfficialCameras", Mock(return_value=cpu))
    monkeypatch.delenv("STEWARD_RENDER_FALLBACK", raising=False)
    with pytest.raises(RuntimeError, match="worker exited"):
        port.capture()
    monkeypatch.setenv("STEWARD_RENDER_FALLBACK", "cpu")
    with pytest.warns(RuntimeWarning, match="CPU SAPIEN"):
        assert port.capture() is cpu.capture.return_value
    assert marker.read_text().strip() == "RuntimeError"
    camera.close.assert_called_once()
    assert port.renderer_info["t4_captures"] == 3
    assert port.renderer_mode == "cpu"
    assert port.capture() is cpu.capture.return_value
    cpu.capture.assert_called_once()


@pytest.mark.parametrize("group", ["aloha", "vlabench", "molmospaces"])
@pytest.mark.parametrize("failure", ["load", "capture"])
def test_auto_recovers_through_simulator_camera(monkeypatch, group, failure):
    monkeypatch.syspath_prepend(str(ROOT / "steward/benchmarks/robot_ports"))
    import renderer_factory as rf

    monkeypatch.setattr(sys, "platform", "linux")
    env = {"NPU_DEVICE": "2"}
    assert configure(group, "auto", env, ROOT) == "t4"
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    camera = Mock(info={"mode": "t4", "captures": 2})
    camera.render.side_effect = RuntimeError("device lost")
    load = Mock(return_value=camera)
    if failure == "load":
        load.side_effect = RuntimeError("worker failed")
    monkeypatch.setattr(rf, "_accelerated", load)
    native = Mock(return_value=(np.zeros((3, 4, 3)), np.ones((3, 4))))
    port = SimpleNamespace()
    with pytest.warns(RuntimeWarning, match="switching to CPU"):
        port.renderer = rf.load_mujoco_renderer(port, native_render=native)
        assert port.renderer.render("camera", 4, 3) is native.return_value
    native.assert_called_once_with("camera", 4, 3)
    assert rf.effective_renderer(port) == "cpu"
    assert port.renderer.info["t4_captures"] == (2 if failure == "capture" else 0)
    assert port.renderer.info["captures"] == 1
    native.side_effect = RuntimeError("native failed")
    with pytest.raises(RuntimeError, match="native failed"):
        port.renderer.render("other", 4, 3)
    load.assert_called_once()
    port.renderer.close()


@pytest.mark.parametrize("convention", ["opengl", "opencv"])
def test_libero_plus_corrupts_raw_sensor_rows(monkeypatch, convention):
    monkeypatch.setenv("STEWARD_RENDER_PIPELINE", "t5")
    monkeypatch.syspath_prepend(str(ROOT / "steward/benchmarks/robot_ports"))
    from libero_plus_port import LiberoPlusPort

    def corrupt(image, severity):
        assert severity == 9
        pixels = np.array(image)
        pixels[0] = 42
        return pixels

    wrapper = SimpleNamespace(motion_blur=corrupt)
    monkeypatch.setitem(sys.modules, "libero.libero.envs", SimpleNamespace(env_wrapper=wrapper))
    macros = SimpleNamespace(IMAGE_CONVENTION=convention)
    monkeypatch.setitem(sys.modules, "robosuite", SimpleNamespace(macros=macros))
    port = LiberoPlusPort.__new__(LiberoPlusPort)
    port.noise = 9
    port.cameras = {"agentview": (4, 3), "wrist": (4, 3)}
    rgb = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    depth = np.arange(12, dtype=float).reshape(3, 4)
    port.renderer = Mock()
    port.renderer.render.return_value = rgb, depth
    image, metres = port.image("agentview")
    expected = rgb.copy()
    expected[-1 if convention == "opengl" else 0] = 42
    np.testing.assert_array_equal(image, expected)
    np.testing.assert_array_equal(metres, depth)
    np.testing.assert_array_equal(port.image("wrist")[0], rgb)


def test_vlabench_prefers_live_model_and_respects_explicit_sidecar(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    for value in (None, "0", "1"):
        env = {"NPU_DEVICE": "2", "LB_SIDE_PY": "libero-python"}
        if value is not None:
            env["STEWARD_RENDER_SIDECAR"] = value
        configure("vlabench", "auto", env, ROOT)
        assert env["STEWARD_RENDER_SIDECAR"] == (value or "0")
    for group, mode in [("libero", "auto"), ("vlabench", "t4"), ("vlabench", "native")]:
        env = {"NPU_DEVICE": "2", "LB_SIDE_PY": "libero-python"}
        configure(group, mode, env, ROOT)
        assert "STEWARD_RENDER_SIDECAR" not in env


def test_robocasa_sky_depth_intersects_side_and_caps_without_overwriting_hits(monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(ROOT / "steward/benchmarks/robocasa"))
    from robocasa_port import _skybox_depth

    pose = np.eye(4)
    depth = np.array([[100., 100., 1.25]])
    result = _skybox_depth(depth, depth > 2, (.5, .5, .5, .5), pose, 100., 4)
    np.testing.assert_allclose(result, [[70., 35., 1.25]])
    np.testing.assert_allclose(depth, [[100., 100., 1.25]])


def test_robocasa_t4_depth_sampling_is_opt_in(monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(ROOT / "steward/benchmarks/robocasa"))
    from robocasa_port import RoboCasaPort

    quality = SimpleNamespace(offsamples=4)
    port = SimpleNamespace(m=SimpleNamespace(vis=SimpleNamespace(quality=quality)))
    renderer = SimpleNamespace(rgb_depth_sample=None)
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    monkeypatch.setenv("STEWARD_MUJOCO_SHADING", "gouraud")
    monkeypatch.delenv("RC_T4_DEPTH_SAMPLE", raising=False)
    RoboCasaPort.configure_t4_camera(port, renderer)
    assert renderer.rgb_depth_sample is None
    for mode, gl, samples, expected in [
        ("auto", "osmesa", 4, (.375, .875)), ("auto", "egl", 4, (.5, .5)),
        ("auto", "osmesa", 1, (.5, .5)), ("center", "osmesa", 4, (.5, .5)),
        ("mesa4", "egl", 1, (.375, .875)), ("legacy", "osmesa", 4, None),
    ]:
        quality.offsamples = samples
        monkeypatch.setenv("MUJOCO_GL", gl)
        monkeypatch.setenv("RC_T4_DEPTH_SAMPLE", mode)
        RoboCasaPort.configure_t4_camera(port, renderer)
        assert renderer.rgb_depth_sample == expected
    monkeypatch.setenv("RC_T4_DEPTH_SAMPLE", "bad")
    with pytest.raises(ValueError, match="RC_T4_DEPTH_SAMPLE"):
        RoboCasaPort.configure_t4_camera(port, renderer)


def test_vlabench_texture_compatibility_is_version_scoped(monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(ROOT / "steward/benchmarks/robot_ports"))
    from vlabench_port import VLABenchPort

    r = SimpleNamespace()
    for version in ["3.2.2", "3.3.1", "3.5.0"]:
        monkeypatch.setattr(mujoco, "__version__", version)
        VLABenchPort.configure_t4_camera(None, r)
        assert r.legacy_uv_binding == (version == "3.2.2")


def test_failed_camera_configuration_closes_renderer(monkeypatch):
    monkeypatch.setenv("STEWARD_RENDER_PIPELINE", "t5")
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(ROOT / "steward/benchmarks/robot_ports"))
    import renderer_factory as rf

    class Port:
        m = None

        def configure_t4_camera(self, renderer):
            raise ValueError("bad sampling mode")

    monkeypatch.setenv("STEWARD_BENCH_RENDERER", "t4")
    renderer = Mock()
    cameras = rf.InProcessMjCameras(Port(), Mock(return_value=renderer))
    with pytest.raises(ValueError, match="bad sampling mode"):
        cameras.render("front", 4, 3)
    renderer.close.assert_called_once()
    assert not cameras.renderers


def test_robocasa_quality_mode_scopes_sampling_to_its_color_pass(monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(ROOT / "steward/benchmarks/robocasa"))
    from robocasa_port import RoboCasaPort

    port = SimpleNamespace(m=SimpleNamespace(mat_shininess=np.array([.2, -1.]),
                                             vis=SimpleNamespace(quality=SimpleNamespace(offsamples=4))))
    r = SimpleNamespace()
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    monkeypatch.setenv("STEWARD_MUJOCO_SHADING", "gouraud")
    monkeypatch.delenv("RC_T4_DEPTH_SAMPLE", raising=False)
    monkeypatch.delenv("RC_T4_RGB", raising=False)
    monkeypatch.delenv("STEWARD_T4_RGB_SSAA", raising=False)
    RoboCasaPort.configure_t4_camera(port, r)
    assert not r.resolve_shininess and not r.supersample_rgb and r.rgb_depth_sample is None
    monkeypatch.setenv("RC_T4_RGB", "material")
    RoboCasaPort.configure_t4_camera(port, r)
    assert r.resolve_shininess and not r.supersample_rgb and r.rgb_depth_sample is None
    monkeypatch.setenv("RC_T4_RGB", "quality")
    RoboCasaPort.configure_t4_camera(port, r)
    assert r.resolve_shininess and r.supersample_rgb and r.rgb_depth_sample == (.375, .875)
    port.m.mat_shininess[:] = .3
    RoboCasaPort.configure_t4_camera(port, r)
    assert not r.resolve_shininess and r.supersample_rgb
    monkeypatch.setenv("STEWARD_T4_RGB_SSAA", "2")
    with pytest.raises(ValueError, match="already supersamples"):
        RoboCasaPort.configure_t4_camera(port, r)
    monkeypatch.setenv("STEWARD_T4_RGB_SSAA", "1")
    monkeypatch.setenv("RC_T4_DEPTH_SAMPLE", "legacy")
    with pytest.raises(ValueError, match="independent"):
        RoboCasaPort.configure_t4_camera(port, r)
    monkeypatch.setenv("RC_T4_RGB", "missing")
    with pytest.raises(ValueError, match="RC_T4_RGB"):
        RoboCasaPort.configure_t4_camera(port, r)


@pytest.mark.parametrize("group", [
    "libero", "libero_plus", "libero_pro", "metaworld", "aloha", "robocasa", "molmospaces", "vlabench", "robotwin",
])
@pytest.mark.skipif(sys.platform != "linux", reason="OSMesa is a Linux backend")
def test_nine_port_pipeline_selection(tmp_path, group):
    icd = tmp_path / "icd.json"
    icd.write_text('{"ICD":{"library_path":"libvulkan_lvp.so"}}')
    for request, pipeline in (("auto", "t5"), ("t5", "t5"), ("t4", "t4")):
        env = dict(NPU_DEVICE="0", STEWARD_LAVAPIPE_ICD=str(icd))
        assert configure(group, request, env, ROOT) == "t4"
        assert env["STEWARD_RENDER_PIPELINE"] == pipeline
        assert env["STEWARD_RENDER_REQUESTED"] == request
        assert ("STEWARD_RENDER_FALLBACK" in env) == (request == "auto")
        assert env.get("RC_T4_RGB") == ("msaa4" if group == "robocasa" and pipeline == "t5" else None)
        assert env.get("MS_T4_RGB") == ("adaptive" if group == "molmospaces" and pipeline == "t5" else None)


def test_t5_requires_a_supported_port_and_device(monkeypatch):
    monkeypatch.delenv("NPU_DEVICE", raising=False)
    with pytest.raises(ValueError, match="NPU_DEVICE"):
        configure("robocasa", "t5", {}, ROOT)
    with pytest.raises(ValueError, match="No T5"):
        configure("calvin", "t5", {"NPU_DEVICE": "0"}, ROOT)
