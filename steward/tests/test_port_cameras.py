"""Deferred camera rendering shared by the robosuite benchmark ports."""
from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PORTS_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "robot_ports"
if str(PORTS_DIR) not in sys.path:
    sys.path.insert(0, str(PORTS_DIR))

import renderer_factory as rf  # noqa: E402


def test_deferred_cameras_render_the_state_of_the_sample_once(monkeypatch):
    observables = types.ModuleType("robosuite.utils.observables")
    observables.sensor = lambda modality: lambda fn: fn
    for name in ("robosuite", "robosuite.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "robosuite.utils.observables", observables)

    live = SimpleNamespace(_data=SimpleNamespace(t=0))
    context = SimpleNamespace(data=live)
    sim = SimpleNamespace(data=live, _render_context_offscreen=context)
    renders = []

    def rgb(cache):
        renders.append(context.data._data.t)
        cache["cam_depth"] = np.full((1, 1, 1), context.data._data.t)
        return np.full((1, 1, 3), context.data._data.t)

    env = SimpleNamespace(sim=sim, _observables={k: SimpleNamespace(_sensor=rgb) for k in ("cam_image", "cam_depth")})
    cameras = rf.DeferredCameras(env, ["cam"], {"cam_image": np.zeros((1, 1, 3)), "cam_depth": np.zeros((1, 1, 1))})
    assert cameras.read("cam")[0].max() == 0 and not renders, "the step before the switch is already rendered"

    for t in (1, 2):
        live._data.t = t
        for observable in env._observables.values():
            observable._sensor({})
    assert not renders
    live._data.t = 3  # the rest of the control step, after the sample
    image, depth = cameras.read("cam")
    cameras.read("cam")
    assert renders == [2] and image.max() == depth.max() == 2 and context.data is live
