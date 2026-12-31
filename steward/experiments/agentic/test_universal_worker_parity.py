"""From a trusted checkout, run the offline tests with unittest, or pass --docker on Linux.

The Docker check uses the existing local STEWARD_PERCEPTION_PYTHON_IMAGE (default
steward-perception-python:1). Both workers need a TMPDIR visible to the daemon.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import io
import json
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
with patch.object(sys, "path", [str(HERE), str(HERE.parents[1] / "src"), *sys.path]):
    import research_cells as rc
    from steward.ego import plugin_worker, python_worker
    from steward.ego.plus_bench_hooks import Hooks, NAMES


EPISODES = (17, 83, 149)

CELL = """import numpy as np, json
with np.load(DATA / "f0.npz", allow_pickle=False) as f, np.load(DATA / "f1.npz", allow_pickle=False) as old:
    result = {"previous": int(old["depth_mm"][0, 0]), "current": int(f["depth_mm"][0, 0])}
    for name, path in json.loads(str(f["cameras_json"]))["cameras"].items():
        with np.load(DATA / path, allow_pickle=False) as cam:
            result[name] = int(cam["depth_mm"][0, 0])
            if name == "wrist-1":
                view = cam["rgb"]
print("multi-view")
"""

PLUGIN = """def on_estimate(ctx):
    state = ctx["state"]
    state["count"] = state.get("count", 0) + 1
    state["depth"] = int(ctx["depth_mm"][0, 0])
    return {"note": str(state["count"])}

def on_plan(ctx):
    ctx["state"]["first"] = int(ctx["rgb"][0, 0, 0])
    return {}

def on_motion(ctx):
    if ctx["params"].get("fail"):
        raise ValueError("requested fixture failure")
    state = ctx["state"]
    return {"action": "continue", "reason": f"{state['first']}/{state['depth']}/{int(ctx['rgb'][0,0,0])}"}
"""


def _frame(value, camera="front"):
    shape = (480, 640) if camera == "front" else (48, 64)
    return dict(stamp=float(value), camera=np.array(camera), K=np.eye(3), T_odom_camera=np.eye(4),
                rgb=np.full((*shape, 3), value, np.uint8), depth_mm=np.full(shape, 1000 + value, np.uint16))


def _frames(folder, value):
    folder.mkdir()
    cameras = {"front": "cam_front.npz", "wrist-1": "cam_wrist-1.npz"}
    metadata = np.array(json.dumps(dict(primary="front", cameras=cameras)))
    np.savez_compressed(folder / "f0.npz", cameras_json=metadata, **_frame(value))
    shutil.copyfile(folder / "f0.npz", folder / cameras["front"])
    np.savez_compressed(folder / "f1.npz", **_frame(value - 1))
    np.savez_compressed(folder / cameras["wrist-1"], **_frame(value + 2, "wrist-1"))


def _client(path, image):
    # Capture the episode's closures before starting threads. The host and other
    # episodes must retain their own worker references throughout execution.
    with patch.object(python_worker, "run_code", python_worker.run_code), \
            patch.object(plugin_worker, "PluginProcess", plugin_worker.PluginProcess), \
            patch.object(plugin_worker, "resolve_image", plugin_worker.resolve_image):
        rc.install_client(path)
        if plugin_worker.resolve_image() != image:
            raise AssertionError("Broker resolved a different worker image or interpreter")
        return python_worker.run_code, plugin_worker.PluginProcess


def _cell(run, frames, case, image):
    result = run(CELL, frames, case, image_id=image[0])
    manifest = json.loads((case / "manifest.json").read_bytes())
    expected = {p.name: python_worker.digest(p) for p in frames.iterdir()}
    if manifest["image"] != image[0] or manifest["files"] != expected:
        raise AssertionError("Worker changed the pinned image or the multi-camera input set")
    artifacts = {name: python_worker.digest(case / name)
                 for name in ("manifest.json", "result.json", "view.png", "stderr.log", "inputs/program.py")}
    return result, artifacts


def _phase(root, plugin, phase, value, **params):
    hooks = Hooks(root, lambda: (_frame(value), {}))
    return hooks._dispatch(plugin, phase, hooks._sample(), params, {}, True)


def _fail_episode(root, plugin, value):
    try:
        _phase(root, plugin, "on_motion", value + 2, fail=True)
    except ValueError as exc:
        if "requested fixture failure" not in str(exc):
            raise
    else:
        raise AssertionError("The first episode must report the plugin failure")


def _exercise(stack, root, brokers):
    image = plugin_worker.resolve_image()
    direct, clients = {}, {}
    for value, broker in brokers.items():
        path = root / str(value)
        frames = path / "data"
        _frames(frames, value)
        cell = _cell(python_worker.run_code, frames, path / "direct", image)
        if cell[0] != {"current": value + 1000, "front": value + 1000,
                       "previous": value + 999, "wrist-1": value + 1002}:
            raise AssertionError("Unexpected direct cell output")
        with closing(plugin_worker.PluginProcess(PLUGIN, image)) as plugin:
            plan = _phase(root, plugin, "on_plan", value)
            motions = []
            for step in range(1, 2 if value == EPISODES[0] else 4):
                sample = value + step
                motion = _phase(root, plugin, "on_motion", sample)
                expected = {"on_estimate": {"note": str(step + 1)}, "on_motion": {
                    "action": "continue", "reason": f"{value}/{sample + 1000}/{sample}"}}
                if motion != expected:
                    raise AssertionError("Direct plugin lost the planning sample or reused stale pixels")
                motions.append(motion)
            if value == EPISODES[0]:
                _fail_episode(root, plugin, value)
        if plan != {"on_estimate": {"note": "1"}, "on_plan": {}}:
            raise AssertionError("Unexpected direct planning callbacks")
        direct[value] = cell, plan, motions
        lifetime = stack.enter_context(ExitStack())
        lifetime.callback(broker.close)
        run, spawn = _client(broker.path, image)
        plugin = lifetime.enter_context(closing(spawn(PLUGIN, image)))
        if set(plugin.hooks) != set(NAMES):
            raise AssertionError("Broker did not install all three callbacks")
        clients[value] = lifetime, run, plugin

    ready = threading.Barrier(len(clients), timeout=30)

    def run_episode(value):
        _, run, plugin = clients[value]
        path = root / str(value)
        ready.wait()
        plan = _phase(root, plugin, "on_plan", value)
        cell = _cell(run, path / "data", path / "broker", image)
        motion = _phase(root, plugin, "on_motion", value + 1)
        baseline, expected_plan, motions = direct[value]
        if (cell[0], plan, motion) != (baseline[0], expected_plan, motions[0]):
            raise AssertionError(f"Episode {value}: direct and broker results or callbacks differ")
        for name, digest in baseline[1].items():
            if cell[1][name] != digest:
                raise AssertionError(f"Episode {value}: broker artifact differs from direct execution: {name}")

    def resume(value):
        lifetime, _, plugin = clients[value]
        for step, expected in enumerate(direct[value][2][1:], start=2):
            if _phase(root, plugin, "on_motion", value + step) != expected:
                raise AssertionError(f"Episode {value}: sibling failure changed live callback state")
        lifetime.close()

    with ThreadPoolExecutor(max_workers=len(clients)) as pool:
        # All three brokers have completed a plan and a motion before the first exits.
        list(pool.map(run_episode, EPISODES))
        failed, *survivors = EPISODES
        lifetime, _, plugin = clients[failed]
        _fail_episode(root, plugin, failed)
        lifetime.close()
        list(pool.map(resume, survivors))
    return image[0]


def check_docker():
    """Exercise three concurrent local Docker episodes without contacting a running CI service."""
    if sys.platform != "linux" or not hasattr(socket, "AF_UNIX"):
        raise RuntimeError("--docker requires Linux with AF_UNIX and a local Docker engine")
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        brokers = {}
        for value in EPISODES:
            path = root / str(value) / "broker.sock"
            brokers[value] = stack.enter_context(closing(rc.CellBroker(path).start()))
        return _exercise(stack, root, brokers)


class OfflineParity(unittest.TestCase):
    """Run the real protocol and artifact code, replacing only Docker and the Unix transport."""

    def _run(self, *, corrupt=False, reset=False):
        with patch.object(sys, "path", [str(HERE), *sys.path]):
            from test_research_cells import Endpoint, IMAGE, Plugin

        sibling_failed = threading.Event()
        owner = threading.current_thread()

        class FakePlugin(Plugin):
            def call(self, meta, pixels, timeout=.25):
                super().call(meta, pixels, timeout)
                if meta["phase"] == "on_plan":
                    self.first = pixels[0]
                    return {}
                if meta["phase"] == "on_estimate":
                    self.depth = int.from_bytes(pixels[-2:], "little")
                    return {"note": str((len(self.history) + 1) // 2)}
                if meta["params"].get("fail"):
                    if threading.current_thread() is not owner:
                        sibling_failed.set()
                    raise ValueError("requested fixture failure")
                if reset and sibling_failed.is_set():
                    self.first = 0
                return {"action": "continue", "reason": f"{self.first}/{self.depth}/{pixels[0]}"}

        def execute(inputs, image):
            self.assertEqual(image, IMAGE[0])
            self.assertEqual((inputs / "program.py").read_text(encoding="utf8"), CELL)
            with np.load(inputs / "data/f0.npz", allow_pickle=False) as f:
                value = int(f["depth_mm"][0, 0])
            result = {"current": value, "front": value, "previous": value - 1, "wrist-1": value + 2}
            png = io.BytesIO()
            Image.new("RGB", (2, 2)).save(png, "PNG")
            diagnostic = "changed" if corrupt and inputs.parent.name == "case" else "multi-view"
            return 0, json.dumps(dict(result=result, png=rc._b64(png.getvalue()))), diagnostic

        threads = []

        def join():
            for thread in threads:
                thread.join(4)
                self.assertFalse(thread.is_alive())

        def connect(path):
            a, b = Endpoint(), Endpoint()
            a.peer, b.peer = b, a
            broker = brokers[int(path.parent.name)]
            thread = threading.Thread(target=broker._serve_one, args=(a,), daemon=True)
            threads.append(thread)
            thread.start()
            return b

        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            stack.enter_context(patch.object(rc, "_connect", connect))
            stack.enter_context(patch.object(plugin_worker, "resolve_image", return_value=IMAGE))
            stack.enter_context(patch.object(plugin_worker, "PluginProcess", FakePlugin))
            stack.enter_context(patch.object(python_worker, "_execute", execute))
            stack.callback(join)
            brokers = {}
            for value in EPISODES:
                path = root / str(value) / "broker.sock"
                path.parent.mkdir()
                brokers[value] = rc.CellBroker(path)
            self.assertEqual(_exercise(stack, root, brokers), IMAGE[0])

    def test_same_image_inputs_and_persistent_callbacks_across_live_episodes(self):
        self._run()

    def test_detects_lost_state_after_another_episode_fails(self):
        with self.assertRaisesRegex(AssertionError, "sibling failure"):
            self._run(reset=True)

    def test_changed_diagnostic_is_a_parity_failure(self):
        with self.assertRaisesRegex(AssertionError, "stderr.log"):
            self._run(corrupt=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--docker"]:
        print("Direct and broker checks passed for three concurrent episodes on", check_docker())
    else:
        unittest.main()
