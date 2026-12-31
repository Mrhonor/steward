"""No external ports. Set RSI_LIVE_CPU=1 on a Docker worker to also test a disposable robot."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
import subprocess
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib.request import urlopen, Request
from urllib.parse import parse_qs, urlparse
import io

from research_runtime import IsolatedRobot, copy_reports, pinned_sources
from research_policy import encode, source
from baseline96 import load_baseline, _contents
import promotion96


class RuntimeTest(unittest.TestCase):
    def test_host_gates_robot_and_ego_with_the_same_launch_and_preserves_preflight(self):
        with tempfile.TemporaryDirectory() as d:
            version = {"sources": {"research_image": "test-image"}}
            robot = IsolatedRobot(Path(d), 8000, 0, "arm", version)
            clock = dict(remainingSeconds=1800, physicsSteps=0, horizonSteps=300)
            temporary = tempfile.TemporaryDirectory(dir=d)
            with (patch.dict(os.environ, RSI_REV=d, STEWARD_POINT_SAM_PORT="1"),
                  patch("research_runtime.tempfile.TemporaryDirectory", return_value=temporary),
                  patch("research_runtime.prepare"), patch("research_runtime.CellBroker"),
                  patch("research_runtime.Proxy") as proxy, patch("research_runtime.subprocess.Popen"),
                  patch("research_runtime.threading.Thread"),
                  patch("steward.ego.python_worker.sandbox_args", return_value=[]),
                  patch("steward.ego.plugin_worker.resolve_image", return_value=("test-image", "python")),
                  patch.object(robot, "_wait_ready", return_value=robot)):
                try:
                    robot.start(clock)
                    relays = {call.args[2]: call.kwargs for call in proxy.call_args_list}
                    self.assertIs(relays["robot"]["launch"], robot.explorer)
                    self.assertIs(relays["robot"]["terminal"], robot._terminal)
                    self.assertIs(relays["ego"]["launch"], robot.explorer)
                    self.assertIsNotNone(relays["sam"]["startup"])
                    self.assertIsNone(relays["sam"]["launch"])
                    self.assertIsNone(relays["point"]["launch"])
                    self.assertEqual(json.loads((robot.input / "clock.json").read_bytes()), clock)
                finally:
                    robot.stack.close()

    def test_startup_grace_is_bounded_measured_and_never_uses_child_time(self):
        for wait, ready_at, exit_code, expected, seconds in (
            (0, 85, None, "timeout", 70),
            (25, 85, None, "ready", 85),
            (20, 105, None, "timeout", 90),
            (1000, 185, None, "timeout", 180),
            (50, 0, 1, "error", 0),
        ):
            with self.subTest(wait=wait, ready=ready_at), tempfile.TemporaryDirectory() as d:
                robot = IsolatedRobot(Path(d), 8000, 0, "arm", {})
                now = [0.]
                def advance(sec):
                    now[0] += sec
                robot.reader, robot.errors, robot.process = Mock(), b"failed", Mock()
                robot.process.poll.return_value = exit_code
                robot._read = lambda: dict(ready=now[0]>=ready_at, startup_phase="first_frame",
                                           wait_s=999, initial_warning="untrusted")
                sam = Mock()
                sam.snapshot.side_effect = sam.finish.side_effect = lambda t: dict(wait_s=min(wait,t))
                with patch("research_runtime.time.monotonic", side_effect=lambda: now[0]), \
                        patch("research_runtime.time.sleep", side_effect=advance):
                    if expected == "ready":
                        self.assertIs(robot._wait_ready(sam, 0), robot)
                    else:
                        with self.assertRaises(TimeoutError if expected=="timeout" else RuntimeError):
                            robot._wait_ready(sam, 0)
                sam.finish.assert_called_once_with(now[0])
                self.assertEqual(robot._terminal.is_set(), expected != "ready")
                report = json.loads((Path(d)/"robot-preflight.json").read_bytes())
                self.assertEqual(report["status"], expected)
                self.assertEqual(report["prelaunch_rejected"], 0)
                self.assertAlmostEqual(report["elapsed_s"], seconds, delta=.121)
                self.assertIsNone(report["initial_warning"])
                self.assertIsNone(robot.last_clock)
                if expected != "ready":
                    with self.assertRaisesRegex(RuntimeError, "launch unavailable"):
                        with robot.explorer.launching(lambda: True):
                            self.fail("an invalid preflight must not launch Explorer")

    def test_finish_is_immediate_and_close_retries_failed_signal(self):
        with tempfile.TemporaryDirectory() as d:
            robot = IsolatedRobot(Path(d), 8000, 0, "arm", {})
            robot.input = robot.out = Path(d)
            robot.process = process = Mock()
            process.wait.return_value = 0
            robot._read = lambda: dict(ready=False, native={"ok": True})
            with patch.object(Path, "touch", side_effect=OSError("temporary write error")):
                robot.finish()
            self.assertTrue(robot._terminal.is_set())
            process.wait.assert_not_called()
            with patch("research_runtime.copy_reports"):
                robot.close()
            self.assertTrue((robot.input / "stop").is_file())
            process.wait.assert_called_once_with(timeout=20)
            robot.finish()
            robot.close()
            with self.assertRaisesRegex(RuntimeError, "fresh"):
                robot.start({})

    def test_shutdown_deadline_never_exports_incomplete_reports(self):
        for phase in ("runtime", "Not public data", ["runtime"], "X" * 512, None):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as d:
                robot = IsolatedRobot(Path(d), 8000, 0, "arm", {})
                robot.input = robot.out = Path(d) / "sandbox"
                robot.out.mkdir()
                if phase is not None:
                    (robot.out / "shutdown-phase.json").write_text(json.dumps({"phase":phase, "secret":"omit"}))
                process = robot.process = Mock()
                process.wait.side_effect = [subprocess.TimeoutExpired("robot", 20), -9]
                with patch("research_runtime.subprocess.run") as cleanup, patch("research_runtime.copy_reports") as copy:
                    with self.assertRaisesRegex(RuntimeError, "Unresponsive research robot"):
                        robot.close()
                copy.assert_not_called()
                self.assertTrue(robot._terminal.is_set())
                self.assertEqual(cleanup.call_args.args[0], ["docker","rm","-f",robot.name])
                self.assertEqual([a.kwargs["timeout"] for a in process.wait.call_args_list], [20, 10])
                data=json.loads((Path(d) / "robot-shutdown.json").read_bytes())
                self.assertEqual(data, dict(status="timeout", shutdown_wait_s=20, stop_sent=True,
                                            child_phase="runtime" if phase=="runtime" else None,
                                            reports_exported=False))

    def test_no_exposure(self):
        a = {"robot": "a"}
        b = {"robot": "b"}
        k = ("robocasa", 0)

        def trial(name):
            return {k: {"source_hits": {name: 1}}}

        p = trial("a.py@hello")
        self.assertFalse(promotion96.no_exposure(a, b, {}, p, p))
        for name in ("a.py@hello[deletion]", "c.toml@segment[usage]", "a.py@other"):
            self.assertEqual(promotion96.no_exposure(a, b, {}, p, trial(name)), {k})

    def test_filter(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "out"
            dst = Path(t) / "trial"
            out.mkdir()
            for f in ["result.json", "actor.jsonl", "policy.json", "shared.jsonl", "cells.jsonl"]:
                (out / f).write_text("[]")
            copy_reports(out, dst)
            self.assertEqual(sorted(x.name for x in dst.iterdir()), ["cells.jsonl", "shared.jsonl"])

    def test_export_keeps_only_public_frame_names(self):
        with tempfile.TemporaryDirectory() as t:
            out, dst = Path(t) / "out", Path(t) / "trial"
            rel = Path("perception-python/obs_test/inputs/data")
            (out / rel).mkdir(parents=True)
            for name in ("f0.npz", "cam_eye_in_hand.npz", "cam_left-camera.npz",
                         "cam_.npz", "cam_private.txt", "private.npz", "f5.npz"):
                (out / rel / name).write_bytes(b"frame")
            copy_reports(out, dst)
            self.assertEqual({p.name for p in (dst / rel).iterdir()},
                             {"f0.npz", "cam_eye_in_hand.npz", "cam_left-camera.npz"})

    def test_pure_removal_requires_control_line_and_two_visits(self):
        file = "src/steward/ego/example.py"

        def version(src):
            return {"robot": json.dumps({"changes": {file: src}})}

        a = version("def f(x):\n    x = x + 3\n    return x\n")
        b = version("def f(x):\n    return x\n")
        key = ("libero", 85)
        hit = {key: dict(source_hits={file + "@f[deletion]": 1})}
        control = {key: dict(source_lines={file: [2, 3]})}
        self.assertEqual(promotion96.no_exposure(a, b, control, hit, hit), set())
        self.assertEqual(promotion96.no_exposure(a, b, control, hit, {key: {}}), {key})
        control[key]["source_lines"][file] = [3]
        self.assertEqual(promotion96.no_exposure(a, b, control, hit, hit), {key})

    @unittest.skipUnless(os.getenv("RSI_LIVE_CPU") == "1", "explicit Docker test")
    def test_docker_isolation(self):
        from lite.test_lite_integration import FakePort
        import numpy as np

        robot = FakePort("libero-mounted-panda")
        slow = os.getenv("RSI_SLOW_PRECHECK_TEST") == "1"
        segments = []

        class Fake(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != "/api/segment":
                    robot.commands.append(self.path)
                    self.send_error(403)
                    return
                self.rfile.read(int(self.headers["Content-Length"]))
                segments.append(time.monotonic())
                if slow and len(segments) == 1:
                    time.sleep(72)
                payload = b'{"results":[]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                data = robot.identity() if self.path == "/identity" else dict(robot.sensors(), imaging="rgbd")
                payload = json.dumps(data).encode()
                kind = "application/json"
                if self.path.startswith("/sensors/rgbd?"):
                    buf = io.BytesIO()
                    cam = parse_qs(urlparse(self.path).query)["camera"][0]
                    np.savez(
                        buf,
                        header=json.dumps(dict(data, episode="offline")),
                        camera=cam,
                        depth=np.full((128, 128), 460, dtype=np.uint16),
                        fovy=48.0,
                        rgb=np.zeros((128, 128, 3), dtype=np.uint8),
                    )
                    payload = buf.getvalue()
                    kind = "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        with tempfile.TemporaryDirectory() as t, ThreadingHTTPServer(("127.0.0.1", 0), Fake) as srv:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(srv.shutdown)
            rev = Path(t) / "rev"
            rev.mkdir()
            with patch.dict(
                os.environ,
                RSI_REV=str(rev),
                STEWARD_POINT_SAM_PORT="1",
                RSI_NATIVE_CORE="1",
                RSI_RESEARCH="1",
                STEWARD_EGO_ENGINE="universal",
                RSI_LITE_BIDIRECTIONAL="1",
                SAM_PORT_BASE=str(srv.server_port),
            ):
                name = "src/steward/ego/point_location.py"
                candidate = load_baseline()
                code = (source() / name).read_text()
                candidate["robot"] = encode(
                    {
                        name: code.replace(
                            "dict(pointSegmentation=True,", "dict(offlineProbe=42,pointSegmentation=True,"
                        )
                    }
                )
                files = _contents(candidate)
                for k, v in files.items():
                    (rev / k).write_bytes(v)
                version = dict(
                    files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                    sources=pinned_sources(),
                )
                b = IsolatedRobot(Path(t), srv.server_port, 0, robot.body, version)
                b.start(dict(remainingSeconds=60, physicsSteps=0, horizonSteps=10))
                try:
                    timing = json.loads((Path(t)/"robot-preflight.json").read_bytes())
                    self.assertEqual((timing["status"], timing["child_phase"]), ("ready", "ready"))
                    self.assertLess(timing["elapsed_s"], 180)
                    self.assertGreater(len(segments), 0)
                    self.assertIs(timing["initial_warning"], False)
                    self.assertEqual(timing["sam"]["requests"], len(segments))
                    self.assertEqual(timing["sam"]["failed"], 0)
                    self.assertEqual(timing["sam"]["pending"], 0)
                    self.assertEqual(timing["prelaunch_rejected"], 0)
                    if slow:
                        self.assertGreaterEqual(timing["sam"]["wait_s"], 72)
                        self.assertGreater(timing["elapsed_s"], 70)
                        print("Simulated SAM preflight", json.dumps(timing))
                    self.assertEqual(b.last_clock["physicsSteps"], 0)
                    self.assertEqual(b.last_clock["remainingSeconds"], 60)
                    with urlopen(f"http://127.0.0.1:{srv.server_port+1}/ego/control", timeout=10) as response:
                        data = json.load(response)
                    self.assertEqual(data.get("engine"), "universal")
                    self.assertEqual(data.get("offlineProbe"), 42)
                    program = (
                        "import numpy as np\nwith np.load(DATA/'f0.npz') as d:\n"
                        "    result={'distance':int(np.median(d['depth_mm']))}"
                    )
                    req = Request(
                        f"http://127.0.0.1:{srv.server_port+1}/ego/perception/python",
                        json.dumps(dict(source=program)).encode(),
                        {"Content-Type": "application/json"},
                    )
                    with urlopen(req, timeout=40) as response:
                        record = json.load(response)
                    self.assertEqual(record.get("result"), dict(distance=460), str(record)[:350])
                    self.assertFalse(b.busy())
                finally:
                    state = b.close()
                self.assertTrue(any(k.endswith(".capabilities") for k in state["source_hits"]))
                self.assertTrue(state["source_lines"].get(name))
                self.assertEqual(code, (source() / name).read_text())
                self.assertFalse(robot.commands)
                self.assertTrue((Path(t) / "cells.jsonl").is_file())
                self.assertEqual(len(list(Path(t).rglob("*/inputs/data/f0.npz"))), 1)
