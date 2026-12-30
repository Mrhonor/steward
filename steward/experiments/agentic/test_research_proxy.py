"""Local mock services only. Run on Linux to include the actual Unix hop."""

import concurrent.futures
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

from research_proxy import ExplorerLaunch, Proxy, SamStartup, _Upstream

_FORM = "multipart/form-data; boundary=abc"


class _Mock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.server.calls.append((self.path, self.headers, body))
        if self.path == "/clock/wait" or (self.path == "/api/segment" and body == b"wait"):
            self.server.waiting.set()
            self.server.release.wait(3)
        binary = self.path.startswith("/sensors/rgbd")
        data = b"PK\x00\xff" if binary else body or b"{}"
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/octet-stream" if binary else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Location", "http://untrusted.invalid/")
        self.end_headers()
        self.wfile.write(data)

    do_POST = do_GET


class TestProxy(unittest.TestCase):
    def setUp(self):
        mock = self.mock = ThreadingHTTPServer(("127.0.0.1", 0), _Mock)
        mock.calls, mock.status = [], 200
        mock.waiting, mock.release = threading.Event(), threading.Event()
        threading.Thread(target=mock.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(mock.server_close)
        self.addCleanup(mock.shutdown)
        self.addCleanup(mock.release.set)

    def proxy(self, kind="robot", listen=0, target=None, *, startup=None, terminal=None, launch=None):
        p = Proxy(listen, target or self.mock.server_port, kind,
                  startup=startup, terminal=terminal, launch=launch).start()
        self.addCleanup(p.close)
        return p

    def call(self, p, path, body=None, media="application/json"):
        c = http.client.HTTPConnection("127.0.0.1", p.port, timeout=4)
        try:
            c.request(
                "GET" if body is None else "POST",
                path,
                body,
                {"Host": "untrusted.invalid", "Content-Type": media, "Authorization": "strip"},
            )
            response = c.getresponse()
            self.assertIsNone(response.getheader("Location"))
            return response.status, response.read()
        finally:
            c.close()

    def test_universal_tools_and_sensor_only_recording(self):
        p = self.proxy("ego")
        for path in ("/ego/query?", "/ego/query?near=e%3A8&radius=0.2&category=coffee+mug",
                     "/ego/gripper/pose", "/ego/cameras/calibration", "/ego/rgb/record/status?recording_id=123"):
            self.assertEqual(self.call(p, path)[0], 200, path)
        for path in ("observe", "explore", "cameras/capture", "rgb/record/start", "rgb/record/stop",
                     "screw-holes", "inspect", "match-face", "annotate", "forget", "candidates"):
            self.assertEqual(self.call(p, "/ego/" + path, b"{}")[0], 200, path)
        robot = self.proxy("robot")
        for action in ("start", "stop"):
            self.assertEqual(self.call(robot, "/sensors/rgb/record/" + action, b"{}")[0], 200)
        self.assertEqual(self.call(robot, "/sensors/rgb/record/status?recording_id=123")[0], 200)
        before = len(self.mock.calls)
        for path in ("/wca/status", "/wca/clock", "/score", "/ego/world_icl", "/ego/inputs",
                     "/ego/query?unlisted=score", "/ego/rgb/record/export", "/sensors/rgb/record/result"):
            for endpoint in (p, robot):
                for request in (None, b"{}"):
                    self.assertEqual(self.call(endpoint, path, request)[0], 403, path)
        self.assertEqual(len(self.mock.calls), before)

    def test_robot_rgbd_and_command(self):
        p = self.proxy()
        self.assertEqual(self.call(p, "/sensors/rgbd?camera=eye_in_hand"), (200, b"PK\x00\xff"))
        self.mock.status = 409
        self.assertEqual(self.call(p, "/command", b'{"a":1}'), (409, b'{"a":1}'))
        self.assertEqual(len(self.mock.calls), 2)
        for _, headers, _ in self.mock.calls:
            self.assertEqual(headers["Host"], "127.0.0.1:%d" % self.mock.server_port)
            self.assertNotIn("Authorization", headers)

    def test_restricted_routes(self):
        for kind, path, body, wrong in (
            ("point", "/locate", b"{}", "/health"),
            ("ego", "/ego/summary?entity=e%3A8&max_age_s=1", None, "/ego/inputs"),
            ("ego", "/ego/perception/locate", b"{}", "/ego/control"),
            ("sam", "/api/segment", b"--abc\r\n\x00\xff", "/api/health"),
        ):
            p = self.proxy(kind)
            media = "multipart/form-data; boundary=abc" if kind == "sam" else "application/json"
            self.assertEqual(self.call(p, path, body, media), (200, body or b"{}"))
            self.assertEqual(self.call(p, wrong, body, media)[0], 403)
        self.assertEqual(len(self.mock.calls), 4)

    def test_denied_without_forward(self):
        p = self.proxy()
        for path in [
            "/score",
            "/score-progress.jsonl",
            "//identity",
            "/sensors/../identity",
            "/%69dentity",
            "/identity?next=score",
            "/camera/rgb?width=65535",
            "/sensors/rgbd?camera=a&camera=b",
            "/sensors/rgbd?camera=%2Fscore",
            "http://untrusted.invalid/identity",
            "/command",
        ]:
            self.assertEqual(self.call(p, path)[0], 403, path)
        for request in [
            b"GET /sensors HTTP/1.1\r\nUpgrade: websocket",
            b"CONNECT localhost:80 HTTP/1.1",
            b"POST /command HTTP/1.1",
            b"POST /command HTTP/1.1\r\nTransfer-Encoding: chunked",
            b"POST /command HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 0",
            b"POST /command HTTP/1.1\r\nContent-Length: 99999999",
        ]:
            with socket.create_connection(("127.0.0.1", p.port), timeout=3) as s:
                s.sendall(request + b"\r\n\r\n")
                self.assertTrue(s.recv(128).startswith(b"HTTP/1.1 4"), request)
        self.assertEqual(self.mock.calls, [])

    def test_no_redirect_and_limits(self):
        p = self.proxy()
        self.mock.status = 307
        self.assertEqual(self.call(p, "/identity")[0], 502)
        self.mock.status = 200
        with patch.dict("research_proxy._MAX_OUT", robot=1):
            self.assertEqual(self.call(p, "/identity")[0], 502)
        self.assertEqual(len(self.mock.calls), 2)

    def test_wait_does_not_block_sensors(self):
        p = self.proxy()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            future = pool.submit(self.call, p, "/clock/wait", b"{}")
            self.assertTrue(self.mock.waiting.wait(1))
            self.assertEqual(self.call(p, "/identity")[0], 200)
            self.assertFalse(future.done())
            self.mock.release.set()
            self.assertEqual(future.result()[0], 200)

    def test_preflight_keeps_sensors_and_sam_but_never_forwards_motion(self):
        terminal = threading.Event()
        launch = ExplorerLaunch(terminal)
        robot = self.proxy(terminal=terminal, launch=launch)
        ego = self.proxy("ego", launch=launch)
        sam = self.proxy("sam", startup=SamStartup())
        for path in ("/command", "/clock/wait"):
            self.assertEqual(self.call(robot, path, b"{}")[0], 409)
        for path in ("/skill/run", "/ego/move-tcp-delta", "/ego/gripper", "/ego/base-delta"):
            self.assertEqual(self.call(ego, path, b"{}")[0], 409)
        self.assertEqual(self.call(robot, "/sensors/rgbd?camera=eye_in_hand")[0], 200)
        self.assertEqual(self.call(ego, "/ego/control")[0], 200)
        self.assertEqual(self.call(sam, "/api/segment", b"image", _FORM)[0], 200)
        self.assertEqual(len(self.mock.calls), 3)
        self.assertEqual(launch.rejected, 2)
        with launch.launching(lambda: True):
            self.assertEqual(self.call(robot, "/command", b"{}")[0], 409)
        self.assertEqual(self.call(robot, "/command", b"{}")[0], 200)
        self.mock.release.set()
        self.assertEqual(self.call(robot, "/clock/wait", b"{}")[0], 200)
        terminal.set()
        for path in ("/command", "/clock/wait"):
            self.assertEqual(self.call(robot, path, b"{}")[0], 409)
        self.assertEqual(self.call(robot, "/clock/release", b"{}")[0], 200)
        self.assertEqual(launch.rejected, 3)
        self.assertEqual(len(self.mock.calls), 6)

    def test_slow_preflight_body_cannot_become_a_live_command(self):
        for kind, path in (("robot", "/command"), ("ego", "/skill/run")):
            terminal, accepted = threading.Event(), threading.Event()
            launch = ExplorerLaunch(terminal)
            original = launch.accept

            def mark(conn, relay):
                original(conn, relay)
                accepted.set()

            p = self.proxy(kind, terminal=terminal, launch=launch)
            with (self.subTest(kind=kind), patch.object(launch, "accept", mark),
                  socket.create_connection(("127.0.0.1", p.port), timeout=3) as s):
                s.sendall(f"POST {path} HTTP/1.1\r\n".encode()
                          + b"Content-Length: 2\r\nContent-Type: application/json\r\n\r\n{")
                self.assertTrue(accepted.wait(2))
                with launch.launching(lambda: True):
                    pass
                s.sendall(b"}")
                self.assertTrue(s.recv(128).startswith(b"HTTP/1.1 409"))
            self.assertEqual(self.call(p, path, b"{}")[0], 200)
        self.assertEqual([row[0] for row in self.mock.calls], ["/command", "/skill/run"])

    def test_first_ego_action_waits_for_launch_success_or_failure(self):
        for outcome in ("live", "failed", "exited", "stopped"):
            terminal, waiting = threading.Event(), threading.Event()
            launch = ExplorerLaunch(terminal)
            ego = self.proxy("ego", launch=launch)
            original = launch.require_explorer

            def check(connection):
                waiting.set()
                original(connection)

            with (self.subTest(outcome=outcome), patch.object(launch, "require_explorer", check),
                  concurrent.futures.ThreadPoolExecutor(1) as pool):
                try:
                    with launch.launching(lambda: outcome != "exited"):
                        first = pool.submit(self.call, ego, "/skill/run", b"{}")
                        self.assertTrue(waiting.wait(2))
                        self.assertFalse(first.done())
                        if outcome == "failed":
                            raise OSError("launch failed")
                        if outcome == "stopped":
                            terminal.set()
                except OSError:
                    self.assertEqual(outcome, "failed")
                self.assertEqual(first.result()[0], 200 if outcome == "live" else 409)
        self.assertEqual([row[0] for row in self.mock.calls], ["/skill/run"])

    def test_terminal_denies_new_motion_without_waiting_for_an_existing_reply(self):
        terminal = threading.Event()
        p = self.proxy(terminal=terminal)
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.call, p, "/clock/wait", b"{}")
            try:
                self.assertTrue(self.mock.waiting.wait(2))
                terminal.set()
                for path in ("/command", "/clock/wait"):
                    self.assertEqual(self.call(p, path, b"{}")[0], 409)
                self.assertEqual(self.call(p, "/sensors")[0], 200)
                self.assertEqual(self.call(p, "/clock/release", b"{}")[0], 200)
                self.assertFalse(pending.done())
            finally:
                self.mock.release.set()
            self.assertEqual(pending.result()[0], 200)
        self.assertEqual([row[0] for row in self.mock.calls], ["/clock/wait", "/sensors", "/clock/release"])

    def test_terminal_during_connect_or_before_first_write_cannot_send_a_late_command(self):
        for method in ("connect", "send"):
            terminal, waiting, release = threading.Event(), threading.Event(), threading.Event()
            p = self.proxy(terminal=terminal)
            original = getattr(_Upstream, method)

            def delayed(up, *args):
                waiting.set()
                release.wait(3)
                return original(up, *args)

            with (self.subTest(method=method), patch.object(_Upstream, method, delayed),
                  concurrent.futures.ThreadPoolExecutor(1) as pool):
                pending = pool.submit(self.call, p, "/command", b"{}")
                try:
                    self.assertTrue(waiting.wait(2))
                    terminal.set()
                finally:
                    release.set()
                self.assertEqual(pending.result()[0], 409)
        self.assertFalse(self.mock.calls)
        self.assertEqual(self.call(self.proxy(terminal=threading.Event()), "/command", b"{}")[0], 200)

    def test_terminal_does_not_truncate_an_admitted_request_body(self):
        terminal = threading.Event()
        p = self.proxy(terminal=terminal)
        send = _Upstream.send

        def stop_after_headers(up, data):
            send(up, data)
            terminal.set()

        with patch.object(_Upstream, "send", stop_after_headers):
            self.assertEqual(self.call(p, "/command", b'{"a":1}'), (200, b'{"a":1}'))
        self.assertEqual(self.call(p, "/command", b"{}")[0], 409)
        self.assertEqual(len(self.mock.calls), 1)

    def test_sam_startup_unions_overlapping_intervals_and_excludes_idle_time(self):
        tracker = SamStartup()
        with patch("research_proxy.time") as clock:
            clock.monotonic.return_value = 10.
            tracker._begin()
            clock.monotonic.return_value = 12.
            tracker._begin()
            self.assertEqual(tracker.snapshot(13.), dict(wait_s=3., requests=2, pending=2, failed=0))
            clock.monotonic.return_value = 14.
            tracker._end(True)
            self.assertEqual(tracker.snapshot(15.), dict(wait_s=5., requests=2, pending=1, failed=0))
            clock.monotonic.return_value = 16.
            tracker._end(False)
            self.assertEqual(tracker.snapshot(15.999)["wait_s"], 15.999 - 10.)
            clock.monotonic.return_value = 22.
            tracker._begin()
            self.assertEqual(tracker.snapshot(21.)["wait_s"], 6.)
            clock.monotonic.return_value = 23.
            tracker._end(True)
            self.assertEqual(tracker.finish(30.), dict(wait_s=7., requests=3, pending=0, failed=1))

    def test_sam_startup_counts_only_authorized_segments_and_finishes_on_errors(self):
        tracker = SamStartup()
        p = self.proxy("sam", startup=tracker)
        with patch("research_proxy.time") as clock:
            clock.monotonic.return_value = 2.
            self.assertEqual(self.call(self.proxy(startup=tracker), "/identity")[0], 200)
            self.assertEqual(self.call(self.proxy("sam"), "/api/segment", b"ok", _FORM)[0], 200)
            self.assertEqual(self.call(p, "/api/health", b"bad", _FORM)[0], 403)
            self.assertEqual(self.call(p, "/api/segment?x=1", b"bad", _FORM)[0], 403)
            self.assertEqual(self.call(p, "/api/segment", b"bad")[0], 415)
            self.assertEqual(self.call(p, "/api/segment")[0], 403)
            self.assertEqual(tracker.snapshot(2.), dict(wait_s=0., requests=0, pending=0, failed=0))
            for upstream, expected in ((200, 200), (503, 503), (307, 502)):
                self.mock.status = upstream
                self.assertEqual(self.call(p, "/api/segment", b"ok", _FORM)[0], expected)
            with patch("research_proxy._Upstream.request", side_effect=TimeoutError):
                self.assertEqual(self.call(p, "/api/segment", b"slow", _FORM)[0], 504)
            self.assertEqual(tracker.finish(3.), dict(wait_s=0., requests=4, pending=0, failed=3))

    def test_sam_startup_finish_during_wait_is_immutable_and_does_not_stop_the_proxy(self):
        tracker = SamStartup()
        p = self.proxy("sam", startup=tracker)
        with patch("research_proxy.time") as clock, concurrent.futures.ThreadPoolExecutor(1) as pool:
            clock.monotonic.return_value = 10.
            first = pool.submit(self.call, p, "/api/segment", b"wait", _FORM)
            try:
                self.assertTrue(self.mock.waiting.wait(2))
                self.assertEqual(tracker.snapshot(11.), dict(wait_s=1., requests=1, pending=1, failed=0))
                clock.monotonic.return_value = 12.
                self.assertEqual(self.call(p, "/api/segment", b"ok", _FORM)[0], 200)
                final = dict(wait_s=4., requests=2, pending=1, failed=0)
                snapshot = tracker.finish(14.)
                self.assertEqual(snapshot, final)
                snapshot["requests"] = 0
                clock.monotonic.return_value = 20.
            finally:
                self.mock.release.set()
            self.assertEqual(first.result()[0], 200)
            self.mock.status = 503
            self.assertEqual(self.call(p, "/api/segment", b"after", _FORM)[0], 503)
            self.assertEqual(tracker.snapshot(21.), final)
            self.assertEqual(tracker.finish(25.), final)

    def test_safe_bind(self):
        for target in [0, True, -1, 65536, "http://localhost", Path("relative")]:
            with self.assertRaises(ValueError):
                Proxy(0, target, "robot")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s"
            path.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                Proxy(path, 9000, "robot").start()
            self.assertEqual(path.read_bytes(), b"keep")

    @unittest.skipUnless(hasattr(socket, "AF_UNIX"), "requires AF_UNIX")
    def test_unix_round_trip_and_safe_close(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s"
            inner = self.proxy(listen=path)
            try:
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o666)
                with self.assertRaises(FileExistsError):
                    Proxy(path, 9000, "robot").start()
                outer = self.proxy(target=path)
                self.assertEqual(self.call(outer, "/sensors/rgbd"), (200, b"PK\x00\xff"))
                self.assertEqual(self.call(outer, "/command", b"{}"), (200, b"{}"))
            finally:
                inner.close()
            self.assertFalse(path.exists())
            replacement = self.proxy(listen=path)
            path.unlink()
            path.write_bytes(b"keep")
            replacement.close()
            self.assertEqual(path.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
