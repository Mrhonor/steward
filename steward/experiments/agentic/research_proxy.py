"""Fixed-destination HTTP relay for a --network none Universal research container.

Use a private, per-trial directory. Mount host-owned sockets read-only, and a
separate writable directory for the container's Ego listener. Each side enforces
the same frozen routes. Neither side imports candidate code or follows redirects.
"""

from __future__ import annotations

import contextlib
import http.client
import os
from pathlib import Path
import re
import socket
import socketserver
import stat
import threading
import time
from urllib.parse import parse_qsl, urlencode

# Public robot ports, Sam3Client, point_location and UniversalEgoRuntime.
# Never derive a permission set from runtime/candidate modules.
_ROUTES = {
    "robot": {
        "GET": {
            "/identity",
            "/sensors",
            "/sensors/proprioception",
            "/sensors/kinematics",
            "/sensors/rgbd",
            "/camera/rgb",
            "/sensors/cameras",
            "/sensors/cameras/calibration",
            "/sensors/rgb/record/status",
        },
        "POST": {
            "/command", "/telemetry", "/clock/wait", "/clock/release", "/clock/renew",
            "/sensors/rgb/record/start", "/sensors/rgb/record/stop",
        },
    },
    "sam": {"POST": {"/api/segment"}},
    "point": {"POST": {"/locate"}},
    "ego": {
        "GET": {
            "/ego/control", "/ego/state", "/ego/summary", "/ego/receipt", "/skill/status",
            "/ego/query", "/ego/cameras/calibration", "/ego/gripper/pose", "/ego/rgb/record/status",
        },
        "POST": {
            "/ego/observe",
            "/ego/cameras/capture",
            "/ego/rgb/record/start",
            "/ego/rgb/record/stop",
            "/ego/explore",
            "/ego/screw-holes",
            "/ego/inspect",
            "/ego/match-face",
            "/ego/annotate",
            "/ego/forget",
            "/ego/candidates",
            "/ego/perception/python",
            "/ego/perception/locate",
            "/ego/estimator/plugin",
            "/ego/predict",
            "/skill/run",
            "/skill/wait",
            "/skill/stop",
            "/ego/alert",
            "/ego/move-tcp-delta",
            "/ego/gripper",
            "/ego/base-delta",
        },
    },
}
_QUERY = {
    "/sensors/rgbd": {"camera"},
    "/camera/rgb": {"camera", "width", "height"},
    "/ego/query": {"category", "near", "radius"},
    "/ego/rgb/record/status": {"recording_id"},
    "/sensors/rgb/record/status": {"recording_id"},
    "/ego/receipt": {"id"},
    "/skill/status": {"job"},
    "/ego/summary": {"entity", "position_tolerance_mm", "size_tolerance_mm", "max_age_s"},
}
_TIMEOUT = {"robot": 120, "sam": 130, "point": 42, "ego": 420}
_MIB = 1024 * 1024
_MAX_IN = {"robot": 2 * _MIB, "sam": 18 * _MIB, "point": 18 * _MIB, "ego": 8 * _MIB}
_MAX_OUT = {"robot": 32 * _MIB, "sam": 32 * _MIB, "point": 8 * _MIB, "ego": 32 * _MIB}
_JSON = re.compile(r'application/json(?:; *charset="?utf-8"?)?', re.I)
_FORM = re.compile(r"multipart/form-data; *boundary=[a-zA-Z0-9_.-]{1,70}", re.I)
_LOCAL = "127.0.0.1"


class SamStartup:
    """Host-side union of SAM relay intervals. No per-request or payload storage."""

    def __init__(self):
        self._lock = threading.Lock()
        self._requests = self._pending = self._failed = 0
        self._wait = 0.0
        self._since = self._last_end = None
        self._final = None

    def _begin(self):
        with self._lock:
            if self._final is not None:
                return False
            if not self._pending:
                self._since = time.monotonic()
            self._requests += 1
            self._pending += 1
            return True

    def _end(self, success):
        with self._lock:
            if self._final is not None:
                return
            self._pending -= 1
            if not success:
                self._failed += 1
            if not self._pending:
                self._last_end = time.monotonic()
                self._wait += self._last_end - self._since
                self._since = None

    def _snapshot(self, now):
        if self._final is not None:
            return self._final.copy()
        wait = self._wait
        if self._since is not None:
            wait += max(0.0, now - self._since)
        if self._last_end is not None:
            # The caller may have sampled now just before the last callback took the lock.
            wait = max(0.0, wait - max(0.0, self._last_end - now))
        return dict(wait_s=wait, requests=self._requests, pending=self._pending, failed=self._failed)

    def snapshot(self, now: float) -> dict:
        with self._lock:
            return self._snapshot(now)

    def finish(self, now: float) -> dict:
        """Freeze the counters at the startup boundary, including any in-flight requests."""
        with self._lock:
            if self._final is None:
                self._final = self._snapshot(now)
            return self._final.copy()


class _Denied(Exception):
    def __init__(self, status=403):
        self.status = status


class ExplorerLaunch:
    """Host-only admission for an isolated robot and its Explorer-facing Ego relay."""

    def __init__(self, terminal):
        self._terminal = terminal
        self._handoff = threading.Lock()
        self._lock = threading.Lock()
        self._early = set()
        self._phase = "preflight"
        self.rejected = 0

    @contextlib.contextmanager
    def launching(self, alive):
        # Hold only the inbound Ego handoff. Robot traffic during launch is
        # still preflight traffic, even if the actor starts very quickly.
        with self._handoff:
            with self._lock:
                if self._phase != "preflight" or self._terminal.is_set():
                    raise RuntimeError("Explorer launch unavailable")
                self._phase = "launching"
            active = False
            try:
                yield
                active = alive()
            finally:
                with self._lock:
                    self._phase = "active" if active and not self._terminal.is_set() else "failed"

    def require_explorer(self, connection):
        # A new actor can issue its first request before Popen returns.
        with self._handoff, self._lock:
            if self._phase != "active" or connection in self._early or self._terminal.is_set():
                raise _Denied(409)

    def accept(self, connection, kind):
        # Remember the phase before scheduling a handler or reading a slow body.
        with self._lock:
            if self._phase == "preflight" or (kind == "robot" and self._phase == "launching"):
                self._early.add(connection)

    def forget(self, connection):
        with self._lock:
            self._early.discard(connection)

    def require_motion(self, connection):
        with self._lock:
            if self._phase != "active" or connection in self._early:
                self.rejected += 1
                raise _Denied(409)


def _route(kind, method, raw):
    path, sep, query = raw.partition("?")
    if path not in _ROUTES[kind].get(method, ()):
        raise _Denied()
    if not sep or (path == "/ego/query" and not query):
        return path
    if path not in _QUERY or not query:
        raise _Denied()
    args = parse_qsl(query, keep_blank_values=True, strict_parsing=True, max_num_fields=4)
    if len(dict(args)) != len(args):
        raise _Denied()
    for key, value in args:
        pattern = r"[\w .-]{1,128}" if key == "category" else r"[a-zA-Z0-9_:.+-]{1,128}"
        if key not in _QUERY[path] or not re.fullmatch(pattern, value):
            raise _Denied()
        if key in {"width", "height"} and not (value.isdecimal() and 0 < int(value) <= 2048):
            raise _Denied()
    return path + "?" + urlencode(args)


class _Upstream(http.client.HTTPConnection):
    """Connect once to a configured socket, ignoring Host and proxy settings."""

    def __init__(self, target, timeout, terminal=None):
        self.target = target
        self.terminal = terminal
        super().__init__(_LOCAL, target if isinstance(target, int) else 80, timeout=timeout)

    def connect(self):
        if isinstance(self.target, Path):
            if not stat.S_ISSOCK(self.target.lstat().st_mode) and os.name != "nt":
                raise OSError("invalid target")
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.settimeout(self.timeout)
            self.sock.connect(str(self.target))
        else:
            super().connect()

    def send(self, data):
        # The last admission check is at the first outbound write, after
        # parsing, preparing headers and connecting. Once admitted, the body
        # and reply can drain without holding up the host's termination path.
        if self.terminal is not None:
            if self.terminal.is_set():
                raise _Denied(409)
            self.terminal = None
        return super().send(data)


class _Handler(socketserver.StreamRequestHandler):
    # Only one request per connection. Rebuild the request and response from
    # scratch. No upgrades, CONNECT, transfer coding, pipelining or header relay.
    timeout = 15

    def _read(self):
        request = self.rfile.readline(4097)
        match = re.fullmatch(rb"(GET|POST) (/[!-~]{0,4060}) HTTP/1\.[01]\r\n", request)
        if not match:
            raise _Denied()
        method, raw = (s.decode("ascii") for s in match.groups())
        headers = {}
        remaining = 16384
        while remaining > 0:
            line = self.rfile.readline(remaining)
            remaining -= len(line)
            if line == b"\r\n":
                break
            field = re.fullmatch(rb"([A-Za-z0-9-]+):[ \t]*([ -~]*)\r\n", line)
            if not field:
                raise _Denied(400)
            name, value = field.groups()
            key = name.decode("ascii").lower()
            if key in headers or key in {
                "upgrade",
                "expect",
                "transfer-encoding",
                "content-encoding",
                "trailer",
                "proxy-connection",
            }:
                raise _Denied(400)
            headers[key] = value.decode("ascii").strip()
        else:
            raise _Denied(431)
        if headers.get("connection", "close").lower() not in {"close", "keep-alive"}:
            raise _Denied(400)
        if method == "POST" and "content-length" not in headers:
            raise _Denied(411)
        length = headers.get("content-length", "0")
        if not re.fullmatch(r"[0-9]{1,10}", length):
            raise _Denied(400)
        n = int(length)
        if n > _MAX_IN[self.server.kind]:
            raise _Denied(413)
        outbound = {"Connection": "close"}
        if method == "GET":
            if n:
                raise _Denied(400)
            return method, _route(self.server.kind, method, raw), None, outbound
        # Drain a well-framed bounded POST before rejecting its path. Closing
        # with an unread request body can reset TCP and lose the HTTP error.
        body = self.rfile.read(n)
        if len(body) != n:
            raise _Denied(400)
        path = _route(self.server.kind, method, raw)
        media = headers.get("content-type", "")
        pattern = _FORM if self.server.kind == "sam" else _JSON
        if not pattern.fullmatch(media):
            raise _Denied(415)
        outbound["Content-Type"] = media
        return method, path, body, outbound

    def _relay(self, request):
        if self.server.stopping.is_set():
            raise _Denied(503)
        timer = self.server.startup
        if timer is None or request[:2] != ("POST", "/api/segment") or not timer._begin():
            return self._forward(request)
        success = False
        try:
            response = self._forward(request)
            success = 200 <= response[0] <= 299
            return response
        finally:
            timer._end(success)

    def _forward(self, request):
        kind = self.server.kind
        limit = _MAX_OUT[kind]
        motion = request[1] in ("/command", "/clock/wait")
        launch = self.server.launch
        if launch is not None:
            if kind == "robot" and motion:
                launch.require_motion(self.request)
            elif kind == "ego" and request[1] in (
                "/skill/run", "/ego/move-tcp-delta", "/ego/gripper", "/ego/base-delta"
            ):
                launch.require_explorer(self.request)
        terminal = self.server.terminal if motion else None
        with contextlib.closing(_Upstream(self.server.target, _TIMEOUT[kind], terminal)) as up:
            if terminal is not None:
                if terminal.is_set():
                    raise _Denied(409)
                up.connect()
            if self.server.stopping.is_set():
                raise _Denied(503)
            up.request(*request)
            with up.getresponse() as reply:
                if not (200 <= reply.status <= 299 or 400 <= reply.status <= 599):
                    raise _Denied(502)
                if reply.length is not None and reply.length > limit:
                    raise _Denied(502)
                media = reply.getheader("Content-Type", "application/octet-stream")
                if media not in {
                    "image/png",
                    "application/octet-stream",
                    "text/plain",
                } and not _JSON.fullmatch(media):
                    media = "application/octet-stream"
                body = reply.read(limit + 1)
                if len(body) > limit or reply.length:
                    raise _Denied(502)
                return reply.status, media, body

    def handle(self):
        try:
            status, media, body = self._relay(self._read())
        except (_Denied, ValueError, OSError, http.client.HTTPException) as exc:
            if isinstance(exc, _Denied):
                status = exc.status
            elif isinstance(exc, TimeoutError):
                status = 504
            else:
                status = 400 if isinstance(exc, ValueError) else 502
            media, body = "application/json", b'{"error":"relay rejected request or upstream unavailable"}'
        with contextlib.suppress(OSError):
            reason = http.client.responses.get(status, "Reply")
            self.wfile.write(
                (
                    f"HTTP/1.1 {status} {reason}\r\nContent-Type: {media}\r\n"
                    f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
                ).encode()
            )
            self.wfile.write(body)


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    request_queue_size = 32
    allow_reuse_address = os.name != "nt"

    def __init__(self, listen, target, kind, startup=None, terminal=None, launch=None):
        self.kind, self.target = kind, target
        self.startup = startup if kind == "sam" else None
        self.terminal = terminal if kind == "robot" else None
        self.launch = launch
        self.stopping = threading.Event()
        self.slots = threading.BoundedSemaphore(8)
        if isinstance(listen, Path):
            self.address_family = socket.AF_UNIX
            self.allow_reuse_address = False
            addr = str(listen)
        else:
            addr = (_LOCAL, listen)
        super().__init__(addr, _Handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            if self.launch is not None:
                self.launch.accept(request, self.kind)
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def shutdown_request(self, request):
        if self.launch is not None:
            self.launch.forget(request)
        super().shutdown_request(request)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class Proxy:
    """Relay one fixed service. Path means AF_UNIX, int means IPv4 loopback.

    Pass listen=0 to allocate an ephemeral TCP port and read it via .port.
    The host must own the parent directory of any host-side listener.
    """

    def __init__(self, listen: Path | int, target: Path | int, kind: str, *,
                 startup: SamStartup | None = None, terminal: threading.Event | None = None,
                 launch: ExplorerLaunch | None = None):
        if kind not in _ROUTES:
            raise ValueError("unknown proxy kind")
        for endpoint, minimum in ((listen, 0), (target, 1)):
            if isinstance(endpoint, Path):
                if not endpoint.is_absolute() or ".." in endpoint.parts or "\0" in str(endpoint):
                    raise ValueError("expected absolute socket path")
            elif type(endpoint) is not int or not minimum <= endpoint <= 65535:
                raise ValueError("expected Path or loopback port")
        self.listen, self.target, self.kind = listen, target, kind
        self.startup, self.terminal, self.launch = startup, terminal, launch
        self.port = self._server = self._bound = self._thread = None

    def start(self):
        if self._server:
            raise RuntimeError("already started")
        uds = isinstance(self.listen, Path)
        if uds and os.path.lexists(self.listen):
            raise FileExistsError(str(self.listen))
        self._server = _Server(self.listen, self.target, self.kind, self.startup, self.terminal, self.launch)
        try:
            if uds:
                self._bound = self.listen.lstat()
                if os.name != "nt":
                    self.listen.chmod(0o666)
            else:
                self.port = self._server.server_address[1]
            self._thread = threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True)
            self._thread.start()
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if not self._server:
            return
        self._server.stopping.set()
        if self._thread and self._thread.is_alive():
            self._server.shutdown()
            self._thread.join()
        self._server.server_close()
        self._server = self._thread = None
        if self._bound:
            with contextlib.suppress(FileNotFoundError):
                current = self.listen.lstat()
                if os.path.samestat(current, self._bound) and (
                    stat.S_ISSOCK(current.st_mode) or os.name == "nt"
                ):
                    self.listen.unlink()
            self._bound = None
