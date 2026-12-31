"""Compare the actual first Universal model request to the reviewed tool definitions, offline."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time

DSH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DSH.parent / "rsi/src"))
from steward_rsi.bench_driver import ego_runtime_patch
from steward_rsi.runner import copy_harness


def canonical(value):
    """Keep registration order and sort only object keys, as in the agentic request snapshots."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _copy_profile(template, home):
    if os.name != "nt":
        copy_harness(template, home)
        return
    # Windows copytree follows pnpm junctions even with symlinks=True.
    import _winapi

    shutil.copytree(template, home, ignore=shutil.ignore_patterns("sessions", "workspace", "node_modules", ".plugin-manager"))
    modules = Path("profiles/ego/node_modules")
    _winapi.CreateJunction(str(template / modules), str(home / modules))


def _dsh():
    if os.name == "nt":
        package = DSH / "node_modules/@deepseek-ai/dsh"
        return ["node", str(package / json.loads((package / "package.json").read_bytes())["bin"]["dsh"])]
    return [str(DSH / "node_modules/.bin/dsh")]


def capture(profile, explicit, locate, discover=False, timeout=180):
    """Launch the installed ego profile with the benchmark driver's actual patch and a loopback provider."""
    control = dict(engine="universal", assemblyProfile="off", runtimePlugins=True, perceptionPython=True,
                   explicitWaypoints=explicit, pointSegmentation=locate)
    seen = Event()
    received = Event()
    snapshots = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            raw = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path == "/ego/control":
                seen.set()
                self.reply(200, control)
            else:
                self.reply(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if seen.is_set() and "tools" in body and not snapshots:
                snapshots.append(body["tools"])
            self.reply(400, {"error": {"message": "End of offline capture"}})
            if snapshots:
                received.set()

    with TemporaryDirectory(prefix="ego-check-") as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        home = Path(tmp) / "home"
        _copy_profile(profile, home)
        cwd = home / "workspace"
        cwd.mkdir()
        patch = Path(tmp) / "ego.patch.yml"
        patch.write_text(ego_runtime_patch(endpoint, owner="operator"), encoding="utf8")
        env = {k: v for k, v in os.environ.items() if k.upper() in (
            "PATH", "SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TMP", "TEMP", "TMPDIR", "LANG",
        )}
        env.update(HOME=tmp, DSH_HOME=str(home), DEEPSEEK_API_KEY="offline", DEEPSEEK_BASE_URL=endpoint,
                   STEWARD_ASSEMBLY_PROFILE="off")
        if not discover:
            env["STEWARD_EGO_ENGINE"] = "universal"
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            command = [*_dsh(), "--profile", "ego", "--patch", str(patch), "--json", "-"]
            with subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
                try:
                    proc.stdin.write(b"Inspect the robot.\n")
                    proc.stdin.close()
                    deadline = time.monotonic() + timeout
                    while not received.wait(0.1):
                        if proc.poll() is not None or time.monotonic() >= deadline:
                            raise RuntimeError(f"Missing DSH request (control={seen.is_set()}, exit={proc.returncode})")
                    return snapshots[0]
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
        finally:
            server.shutdown()
            worker.join()


# A change to any description, parameter, tool name or position needs review against the agentic snapshots.
NATIVE = frozenset("""
body_stop ego_annotate ego_camera_calibration ego_candidates ego_capture_cameras ego_estimator_inspect ego_explore
ego_forget ego_gripper_pose ego_inspect ego_match_face ego_observe ego_plugin_install ego_plugin_remove
ego_plugin_rollback ego_plugin_status ego_plugin_test ego_plugin_update ego_predict ego_query ego_rgb_recording_start
ego_rgb_recording_status ego_rgb_recording_stop ego_run_python ego_screw_holes ego_state report_problem skill_run skill_status
""".split())
ATOMIC = {"ego_move_tcp_delta", "ego_base_delta", "ego_gripper"}
EXPECTED = {
    (False, False): "94bdac8069748fdbb40545002c48226f8e493c46b8645622ec792bb53352b8e9",
    (True, False): "fbc65faf34d05ef27d9f64ce04c349bb63726c7829928d7a298ce9ca3452ef39",
    (False, True): "b4e2323aa6e5fa7cdc346d89c010919e9f89c193e6224c7ce3583a43fecebf64",
    (True, True): "248728b4213a187cc9d0841e996a49e217e4618b1f3c5b5922448a08d0d6701c",
}


def summarize(tools, explicit, locate, definitions=False):
    """Reject omissions, extra tools, reordering and changes to provider-visible metadata."""
    if not isinstance(tools, list) or any(
        not isinstance(tool, dict) or set(tool) != {"name", "description", "input_schema"}
        or not isinstance(tool["name"], str) for tool in tools
    ):
        raise ValueError("Unexpected DeepSeek tool format")
    names = [tool["name"] for tool in tools]
    expected = NATIVE | (ATOMIC if explicit else set()) | ({"ego_locate"} if locate else set())
    if set(names) != expected:
        raise ValueError(f"Missing tools {sorted(expected.difference(names))}, extra tools {sorted(set(names) - expected)}")
    if len(names) != len(expected):
        raise ValueError("Duplicate DeepSeek tools")
    digest = hashlib.sha256(canonical(tools).encode()).hexdigest()
    if digest != EXPECTED[explicit, locate]:
        raise ValueError(f"Tool definitions or registration order changed. Review SHA-256 {digest}")
    report = dict(explicitWaypoints=explicit, pointSegmentation=locate, count=len(tools), names=names, sha256=digest)
    if definitions:
        report["definitions"] = tools
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", required=True, type=Path, help="Prepared DSH_HOME with the official ego profile")
    body = parser.add_mutually_exclusive_group()
    body.add_argument("--explicit", action="store_true", help="Only check a waypoint-capable robot")
    body.add_argument("--ordinary", action="store_true", help="Only check a robot without waypoint support")
    parser.add_argument("--locate", action="store_true", help="Enable point segmentation for the selected body")
    parser.add_argument("--discover", action="store_true", help="Omit STEWARD_EGO_ENGINE on the DSH side")
    parser.add_argument("--definitions", action="store_true", help="Include all ordered provider-visible tool definitions")
    args = parser.parse_args()
    if args.locate and not (args.explicit or args.ordinary):
        parser.error("--locate requires --explicit or --ordinary")
    cases = [(args.explicit, args.locate)] if args.explicit or args.ordinary else EXPECTED
    for explicit, locate in cases:
        tools = capture(args.profile_dir.resolve(strict=True), explicit, locate, args.discover)
        report = summarize(tools, explicit, locate, args.definitions)
        sys.stdout.buffer.write(canonical(report).encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
