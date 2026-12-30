"""Check each DSH profile's first model request on loopback without a model account."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

import trial

# Tool arrays from isolated DSH sessions, including schema, description and order.
SNAPSHOTS = {
    ("bridge", False): (14, "0d6b040e3319f6088ce257825a02943b4c5782d091f3ec6d68eec2a768ba2a29"),
    ("universal", False): (29, "94bdac8069748fdbb40545002c48226f8e493c46b8645622ec792bb53352b8e9"),
    ("universal", True): (32, "fbc65faf34d05ef27d9f64ce04c349bb63726c7829928d7a298ce9ca3452ef39"),
}


def capture(engine, explicit):
    requests = Queue()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, status=200):
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.reply(dict(engine=engine, assemblyProfile="off", perceptionPython=True,
                            runtimePlugins=True, explicitWaypoints=explicit))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "tools" in body:
                requests.put(body["tools"])
            self.reply({"error": {"message": "End of offline capture"}}, 400)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, TemporaryDirectory() as tmp:
        port = server.server_port
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            with patch.dict(os.environ, STEWARD_EGO_ENGINE=engine,
                            DEEPSEEK_API_KEY="offline", DEEPSEEK_BASE_URL=f"http://127.0.0.1:{port}"):
                guidance, version = trial.policy()
                actor, reader, _ = trial.launch_agent(Path(tmp), port, "offline", guidance, version)
            try:
                return requests.get(timeout=45)
            finally:
                trial.stop(actor)
                reader.join(timeout=5)
                if reader.is_alive():
                    raise RuntimeError("DSH output stream did not close")
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    for (engine, explicit), expected in SNAPSHOTS.items():
        tools = capture(engine, explicit)
        raw = json.dumps(tools, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        actual = len(tools), hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"Review {engine} tools with explicitWaypoints={explicit}. Expected {expected}, got {actual}")
        print(engine, explicit, *actual)
