"""Require an actual frame from the simulator before connecting the PR container."""
from pathlib import Path
from urllib.request import urlopen
import json, os, time

base = "http://127.0.0.1:18660"
deadline = time.monotonic() + 240
while True:
    try:
        with urlopen(base + "/identity", timeout=4) as response:
            identity = json.load(response)
        break
    except OSError:
        if time.monotonic() >= deadline:
            raise
        time.sleep(0.4)
with urlopen(base + "/camera/rgb", timeout=130) as response:
    png = response.read(8000000)
if not png.startswith(b"\x89PNG\r\n\x1a\n") or b"IEND" not in png[-12:]:
    raise ValueError("Invalid RGB frame")
out = Path(os.environ["T2_RUN"]) / "episode"
result = json.loads((out/"eval.json").read_text())
mode = result["renderer"]
if isinstance(mode, dict):
    if mode["runtime"]["device"] != "npu:0":
        raise ValueError("Unexpected RoboTwin device")
    mode = mode["renderer"]
if mode != "npu_tex":
    raise ValueError(f"Requested npu_tex, received {mode}")
print(f"T2_OK renderer={mode} rgb_png_bytes={len(png)}")
