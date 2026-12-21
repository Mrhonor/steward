"""Optional saved-frame integration check through the built Harness, HTTP, and Docker."""
from pathlib import Path
import json
import math
import os
import subprocess
import time

import numpy as np
import pytest

from steward.ego.server import ego_api
from steward.math3d import quat_from_matrix
from test_program_belief import runtime


ROOT = Path(__file__).resolve().parents[1]
CLIENT = """import { Context } from '@deepseek-ai/cordis'
import { EgoRuntimeClient } from '@steward/dsh-ego-runtime-client'
import { egoTools } from '@steward/dsh-tool-ego'
const ctx = new Context()
try {
  const client = new EgoRuntimeClient(ctx,{endpoint:process.argv[1], timeoutMs:10000})
  const profile = await client.assemblyProfile()
  const tools = egoTools(client,profile)
  const reply = []
  for (const [name,args] of JSON.parse(process.argv[2])) {
    const tool = tools.find(t => t.name === name)
    if (!tool) throw Error(name + ' absent')
    reply.push(await tool.execute(args,{name,arguments:args,signal:new AbortController().signal,callId:'smoke'}))
  }
  console.log(JSON.stringify(reply))
} finally { await ctx.fiber.dispose() }
"""
# A stress case for admission control, deliberately conservative on sparse views.
SOURCE = """def on_frame(ctx):
    counts = ctx["state"]
    counts["frames"] = counts.get("frames", 0) + int(ctx["fresh"])
    return f'frames={counts["frames"]} proposals={len(ctx["detections"])}'

def on_track_create(ctx, d):
    # Give small new regions a second exposure. Large supports use native confirmation.
    if max(d["size_m"]) > 0.30:
        return True
    key = tuple(np.rint(np.array(d["center_m"]) / 0.03).astype(int))
    seen = ctx["state"].setdefault("first", {})
    first = seen.setdefault(key, ctx["stamp"])
    return ctx["stamp"] > first
"""


def request(url, operations):
    data = subprocess.check_output(["node", "--input-type=module", "-e", CLIENT, url, json.dumps(operations)],
                                   cwd=ROOT/"dsh", text=True, timeout=90)
    return json.loads(data.strip().splitlines()[-1])


def readings(folder):
    # Observation IDs are random. Replay a single episode in sensor order so that
    # the lifecycle does not reject valid older exposures as late arrivals.
    def capture_order(path):
        with np.load(path, allow_pickle=False) as packet:
            return float(packet["stamp"]), path

    for path in sorted(folder.glob("*/data/f0.npz"), key=capture_order):
        with np.load(path, allow_pickle=False) as f:
            if "sam_mask" not in f.files:
                continue
            depth = f["depth_mm"]
            transform = f["T_odom_camera"]
            optical = np.array([[0,0,1],[-1,0,0],[0,-1,0]])
            pose = dict(p=transform[:3,3].tolist(), q=quat_from_matrix(transform[:3,:3] @ optical.T))
            header = dict(episode="episode-a", stamp=float(f["stamp"]), joints={}, grippers={},
                          gripper={"state":"open","holding":False},
                          odometry=dict(x=0.,y=0.,yaw=0.,sigma={"pos":.001,"yaw":.001}))
            frame = dict(header=header, camera=str(f["camera"]), rgb=f["rgb"],
                         depth=depth.astype(np.float32)/1000., mask=f["sam_mask"],
                         fovy=math.degrees(2*math.atan(depth.shape[0]/2/f["K"][1,1])),
                         labels={int(k):v for k,v in json.loads(str(f["labels_json"])).items()})
            yield path.parts[-3], pose, frame


def send(rt, pose, frame):
    # These archives contain calibrated views but no synchronized robot joint history.
    est = rt.estimator
    est.camera_pose = lambda *args, **kw: pose
    est.on_body = lambda points: np.zeros(len(points), dtype=bool)
    start = time.monotonic()
    est.update_rgbd(frame)
    assert not rt.plugins.last_error, rt.plugins.last_error
    return dict(ms=round(1000*(time.monotonic()-start),2), live=len(est.tracks), dropped=len(est.dropped))


@pytest.mark.skipif(not os.getenv("STEWARD_PLUGIN_REPLAY"), reason="set to a saved sensor programs directory")
def test_harness_plugin_replay(tmp_path):
    native = runtime(tmp_path/"native","correct-egostate")
    rt = runtime(tmp_path/"experimental","correct-egostate")
    server = ego_api(rt, port=0).start()
    bundle = dict(name="confirm", source=SOURCE)
    results = []
    try:
        inspection, = request(server.url, [["ego_estimator_inspect", {}]])
        selected, install = request(server.url, [
            ["ego_plugin_select", dict(names=["tableware"], revision=inspection["plugin"]["revision"])],
            ["ego_plugin_install", bundle]])
        assert selected["native"] == install["native"] == ["tableware"]
        assert not inspection["plugin"]["active"] and install["active"]
        for name, pose, frame in readings(Path(os.environ["STEWARD_PLUGIN_REPLAY"])):
            control = send(native, pose, frame)
            experiment = send(rt, pose, frame)
            results.append(dict(sample=name, native=control, plugin=experiment, last_frame=rt.plugins.last_frame))
        assert results, "expected */data/f0.npz with SAM masks"
        status, test, update, rollback, remove = request(server.url,[
            ["ego_plugin_status",{}], ["ego_plugin_test",bundle],
            ["ego_plugin_update",dict(name="confirm",source='def on_frame(ctx): return "check"')],
            ["ego_plugin_rollback",{"name":"confirm"}], ["ego_plugin_remove",{"name":"confirm"}]])
        assert status["stats"]["calls"] == len(results)
        assert len(test["preview"]) == min(len(results),4)
        assert update["current"] != rollback["current"] == install["current"]
        assert not remove["active"] and remove["native"] == ["tableware"]
        core, = request(server.url, [["ego_plugin_select", dict(names=[], revision=remove["revision"])]])
        assert not core["native"]
        report = tmp_path/"plugin-replay.json"
        report.write_text(json.dumps(dict(measurements=results, status=status, preview=test["preview"],
                                         install=install, update=update, rollback=rollback, remove=remove), indent=2))
        print(report, status["stats"], results[-1])
    finally:
        server.stop()
        rt.plugins.close()
        native.plugins.close()
