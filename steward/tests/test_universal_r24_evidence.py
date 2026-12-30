"""Read-only RGB-D and public robot measurements for Universal's Python cells."""
import base64
from copy import deepcopy
import hashlib
import io
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from steward.ego import perception_python, point_location, rsi_jaw, rsi_workspace
from steward.ego.lite_port_motion import Rig, pose, xyzq
from steward.ego.universal_programs import _Cells, UniversalPrograms


@pytest.fixture(params=["libero-mounted-panda", "robocasa-panda-omron"])
def arm(request):
    rig = Rig(request.param)
    group = request.param.split("-")[0]
    odom = dict(x=.12, y=-.16, yaw=.2)
    joints = dict(rig.arm["home"])
    fingers = [j["name"] for link in rig.links.values() for j in link["joints"] if "finger" in j["name"]]
    joints.update(zip(fingers, [.04, -.04], strict=True))
    grip = dict(state="open", holding=False, fingerQpos=[.04, -.04])
    state = dict(stamp=1., joints=joints, odometry=odom, tcp=xyzq(rig.tip("tcp", joints, odom)),
                 grippers=dict(gripper=grip))
    return rig, group, state


def wrist(rig, state, width=640, height=480):
    cam = rig.cams["robot0_eye_in_hand"]
    camera = rig.fk(cam["body"], state["joints"], state["odometry"]) @ pose(cam["mount"])
    camera[:3, :3] = camera[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    f = height / (2 * np.tan(np.deg2rad(cam["fovy"]) / 2))
    k = np.array([[f, 0, (width - 1)/2], [0, f, (height - 1)/2], [0, 0, 1]])
    return dict(depth_mm=np.full((height, width), 160, np.uint16), rgb=np.zeros((height, width, 3), np.uint8),
                camera=np.array(cam["id"]), stamp=np.float64(state["stamp"]),
                robot_json=np.array(json.dumps(state)), K=k, T_odom_camera=camera)


@pytest.mark.parametrize("width,height,bounds", [
    (128, 128, [42, 95, 85, 106]), (640, 480, [239, 357, 400, 401]), (1280, 720, [519, 536, 760, 602]),
])
def test_open_jaws_use_native_wrist_grid_and_every_pixel(arm, width, height, bounds):
    rig, _, state = arm
    frame = wrist(rig, state, width, height)
    evidence = rsi_jaw.review(rig, frame)
    assert evidence["f0_wh"] == [width, height]
    assert evidence["z15_f0_xyxy_px"] == bounds
    x0, y0, x1, y1 = bounds
    assert evidence["ray_counts"][1] == [(x1 - x0 + 1) * (y1 - y0 + 1), 0, 0, 0]
    json.dumps(evidence, allow_nan=False)
    for invalid_or_occluded in (0, 65535, 104):
        frame["depth_mm"][y1, x1] = invalid_or_occluded
        assert rsi_jaw.review(rig, frame) is None


def test_inconsistent_wrist_or_robot_measurements_abstain(arm):
    rig, group, state = arm
    frame = wrist(rig, state)
    frame["K"][0, 0] *= .9
    assert rsi_jaw.review(rig, frame) is None
    state["grippers"]["gripper"]["fingerQpos"][1] = 0.
    assert rsi_jaw.review(rig, wrist(rig, state)) is None
    for changed in (dict(stamp=2.), dict(tcp_left=state["tcp"]), dict(joints={})):
        broken = dict(frame, robot_json=np.array(json.dumps(state | changed)))
        assert rsi_workspace.review_poses(rig, broken, group, [state["tcp"]]) is None


def test_cartesian_fits_match_measured_tcp_and_adapter_yaw(arm):
    rig, group, state = arm
    frame = wrist(rig, state)
    tcp = state["tcp"]
    rot = pose(tcp)[:3, :3]
    semantic = dict(p=tcp["p"], approach=rot[:, 2].tolist(), jaw_axis=rot[:, int(group == "libero")].tolist())
    evidence = perception_python._arm_evidence(rig, frame, group, {"pose_check": [tcp, semantic]})
    assert evidence["poseFits"]["projection"] == "Cartesian"
    assert all(row["request_mm"] == row["angle_deg"] == 0 for row in evidence["poseFits"]["fits"])
    assert "jawRays" in evidence and "localWorkspace" not in evidence
    assert "poseFits" not in perception_python._arm_evidence(rig, frame, group, {"pose_check": [tcp], "waypoints": []})
    chain = rsi_workspace._measured_chain(rig, frame, near_only=False)
    candidate = rsi_workspace._candidate(dict(p=tcp["p"], yaw_rad=.45), chain, group, rig.arm)
    yaw = .45 - (state["odometry"]["yaw"] if group == "libero" else 0)
    expected = Rotation.from_euler("z", yaw).as_matrix() @ rig.arm["tcp"]["tool_down"]
    np.testing.assert_allclose(candidate[:3, :3], expected, atol=1e-9)
    np.testing.assert_allclose(candidate[:3, 3], chain.start[:3, 3], atol=1e-9)
    assert rsi_workspace.review_poses(rig, frame, "robotwin", [tcp]) is None
    assert rsi_workspace.review_poses(rig, frame, group, [tcp] * 4) is None


def test_local_workspace_needs_single_arm_near_a_limit(arm):
    rig, group, state = arm
    key = rig.arm["chain"][0]
    state["joints"][key] = rig.arm["limits"][key][0] + .01
    state["tcp"] = xyzq(rig.tip("tcp", state["joints"], state["odometry"]))
    frame = wrist(rig, state)
    chart, _ = rsi_workspace.review(rig, frame, group)
    assert chart["joint"] == key and chart["limit"] == "lower"
    assert chart["projection"] == "Cartesian" and chart["common_left_shift_mm"] == 0
    assert rsi_workspace.review(rig, frame, "robodojo") is None


def translated(stamp, offset):
    mask = np.zeros((128, 128), np.uint8)
    mask[60:70, 58 + offset:70 + offset] = 1
    robot = dict(stamp=stamp, tcp=dict(p=[offset * .0025, 0., .5], q=[1., 0., 0., 0.]),
                 grippers=dict(gripper=dict(holding=True)))
    return dict(stamp=np.float64(stamp), camera=np.array("front"), robot_json=np.array(json.dumps(robot)),
                K=np.array([[200., 0., 64.], [0., 200., 64.], [0., 0., 1.]]), T_odom_camera=np.eye(4),
                depth_mm=np.where(mask, 500, 550).astype(np.uint16), sam_mask=mask,
                rgb=np.zeros((*mask.shape, 3), np.uint8))


@pytest.mark.parametrize("search", [[.08, 0., 0.], .08])
def test_translated_surface_is_compared_to_previous_frame_only(tmp_path, search):
    old, current = translated(1, 0), translated(2, 16)
    checks = dict(carry_check=["tcp", 1, 1], slide_check=[1, search])
    missing = perception_python._compare_frames(tmp_path, current, None, checks)
    assert all(v["evidence"] == "unknown" for v in missing.values())
    np.savez(tmp_path / "f1.npz", **old)
    moved = perception_python._compare_frames(tmp_path, current, None, checks)
    assert moved["carryEvidence"]["evidence"] == "consistent_with_tcp"
    assert moved["slideEvidence"]["delta_m"] == [.04, 0., 0.]
    old["sam_mask"] = old["sam_mask"].reshape(64, 256)
    np.savez(tmp_path / "f1.npz", **old)
    bad = perception_python._compare_frames(tmp_path, current, None, checks)
    assert all(v["evidence"] == "unknown" for v in bad.values())


def test_gripper_overlap_keeps_the_appearance_veto(arm, tmp_path):
    rig, _, state = arm
    state["grippers"]["gripper"].update(state="closed", holding=True)
    old = wrist(rig, state)
    state["stamp"] += 1
    state["odometry"]["x"] += .05
    state["tcp"] = xyzq(rig.tip("tcp", state["joints"], state["odometry"]))
    current = wrist(rig, state)
    for frame in (old, current):
        frame["depth_mm"].fill(102)
    current["rgb"].fill(128)
    np.savez(tmp_path / "f1.npz", **old)
    pixels = [y * 640 + x for y in range(389, 399) for x in range(183, 231)]
    out = perception_python._compare_frames(tmp_path, current, rig, dict(carry_check=["tcp", pixels, pixels]))
    assert out["carryEvidence"]["evidence"] == "unknown"
    assert out["carryEvidence"]["reason"] == "appearance changed"
    assert 0 < out["carrySelection"]["f0"]["inside"] < len(pixels)


@pytest.mark.parametrize("field", ["camera", "stamp", "K", "T_odom_camera", "rgb", "depth_mm", "episode", "version"])
def test_location_requires_same_packet_and_revision(field):
    frame = translated(1, 0)
    stale = deepcopy(frame)
    if field == "camera":
        stale[field] = np.array("wrist")
    elif field in frame:
        stale[field] = stale[field] + 1
    cells = perception_python.PythonPerception(None)
    cells._point = (7, 3, (stale, frame["sam_mask"].astype(bool), "cup", "confirmed", [64, 64]))
    assert cells._same_location(frame, 8 if field == "episode" else 7, 4 if field == "version" else 3) is None
    assert "locate_mask" not in frame and "locate_json" not in frame
    if field in ("episode", "version"):
        assert cells._point is None



@pytest.mark.parametrize("engine_name,reject", [
    ("universal", False), ("stock", False), ("bridge", False), ("universal", True)
])
def test_locate_and_parallel_views_keep_primary_calibration_and_state(tmp_path, monkeypatch, engine_name, reject):
    e = UniversalPrograms.__new__(UniversalPrograms)
    e.engine_name = engine_name
    e.out_dir = tmp_path
    e._lock = threading.Lock()
    e.binding = SimpleNamespace(serial=threading.Lock(), busy=lambda: False, generation=0)
    e.corrections = SimpleNamespace(revision=0, snapshot=lambda: [])
    e.current_job, e.objects, e.is_dual_arm = None, {}, False
    e._tcp_map_pos = lambda h, arm: [0., 0., h["stamp"]]
    identity = dict(p=[0., 0., 0.], q=[1., 0., 0., 0.])
    e._link_poses = lambda **kw: {"head": identity}
    e._primary_camera = "front"
    stamps = dict(front=1, wrist=2, side=3)
    e._cameras = {cam: ("head", dict(mount=identity)) for cam in stamps}
    intrinsics = {cam: [[10 + i, 0, 4], [0, 10 + i, 4], [0, 0, 1]] for cam, i in stamps.items()}

    def capture(cam):
        out = io.BytesIO()
        header = dict(stamp=stamps[cam], episode=9, joints={}, odometry={})
        np.savez(out, rgb=np.full((9, 9, 3), stamps[cam], np.uint8), depth=np.full((9, 9), 1200, np.uint16),
                 camera=cam, fovy=90., header=json.dumps(header))
        return out.getvalue()

    def infer(port, rgb, target):
        mask = io.BytesIO()
        Image.fromarray(np.ones((9, 9), np.uint8)).save(mask, format="PNG")
        return json.dumps(dict(ok=True, target=target, review="confirmed", point_xy=[4, 4],
                               trace_id="f" * 32, rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                               mask=base64.b64encode(mask.getvalue()).decode(), width=9, height=9, rounds=1,
                               sam_calls=1, vlm_calls=1, accepted_round=1, quality=.95, reason=None))

    batches = []

    def segment(rgb):
        return SimpleNamespace(mask=rgb[..., 0], labels={})

    def batch(pairs):
        batches.append([int(rgb[0, 0, 0]) for rgb, _ in pairs])
        return [segment(rgb) for rgb, _ in pairs]

    e.link = SimpleNamespace(rgbd=capture, sensors=lambda: dict(cameras=[
        dict(id=cam, intrinsic_cv=k) for cam, k in intrinsics.items()]))
    e.segmenter = SimpleNamespace(segment=segment, segment_frames=batch)
    e.cells = _Cells(e)
    e.locator = point_location.PointLocator(1, e._cameras, e._primary_camera, e.location_frame)
    monkeypatch.setattr(point_location, "_request", infer)
    located = e.locate(None, dict(target="cup", camera="wrist"))
    assert located["stamp"] == 2 and located["found"]
    json.dumps(located, allow_nan=False)

    def inspect_cell(source, staged, cell):
        cell.mkdir()
        assert e.cells.link.local.header["stamp"] == 2
        with np.load(staged / "f0.npz", allow_pickle=False) as frame:
            assert json.loads(str(frame["robot_json"]))["stamp"] == frame["stamp"] == 2
            assert frame["camera"] == "wrist"
        for cam in stamps:
            with np.load(staged / f"cam_{cam}.npz", allow_pickle=False) as frame:
                np.testing.assert_array_equal(frame["K"], intrinsics[cam])
                assert np.all(frame["sam_mask"] == stamps[cam])
                shared = engine_name == "universal" and cam == "wrist"
                assert ("locate_mask" in frame) == ("locate_json" in frame) == shared
                if shared:
                    assert frame["locate_mask"].all()
                    assert json.loads(str(frame["locate_json"]))["target"] == "cup"
        if reject:
            e.binding.generation += 1
        return dict(carry_check=["tcp", 1, 1], slide_check=[1, .08])

    monkeypatch.setattr(perception_python, "run_code", inspect_cell)
    reply = e.cells.run(dict(source="pass", camera="wrist", sam=True))
    assert batches == [[1, 3]] and reply["ok"] == (not reject)
    if engine_name == "universal" and not reject:
        assert reply["locateEvidence"]["sam"] == [dict(id=2, iou=1.)]
        assert reply["carryEvidence"]["evidence"] == reply["slideEvidence"]["evidence"] == "unknown"
    else:
        assert {"locateEvidence", "carryEvidence", "slideEvidence", "jawRays"}.isdisjoint(reply)
