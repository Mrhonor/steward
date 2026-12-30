"""Offline tests using synthetic public cells only."""

import base64
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import evidence96 as gate
import research_evidence as ev


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ResearchEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "workspace"
        train = json.loads((gate.ROOT / "train_v2.json").read_bytes())
        case = train["cases"][0]
        self.case = dict(
            case,
            group=case["benchmark"],
            success=False,
            official_success=False,
            infra_error=False,
            reason="agent_done",
            split="train",
            splitVersion="v2",
            trainSha256=gate.PANEL_SHA,
            manifestSha256=train["manifestSha256"],
            selection="panel",
            caseSha256=gate.digest(case),
            steps=71,
            limit=600,
            server_private="never-export-this",
        )
        self.tag = f"b-{case['benchmark']}-{case['index']}-try2"
        self.run = self.root / "runs" / self.tag
        self.run.mkdir(parents=True)
        save(self.run / "result.json", self.case)
        self.handle = "obs_" + ("f" * 32)
        self.cell = self.run / "perception-python" / self.handle
        inputs = self.cell / "inputs"
        data = inputs / "data"
        data.mkdir(parents=True)
        self.program = inputs / "program.py"
        self.packet = data / "f0.npz"
        self.program.write_bytes(b'result = {"center": [0.2, 0.3]}\n')
        features = {"1": {"bowl": 0.89}}
        self.rgb = np.arange(8 * 9 * 3, dtype="uint8").reshape((8, 9, 3))
        np.savez_compressed(
            self.packet,
            rgb=self.rgb,
            depth_mm=np.full((8, 9), 232, dtype="uint16"),
            K=np.eye(3),
            T_odom_camera=np.eye(4),
            stamp=0.75,
            camera=np.array("wrist"),
            sam_mask=np.ones((8, 9), dtype="uint8"),
            labels_json=np.array(json.dumps(features)),
            header=np.array("never-export-this"),
            instance_mask=np.ones((8, 9)),
            robot_json=np.array("never-export-this"),
            unrelated=np.array([{}], dtype=object),
        )
        self.pin()
        save(self.cell / "observation.json", dict(inputs=[self.handle]))
        save(self.cell / "result.json", dict(center=[0.2, 0.3]))
        Image.fromarray(self.rgb).save(self.cell / "view.png")
        self.row = dict(wall=4.2, ok=True, sam=True, frame=self.handle, extra="never-export-this")
        self.log("cells", self.row)
        self.log(
            "actions",
            dict(
                execution=dict(
                    stage="before_command",
                    waypoint=2,
                    command=dict(gripper="open", ignored=7),
                    internal="never-export-this",
                ),
                measured=dict(tcp=dict(p=[1.0, 2.0, 3.0]), unknown="never-export-this"),
                wall=5.3,
            ),
        )

    def pin(self):
        save(
            self.cell / "manifest.json",
            dict(program_sha256=digest(self.program), files={"f0.npz": digest(self.packet)}),
        )

    def log(self, name, *records):
        with (self.run / f"{name}.jsonl").open("w", encoding="utf8") as f:
            for row in records:
                f.write(json.dumps(row) + "\n")

    def collect(self, frames=None):
        return ev.collect_public(self.root, self.tag, frames)

    def unpack(self, files):
        return ev.materialize(self.work, self.tag, files)

    def test_mobile_export_preserves_only_verified_action_coordinates(self):
        tcp = dict(p=[.002,.4,.8],q=[1.,0.,0.,0.],detail="not-public")
        requested = dict(tcp=tcp, tcp_projected=dict(p=[0.,.4,.8],hint="not-public"))
        event = dict(job="lite-job-1", command=dict(joints=dict(reach=.19)), stage="before_command",
                     waypoint=0,tcp_targets=requested)
        self.log("actions", dict(execution=event))
        row, = json.loads(ev._actions(self.run,[],mobile=True))
        self.assertEqual(row["tcp_targets"],dict(tcp=dict(p=tcp["p"],q=tcp["q"]),
                                                  tcp_projected=dict(p=[0.,.4,.8])))
        self.assertEqual(row["target_source"],"action")
        self.assertNotIn("not-public",str(row))
        self.assertNotIn("tcp_targets",json.loads(ev._actions(self.run,[]))[0])
        self.log("actions",dict(execution=dict(event,tcp_targets={})))
        self.assertNotIn("tcp_targets",json.loads(ev._actions(self.run,[],mobile=True))[0])
        tcp["q"]=[0.,0.,0.,0.]
        self.assertNotIn("q",ev._mobile_targets(event)["tcp"])
        tcp["p"]=[.002,"not-public",.8]
        self.assertEqual(ev._mobile_targets(event),{})

    def test_twin_targets_require_exact_receipt_job_and_command(self):
        cmd = {"joints": {"fl_joint1": 0.5}}
        e = dict(job="lite-job-5", command=cmd, stage="before_command", waypoint=0)
        self.log("actions", dict(execution=e))
        wp = dict(tcp_left=dict(p=[.3, .2, .4], yaw_rad=0.), internal="never-export-this")
        plan = dict(waypoints=[wp], commands=[dict(command=cmd)])
        pred = dict(event="predict", receipt=dict(id="lite-rcpt-1", feasible=True, plan=plan))
        job = dict(event="job", job=dict(id=e["job"], receipt="lite-rcpt-1"), commands=1)

        def targets(*rows):
            self.log("native_hooks", *rows)
            raw = ev._actions(self.run, [], twin=True)
            self.assertNotIn(b"never-export-this", raw)
            return json.loads(raw)[0].get("tcp_targets", {})

        pose = targets(pred, job)["tcp_left"]
        self.assertEqual(pose["p"], [.3, .2, .4])
        np.testing.assert_allclose(pose["q"], [2**-.5, 0, 2**-.5, 0], atol=1e-8)
        for rows in ((pred,), (pred, job, job), (pred, pred, job),
                     (pred, dict(job, commands=0)), (pred, job, dict(job, job=dict(job["job"], id="lite-job-8")))):
            self.assertEqual(targets(*rows), {})
        wp["tcp_left"] = dict(key="unknown")
        self.assertEqual(targets(pred, job), {})
        wp["tcp_left"] = [.1, .2, .3]
        self.assertEqual(targets(pred, job)["tcp_left"], {"p": [.1, .2, .3]})
        plan["commands"][0]["command"] = {"joints": {"fl_joint1": .55}}
        self.assertEqual(targets(pred, job), {})
        e["tcp_targets"] = dict(tcp_left=pose, internal="never-export-this")
        self.log("actions", dict(execution=e))
        self.assertEqual(targets()["tcp_left"]["p"], pose["p"])
        self.assertNotIn("tcp_targets", json.loads(ev._actions(self.run, []))[0])

    def test_exception_without_traceback(self):
        self.log("cells", dict(self.row, ok=False))
        save(self.cell / "observation.json", dict(reused_program_id="private"))
        file = self.cell / "error.txt"
        file.write_text("code exited 1: /home/private\nKeyError: 'missing_field'")

        def observation():
            return json.loads(base64.b64decode(self.collect()["index.json"]))["cells"][0]

        self.assertEqual(observation()["exception"], "KeyError: 'missing_field'")
        self.assertTrue(observation()["reuse"])
        file.write_text("KeyError: /home/private/secret")
        self.assertNotIn("exception", observation())

    def test_select_public_inputs_only_and_preserve_calibration(self):
        bundle = self.collect()
        dest = self.unpack(bundle)
        self.assertEqual(dest, self.work / "evidence" / self.tag)
        self.assertLess(len(json.dumps(bundle)), ev.MAX_WIRE)
        for name, encoded in bundle.items():
            data = base64.b64decode(encoded)
            self.assertEqual((dest / name).read_bytes(), data)
            self.assertNotIn(b"never-export-this", data)
        idx = json.loads((dest / "index.json").read_bytes())
        self.assertEqual(idx["cells"][0]["inputs"], [1])
        self.assertEqual(idx["cells"][0]["notes"], [])
        frame = dest / "frames/1"
        self.assertEqual((frame / "program.py").read_bytes(), self.program.read_bytes())
        self.assertEqual(json.loads((frame / "result.json").read_bytes())["center"], [0.2, 0.3])
        with np.load(frame / "f0.npz", allow_pickle=False) as arrays:
            self.assertEqual(
                set(arrays),
                {"rgb", "K", "T_odom_camera", "depth_mm", "camera", "stamp", "sam_mask", "labels_json"},
            )
            self.assertTrue(np.array_equal(arrays["rgb"], self.rgb))
            self.assertEqual(arrays["depth_mm"].dtype, np.uint16)
            self.assertEqual(float(arrays["stamp"]), 0.75)
            self.assertEqual(str(arrays["camera"]), "wrist")
            self.assertEqual(json.loads(str(arrays["labels_json"])), {"1": {"bowl": 0.89}})
        with Image.open(frame / "view.png") as image:
            self.assertTrue(np.array_equal(np.asarray(image), self.rgb))
        (cmd,) = json.loads((dest / "actions.json").read_bytes())
        self.assertEqual(cmd["command"], {"gripper": "open"})
        self.assertEqual(cmd["measured"], {"tcp": {"p": [1.0, 2.0, 3.0]}})

    def test_same_rgbd_is_independent_of_mask_and_stamp_but_not_depth_or_camera_pose(self):
        def fingerprint(depth=200, offset=0., stamp=1., label=1):
            pose = np.eye(4)
            pose[0, 3] = offset
            handle = io.BytesIO()
            np.savez(handle, rgb=self.rgb, depth_mm=np.full((8, 9), depth, np.uint16),
                     K=np.eye(3), T_odom_camera=pose, stamp=stamp, sam_mask=np.full((8,9), label, np.uint8))
            meta = {}
            ev._frame(handle.getvalue(), meta)
            return meta["rgbd_sha256"]
        self.assertEqual(fingerprint(), fingerprint(stamp=2., label=3))
        self.assertNotEqual(fingerprint(), fingerprint(offset=.001))
        self.assertNotEqual(fingerprint(), fingerprint(depth=201))

    def test_camera_hints_join_by_sensor_time_without_exporting_unselected_frames(self):
        from research_session import _fetch_summary
        handles = []
        for i, (name,stamp) in enumerate((
                ("wrist",.75),("left",.75),("wrist",.75),("right",.75),("later",.751),
                ("left",.75),("private/path never-export-this",.75),("absent",None),
                ("other",True),("unknown",.75))):
            frame = "obs_" + f"{i:032x}" if i else self.handle
            handles.append(frame)
            folder = self.cell.parent / frame
            folder.mkdir(exist_ok=True)
            save(folder / "observation.json", dict(stamp=stamp, camera=name,
                 frame_id=frame if i!=9 else self.handle, private="never-export-this"))
        self.log("cells", *[dict(self.row, frame=k, wall=2.0*j) for j,k in enumerate(handles)])
        files = self.collect([1])
        index = json.loads(base64.b64decode(files["index.json"]))
        self.assertEqual(index["cells"][0]["same_stamp_other_cameras"], [2,4])
        self.assertEqual(_fetch_summary(index,[1],files)["selected_cells"][0]["same_stamp_other_cameras"], [2,4])
        self.assertNotIn("never-export-this", str(index))
        self.assertFalse(any(k.startswith("frames/2/") for k in files))
        self.assertNotIn("same_stamp_other_cameras", str(json.loads(base64.b64decode(self.collect([])["index.json"]))))
        # A non-regular file is never followed, even for an optional hint.
        bad = self.cell.parent / handles[3] / "observation.json"
        bad.unlink()
        bad.mkdir()
        partial = json.loads(base64.b64decode(self.collect([1])["index.json"]))
        self.assertEqual(partial["cells"][0]["same_stamp_other_cameras"], [2])
        with self.assertRaises((OSError, ValueError)):
            self.collect([4])
        save(self.cell / "observation.json", dict(frame_id=self.handle, stamp=1., camera="wrist"))
        current = json.loads(base64.b64decode(self.collect([1])["index.json"]))
        self.assertNotIn("same_stamp_other_cameras", current["cells"][0])

    def test_bad_tags_do_not_open_any_files(self):
        with patch.object(ev, "_read", side_effect=AssertionError):
            for tag in [
                "h-" + self.tag,
                "holdout",
                "validation-4",
                "../" + self.tag,
                "b-libero-00",
                "r1x",
                1,
            ]:
                with self.assertRaisesRegex(ValueError, ev.DENIED):
                    ev.collect_public(self.root, tag)

    def test_xyz_odom_only_replays_verified_point_images_in_their_own_slot(self):
        depth = np.array([[0, 1000], [2000, 500]], np.uint16)
        base = dict(rgb=self.rgb[:2, :2], depth_mm=depth,
                    K=np.array([[2., 1., 0.], [0., 2., 0.], [0., 0., 1.]]),
                    T_odom_camera=np.array([[0., -1., 0., 1.], [1., 0., 0., 2.],
                                            [0., 0., 1., 3.], [0., 0., 0., 1.]]))
        xyz = np.array([[[np.nan] * 3, [1., 2.5, 4.]], [[0., 1.5, 5.], [.75, 2.125, 3.5]]], np.float32)
        old = self.packet.with_name("f1.npz")
        np.savez_compressed(old, **base)
        hidden = xyz.copy()
        hidden.view(np.uint32)[0, 0, 0] = 0x7fc00042
        np.savez_compressed(self.packet, **base, xyz_odom=hidden, secret="omit")
        save(self.cell / "manifest.json", dict(program_sha256=digest(self.program),
             files={"f0.npz": digest(self.packet), "f1.npz": digest(old)}))
        dest = self.unpack(self.collect())
        meta = json.loads((dest / "index.json").read_bytes())["cells"][0]["packets"]
        self.assertEqual(meta["f0.npz"]["xyz_odom"], "verified")
        self.assertEqual(meta["f1.npz"]["xyz_odom"], "missing")
        with np.load(dest / "frames/1/f0.npz", allow_pickle=False) as data:
            self.assertEqual(set(data.files), set(base) | {"xyz_odom"})
            np.testing.assert_array_equal(data["xyz_odom"].view(np.uint32), xyz.view(np.uint32))
        with np.load(dest / "frames/1/f1.npz", allow_pickle=False) as data:
            self.assertNotIn("xyz_odom", data)
        partial_nan = xyz.copy()
        partial_nan[0, 0, 1] = 0.
        extra_nan = xyz.copy()
        extra_nan[1, 0, 0] = np.nan
        for changed in (dict(xyz_odom=xyz.astype(float)), dict(xyz_odom=xyz[:1]), dict(xyz_odom=xyz + .01),
                        dict(xyz_odom=partial_nan), dict(xyz_odom=extra_nan), dict(K=np.zeros((3, 3))),
                        dict(T_odom_camera=np.eye(4))):
            with self.subTest(field=list(changed)):
                np.savez_compressed(self.packet, **(base | {"xyz_odom": xyz} | changed))
                meta = {}
                encoded = ev._frame(self.packet.read_bytes(), meta)
                self.assertEqual(meta["xyz_odom"], "invalid")
                with np.load(io.BytesIO(encoded), allow_pickle=False) as data:
                    self.assertEqual(set(data.files), set(base))

    def test_xyz_odom_request_delivery_and_source_pattern_are_separate(self):
        self.log("actor", dict(type="tool_call", tool="ego_run_python", callId="a",
                               input={"xyz_odom": True, "source": "never-export-this"}),
                 dict(type="tool_result", status="completed", callId="a", result={"frame_id": self.handle}))
        report = dict(self.case, cells=1, tools=1)
        self.assertEqual(ev.verifier_access(self.run, report)["xyz_odom"]["verified_f0"], 0)
        np.savez_compressed(self.packet, rgb=self.rgb[:1, :1], depth_mm=np.array([[1000]], np.uint16),
                            K=np.eye(3), T_odom_camera=np.eye(4), xyz_odom=np.array([[[0, 0, 1]]], np.float32))
        self.program.write_text('# xyz_odom\nresult = {}')
        self.pin()
        proof = ev.verifier_access(self.run, report)
        self.assertNotIn("never-export-this", json.dumps(proof))
        self.assertEqual(proof["xyz_odom"], dict(requests=1, checked_f0=1, verified_f0=1,
                                                 read_patterns=0, ok_with_read_pattern=0))
        self.program.write_text('points = frame["xyz_odom"]')
        self.pin()
        proof = ev.verifier_access(self.run, report)
        self.assertEqual(proof["xyz_odom"]["ok_with_read_pattern"], 1)
        self.assertEqual(proof["submitted"]["xyz_odom"]["first"]["cell"], 1)

    def test_public_summary_pairs_submitted_patterns_with_observed_errors_and_replies(self):
        read = 'a=json.loads(str(f["native_objects_json"]))\n'
        self.program.write_text(read + 'x=a.get("objects")\n')
        self.pin()
        (self.cell / "error.txt").write_text("AttributeError: 'list' object has no attribute 'get'")
        second = "obs_" + "a" * 32
        other = self.cell.parent / second
        (other / "inputs").mkdir(parents=True)
        source = other / "inputs/program.py"
        source.write_text(read + 'for v in a:\n    v.get("id")\nj=json.loads(str(f["last_motion_json"]))')
        save(other / "manifest.json", dict(program_sha256=digest(source)))
        self.log("cells", dict(self.row, ok=False), dict(self.row, frame=second))
        events = []

        def call(tool, **kw):
            key = "never-export-this" + str(len(events))
            events.extend([dict(type="tool_call", callId=key, tool=tool),
                           dict(type="tool_result", callId=key, status="completed", result=json.dumps(kw))])

        gap = "Final TCP target minus measured xyz in odometry [0.0, 1.0, -2.0] mm, orientation gap 12.1 deg."
        call("ego_state", motionAPI='json.loads(str(f["native_objects_json"])) returns a possibly empty list')
        call("ego_run_python", frame_id=self.handle, result={"motionAPI": gap}, message=gap)
        call("skill_run", message=gap, ignored="never-export-this")
        call("ego_run_python", frame_id=second)
        call("ego_state", currentSkill=dict(message=gap.replace("TCP", "base pivot")))
        events.extend([dict(type="tool_call", callId="plugin", tool="ego_plugin_install"),
                       dict(type="tool_result", callId="plugin", status="completed", result="installed")])
        self.log("actor", *events)
        save(self.run / "result.json", dict(self.case, source_hits={}, cells=2, tools=6))
        result = gate.evidence(self.tag, root=self.root)
        self.assertNotIn("never-export-this", json.dumps(result))
        self.assertNotIn("odometry", json.dumps(result))
        access = result["explorer_access"]
        self.assertFalse(access["partial"])
        self.assertEqual(access["verified_cells"], 2)
        self.assertIn("last_motion_json", access["submitted"])
        submitted = access["submitted"]["native_objects_json"]
        self.assertEqual(submitted["first"], dict(cell=1, tool=2, ok=False, forms=["get", "module_assign"]))
        self.assertEqual(submitted["list_get_errors"], 1)
        self.assertEqual(submitted["first_ok_list_pattern"], 2)
        self.assertEqual(submitted["next_ok"], dict(cell=2, tool=4, ok=True, forms=["iterate", "module_assign"]))
        rendered = access["rendered"]
        self.assertEqual(rendered["native_list_hint"]["first_tool"], 1)
        self.assertEqual(rendered["tcp_gap"], dict(count=1, first_tool=3, calls_at_reply=3, next_call="ego_run_python"))
        self.assertEqual(rendered["currentSkill"]["count"], 1)
        self.assertEqual(rendered["base_gap"]["count"], 1)
        self.assertEqual(gate.evidence("h-" + self.tag, root=self.root), gate.DENIED)
        save(self.run / "result.json", dict(self.case, split="test", source_hits={}))
        self.assertEqual(gate.evidence(self.tag, root=self.root), gate.DENIED)

    def test_unverified_cells_and_synthetic_messages_do_not_imply_access(self):
        self.program.write_text('a=json.loads(str(f["native_objects_json"]))')
        self.log("actor", dict(type="tool_call", callId="a", tool="ego_state"),
                 dict(type="tool_result", callId="a", status="completed", truncated=True,
                      result='{"motionAPI":"native_objects_json is a list"}'))
        access = ev.verifier_access(self.run, self.case)
        self.assertEqual(access, dict(verified_cells=0, rendered={}, submitted={}, partial=True,
                                      grip_channels_checked=False))
        self.program.write_text('# json.loads(str(f["native_objects_json"]))\nresult = {}')
        self.pin()
        self.assertFalse(ev.verifier_access(self.run, self.case)["submitted"])

    def test_synchronous_dual_flags_and_python_extensions_only_from_own_reply(self):
        reading = dict(grippers=dict(L_link6=dict(holding=True), R_link6=dict(holding=False)))
        reverse = dict(grippers=dict(L_link6=dict(holding=False), R_link6=dict(holding=True)))
        events = []

        def add(tool, reply, state="completed"):
            key = str(len(events))
            events.extend((dict(type="tool_call", callId=key, tool=tool),
                           dict(type="tool_result", callId=key, result=reply, status=state)))

        add("ego_state", dict(measuredBody=reading, currentSkill=dict(postcondition=dict(actual=reverse))))
        add("skill_run", dict(postcondition=dict(actual=reading)))
        add("skill_status", dict(postcondition=dict(actual=reverse)), "failed")
        add("ego_state", dict(measuredBody=dict(grippers={"R_link6": {"holding": False}})))
        add("ego_state", dict(measuredBody=dict(grippers={"L_link6": {"holding": 1}, "R_link6": {"holding": 0}})))
        reply = dict(frame_id=self.handle, ok=True, diagnostic_hint={"value": "never-export-this"},
                     result={"impostor": 1}, console="never-export-this", postcondition=dict(actual=reverse))
        add("ego_run_python", reply)
        self.log("actor", *events)
        access = ev.verifier_access(self.run, dict(self.case, cells=1, tools=6))
        self.assertFalse(access["partial"])
        self.assertEqual(set(access["rendered"]), {"currentSkill", "holding_L_only"})
        self.assertEqual(access["rendered"]["holding_L_only"]["count"], 2)
        self.assertEqual(access["rendered"]["holding_L_only"]["last_channel"], "skill_run")
        self.assertEqual(access["rendered"]["holding_L_only"]["last_tool"], 2)
        key = ev._sha(b"diagnostic_hint")[:16]
        self.assertEqual(access["python_reply_fields"][key], dict(count=1, first_tool=6, first_cell=1,
                                                                  calls_at_reply=6))
        self.assertNotIn("diagnostic_hint", json.dumps(access))
        self.assertNotIn("never-export-this", json.dumps(access))
        self.assertNotIn(ev._sha(b"impostor")[:16], access["python_reply_fields"])
        add("ego_run_python", reply)  # Same frame cannot prove which invocation returned the field.
        self.log("actor", *events)
        ambiguous = ev.verifier_access(self.run, dict(self.case, cells=1, tools=7))
        self.assertTrue(ambiguous["partial"])
        self.assertNotIn("python_reply_fields", ambiguous)
        self.log("actor", *events[:-2])
        self.program.write_text("result = 2")
        self.assertNotIn("python_reply_fields", ev.verifier_access(self.run, self.case))

    def test_atomic_routes_require_unique_receipts_and_terminal_confirmation(self):
        def plan(key, skill, ok=True):
            return dict(event="predict", receipt=dict(
                id=key, skill=skill, feasible=ok, params=dict(waypoints=[dict(gripper="close")]),
                plan=dict(commands=[{}], private="never-export-this")))

        def job(key, skill, count):
            return dict(event="job", commands=count, job=dict(
                id="job-"+key, receipt=key, skill=skill, state="succeeded" if count else "failed",
                postcondition=dict(commands=count)))

        raw = [plan("a", "move_arms"), plan("b", "move_arms", False),
               plan("c", "gripper"), job("c", "gripper", 1), job("a", "move_arms", 0)]
        report = dict(self.case, engine="universal_lite", tools=4, jobs=2, sent_commands=1, predictions=3)
        args = dict(skill="move_arms", waypoints=[dict(gripper="close")])
        self.log("actor", *(dict(type="tool_call", callId=str(i), tool=tool, input=args if i<2 else {})
                             for i, tool in enumerate(("ego_predict","ego_predict","ego_gripper","ego_gripper"))))

        def check(rows, **extra):
            self.log("native_hooks", *rows)
            return ev.verifier_access(self.run, dict(report, **extra))

        access = check(raw)
        self.assertNotIn("never-export-this", json.dumps(access))
        self.assertEqual(access["motion_routes"], {
            "explicit": dict(requests=2, receipts=2, feasible=1, jobs=1, sent=0),
            "gripper": dict(requests=2, receipts=1, feasible=1, jobs=1, sent=1)})
        self.assertFalse(access["grip_channels_checked"])
        for bad in (raw[:-1], raw + raw[:1], raw[:-1] + [raw[-2]], raw[:-1] + [job("b", "move_arms", 0)],
                    raw[:-1] + [job("a", "gripper", 0)], raw[:-1] + [dict(raw[-1], commands=1)]):
            self.assertNotIn("motion_routes", check(bad))
        self.assertNotIn("motion_routes", check(raw, sent_commands=0))
        self.assertNotIn("motion_routes", check(raw, engine="universal_plus"))

    def test_program_route_is_not_an_explicit_waypoint_or_a_grasp(self):
        pid = "prog_" + "4"*32
        record = dict(id="private-receipt", skill="move_arms", feasible=True, params={"program_id":pid},
                      plan=dict(programFrame=self.handle, waypointVersion=2, commands=[{}, {}]))
        submit = dict(type="tool_call", callId="a", tool="ego_predict",
                      input=dict(skill="move_arms", program_id=pid))
        self.log("actor", submit, dict(type="tool_result", callId="a", status="completed", result={}))
        report = dict(self.case, engine="universal_lite", tools=1, jobs=0)
        self.log("native_hooks", dict(event="predict", receipt=record))
        access = ev.verifier_access(self.run, report)
        self.assertTrue(access["grip_channels_checked"])
        self.assertEqual(access["motion_routes"], {"program":dict(requests=1, receipts=1, feasible=1,
                                                                   jobs=0, sent=0)})
        self.assertNotIn(pid, json.dumps(access))
        del record["plan"]["waypointVersion"]
        self.log("native_hooks", dict(event="predict", receipt=record))
        self.assertNotIn("motion_routes", ev.verifier_access(self.run, report))

    def test_single_grip_feedback_is_typed_and_channel_specific(self):
        def body(value):
            return dict(grippers=dict(gripper=dict(holding=value)))
        self.assertEqual(ev._signals(dict(measuredBody=body(False), postcondition=dict(actual=body(True)))),
                         ({"single_grip_false"},{"single_grip_true"}))
        for bad in (None,1,"false",[]):
            self.assertEqual(ev._signals(dict(measuredBody=body(bad))), (set(),set()))
        self.assertEqual(ev._signals(dict(postcondition=dict(intended=body(True)),result=body(True))),
                         (set(),set()))
        events=[]
        result=dict(postcondition=dict(actual=body(False)))
        for i,(tool,status) in enumerate((("ego_run_python","completed"),("skill_status","failed"),
                                          ("ego_gripper","completed"))):
            events.extend([dict(type="tool_call",callId=str(i),tool=tool),
                           dict(type="tool_result",callId=str(i),result=result,status=status)])
        self.log("actor",*events)
        info=ev.verifier_access(self.run, dict(self.case,tools=3))["rendered"]
        self.assertEqual(set(info),{"single_grip_false"})
        self.assertEqual(info["single_grip_false"]["count"],1)
        self.assertEqual(info["single_grip_false"]["last_tool"],3)

    def test_dual_arm_report_is_tool_feedback_not_a_base_error(self):
        for field in ("tcp_left", "tcp_right"):
            message = (f"Final {field} target minus measured xyz in odometry [0.0, 1.2, -3.4] mm, "
                       "orientation gap 0.1 deg. Check actual poses and fresh RGB-D.")
            self.assertEqual(ev._signals({"message": message}), (set(), {"tcp_gap"}))
            self.assertEqual(ev._signals({"result": {"message": message}}), (set(), set()))

    def test_gap_followup_excludes_parallel_calls_and_later_sessions(self):
        gap = "Final TCP target minus measured xyz in odometry [1.0, 2.0, 3.0] mm, orientation gap 4.0 deg."
        self.log("actor",
                 dict(type="tool_call", tool="skill_status", callId="a"),
                 dict(type="tool_call", tool="ego_run_python", callId="b"),
                 dict(type="tool_result", status="completed", callId="a", result=json.dumps(dict(message=gap))),
                 dict(type="session", sessionId="next"),
                 dict(type="tool_call", tool="ego_state", callId="c"))
        access = ev.verifier_access(self.run, self.case)
        self.assertTrue(access["partial"])
        self.assertEqual(access["rendered"]["tcp_gap"], dict(count=1, first_tool=1, calls_at_reply=2))

    def test_link_waypoint_budget_to_first_later_request_only(self):
        pid = "prog_" + "2" * 32
        rec = dict(frame_id=self.handle, program_id=pid)
        save(self.cell / "observation.json", rec)
        clock = dict(physicsSteps=9, horizonSteps=600)
        output = dict(waypoints=[{"gripper": "close"}], trialClock=clock)
        reply = dict(**rec, ok=True, canPlanWaypoints=True, result=output)
        request = dict(skill="move_arms", program_id=pid)
        def check(payload, args=request, parallel=False):
            a = dict(type="tool_call", callId="one", tool="ego_run_python")
            b = dict(type="tool_result", callId="one", result=payload, status="completed")
            c = dict(type="tool_call", callId="two", tool="ego_predict", input=json.dumps(args))
            d = dict(type="tool_result", callId="two", result={}, status="completed")
            self.log("actor", a, c if parallel else b, b if parallel else c, d)
            out = ev.verifier_access(self.run, dict(self.case, cells=1, tools=2))
            self.assertNotIn(pid, json.dumps(out))
            self.assertNotIn(ev._sha(pid.encode()), json.dumps(out))
            return out
        result = check(reply)
        self.assertFalse(result["partial"])
        self.assertEqual(result["waypoint_budget"], dict(registered=1, next_predict=1,
                                                       budget_returned=0, budget_next_predict=0))
        seen = dict(reply, trialClock=clock)
        self.assertEqual(check(seen)["waypoint_budget"]["budget_next_predict"], 1)
        self.assertEqual(check(seen)["prediction_requests"], dict(program=1, explicit=0, other=0))
        explicit = dict(skill="move_arms", waypoints=[dict(gripper="close")])
        bypass = check(dict(seen, result={}, canPlanWaypoints=False), explicit)
        self.assertEqual(bypass["prediction_requests"], dict(program=0, explicit=1, other=0))
        self.assertNotIn("waypoint_budget", bypass)
        self.assertNotIn(b"registration", base64.b64decode(self.collect([])["tool_clocks.json"]))
        for args in (dict(request, program_id="prog_"+"5"*32), dict(request, waypoints=[]), {}):
            self.assertEqual(check(seen, args)["waypoint_budget"]["budget_next_predict"], 0)
        self.assertEqual(check(seen, parallel=True)["waypoint_budget"]["next_predict"], 0)
        for c in (dict(clock, horizonSteps=601), dict(clock, physicsSteps=601), dict(clock, physicsSteps=True)):
            out = check(dict(reply, trialClock=c))
            self.assertEqual(out["waypoint_budget"]["budget_returned"], 0)
            self.assertTrue(out["partial"])
        for altered in (dict(seen, result={}), dict(seen, ok=False), dict(seen, canPlanWaypoints=1)):
            self.assertNotIn("waypoint_budget", check(altered))
        save(self.cell / "observation.json", dict(rec, program_id="prog_"+"3"*32))
        self.assertNotIn("waypoint_budget", check(seen))
        self.assertTrue(check(seen)["partial"])

    def test_tool_clocks_only_use_the_rendered_envelope(self):
        def call(key, tool="ego_run_python"):
            return dict(type="tool_call", callId=key, tool=tool, input="never-export-this", wall=1)

        def result(key, value):
            return dict(type="tool_result", callId=key, status="completed", result=json.dumps(value), wall=2)

        clock = dict(physicsSteps=0, horizonSteps=600, remainingSeconds=1698, clockTicks=26)
        fake = dict(physicsSteps=71)
        self.log("actor",
                 call("first", "ego_state"), call("second"),
                 result("second", dict(frame_id=self.handle, result=dict(trialClock=fake))),
                 result("first", dict(trialClock=dict(clock, private="never-export-this"))),
                 call("invalid"), result("invalid", dict(trialClock=dict(physicsSteps=True))),
                 call("failed"), dict(type="tool_result", callId="failed", status="error",
                                      result="never-export-this"),
                 call("pending"))
        dest = self.unpack(self.collect([]))
        raw = (dest / "tool_clocks.json").read_bytes()
        self.assertNotIn(b"never-export-this", raw)
        rows = json.loads(raw)
        self.assertEqual([x["clock_status"] for x in rows],
                         ["recorded", "absent", "invalid", "non_json", "no_reply"])
        self.assertEqual([x["trialClock"] for x in rows], [clock, None, None, None, None])
        self.assertEqual(rows[1]["cell"], 1)
        self.assertEqual(rows[3]["status"], "error")
        self.assertEqual(json.loads((dest / "index.json").read_bytes())["cells"][0]["tool_seq"], 2)
        info = ev.archive_clocks(self.run, [self.row])
        self.assertEqual((info["recorded"], info["calls"]), (1, 5))
        save(self.run / "result.json", dict(self.case, tool_clocks=info))
        (self.run / "actor.jsonl").unlink()
        portable = self.collect([])
        self.assertEqual(base64.b64decode(portable["tool_clocks.json"]), raw)
        self.assertEqual(json.loads(base64.b64decode(portable["index.json"]))["cells"][0]["tool_seq"], 2)
        # Even a correctly hashed local table must pass the public field filter.
        rows[0]["private"] = "never-export-this"
        path = self.run / "tool_clocks.json"
        save(path, rows)
        save(self.run / "result.json", dict(self.case, tool_clocks=dict(info, sha256=digest(path))))
        self.assertEqual(json.loads(base64.b64decode(self.collect([])["tool_clocks.json"])), [])

    def test_truncated_clock_requires_same_session_call_and_prefix(self):
        import zstandard

        clock = {"remainingSeconds": 1640, "physicsSteps": 48, "horizonSteps": 600}
        sid = "session_A"
        text = json.dumps(dict(objects="a" * 9000, trialClock=clock, motionAPI="native_objects_json is a list"))
        self.log("actor", dict(type="session", sessionId=sid),
                 dict(type="tool_call", callId="key", tool="ego_state"),
                 dict(type="tool_result", callId="key", status="completed", truncated=True, result=text[:8192]))
        folder = self.run / "dsh-home" / "sessions" / "workspace" / sid
        folder.mkdir(parents=True)
        (folder.parent.parent / "index.json").write_text("{}")
        path = folder / "session.v4.jsonl.zstd"

        def session(id=sid, call="key", body=text, op="append"):
            msg = dict(role="tool", toolCallId=call, content=[dict(type="text", text=body)])
            events = [dict(type="session", version=4, id=id),
                      dict(type="tool/result", surfaceOp=op, data=dict(message=msg))]
            path.write_bytes(b"".join(zstandard.ZstdCompressor().compress(ev._dump(row) + b"\n")
                                      for row in events))

        def read():
            return json.loads(base64.b64decode(self.collect([])["tool_clocks.json"]))[0]

        self.assertEqual(read()["clock_status"], "truncated")
        for kw in (dict(id="other"), dict(call="other"), dict(op="replace"), dict(body=" " + text)):
            session(**kw)
            self.assertIsNone(read()["trialClock"])
            self.assertFalse(ev.verifier_access(self.run, self.case)["rendered"])
        session()
        self.assertEqual(read()["trialClock"], clock)
        self.assertEqual(read()["source"], "session")
        self.assertIn("native_list_hint", ev.verifier_access(self.run, self.case)["rendered"])

    def motion_session(self, tool="skill_run", *, state="succeeded", pad=0, mutate=None):
        """Two calls dispatched in series from one message, then an independent message."""
        import zstandard

        sid = "synthetic_session"
        axes = dict(lift=1.25, wrist_pitch=-0.4, L_joint1=-0.2, fake_axis=9, reach=False)
        actual = dict(stamp=6.25, joints=dict(axes, lift=1.2, wrist_pitch=-0.51, reach=0.4))
        reply = dict(state=state, message="Reach −4.2mm never-export-this", job="never-export-this",
                     padding="x"*pad, postcondition=dict(actual=actual, intended=dict(joints=axes)),
                     trialClock=dict(physicsSteps=37))
        text = json.dumps(reply)
        tools = [tool, "ego_state", "skill_status"]
        calls = [dict(type="tool-call", id=f"private_id_{n}", name=name) for n, name in enumerate(tools)]
        session = [dict(type="session", id=sid, version=4)]
        events = [dict(type="session", sessionId=sid)]
        for group in (calls[:2], calls[2:]):
            session.append(dict(type="assistant/message", surfaceOp="append",
                                data=dict(message=dict(role="assistant", content=group))))
            for call in group:
                key = call["id"]
                body = text if key != calls[-1]["id"] else json.dumps(dict(reply, message="Finished"))
                events.extend([dict(type="tool_call", callId=key, tool=call["name"]),
                               dict(type="tool_result", callId=key, status="completed",
                                    result=body[:8192], truncated=len(body) > 8192)])
                session.append(dict(type="tool/result", surfaceOp="append", data=dict(message=dict(
                    role="tool", toolCallId=key, content=[dict(type="text", text=body)]))))
        if mutate:
            mutate(events, session)
        self.log("actor", *events)
        folder = self.run / "dsh-home" / "sessions" / "workspace" / sid
        folder.mkdir(parents=True, exist_ok=True)
        session_path = folder / "session.v4.jsonl.zstd"
        session_path.write_bytes(zstandard.ZstdCompressor().compress(
            b"".join(ev._dump(record) + b"\n" for record in session)))
        return session_path

    def test_joint_feedback_only_attests_shared_axes_and_later_messages(self):
        self.motion_session()
        table = base64.b64decode(self.collect([])["tool_clocks.json"])
        for private in (b"never-export-this", b"private_id", b"fake_axis", b"synthetic_session"):
            self.assertNotIn(private, table)
        first, state, last = json.loads(table)
        expected = dict(state="succeeded", stamp=6.25, mentions_axis=True, mentions_unit=True, next_message=3,
                        pairs=dict(lift=[1.25, 1.2], wrist_pitch=[-0.4, -0.51], L_joint1=[-0.2, -0.2]))
        self.assertEqual(first["joint_reply"], expected)
        self.assertNotIn("joint_reply", state)
        self.assertEqual(last["joint_reply"], dict(expected, next_message=None, mentions_axis=False,
                                                   mentions_unit=False))
        summary = ev.verifier_access(self.run, dict(self.case, tools=3))["joint_replies"]
        self.assertEqual(summary, dict(count=2, pairs=6, succeeded=2, mentions_axis=1,
                                       mentions_unit=1, next_message=1))
        for kind in ("ego_predict", "ego_run_python", "ego_plugin_test"):
            self.motion_session(kind)
            self.assertNotIn("joint_reply", ev._tool_clocks(self.run, [], [])[0])
        for state in ("running", "invalid"):
            self.motion_session(state=state)
            self.assertNotIn("joint_replies", ev.verifier_access(self.run, self.case))
        for state in ("failed", "stopped"):
            self.motion_session(tool="ego_move_tcp_delta", state=state, pad=9000)
            first = ev._tool_clocks(self.run, [], [])[0]
            self.assertEqual(first["source"], "session")
            self.assertEqual(first["joint_reply"], dict(expected, state=state))

    def test_joint_reply_requires_complete_ledger_and_unambiguous_rendered_bytes(self):
        def change(events, session):
            session[1]["data"]["message"]["content"].reverse()
        for mutate in (
            change,
            lambda e, s: s[0].update(id="other"),
            lambda e, s: s[2].update(surfaceOp="replace"),
            lambda e, s: s[2]["data"]["message"].update(toolCallId="other"),
            lambda e, s: s.append(s[2]),
            lambda e, s: s.pop(4),
            lambda e, s: e.append(e[2]),
            lambda e, s: e[2].update(result=" " + e[2]["result"]),
            lambda e, s: e[2].update(truncated=True),
            lambda e, s: e[2].update(tool="ego_run_python"),
            lambda e, s: e[2].update(status="failed"),
            lambda e, s: e.insert(2, dict(type="session", sessionId="other")),
            lambda e, s: e.append(e[0]),
        ):
            with self.subTest(mutate=mutate):
                self.motion_session(mutate=mutate)
                self.assertNotIn("joint_reply", ev._tool_clocks(self.run, [], [])[0])
        self.motion_session(pad=9000, mutate=lambda e, s: e[2].update(result="y" + e[2]["result"][1:]))
        self.assertNotIn("joint_reply", ev._tool_clocks(self.run, [], [])[0])
        self.motion_session().unlink()
        self.assertNotIn("joint_replies", ev.verifier_access(self.run, self.case))

    def test_joint_legacy_portable_upgrade_requires_all_existing_values(self):
        path = self.motion_session()
        raw = ev._tool_clocks(self.run, [], [])
        legacy = [{k:v for k,v in r.items() if k not in {"joint_reply", "message_first_tool"}} for r in raw]
        def export():
            payload = ev._table(legacy)
            (self.run / "tool_clocks.json").write_bytes(payload)
            report = dict(tool_clocks=dict(sha256=ev._sha(payload), calls=len(legacy)))
            result = json.loads(ev._clock_export(self.run, report, [], []))
            self.assertEqual((self.run / "tool_clocks.json").read_bytes(), payload)
            return result
        self.assertEqual(export(), raw)
        with patch.dict(legacy[-1], trialClock={"physicsSteps": 38}):
            self.assertEqual(export(), legacy)
        path.unlink()
        self.assertEqual(export(), legacy)

    def test_joint_cached_schema_rejects_forged_metadata_and_caps_size(self):
        self.motion_session()
        info = ev.archive_clocks(self.run, [])
        clock_path = self.run / "tool_clocks.json"
        original = json.loads(clock_path.read_bytes())
        self.assertIn("joint_reply", original[0])
        (self.run / "actor.jsonl").unlink()
        self.assertEqual(json.loads(ev._clock_export(self.run, dict(tool_clocks=info), [], [])), original)
        for change in (dict(state="running"), dict(stamp=False), dict(next_message=2), dict(next_message=True),
                       dict(mentions_axis=1), dict(message="never-export-this"), dict(pairs={}),
                       dict(pairs=dict(unknown=[0, 1])), dict(pairs=dict(reach=[False, 0])),
                       dict(pairs=dict(lift=[0, 1e12])), dict(pairs=dict(lift=[0]))):
            with self.subTest(change=change), patch.dict(original[0]["joint_reply"], change):
                body = ev._table(original)
                clock_path.write_bytes(body)
                report = dict(tool_clocks=dict(info, sha256=ev._sha(body)))
                self.assertEqual(json.loads(ev._clock_export(self.run, report, [], [])), [])
        self.assertFalse(ev._encoder(float("nan")))
        self.assertFalse(ev._encoder(float("-inf")))
        notes = []
        with patch.object(ev, "MAX_CLOCK_BYTES", len(ev._table(original)) - 1):
            compact = ev._clock_bytes(original, notes)
            self.assertLessEqual(len(compact), ev.MAX_CLOCK_BYTES)
            self.assertEqual(len(json.loads(compact)), 3)
            self.assertNotIn(b"joint_reply", compact)
            self.assertTrue(notes)

    def tcp_session(self, *, mixed=False, no_end=False, pad=0, mutate=None):
        def prepare(events, ledger):
            for i, j in ((2, 2), (4, 3), (6, 5)):
                if mixed and i == 2:
                    continue
                # The last returned job ended before a final action sample was written.
                target = [[0, -1, 0, -0.2], [1, 0, 0, 0.06], [0, 0, 1, 0.5], [0, 0, 0, 1]]
                actual = dict(stamp=0.25*i, tcp=dict(p=[-0.11, 0.052, 0.421], q=[0, 0, 0, 1]),
                              joints=dict(robot0_joint4=-1.75, robot0_joint7=0.1, robot0_joint1=True,
                                          lift=1.3, gripper0_finger_joint1=0.02, secret_axis=4))
                if i == 6 and no_end:
                    del actual["tcp"]
                payload = dict(state="failed" if i == 6 else "succeeded", padding="x"*pad,
                               postcondition=dict(actual=actual, intended=dict(tcp=target, gripper="close")))
                text = json.dumps(payload)
                ledger[j]["data"]["message"]["content"][0]["text"] = text
                events[i].update(result=text[:8192], truncated=len(text) > 8192)
            if mutate:
                mutate(events, ledger)
        return self.motion_session(mutate=prepare)

    def test_tcp_terminal_translation_and_encoder_angles_come_from_the_same_reply(self):
        self.tcp_session(pad=9000)
        self.log("actions")  # No action sample, including for the interrupted final wait.
        raw = base64.b64decode(self.collect([])["tool_clocks.json"])
        first, state, last = json.loads(raw)
        sample = dict(state="succeeded", stamp=0.5, target_m=[-0.2, 0.06, 0.5], actual_m=[-0.11, 0.052, 0.421],
                      joints_rad={"robot0_joint4": -1.75, "robot0_joint7": 0.1}, next_message=3)
        self.assertEqual(first["tcp_reply"], sample)
        self.assertNotIn("tcp_reply", state)
        self.assertEqual(last["tcp_reply"], dict(sample, stamp=1.5, state="failed", next_message=None))
        self.assertEqual(last["source"], "session")
        self.assertNotIn(b"secret_axis", raw)
        self.assertNotIn(b"private_id", raw)
        self.assertNotIn(b"joint_reply", raw)
        summary = ev.verifier_access(self.run, dict(self.case, tools=3))
        self.assertEqual(summary["tcp_replies"], dict(count=2, succeeded=1, with_joints=2, next_message=1))
        self.assertNotIn("joint_replies", summary)
        # An earlier action measurement must not repair a missing terminal TCP.
        self.log("actions", dict(execution=dict(stage="tracking"),
                                 measured=dict(stamp=1.3, tcp=dict(p=[0.1, 0.1, 0.1]))))
        self.tcp_session(no_end=True)
        self.assertNotIn("tcp_reply", ev._tool_clocks(self.run, [], [])[-1])

    def test_tcp_requires_verified_tool_messages_and_explicit_valid_translation(self):
        for mutate in (lambda e, s: s.append(s[2]), lambda e, s: s[2].update(surfaceOp="replace"),
                       lambda e, s: s[0].update(id="other"), lambda e, s: s.pop(4),
                       lambda e, s: e[2].update(result=" " + e[2]["result"]),
                       lambda e, s: e.insert(2, dict(type="session", sessionId="other"))):
            with self.subTest(mutate=mutate):
                self.tcp_session(mutate=mutate)
                self.assertNotIn("tcp_reply", ev._tool_clocks(self.run, [], [])[0])
        matrix = np.eye(4).tolist()
        def project(target=matrix, p=None, stamp=0.0, state="stopped"):
            actual = dict(tcp=dict(p=[0, 0, 0] if p is None else p), stamp=stamp)
            return ev._tcp_reply(dict(state=state, postcondition=dict(intended=dict(tcp=target), actual=actual)))
        self.assertEqual(project(), dict(state="stopped", target_m=[0, 0, 0], actual_m=[0, 0, 0], stamp=0.0))
        for values in (dict(state="running"), dict(p=[0, 0]), dict(p=[0, False, 0]), dict(p=[0, 10, 0]),
                       dict(stamp=False), dict(stamp=float("inf")), dict(target=matrix[:3]),
                       dict(target=matrix[:3]+[[0, 0, 0, 0]]), dict(target=matrix[:3]+[[0, 0, 0, True]]),
                       dict(target=[[1, 0, 0, float("nan")]] + matrix[1:]),
                       dict(target=[[1, 0, 0]] + matrix[1:]), dict(target=[0, 0, 0, 1])):
            with self.subTest(values=values):
                self.assertIsNone(project(**values))

    def test_old_joint_table_can_add_tcp_only_after_agreement_and_keeps_byte_limit(self):
        self.tcp_session(mixed=True)
        original = ev._tool_clocks(self.run, [], [])
        self.assertIn("joint_reply", original[0])
        self.assertIn("tcp_reply", original[-1])
        legacy = [{k: v for k, v in r.items() if k != "tcp_reply"} for r in original]
        path = self.run / "tool_clocks.json"
        def export():
            path.write_bytes(ev._table(legacy))
            info = dict(tool_clocks=dict(sha256=digest(path), calls=3))
            return json.loads(ev._clock_export(self.run, info, [], []))
        self.assertEqual(export(), original)
        self.assertEqual(json.loads(path.read_bytes()), legacy)
        with patch.dict(legacy[0]["joint_reply"], stamp=7):
            self.assertEqual(export(), legacy)
        with patch.object(ev, "MAX_CLOCK_BYTES", len(ev._table(legacy))):
            self.assertEqual(export(), legacy)
        for change in (dict(state="running"), dict(next_message=1), dict(stamp=-1), dict(extra=0),
                       dict(joints_rad={"lift": 0.5}), dict(joints_rad={"robot0_joint4": True}),
                       dict(joints_rad={}), dict(actual_m=[1, 2, "3"]), dict(target_m=[0.0, 0.01])):
            with self.subTest(change=change), patch.dict(original[-1]["tcp_reply"], change):
                self.assertFalse(ev._valid_clocks(original, 0))
        with patch.dict(original[-1], joint_reply=original[0]["joint_reply"]):
            self.assertFalse(ev._valid_clocks(original, 0))
        ev.archive_clocks(self.run, [])
        (self.run / "actor.jsonl").unlink()
        standalone = dict(tool_clocks=dict(sha256=digest(path), calls=3))
        self.assertEqual(json.loads(ev._clock_export(self.run, standalone, [], [])), original)

    def test_jaw_axis_survives_only_when_recorded_and_verified_in_that_frame(self):
        with np.load(self.packet, allow_pickle=False) as data:
            frames = {k: data[k] for k in ("rgb", "depth_mm", "K", "T_odom_camera")}
        robot = dict(tcp=dict(q=[0.5] * 4, p=[0.3, 0.1, 0.5]), stamp=3)
        valid = dict(jawAxisOdom=[0, 1, 0], **robot)
        tests = ((valid, "present", valid), (robot, "present", robot),
                 (dict(robot, jawAxisOdom=[1, 0, 0]), "filtered", robot),
                 (dict(valid, score=1), "filtered", valid))
        for source, state, expected in tests:
            with self.subTest(state=state, source=source):
                np.savez_compressed(self.packet, **frames, robot_json=json.dumps(source))
                self.pin()
                files = self.collect()
                meta = json.loads(base64.b64decode(files["index.json"]))["cells"][0]["packets"]["f0.npz"]
                self.assertEqual(meta["robot_json"], state)
                frame = io.BytesIO(base64.b64decode(files["frames/1/f0.npz"]))
                with np.load(frame, allow_pickle=False) as data:
                    packet = str(data["robot_json"])
                    self.assertEqual(json.loads(packet), expected)
                    if state == "present":
                        self.assertEqual(packet, json.dumps(source))

    def test_verified_previous_packets_keep_positions_and_public_readings(self):
        old = self.packet.with_name("f2.npz")
        robot = dict(joints=dict(lift=0.13, private=1), tcp=dict(p=[1, 2, 3]), secret="never-export-this")
        with np.load(self.packet, allow_pickle=False) as data:
            parts = {k: data[k] for k in ("rgb", "depth_mm", "K", "T_odom_camera")}
        np.savez_compressed(old, **parts, robot_json=np.array(json.dumps(robot)))
        manifest = json.loads((self.cell / "manifest.json").read_bytes())
        manifest["files"].update({"f2.npz": digest(old), "../f3.npz": digest(old)})
        save(self.cell / "manifest.json", manifest)
        dest = self.unpack(self.collect())
        cell = json.loads((dest / "index.json").read_bytes())["cells"][0]
        self.assertEqual(cell["packet_files"], ["f0.npz", "f1.npz", "f2.npz"])
        self.assertEqual(cell["packets"]["f0.npz"]["robot_json"], "invalid")
        self.assertEqual(cell["packets"]["f2.npz"]["robot_json"], "filtered")
        self.assertIn("f1.npz missing", " ".join(cell["notes"]))
        with np.load(dest / "frames/1/f2.npz", allow_pickle=False) as data:
            self.assertEqual(json.loads(str(data["robot_json"])), {"joints": {"lift": 0.13}, "tcp": {"p": [1,2,3]}})
        old.write_bytes(b"wrong")
        self.assertNotIn("frames/1/f2.npz", self.collect())

    def test_replay_preserves_known_key_order_and_never_fabricates_empty_tracks(self):
        with np.load(self.packet, allow_pickle=False) as data:
            base = {k: data[k] for k in ("rgb", "depth_mm", "K", "T_odom_camera")}

        def projection(tracks, last, source=b"result = list(f.keys())"):
            self.program.write_bytes(source)
            np.savez_compressed(self.packet, camera="wrist", stamp=0.3, **base, hidden="never-export-this",
                                program_tracks_json=tracks, last_motion_json=last)
            self.pin()
            export = self.collect()
            meta = json.loads(base64.b64decode(export["index.json"]))["cells"][0]["packets"]["f0.npz"]
            with np.load(io.BytesIO(base64.b64decode(export["frames/1/f0.npz"])), allow_pickle=False) as f:
                return {k:str(f[k]) for k in f.files}, meta

        secret = json.dumps(dict(skill="move_arms", state="succeeded", message="never-export-this",
                                 receipt="never-export-this", postcondition={"actual":{"unknown":"private"}}))
        original = ["camera", "stamp", *base]
        out, meta = projection("[]", secret)
        self.assertEqual(list(out), original + ["program_tracks_json", "last_motion_json"])
        self.assertNotIn("never-export-this", str(out))
        self.assertEqual(out["program_tracks_json"], "[]")
        self.assertEqual(json.loads(out["last_motion_json"]), dict(skill="move_arms", state="succeeded"))
        self.assertEqual(meta["last_motion_json"], "filtered")
        self.assertEqual(meta["program_tracks_json"], "empty")
        self.assertEqual(list(projection("[]", secret, b"result = 1")[0]), original)
        for malformed in ("not JSON", '{"skill":"move_arms","state":"private"}',
                          '{"skill":"move_arms","state":"failed","state":"succeeded"}', "{} " + " " * 65536):
            out, meta = projection('[{"id":"private"}]', malformed)
            self.assertEqual(list(out), original)
            self.assertEqual(meta["program_tracks_json"], "unsupported")
            self.assertEqual(meta["last_motion_json"], "unsupported")
        out, meta = projection("[]", "{}", b"result = str(f['last_motion_json'])")
        self.assertEqual(list(out), original + ["last_motion_json"])
        self.assertEqual(meta["last_motion_json"], "empty")

    def test_replay_preserves_label_text_and_limits_estimator_fields(self):
        with np.load(self.packet, allow_pickle=False) as data:
            parts = {k: data[k] for k in ("rgb", "depth_mm", "K", "T_odom_camera", "sam_mask", "labels_json")}
        objects = [{"id": "e:1", "category": "box", "prompts": ["never-export-this"]}]
        np.savez_compressed(self.packet, **parts, native_objects_json=json.dumps(objects))
        self.pin()
        root = self.unpack(self.collect())
        path = root / "frames/1/f0.npz"
        def status():
            cell = json.loads((root/"index.json").read_bytes())["cells"][0]
            return cell["packets"]["f0.npz"]["native_objects_json"]
        self.assertEqual(status(), "source_list_omitted")
        self.assertNotIn(b"never-export-this", (root/"index.json").read_bytes())
        with np.load(path, allow_pickle=False) as data:
            self.assertNotIn("native_objects_json", data)
        self.program.write_bytes(b"result = str(f['native_objects_json'])")
        self.pin()
        self.unpack(self.collect())
        self.assertEqual(status(), "filtered")
        with np.load(path, allow_pickle=False) as data:
            self.assertEqual(str(data["labels_json"]), str(parts["labels_json"]))
            self.assertEqual(json.loads(str(data["native_objects_json"])), [{"id": "e:1", "category": "box"}])
        for field, expected in (({}, "missing"), (dict(native_objects_json="{}"), "invalid")):
            np.savez_compressed(self.packet, **parts, **field)
            self.pin()
            self.unpack(self.collect())
            self.assertEqual(status(), expected)
            with np.load(path, allow_pickle=False) as data:
                self.assertNotIn("native_objects_json", data)

    def test_only_finished_matching_public_cases(self):
        with patch.object(ev, "_records", side_effect=AssertionError):
            for kv in [
                dict(split="validation"),
                dict(error="unexpected"),
                dict(reason="startup_error"),
                dict(official_success=True),
                dict(infra_error=True),
                dict(trainSha256="bad"),
                dict(caseSha256="bad"),
            ]:
                save(self.run / "result.json", dict(self.case, **kv))
                with self.assertRaisesRegex(ValueError, ev.DENIED):
                    self.collect()
            save(self.run / "result.json", self.case)
            other = "r02-robotwin-999-repeat"
            self.run.rename(self.run.parent / other)
            with self.assertRaisesRegex(ValueError, ev.DENIED):
                ev.collect_public(self.root, other)

    def test_legacy_missing_frames_and_unverified_inputs(self):
        self.packet.write_bytes(b"not trusted")
        self.program.unlink()
        bundle = self.collect()
        self.assertNotIn("frames/1/f0.npz", bundle)
        self.assertNotIn("frames/1/program.py", bundle)
        info = json.loads(base64.b64decode(bundle["index.json"]))
        self.assertIn("mismatched digest", " ".join(info["cells"][0]["notes"]))
        (self.run / "cells.jsonl").unlink()
        info = json.loads(base64.b64decode(self.collect()["index.json"]))
        self.assertTrue(info["notes"])
        self.assertEqual(info["cells"], [])

    def test_sensitive_payloads_and_malformed_arrays_are_omitted(self):
        self.program.write_text('API_KEY = "x"', encoding="utf-8")
        (self.cell / "result.json").write_bytes(b'{"authoriz\\u0061tion":"private"}')
        np.savez(self.packet, rgb=np.array([None], dtype=object))
        self.pin()
        self.assertEqual(set(self.collect()), {"frames/1/view.png", "index.json", "actions.json", "tool_clocks.json"})

    def test_ordinals_and_bounded_selection(self):
        self.log("cells", *([self.row] * 12))
        self.assertEqual(set(self.collect([])), {"actions.json", "index.json", "tool_clocks.json"})
        self.assertEqual(json.loads(base64.b64decode(self.collect()["index.json"]))["selected"], [1, 6, 12])
        self.assertIn("frames/7/program.py", self.collect([7]))
        for bad in ([0], [True], [13], [1, 1], list(range(1, 8)), "1"):
            with self.assertRaises(ValueError):
                self.collect(bad)
        with patch.object(ev, "BUDGET", 120):
            self.assertNotIn("frames/1/f0.npz", self.collect([1]))

    def test_no_traversal_or_tampered_inputs_on_import(self):
        payload = self.collect()
        for key in ("..", "frames/1/../bad", "/evil", "frames/1/program.py:ads", "frames\\1\\result.json"):
            with self.assertRaises(ValueError):
                self.unpack({**payload, key: "WA=="})
        with self.assertRaises(ValueError):
            self.unpack({**payload, "frames/1/program.py": "WA=="})
        with self.assertRaises(ValueError):
            ev.materialize(self.work, "h-" + self.tag, payload)
        self.assertFalse(self.work.exists())

    def test_linked_source_and_destination_are_blocked(self):
        bundle = self.collect()
        f = self.cell / "view.png"
        dest = self.work / "evidence" / self.tag
        dest.mkdir(parents=True)
        # The desktop sandbox disallows linking real files. Simulate the exact OS metadata.
        real_stat = Path.lstat

        def linked(p):
            if p == f:
                return SimpleNamespace(st_mode=ev.stat.S_IFREG, st_nlink=2)
            if p == dest:
                return SimpleNamespace(st_mode=ev.stat.S_IFLNK, st_nlink=1)
            return real_stat(p)

        with patch.object(Path, "lstat", linked):
            with self.assertRaises(ValueError):
                self.collect()
            with self.assertRaises(ValueError):
                self.unpack(bundle)
        self.assertFalse((dest / "actions.json").exists())


if __name__ == "__main__":
    unittest.main()
