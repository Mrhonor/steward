"""Run the actual Lite execution loop against a deterministic, non-moving port."""

import math
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from experiments.agentic.lite.test_lite_motion import setup as fake_port
from core96 import DEFAULT_SOURCE, MeasuredRules
from steward.ego import lite_execution as execution, lite_motion
from steward.ego.lite_core_rules import validate_execution_policy


def setup(body="libero-mounted-panda"):
    return fake_port(body, move_on_command=False)


class TestExecutionPolicy(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch.object(lite_motion, "call"))

    def test_port_can_move_before_command_acknowledgement(self):
        lm = setup()
        state = lm.rt.robot.state()
        state["grippers"] = {"gripper": {"state": "closed", "holding": False}}
        lm.rt.robot.state = lambda: dict(state)

        def partial(cmd):
            self.assertEqual(cmd["gripper"], "open")
            state["grippers"] = {"gripper": {"state": "open", "holding": False}}
            raise lite_motion.HttpError(409, "internal response")

        lm.rt.link.command.side_effect = partial
        job = lm.atomic("gripper", {"action":"open"})
        post = job["postcondition"]
        self.assertEqual(job["state"], "failed")
        self.assertIn("409", job["message"])
        self.assertIn("may have moved", job["message"])
        self.assertNotIn("internal response", job["message"])
        self.assertEqual((post["commands"], post["ticks"], post["intended"]), (0,0,None))
        self.assertEqual(post["actual"]["grippers"]["gripper"]["state"], "open")
        self.assertEqual(post["interruptedRequest"], dict(phase="command", waypoint=0,
            command={"gripper":"open"}, commandStatus="unconfirmed"))
        self.assertEqual(lm.rt.audit.call_args.kwargs["job"]["postcondition"], post)
        self.assertTrue(lm.receipt(job["receipt"])["expired"])
        self.clock.assert_not_called()
        lm.rt.link.command.assert_called_once()

    def test_wait_interruption_preserves_acknowledgement_and_only_completed_ticks(self):
        for completed in (0,4):
            with self.subTest(completed=completed):
                lm = setup()
                self.clock.side_effect = ([{}] if completed else []) + [lite_motion.HttpError(409,"detail")]
                rid = lm.predict(dict(waypoints=[dict(gripper="close",ticks=8),dict(gripper="open")]))["id"]
                job = lm.wait(lm.run(rid)["id"], 5)
                self.assertEqual(job["state"], "failed")
                post = job["postcondition"]
                self.assertEqual((post["commands"],post["ticks"]), (1,completed))
                self.assertEqual(post["interruptedRequest"], dict(phase="clock_wait", waypoint=0,
                    command=post["intended"], commandStatus="acknowledged", ticksRequested=4))
                self.assertIn("acknowledged",job["message"])
                lm.rt.link.command.assert_called_once()
                self.assertTrue(lm.receipt(rid)["expired"])

    def test_unknown_second_dispatch_is_distinct_from_previous_confirmed_target(self):
        lm = setup()
        lm.rt.link.command.side_effect = [{"ok":True}, TimeoutError("timed out")]
        rid = lm.predict(dict(waypoints=[dict(gripper="close",ticks=1),dict(gripper="open"),
                                         dict(gripper="close")]))["id"]
        job = lm.wait(lm.run(rid)["id"], 5)
        post = job["postcondition"]
        self.assertEqual(job["state"], "failed")
        self.assertEqual((post["commands"],post["ticks"]), (1,1))
        self.assertEqual(post["intended"]["gripper"],"close")
        self.assertEqual(post["interruptedRequest"],dict(phase="command", waypoint=1,
            command={"gripper":"open"},commandStatus="unconfirmed"))
        self.assertEqual(lm.rt.link.command.call_count, 2)
        self.clock.assert_called_once()

    def test_no_interrupted_request_for_success_or_pre_dispatch_failure(self):
        for dispatch in (True,False):
            lm = setup()
            if not dispatch:
                lm.rt.hooks.event.side_effect = lambda *a,**kw: (
                    {"action":"stop","reason":"veto"} if "on_motion" in a else {})
            job = lm.atomic("gripper", {"action":"open"})
            self.assertNotIn("interruptedRequest",job["postcondition"])
            self.assertEqual(job["state"],"succeeded" if dispatch else "stopped")
            self.assertEqual(lm.rt.link.command.call_count,int(dispatch))

    def test_busy_marker_without_job_has_no_stoppable_id(self):
        lm = setup()
        lm.idle.clear()
        self.assertEqual(lm.stop(), {"stopping": False, "stopped": None})
        self.assertTrue(lm.rt._stop_event.is_set())
        lm.close()

    def test_permanent_close_expires_even_unused_receipts(self):
        lm = setup()
        params = dict(waypoints=[dict(gripper="close")])
        rid = lm.predict(params)["id"]
        lm.close()
        lm.close()
        lm.rt._stop_event.clear()  # Another user of the shared stop flag cannot reopen the runtime.
        self.assertTrue(lm.receipt(rid)["expired"])
        for operation in (lambda: lm.run(rid), lambda: lm.predict(params),
                          lambda: lm.atomic("gripper", dict(action="open"))):
            with self.assertRaisesRegex(ValueError,"closed"):
                operation()
        lm.rt.link.command.assert_not_called()
        self.clock.assert_not_called()

    def test_close_during_authorization_or_publication(self):
        for phase in ("audit","receipt"):
            lm = setup()
            params = dict(waypoints=[dict(gripper="close")])
            if phase == "audit":
                lm.rt.audit.side_effect = lambda *a, **kw: lm.close()
                with self.assertRaisesRegex(ValueError,"closed"):
                    lm.predict(params)
                self.assertEqual(lm.receipts, {})
            else:
                rid = lm.predict(params)["id"]
                receipt = lm.receipt
                def stale(key):
                    rec = receipt(key)
                    lm.close()
                    return rec
                with patch.object(lm, "receipt", side_effect=stale), self.assertRaisesRegex(ValueError,"closed"):
                    lm.run(rid)
                self.assertTrue(lm.receipt(rid)["expired"])
            self.assertFalse(lm.busy())
            lm.rt.link.command.assert_not_called()
        self.clock.assert_not_called()

    def test_stop_in_command_preserves_receipt_without_new_waits(self):
        for end in ("stop", "close"):
            lm = setup()
            def send(cmd):
                getattr(lm, end)()
                return {"ok": True}
            lm.rt.link.command.side_effect = send
            rid = lm.predict(dict(waypoints=[dict(gripper="close"),dict(gripper="open")]))["id"]
            job = lm.wait(lm.run(rid)["id"], 3)
            self.assertEqual(job["state"], "stopped")
            self.assertEqual(job["postcondition"]["commands"], 1)
            self.assertEqual(job["postcondition"]["ticks"], 0)
            self.assertTrue(lm.receipt(rid)["expired"])
            lm.rt.link.command.assert_called_once()
            actions = [c for c in lm.rt.audit.call_args_list if c.args[0]=="actions"]
            self.assertEqual([a.kwargs["clock_ticks"] for a in actions], [0])
            self.clock.assert_not_called()
            if end == "stop":
                lm.rt.link.command.side_effect = None
                self.assertEqual(lm.atomic("gripper",dict(action="open"))["state"],"succeeded")
                self.assertEqual(lm.rt.link.command.call_count, 2)
                self.clock.reset_mock()

    def test_failed_worker_start_is_not_left_running(self):
        lm = setup()
        token = lm.predict(dict(waypoints=[dict(gripper="close")]))["id"]
        with patch.object(threading.Thread,"start",side_effect=RuntimeError("no thread")), self.assertRaises(RuntimeError):
            lm.run(token)
        self.assertFalse(lm.busy())
        self.assertTrue(lm.receipt(token)["used"])
        self.assertEqual(lm.current["state"], "failed")
        lm.close()
        lm.rt.link.command.assert_not_called()
        self.clock.assert_not_called()

    def test_budget_uses_only_valid_host_clock_and_exact_boolean_decision(self):
        valid = dict(physicsSteps=1, horizonSteps=100, remainingSeconds=120)
        with patch.object(execution.policy, "report_budget", return_value=True) as rule:
            for item in (None, {}, dict(valid, physicsSteps=-1), dict(valid, horizonSteps=0),
                         dict(valid, physicsSteps=101), dict(valid, remainingSeconds=-1),
                         dict(valid, physicsSteps=True), dict(valid, remainingSeconds=1.1)):
                self.assertIsNone(execution.public_budget(lambda: item))
            rule.assert_not_called()
            result = execution.public_budget(lambda: valid)
            self.assertEqual(result, valid)
            self.assertIsNot(result, valid)
            rule.assert_called_once_with(99,100,120)
            rule.return_value = 1
            self.assertIsNone(execution.public_budget(lambda: valid))
            rule.side_effect = ValueError("bad optional feedback")
            self.assertIsNone(execution.public_budget(lambda: valid))

    def test_boolean_programs_only(self):
        source = Path(execution.policy.__file__).read_text(encoding="utf8")
        prefix = source.rsplit("return False", 1)[0]
        validate_execution_policy(source)
        validate_execution_policy(prefix + "return distance_mm > 30 or angle_deg > 15")
        for expr in ("1", "'done'", "object()", "base.__class__", "job.update()",
                     "False if grip else remaining", "False if True else side_effect()"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                validate_execution_policy(prefix + "return " + expr)
        for extra in ("import os", "report = 1", "def x(): return False"):
            with self.assertRaises(ValueError):
                validate_execution_policy(source + "\n" + extra)
        with self.assertRaises(ValueError):
            validate_execution_policy(source.replace("return True", "return True if final else 1"))
        with self.assertRaises(ValueError):
            validate_execution_policy("# coding: latin-1\n" + source)

    def test_pure_reporting_keeps_raw_result_and_cannot_reuse_target(self):
        lm = setup()
        with patch.object(execution.policy, "report", side_effect=lambda d, a, *_: d > 30 or a > 15) as report:
            job = lm.atomic("move_tcp_delta", dict(dx=.04, ticks=8))
            self.assertEqual(job["state"], "succeeded")
            self.assertIn("[40.0,", job["message"])
            self.assertAlmostEqual(report.call_args.args[0], 40.)
            self.assertEqual(lm.rt.link.command.call_count, 1)
            self.assertEqual(job["postcondition"]["actual"], lm.rt.robot.state())
            self.assertEqual(job["postcondition"]["intended"], lm.rt.link.command.call_args.args[0])
            self.assertEqual(lm.job(job["id"]), job)
            self.assertEqual(lm.current, job)
            job = lm.atomic("gripper", dict(action="open"))
            self.assertNotIn("orientation gap", job["message"])
            self.assertEqual(report.call_count, 1)

    def test_base_wrap_and_distinct_joint_units(self):
        a = dict(odometry=dict(x=.01, y=.02, yaw=-math.pi+.01))
        gap = execution.measure(dict(base=[.04, .06, math.pi-.01]), a)
        self.assertAlmostEqual(gap.distance, 50)
        self.assertAlmostEqual(gap.angle, math.degrees(.02))
        self.assertTrue(gap.base)
        self.assertIsNone(execution.measure({"joints": {"lift": .5}}, a))
        self.assertIsNone(execution.measure({"base": [1, 2, 3]}, {}))
        self.assertIsNone(execution.measure({"tcp": [1, 2, 3]}, a))
        lm = setup("robotwin-aloha-agilex")
        with patch.object(execution.policy, "report") as report:
            self.assertEqual(lm.atomic("gripper", dict(action="close", arm="L"))["state"], "succeeded")
            report.assert_not_called()
            self.clock.assert_not_called()

    def test_mobile_delta_uses_first_sample_and_keeps_pose_out_of_commands(self):
        lm = setup("robocasa-panda-omron")
        sample = lm.rt.robot.state
        first = sample()
        # The base faces +Y. A later validation sample has a different position.
        validation = sample()
        validation["tcp"]["p"][1] += .02
        states = iter((first, validation))
        lm.rt.robot.state = lambda: next(states, sample())
        with patch.object(execution.policy,"report", return_value=True) as report, \
             patch.object(execution.policy,"interrupt", return_value=False) as interrupt:
            job = lm.atomic("move_tcp_delta",dict(dy=.04, dz=-.02, dyaw=.13, ticks=8))
        self.assertEqual(job["state"], "succeeded")
        self.assertIn("[0.0, 40.0, -20.0]",job["message"])
        from research_evidence import _signals
        self.assertIn("tcp_gap", _signals(job)[1])
        self.assertAlmostEqual(report.call_args.args[0],math.hypot(40,20))
        self.assertAlmostEqual(report.call_args.args[1],math.degrees(.13))
        self.assertEqual(report.call_args.args[-2:], (False,False))
        self.assertAlmostEqual(interrupt.call_args.args[0],math.hypot(40,20))
        self.assertEqual(set(lm.rt.link.command.call_args_list[0].args[0]), {"tcp"})
        self.assertEqual(lm.rt.link.command.call_args.args[0], {"hold": "all"})
        self.assertEqual(self.clock.call_count,2)
        self.assertNotIn("tcp_targets",job["postcondition"]["intended"])

    def test_mobile_tracking_cannot_erase_user_position_error(self):
        lm = setup("robocasa-panda-omron")
        start = lm.rt.robot.state()
        start["tcp"]["p"] = [.0015,.46,1.1]
        lm.rt.robot.state = lambda: start
        observed = []
        def send(cmd):
            observed.append(cmd)
            start["tcp"]["p"] = [0.,.50,1.1]
            return {"ok":True}
        lm.rt.link.command.side_effect = send
        with patch.object(execution.policy, "reached", return_value=False) as check:
            job = lm.atomic("move_tcp_delta",dict(dy=.04,ticks=3))
        targets = job["lastMotion"]["tcp_targets"]
        self.assertEqual(targets["tcp"]["p"], [.0015,.50,1.1])
        self.assertNotIn("tcp_projected", targets)
        self.assertAlmostEqual(check.call_args.args[0],1.5)
        self.assertEqual(job["state"],"stopped")
        self.assertEqual(observed[1:], [{"hold": "all"}])
        self.assertEqual(observed[0],job["postcondition"]["intended"])

    def test_mobile_explicit_tcp_and_measured_key_share_the_same_target(self):
        lm = setup("robocasa-panda-omron")
        current = [.006, .5, 1.]
        lm.rt.corrections.snapshot = lambda:[dict(state="measured",key="p",center_m=current)]
        for target in (dict(key="p",yaw_rad=-math.pi/2), dict(p=current,yaw_rad=-math.pi/2)):
            rec = lm.predict(dict(waypoints=[dict(tcp=target,gripper="open",ticks=6),dict(gripper="close")]))
            self.assertTrue(rec["feasible"],rec["issues"])
            first,second=rec["plan"]["commands"]
            self.assertNotIn("tcp_targets",second)
            self.assertEqual(set(first["command"]),{"tcp","gripper"})
            requested = first["tcp_targets"]["tcp"]
            self.assertEqual(requested["p"],current)
            actual = dict(tcp=dict(p=[0.,.50,1.], q=requested["q"]))
            gap=execution.gaps(first["command"],actual,first["tcp_targets"])["tcp"]
            self.assertAlmostEqual(gap.distance,6.)
            self.assertAlmostEqual(gap.angle,0.)
            self.assertTrue(gap.grip)
            with patch.object(execution.policy,"interrupt",return_value=True):
                job=lm.wait(lm.run(rec["id"])["id"],3)
            self.assertEqual(job["state"],"stopped")
            self.assertEqual(job["postcondition"]["commands"],1)
            self.assertEqual(job["postcondition"]["ticks"],4)
        self.assertEqual(lm.rt.link.command.call_count,4)  # two requests and two mobile holds
        self.assertEqual(self.clock.call_count,2)

    def test_mobile_raw_joint_and_unknown_attitude_have_no_inferred_pose(self):
        lm=setup("robocasa-panda-omron")
        sample = lm.rt.robot.state()
        sample["tcp"]["q"] = [0.,0.,0.,0.]
        lm.rt.robot.state=lambda:sample
        with patch.object(execution.policy,"reached",return_value=False) as check:
            with self.assertRaises(ValueError):
                lm.atomic("move_tcp_delta",dict(dy=.02))
            lm.rt.link.command.assert_not_called()
            rec=lm.predict(dict(waypoints=[dict(joints={"lift":.9})]))
            job=lm.wait(lm.run(rec["id"])["id"],3)
            self.assertNotIn("tcp_targets",job["lastMotion"])
            check.assert_not_called()

    def test_dual_arm_targets_are_measured_per_arm_and_never_sent_as_extra_commands(self):
        lm = setup("robotwin-aloha-agilex")
        st = lm.rt.robot.state()
        wp = dict(tcp_left=st["tcp_left"], tcp_right=st["tcp_right"], gripper_right="close")
        lm.rt.robot.rig.ik = lambda side, *_: ({side + "_joint1": .3}, {})
        r = lm.predict(dict(waypoints=[wp]))
        self.assertTrue(r["feasible"], r["issues"])
        item = r["plan"]["commands"][0]
        self.assertEqual(set(item["tcp_targets"]), {"tcp_left","tcp_right"})
        st["tcp_left"]["p"][0] -= .04
        st["tcp_right"]["p"][1] += .05
        lm.rt.robot.state = lambda: st
        with patch.object(execution.policy, "report", side_effect=lambda d, a, b, grip: grip) as report:
            job = lm.wait(lm.run(r["id"])["id"], 3)
        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(report.call_count, 2)
        self.assertAlmostEqual(report.call_args_list[0].args[0], 40.)
        self.assertAlmostEqual(report.call_args_list[1].args[0], 50.)
        self.assertIn("tcp_right", job["message"])
        self.assertNotIn("tcp_left", job["message"])
        self.assertIn("-50.0", job["message"])
        lm.rt.link.command.assert_called_once_with({"joints": {"L_joint1": .3, "R_joint1": .3},
                                                   "gripper": {"R": "close"}})
        self.assertEqual(job["lastMotion"]["tcp_targets"], item["tcp_targets"])
        self.clock.assert_not_called()

    def test_twin_unknowns_and_stop_cannot_leak_last_target_to_next_waypoint(self):
        lm = setup("robotwin-aloha-agilex")
        lm.rt.robot.rig.ik = lambda side, *_: ({side + "_joint1": .3}, {})
        for target, stops in (([.3,.2,.1], False), (dict(p=[.3,.2,.1], yaw_rad=.4), True)):
            r = lm.predict(dict(waypoints=[dict(tcp_right=target), dict(gripper_left="open")]))
            with patch.object(execution.policy, "reached", return_value=False) as reached, \
                 patch.object(execution.policy, "report", return_value=True) as report:
                job = lm.wait(lm.run(r["id"])["id"], 3)
                self.assertEqual(job["state"], "stopped" if stops else "succeeded")
                self.assertEqual(job["postcondition"]["commands"], 1 if stops else 2)
                self.assertEqual(reached.call_count, int(stops))
                report.assert_not_called()
        self.assertEqual(execution.gaps({"joints": {}}, {}, {"tcp_left": target}), {})
        self.assertIn("tcp_right",job["message"])

    def test_missing_feedback_on_a_full_target_prevents_following_grip(self):
        for body, key in (("libero-mounted-panda", "tcp"), ("robocasa-panda-omron", "base"),
                          ("robocasa-panda-omron", "tcp"), ("robotwin-aloha-agilex", "tcp_right"),
                          ("robotwin-aloha-agilex", "tcp_left")):
            lm = setup(body)
            state = lm.rt.robot.state()
            lm.rt.core_rules = MeasuredRules(DEFAULT_SOURCE, DEFAULT_SOURCE)
            close = dict(gripper="close")
            if key == "base":
                target = dict(base=[.1, .1, .2], ticks=8)
                state["odometry"]["yaw"] = float("nan")
            elif key.startswith("tcp_"):
                lm.rt.robot.rig.ik = lambda side, *_: ({side + "_joint1": .3}, {})
                target = dict(tcp_left=state["tcp_left"], tcp_right=state["tcp_right"])
                close = dict(gripper_left="close")
                del state[key]  # The opposite arm still reports a valid pose.
            else:
                target = dict(tcp=[0., .5, 1.], ticks=1)
                if body.startswith("libero"):
                    del state["tcp"]["q"]
                else:
                    state["tcp"]["q"] = [0., 0., 0., 0.]
            rec = lm.predict(dict(waypoints=[target, close]))
            self.assertTrue(rec["feasible"], rec)
            lm.rt.robot.state = lambda: state
            with self.subTest(body=body, key=key), patch.object(execution.policy, "reached") as check, \
                 patch.object(execution.policy, "interrupt") as interrupt:
                job = lm.wait(lm.run(rec["id"])["id"], 3)
                self.assertEqual(job["state"], "failed")
                self.assertIn(f"{key} feedback", job["message"])
                self.assertEqual(job["postcondition"]["commands"], 1)
                self.assertEqual(job["postcondition"]["ticks"], 4 if key == "base" else 1)
                self.assertTrue(lm.receipt(rec["id"])["expired"])
                self.assertEqual(lm.rt.link.command.call_count, 2 if body.startswith("robocasa") else 1)
                check.assert_not_called()
                interrupt.assert_not_called()

    def test_feedback_requirement_applies_only_to_complete_targets(self):
        lm = setup("robotwin-aloha-agilex")
        lm.rt.robot.rig.ik = lambda side, *_: ({side + "_joint1": .3}, {})
        st = lm.rt.robot.state()
        pose = dict(tcp_left=st["tcp_left"]["p"], tcp_right=st["tcp_right"])
        rec = lm.predict(dict(waypoints=[pose, dict(gripper_left="open")]))
        self.assertTrue(rec["feasible"], rec)
        del st["tcp_left"]
        lm.rt.robot.state = lambda: st
        with patch.object(execution.policy, "reached", return_value=True) as reached:
            job = lm.wait(lm.run(rec["id"])["id"], 3)
        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(job["postcondition"]["commands"], 2)
        reached.assert_called_once()
        for command in ({"gripper": "open"}, {"joints": {"lift": .9}}):
            self.assertEqual(execution.gaps(command, {}, {}, require_feedback=True), {})

    def test_stop_before_next_command_even_on_bad_policy(self):
        for name, value, state, ticks in (("interrupt", True, "stopped", 4),
                                          ("reached", False, "stopped", 8),
                                          ("reached", 1, "failed", 8)):
            with self.subTest(name=name, value=value), patch.object(execution.policy, name, return_value=value):
                lm = setup()
                r = lm.predict(dict(waypoints=[dict(tcp=[.4, .01, .1], ticks=8, mode="dwell"), dict(gripper="open")]))
                job = lm.wait(lm.run(r["id"])["id"], 3)
                self.assertEqual(job["state"], state)
                self.assertEqual(job["postcondition"]["ticks"], ticks)
                self.assertEqual(lm.rt.link.command.call_count, 1)
                self.assertTrue(lm.receipt(r["id"])["expired"])
                lm.rt.after_motion.assert_called_once()

    def test_stop_during_final_clock_and_declined_command_take_precedence(self):
        for refused in (False, True):
            lm = setup()
            self.clock.side_effect = lambda *a, **kw: lm.stop()
            lm.rt.link.command.side_effect = None
            lm.rt.link.command.return_value = {"ok": not refused}
            with patch.object(execution.policy, "report", return_value=True) as report:
                job = lm.atomic("move_tcp_delta", dict(dx=.05, ticks=1))
                self.assertEqual(job["state"], "failed" if refused else "stopped")
                self.assertTrue(lm.receipt(job["receipt"])["expired"])
                report.assert_not_called()

    def test_failed_predict_audit_never_publishes_or_reuses_its_id(self):
        lm = setup()
        lm.rt.audit.side_effect = OSError("audit unavailable")
        with self.assertRaisesRegex(OSError, "audit unavailable"):
            lm.predict(dict(waypoints=[dict(gripper="open")]))
        orphan = lm.rt.audit.call_args.kwargs["receipt"]["id"]
        self.assertNotIn(orphan, lm.receipts)
        lm.rt.audit.side_effect = None
        valid = lm.predict(dict(waypoints=[dict(gripper="close")]))
        self.assertTrue(valid["feasible"])
        self.assertNotEqual(orphan, valid["id"])
        with self.assertRaises(KeyError):
            lm.run(orphan)
        lm.rt.link.command.assert_not_called()

    def test_no_premature_publication_when_postprocessing_fails(self):
        lm = setup()
        entered, release = threading.Event(), threading.Event()

        def post():
            entered.set()
            release.wait(4)
            raise RuntimeError("scene update failed")

        lm.rt.after_motion.side_effect = post
        token = lm.predict(dict(waypoints=[dict(tcp=[.4,.01,.1])]))["id"]
        job_id = lm.run(token)["id"]
        try:
            self.assertTrue(entered.wait(3))
            self.assertEqual(lm.current["state"], "running")
            self.assertEqual(lm.job(job_id)["state"], "running")
            self.assertTrue(lm.receipt(token)["expired"])
        finally:
            release.set()
        job = lm.wait(job_id, 3)
        self.assertEqual(job["state"], "failed")
        self.assertEqual(lm.current, job)
        self.assertIn("scene update failed", job["message"])
        self.assertEqual(lm.rt.audit.call_args.kwargs["job"]["state"], "failed")
        lm.rt.corrections.snapshot = lambda: [
            dict(key="old", state="measured", center_m=[.2, .1, .3])
        ]
        with self.assertRaisesRegex(ValueError, "cleanup failed"):
            lm.predict(dict(waypoints=[dict(tcp=dict(key="old"))]))
        with self.assertRaisesRegex(ValueError, "cleanup failed"):
            lm.atomic("gripper", dict(action="open"))
        self.assertEqual(lm.rt.link.command.call_count, 1)

    def test_release_failure_still_expires_pending_receipts(self):
        lm = setup()
        lm.rt.programs["old"] = dict(generation=0, version=1, frame="f",
                                     waypoints=[dict(gripper="open")])
        old = lm.predict(dict(program_id="old"))["id"]
        pending = lm.predict(dict(waypoints=[dict(gripper="close")]))["id"]
        lm.rt.binding.invalidate_receipts = lambda: (_ for _ in ()).throw(RuntimeError("invalid generation"))
        job = lm.atomic("gripper", dict(action="open"))
        self.assertEqual(job["state"], "failed")
        lm.rt.after_motion.assert_called_once()
        self.assertFalse(lm.rt.programs)
        self.assertTrue(lm.receipt(old)["expired"])
        self.assertTrue(lm.receipt(pending)["expired"])
        self.assertFalse(lm.busy())
        with self.assertRaisesRegex(ValueError, "cleanup failed"):
            lm.predict(dict(program_id="old"))
        with self.assertRaisesRegex(ValueError, "cleanup failed"):
            lm.run(old)
        self.assertEqual(lm.rt.link.command.call_count, 1)

    def test_invalid_reports_fall_back_without_altering_audit_or_command(self):
        lm = setup()

        def observe(phase, params, event):
            params["commands"].clear()
            params["plan"]["commands"].clear()
            if event:
                event["command"].clear()
            return {}

        lm.rt.hooks.event.side_effect = observe
        with patch.object(execution.policy, "report", side_effect=ValueError("bad hint")):
            job = lm.atomic("move_tcp_delta", dict(dx=.05, ticks=4))
        self.assertEqual(job["state"], "succeeded")
        self.assertIn("Sequence ended", job["message"])
        self.assertIn("tcp", lm.rt.link.command.call_args.args[0])
        self.assertEqual(lm.rt.audit.call_args.kwargs["job"], job)
        cmd = job["postcondition"]["intended"]
        for bad in (None, {}, {"tcp": {"p": [0,0,0], "q": [0,0,0,0]}},
                    {"tcp": {"p": [math.nan,0,0], "q": [1,0,0,0]}}):
            self.assertIsNone(execution.measure(cmd, bad))
