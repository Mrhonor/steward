"""Synthetic motion logs only. No robot, trial process, model or network."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evidence96
import telemetry
import trial


class MotionLogs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        panel = json.loads((evidence96.ROOT / "train_v2.json").read_bytes())
        case = panel["cases"][0]
        self.d = self.root / "runs" / "public"
        (self.d / "port").mkdir(parents=True)
        (self.d / "port/eval.json").write_text('{"success": false}')
        self.log("actor", dict(type="final", text="TASK_UNCONFIRMED"))
        self.report = dict(
            case, group=case["benchmark"], engine="universal", split="train", splitVersion="v2",
            trainSha256=evidence96.PANEL_SHA, manifestSha256=panel["manifestSha256"],
            selection="panel", caseSha256=evidence96.digest(case), success=False,
            official_success=False, infra_error=False, reason="agent_done",
        )

    def log(self, name, *rows):
        (self.d / (name + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in rows))

    def results(self, **totals):
        (self.d / "result.json").write_text(json.dumps(dict(self.report, **totals)))
        public = evidence96.evidence(self.d.name, root=self.root)
        monitor = telemetry.episode(self.d, 1)
        for row in (public, monitor):
            self.assertEqual(row["state"], "finished")
            self.assertFalse(row["success"])
            self.assertNotIn("PRIVATE", json.dumps(row))
        for key in ("plans", "rejected", "jobs", "job_states", "failed_jobs", "commands",
                    "sent_commands", "unsampled_commands"):
            self.assertEqual(public[key], monitor[key], key)
        return public

    @staticmethod
    def terminal(key, sent, state="failed"):
        return dict(event="job", commands=sent, ticks=52, job=dict(
            id=key, state=state, message="Robot port request ended (PRIVATE)",
            postcondition=dict(commands=sent, ticks=52)))

    @staticmethod
    def sample(job, waypoint, stage="before_command"):
        return dict(execution=dict(job=job, waypoint=waypoint, stage=stage, command={"tcp": []}),
                    measured={"PRIVATE": 1})

    def test_lite_final_send_can_lack_a_post_send_sample(self):
        self.log("native_hooks", dict(event="predict", commands=99, receipt=dict(feasible=True)),
                 self.terminal("one", 3))
        self.log("actions", self.sample("one", 0), self.sample("one", 0, "tracking"),
                 self.sample("one", 1), self.sample("one", 1, "tracking"))
        summary = trial.motion_evidence(self.d, "universal")
        self.assertEqual(summary, trial.motion_evidence(self.d, "universal_lite"))
        for totals in ({"jobs": 1}, summary):
            row = self.results(**totals)
            self.assertEqual((row["commands"], row["sent_commands"], row["unsampled_commands"]), (2, 3, 1))
            self.assertEqual((row["actions"], row["failed_jobs"]), (4, 1))
            self.assertTrue(row["last_job_port_ended"])
            self.assertFalse(row["partial_log"])
            self.assertFalse(row["official_success"])

        (self.d / "port/eval.json").write_text('{"success": true}')
        success = dict(self.report, **summary, success=True, official_success=True, reason="success")
        (self.d / "result.json").write_text(json.dumps(success))
        row = telemetry.snapshot(self.root)["runs"][0]
        self.assertTrue(row["official_success"])
        self.assertEqual((row["state"], row["unsampled_commands"]), ("finished", 1))

    def test_real_lite_execution_distinguishes_decline_from_failed_wait(self):
        from lite.test_lite_motion import setup
        from steward.ego import lite_motion

        for declined in (False, True):
            with self.subTest(declined=declined):
                motion = setup("robocasa-panda-omron")
                motion.rt.link.command.side_effect = [{"ok": True}, {"ok": True}, {"ok": not declined}, {"ok": True}]
                waypoints = [dict(gripper=action, ticks=ticks, mode="dwell") for action, ticks in
                             (("open", 24), ("close", 28), ("open", 4))]
                waits = [None] * 13 + [lite_motion.HttpError(410, "PRIVATE")]
                with patch.object(lite_motion, "call", side_effect=waits):
                    receipt = motion.predict({"waypoints": waypoints})
                    job = motion.wait(motion.run(receipt["id"])["id"])
                self.assertEqual(job["state"], "failed")
                self.assertEqual(job["postcondition"]["ticks"], 52)
                self.assertEqual(motion.rt.link.command.call_count, 4)
                for stream in ("native_hooks", "actions"):
                    self.log(stream, *(call.kwargs for call in motion.rt.audit.call_args_list
                                       if call.args[0] == stream))
                row = self.results(**trial.motion_evidence(self.d, "universal"))
                self.assertEqual(row["commands"], 2)
                self.assertEqual(row["actions"], 13)
                self.assertEqual(row["sent_commands"], 2 if declined else 3)
                self.assertEqual(row["unsampled_commands"], 0 if declined else 1)
                self.assertEqual(row["last_job_port_ended"], not declined)

    def test_track_samples_once_and_ignore_unsent_plans_or_stops(self):
        stop = self.terminal("paused", 0, "stopped")
        stop["job"]["lastMotion"] = {"command": {"PRIVATE": 1}}
        self.log("native_hooks", dict(event="predict", commands=12, receipt=dict(feasible=False)),
                 stop, self.terminal("done", 1, "succeeded"), self.terminal("declined", 0))
        self.log("actions", self.sample("done", 0), self.sample("done", 0, "tracking"))
        row = self.results(jobs=3)
        self.assertEqual((row["commands"], row["sent_commands"], row["unsampled_commands"]), (1, 1, 0))
        self.assertEqual((row["rejected"], row["failed_jobs"]), (1, 1))
        live = telemetry.motion_stats(self.d, set(), self.report, closed=False)
        self.assertIsNone(live["sent_commands"])
        self.assertIsNone(live["unsampled_commands"])

    def test_lite_requires_unique_matching_jobs_and_command_totals(self):
        one = self.terminal("one", 1)
        no_post = self.terminal("one", 1)
        del no_post["job"]["postcondition"]["commands"]
        self.log("actions", self.sample("one", 0))
        cases = [[one, one], [no_post], [dict(one, commands=2)], [dict(one, event="atomic")],
                 [dict(one, ticks=10)], [self.terminal("", 1)], [self.terminal("other", 1)],
                 [self.terminal("one", 3)], [self.terminal("one", 2, "succeeded")],
                 [self.terminal("one", True)], [self.terminal("one", -1)], [self.terminal("one", None)],
                 # The global counts agree but the command belongs to the wrong job.
                 [self.terminal("one", 0), self.terminal("two", 1)]]
        for events in cases:
            with self.subTest(events=events):
                self.log("native_hooks", *events)
                row = self.results(jobs=len(events))
                self.assertEqual(row["commands"], 1)
                self.assertIsNone(row["sent_commands"])
                self.assertIsNone(row["unsampled_commands"])
        self.log("native_hooks", one)
        for report in (dict(jobs=2), dict(commands=2), dict(sent_commands=2), dict(unsampled_commands=1),
                       dict(engine="universal_plus"), dict(engine=None), dict(engine="bridge")):
            with self.subTest(report=report):
                row = self.results(**report)
                self.assertIsNone(row["sent_commands"])
                self.assertIsNone(row["unsampled_commands"])

    def test_lite_unsampled_requires_usable_action_log(self):
        self.log("native_hooks", self.terminal("one", 1))
        for data in (None, b'{"execution":'):
            if data is not None:
                (self.d / "actions.jsonl").write_bytes(data)
            row = self.results()
            self.assertEqual(row["sent_commands"], 1)
            self.assertIsNone(row["unsampled_commands"])
            archived = self.results(commands=1)
            self.assertEqual(archived["sent_commands"], 1)
            self.assertIsNone(archived["unsampled_commands"])
        self.log("actions")
        self.assertEqual(self.results()["unsampled_commands"], 1)
        self.log("native_hooks", self.terminal("one", 2))
        for samples in ((self.sample("one", 0), self.sample("one", 0)), (self.sample("one", 1),),
                        (self.sample("one", 0, "tracking"),), (self.sample("", 0),), ({},),
                        (dict(execution=dict(stage="before_command", job="one")),)):
            with self.subTest(samples=samples):
                self.log("actions", *samples)
                row = self.results()
                self.assertIsNone(row["sent_commands"])
                self.assertIsNone(row["unsampled_commands"])
        self.log("actions")
        self.log("native_hooks", dict(self.terminal("one", 1), event="other"))
        self.assertIsNone(self.results()["sent_commands"])

    def test_old_lite_final_is_recovered_without_rewriting_the_result(self):
        old = dict(jobs=0, false_completion=False, category="agent_done_without_success")
        for marker, expected in (("TASK_COMPLETE", True), ("TASK_UNCONFIRMED", False), ("OTHER", None)):
            self.log("actor", dict(type="final", text=marker + "\nPRIVATE"))
            public = self.results(**old)
            self.assertIs(public["completion_claimed"], expected)
            self.assertIs(public["false_completion"], expected)
            self.assertTrue(public["final_present"])
            self.assertEqual(public["category"], old["category"])
            self.assertEqual(trial.read(self.d / "result.json"), dict(self.report, **old))

        path = self.d / "actor.jsonl"
        for raw in (None, b'{"type":"final","text":"TASK_COMPLETE"}',
                    b'{"type":"final","text":"TASK_COMPLETE","truncated":true}\n'):
            if raw is None:
                path.unlink()
            else:
                path.write_bytes(raw)
            row = self.results(**old)
            self.assertTrue(row["partial_log"])
            for key in ("completion_claimed", "final_present", "false_completion"):
                self.assertIsNone(row[key])

    def test_show_only_the_exact_task_that_reached_the_operator(self):
        path = self.d / "task.txt"
        text = "Pick up a bottle with the left arm"
        digest = evidence96.instruction_hash(text)
        path.write_text(f"操作员任务：{text}\nPRIVATE", encoding="utf8")
        self.log("native_hooks")
        out = self.results(instructionSha256=digest)
        self.assertEqual(out["instruction"], text)
        self.assertEqual(out["instructionSha256"], digest)
        self.assertIsNone(self.results()["instruction"])
        path.write_text("操作员任务：Keep the bottle upright\nPRIVATE", encoding="utf8")
        self.assertIsNone(self.results(instructionSha256=digest)["instruction"])
        path.write_text("操作员任务：api_key=PRIVATE\n", encoding="utf8")
        self.assertIsNone(self.results(instructionSha256=evidence96.instruction_hash("api_key=PRIVATE"))["instruction"])

    def test_non_object_cell_results_are_valid_but_missing_results_are_partial(self):
        frame = "obs_" + "1" * 32
        parent = self.d / "perception-python" / frame
        parent.mkdir(parents=True)
        self.log("cells", dict(frame=frame, ok=True))
        self.log("native_hooks")
        (parent / "manifest.json").write_text("{}")
        for value in (None, [], [3], 1, "PRIVATE", False):
            (parent / "result.json").write_text(json.dumps(value))
            row = self.results(jobs=0)
            self.assertFalse(row["partial_log"])
            self.assertEqual(row["shared"]["waypoint_cells"], 0)
        (parent / "result.json").write_text("{")
        self.assertTrue(self.results(jobs=0)["partial_log"])
        (parent / "result.json").unlink()
        self.assertTrue(self.results(jobs=0)["partial_log"])

    def test_last_port_error_is_context_and_never_overrides_score_or_failure_counts(self):
        first = dict(event="job", job=dict(id="one", state="succeeded"))
        second = dict(event="job", job=dict(id="two", state="failed", message="Robot port request ended (PRIVATE)"))
        self.log("native_hooks", first, second)
        row = self.results(jobs=2, reason="horizon_done")
        self.assertTrue(row["last_job_port_ended"])
        self.assertEqual(row["failed_jobs"], 1)
        self.log("native_hooks", second, first)
        self.assertFalse(self.results(jobs=2)["last_job_port_ended"])
        self.log("native_hooks", first, first)
        row = self.results(jobs=2)
        self.assertIsNone(row["last_job_port_ended"])
        self.assertIsNone(row["failed_jobs"])
        self.assertTrue(row["partial_log"])

    def test_native_legacy_report_and_new_totals(self):
        records = []
        for i, status in enumerate(("succeeded", "failed", "stopped", None), 1):
            rid = f"lite-rcpt-{i}"
            params = {"program_id": "PRIVATE"} if i == 1 else {"waypoints": []}
            records.append(dict(event="predict", receipt=dict(
                id=rid, feasible=status is not None, params=params, issues=["PRIVATE"])))
            if status:
                records.append(dict(event="job", job=dict(
                    id=f"lite-job-{i}", receipt=rid, state=status, message="PRIVATE",
                    postcondition={"actual": "PRIVATE"}), commands=int(i == 1), ticks=4))
        self.log("native_hooks", *records)
        self.log("actions", *(dict(execution=dict(stage=stage, job="lite-job-1", command={"tcp": []}))
                              for stage in ("before_command", "tracking")))
        self.log("jobs", records[1])
        self.log("plans", records[0])
        summary = trial.motion_evidence(self.d, "universal")
        self.assertNotIn("PRIVATE", json.dumps(summary))
        for totals in ({"jobs": 3}, summary):
            row = self.results(**totals)
            self.assertEqual((row["plans"], row["rejected"], row["jobs"]), (4, 1, 3))
            self.assertEqual(row["job_states"], {"succeeded": 1, "failed": 1, "stopped": 1})
            self.assertEqual(row["failed_jobs"], 1)
            self.assertEqual((row["executed_jobs"], row["commands"]), (1, 1))
            self.assertEqual((row["program_predictions"], row["program_jobs"]), (1, 1))
            self.assertFalse(row["partial_log"])

    def test_bridge_keeps_own_logs_and_ignores_mirrored_native(self):
        self.report["engine"] = "bridge"
        self.log("plans", {"receipt": dict(id="r1", feasible=True, params={"program_id": "PRIVATE"})})
        self.log("jobs", {"job": dict(id="j1", state="stopped", receipt="r1", message="PRIVATE")})
        self.log("actions", {"execution": {"job": "j1", "stage": "before_command"}})
        self.log("native_hooks", {"event": "job", "job": {"state": "failed"}})
        totals = trial.evidence(self.d, [], "agent_done", False, True)
        row = self.results(**totals)
        self.assertEqual((row["jobs"], row["program_jobs"], row["failed_jobs"]), (1, 1, 0))
        self.assertEqual(row["job_states"], {"stopped": 1})
        self.assertFalse(row["partial_log"])

    def test_missing_or_unrecognized_terminal_never_means_zero_failures(self):
        row = self.results()
        self.assertIsNone(row["failed_jobs"])
        self.assertTrue(row["partial_log"])
        for state in (None, "PRIVATE", ["PRIVATE"]):
            if state is not None:
                self.log("native_hooks", {"event": "job", "job": {"state": state}})
            row = self.results(jobs=1)
            self.assertTrue(row["partial_log"])
            self.assertIsNone(row["failed_jobs"])
        self.log("native_hooks", {"event": "atomic", "skill": "PRIVATE"})
        self.assertIsNone(self.results(jobs=1, engine="universal_plus")["failed_jobs"])

    def test_arm_commands_are_distinct_from_gripper_commands_and_tracking(self):
        self.log("native_hooks")
        commands = [dict(joints=dict(fl_joint1=-1.2, L_joint1=-1.2), gripper={"R": "close"}),
                    dict(joints=dict(L_joint3=0, fr_joint2=-1.1, R_joint2=-1.1)),
                    dict(joints=dict(fr_joint7=1, fr_joint1=True, R_joint6="PRIVATE"))]
        self.log("actions", *(dict(execution=dict(stage="before_command", command=cmd)) for cmd in commands),
                 dict(execution=dict(stage="tracking", command=commands[1])))
        self.assertEqual(self.results(jobs=0)["command_parts"],
                         {"joints": 3, "L-arm": 2, "R-arm": 1, "R-close": 1})

    def test_rejection_only_and_lost_job(self):
        self.log("native_hooks", {"event": "predict", "receipt": {"id": "r", "feasible": False}})
        row = self.results(jobs=0)
        self.assertEqual((row["plans"], row["rejected"], row["failed_jobs"]), (1, 1, 0))
        self.assertFalse(row["partial_log"])
        self.log("actions", {"execution": {"job": "j", "stage": "before_command"}})
        live = telemetry.motion_stats(self.d, issues := set(), self.report, closed=False)
        self.assertFalse(issues)
        self.assertEqual(live["executed_jobs"], 1)
        row = self.results(jobs=0)
        self.assertTrue(row["partial_log"])
        self.assertIsNone(row["failed_jobs"])

    def test_truncated_job_and_safe_aggregate_fallback(self):
        self.log("native_hooks", {"event": "job", "job": {"id": "x", "state": "stopped"}})
        with (self.d / "native_hooks.jsonl").open("ab") as f:
            f.write(b'{"event":"job"')
        row = self.results(jobs=2)
        self.assertTrue(row["partial_log"])
        self.assertEqual(row["job_states"], {"stopped": 1})
        self.assertIsNone(row["failed_jobs"])
        row = self.results(engine="bridge", jobs=2, job_states={"failed": 2, "PRIVATE": "PRIVATE"})
        self.assertTrue(row["partial_log"])
        self.assertEqual(row["failed_jobs"], 2)
        self.assertEqual(row["job_states"], {"failed": 2})
