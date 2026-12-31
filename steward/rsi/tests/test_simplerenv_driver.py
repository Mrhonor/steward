"""Offline Google Robot selection, budget and terminal verdict tests."""

import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from steward_rsi import bench_driver as driver, bench_score


BODY = "simplerenv-google-robot"


def report(steps=0, **overrides):
    return {
        "key": "coke_h", "idx": 0, "env_name": "GraspSingleOpenedCokeCanInScene-v0",
        "body": BODY, "robot": "google_robot_static", "lang": "pick up the can",
        "control_hz": 3, "max_steps": 80, "renderer": "native", "step_count": "all",
        "official_comparable": True, "steps": steps, "sim_steps": steps, "final": False,
        **overrides,
    }


class SimplerEnvDriverTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"

    def config(self, **overrides):
        return driver.DriverConfig(**{
            "bench": "simplerenv", "task": "coke_h", "seed": 0, "body_override": BODY,
            "port": 20961, "repo_root": self.root, "out_dir": self.out, "dsh_bin": "dsh",
            "port_env": {"STEWARD_BENCH_RENDERER": "native", "SX_STEP_COUNT": "all"}, **overrides,
        })

    def test_only_explicit_google_profile_selects_the_official_grid(self):
        for changes in (dict(body_override=""), dict(bench="simplerenv_widowx"), dict(bench="robotwin"),
                        dict(body_override="simplerenv-widowx"), dict(baseline_params={})):
            self.assertFalse(self.config(**changes)._google_80)
        for key, count in (("coke_h", 100), ("coke_s", 100), ("coke_v", 100), ("move_near", 240)):
            for idx in range(count):
                cfg = self.config(task=key, seed=idx)
                rec = report(key=key, idx=idx)
                if key == "move_near":
                    rec["env_name"] = "MoveNearGoogleBakedTexInScene-v0"
                self.assertEqual(driver._google_report(cfg, rec, "initial")["horizon_steps"], 80)
            for idx in (count, -1, False, 0.0):
                with self.assertRaises(ValueError):
                    self.config(task=key, seed=idx)
        with self.assertRaises(ValueError):
            self.config(task="unknown")

    def test_initial_and_terminal_reports_must_match_the_requested_episode(self):
        cfg = self.config()
        for phase, rec in (("initial", report()), ("final", report(80, final=True, success=True))):
            for k, bad in dict(key="coke_v", idx=1, body="simplerenv-widowx", env_name="wrong", robot="widowx",
                               renderer="npu_tex", step_count="motion", control_hz=5, max_steps=60,
                               official_comparable=1, steps=True, sim_steps=12, final=1, infra_error=True).items():
                with self.subTest(phase=phase, key=k), self.assertRaises(ValueError):
                    driver._google_report(cfg, {**rec, k: bad}, phase)
        for rec in (report(1), report(lang="  "), report(idx=False), report(final=True, success=True)):
            with self.assertRaises(ValueError):
                driver._google_report(cfg, rec, "initial")
        for rec in (report(10), report(80), report(80, final=True), report(80, final=True, success=1),
                    report(81, final=True, success=True), report(-1, final=True, success=False)):
            with self.assertRaises(ValueError):
                driver._google_report(cfg, rec, "final")

    def episode(self, final, *, initial=None, running=None, body=BODY, dsh_rc=0, timed_out=False):
        cfg = self.config(wall_s=0.25 if timed_out else 1800)
        port, ego, dsh = Mock(), Mock(), Mock()
        for group in (port, ego, dsh):
            group.spawn.return_value.poll.return_value = None
            group.spawn.return_value.returncode = 0
        dsh.spawn.return_value.poll.return_value = dsh_rc
        path = self.out / "eval.json"

        def write(rec):
            path.write_text(json.dumps(rec), encoding="utf-8")

        def start_port(*args, **kwargs):
            write(initial or report())
            return port.spawn.return_value

        port.spawn.side_effect = start_port
        port.cleanup.side_effect = lambda **kw: write(final)
        dsh.spawn.return_value.stdin.close.side_effect = lambda: write(running or report(14))
        with (patch.object(driver, "_ManagedGroup", side_effect=[port, ego, dsh]),
              patch.object(driver, "_wait_http", return_value={"embodiment": body}),
              patch.object(driver, "_episode_memory", return_value=("", None, ())),
              patch.object(driver, "_http_json"),
              patch.object(driver, "_prepare_dsh_home", return_value=self.out / "home"),
              patch.object(driver, "build_robot_prompt", return_value="pick up the can"),
              patch.object(driver.time, "monotonic", side_effect=itertools.count())):
            rc = driver._run_port_episode(cfg)
        ev = json.loads(path.read_bytes())
        dr = json.loads((self.out / "driver.json").read_bytes())
        self.assertEqual(ev["endReason"], dr["endReason"])
        self.assertEqual(bool(rc), dr["infraError"])
        self.assertEqual(bench_score.score_benchmark_episode(self.out)["valid"], rc == 0)
        if ev["endReason"] == "port_startup_failed":
            ego.spawn.assert_not_called()
        return rc, ev

    def test_wrong_port_is_rejected_before_ego_starts(self):
        rc, ev = self.episode(report(80, final=True, success=True), body="simplerenv-widowx")
        self.assertEqual((rc, ev["endReason"], ev["success"]), (1, "port_startup_failed", False))

    def test_non_fresh_start_is_rejected_before_ego_starts(self):
        rc, ev = self.episode(report(80, final=True, success=True), initial=report(1))
        self.assertEqual((rc, ev["endReason"], ev["success"]), (1, "port_startup_failed", False))

    def test_early_signal_snapshot_is_auditable_but_does_not_win(self):
        rc, ev = self.episode(report(14, final=True, success=True))
        self.assertEqual((rc, ev["endReason"]), (0, "agent_done"))
        self.assertEqual((ev["port_snapshot"], ev["end_at_80"], ev["success"]), (True, False, False))
        budget = json.loads((self.out / "public-budget.json").read_bytes())
        self.assertEqual((budget["physicsSteps"], budget["horizonSteps"]), (14, 80))
        self.assertNotIn("port_snapshot", budget)

    def test_final_step_success(self):
        end = report(80, final=True, success=True)
        rc, ev = self.episode(end, running=end)
        self.assertEqual((rc, ev["endReason"], ev["horizon_steps"]), (0, "success", 80))
        self.assertEqual((ev["port_snapshot"], ev["end_at_80"], ev["success"]), (True, True, True))

    def test_final_step_miss_ends_without_waiting_for_the_controller(self):
        end = report(80, final=True, success=False)
        rc, ev = self.episode(end, running=end, dsh_rc=None)
        self.assertEqual((rc, ev["endReason"], ev["success"]), (0, "horizon_done", False))

    def test_timeout_precedes_late_success(self):
        rc, ev = self.episode(report(80, final=True, success=True), dsh_rc=None, timed_out=True)
        self.assertEqual((rc, ev["endReason"], ev["port_snapshot"], ev["success"]), (0, "timeout", True, False))

    def test_controller_exit_cannot_override_the_deadline(self):
        end = report(80, final=True, success=True)
        rc, ev = self.episode(end, running=end, dsh_rc=0, timed_out=True)
        self.assertEqual((rc, ev["endReason"], ev["success"]), (0, "timeout", False))

    def test_crash_at_the_endpoint_invalidates_the_episode(self):
        end = report(80, final=True, success=True)
        rc, ev = self.episode(end, running=end, dsh_rc=1)
        self.assertEqual((rc, ev["endReason"], ev["port_snapshot"], ev["success"]), (1, "dsh_crash", True, False))

    def test_changed_selector_after_cleanup_cannot_pass(self):
        rc, ev = self.episode(report(80, final=True, success=True, idx=1), running=report(80, final=True, success=True))
        self.assertEqual((rc, ev["endReason"], ev["success"]), (1, "worker_error", False))

    def test_missing_terminal_record_invalidates_the_episode(self):
        rc, ev = self.episode(report(14))
        self.assertEqual((rc, ev["endReason"], ev["success"]), (1, "worker_error", False))

    def test_intermediate_mismatch_cannot_be_repaired_by_final_record(self):
        rc, ev = self.episode(report(80, final=True, success=True), running=report(10, sim_steps=12))
        self.assertEqual((rc, ev["endReason"], ev["success"]), (1, "worker_error", False))
