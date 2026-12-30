"""Universal RSI public control selection and CLI preflight, without an accelerator or network."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import campaign96
import experiment96 as exp
import replay96
import trial
from steward_rsi.evolution import memory_spec


class UniversalRsiTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, RSI_CONTROL_VOTES="3", RSI_WORLD_ICL="off"))
        self.enterContext(patch.object(exp, "STATE", self.root))
        self.enterContext(patch.object(exp, "note"))
        self.key = next(iter(exp.panel))
        self.tag = exp.basename("base", self.key)
        self.policy = {"helpers": "", "guards": "", "guidance": ""}
        self.rows = [dict(state="finished", tag=self.tag + suffix, g=self.key[0], i=self.key[1],
                          policy_revision="base", policySha256=exp.policysha(self.policy), limit=50,
                          instructionSha256="a"*64, caseSha256=exp.sha(exp.panel[self.key]), actual_seed=77,
                          protocol_ok=True, sources="same", npu_frames=3, success=ok, official_success=ok)
                     for suffix, ok in [("", False), ("-try2", True), ("-try3", True)]]

    def collect(self, rows):
        with patch.object(exp, "latest", return_value={"worker": dict(runs=rows, pending=[])}):
            return exp.collect(1, {"base": self.policy}, [self.key], "test")["base"][self.key]

    def test_selects_first_agreeing_real_run_in_slot_order_and_freezes_votes(self):
        self.assertIs(self.collect(self.rows[::-1]), self.rows[1])
        self.assertIs(self.collect(self.rows), self.rows[1])
        self.rows[0].update(success=True, official_success=True)
        with self.assertRaisesRegex(ValueError, "Frozen"):
            self.collect(self.rows)

    def test_invalid_is_replaced_but_a_scored_failure_counts(self):
        replacement = dict(self.rows[2], tag=self.tag + "-repeat", success=False, official_success=False)
        self.rows[2].update(state="invalid", alive=False, invalid=True)
        self.assertIs(self.collect([replacement, *self.rows]), self.rows[0])

    def test_missing_votes_submit_only_the_remaining_slots(self):
        first = dict(runs=self.rows[:1], pending=[self.rows[1]["tag"]])
        complete = dict(runs=self.rows, pending=[])
        with patch.object(exp, "latest", side_effect=[{"w": first}, {"w": complete}]), \
                patch.object(exp.time, "sleep"), patch.object(exp, "call") as submit:
            exp.collect(1, {"base": self.policy}, [self.key], "test")
        submit.assert_called_once()
        self.assertEqual([j["tag"] for j in submit.call_args.kwargs["jobs"]], [self.rows[2]["tag"]])

    def test_failed_checks_do_not_become_votes(self):
        for field, value in (("sources", "other"), ("actual_seed", 99), ("official_success", False),
                             ("promptSha256", "different"), ("world_icl", "other")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.collect([*self.rows[:2], dict(self.rows[2], **{field: value})])
        with patch.dict(os.environ, RSI_WORLD_ICL="v0"), self.assertRaisesRegex(ValueError, "libraries"):
            self.collect(self.rows)

    def test_single_control_compatibility_and_private_audit(self):
        with patch.dict(os.environ, RSI_CONTROL_VOTES="1"):
            self.assertIs(self.collect(self.rows), self.rows[0])
        private = dict(self.rows[0], tag="h-" + self.tag)
        with patch.object(exp, "controls_private", return_value=exp.panel), \
                patch.object(exp, "latest", return_value={"worker": dict(runs=[private], pending=[])}):
            self.assertIs(exp.collect(1, {"base": self.policy}, [self.key], "test", private=True)
                          ["base"][self.key], private)
        self.assertFalse((self.root / "control-votes").exists())

    def test_explorer_memory_is_logged_without_changing_the_template_digest(self):
        version = dict(bidirectional=True)
        with patch.dict(os.environ, STEWARD_EGO_ENGINE="universal"):
            instruction = "pick and place the bowl"
            before, template, _ = trial.explorer_launch(instruction, "", version)
            evidence = {}
            with patch.dict(os.environ, RSI_WORLD_ICL="v0"):
                version.update(benchmark="libero", sources={"world_icl": memory_spec()})
                prompt, after, _ = trial.explorer_launch(instruction, "", version, record=evidence)
                self.assertEqual(template, after)
                self.assertTrue(prompt.startswith(before + "\n\n"))
                self.assertTrue(evidence["cards"])
            with self.assertRaisesRegex(ValueError, "changed"):
                trial.explorer_launch(instruction, "", version)

    def test_replay_rejects_nonpublic_cases_before_rpc(self):
        with patch.object(replay96, "call") as rpc:
            for tag in ("h-" + self.tag, "b-libero-99999999", "../" + self.tag):
                with self.assertRaises(ValueError):
                    replay96.replay(tag, [1])
            rpc.assert_not_called()
            replay96.replay(self.tag, [1, 2])
            rpc.assert_called_once_with(exp.host(self.key), "replay_cell", tag=self.tag, frames=[1, 2])

    def test_all_profiles_preflight_in_a_clean_interpreter_without_writing_state(self):
        source = Path(__file__).resolve().parents[2]
        state = self.root / "campaign"
        for profile in ("bridge", "lite", "research"):
            with self.subTest(profile=profile):
                cmd = [sys.executable, "-B", "-m", "steward_rsi", "evolve", "--repo-root", str(source.parent),
                       "--dry-run", "--profile", profile, "--state-dir", str(state), "--memory", "v0"]
                proc = subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=str(source / "rsi/src")),
                                      capture_output=True, timeout=30)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                plan = json.loads(proc.stdout)
                self.assertEqual(plan["public_tasks"], 48)
                self.assertEqual(plan["protocol"]["engine"], "bridge" if profile == "bridge" else "universal")
                self.assertEqual(plan["protocol"].get("research", False), profile == "research")
                self.assertFalse(state.exists())

    def test_retired_engine_names_do_not_start_a_campaign(self):
        for engine in ("universal_lite", "universal_plus", "direct_macro"):
            with patch.dict(os.environ, STEWARD_EGO_ENGINE=engine), self.assertRaisesRegex(ValueError, "Choose"):
                campaign96.protocol_spec(3)

    def test_resume_rejects_modified_vote_count(self):
        with patch.object(campaign96, "STATE", self.root):
            spec = campaign96.protocol_spec(3)
            (self.root / "protocol.json").write_text(json.dumps(spec))
            with patch.dict(os.environ, RSI_CONTROL_VOTES="1"), self.assertRaisesRegex(RuntimeError, "Changed"):
                campaign96.preflight()
