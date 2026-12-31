"""Exercise the public Universal RSI CLI without hardware, accounts or network access."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from steward_rsi import evolution
from steward_rsi.__main__ import main


class EvolutionTest(unittest.TestCase):
    def invoke(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            status = main(args)
        return status, out.getvalue()

    def test_worker_settings_are_explicit_and_never_serialize_ambient_credentials(self):
        with patch.dict(os.environ, {"RSI_EVOLVER_KEY_FILE": "private", "RSI_NATIVE_CORE": "1"}):
            code, out = self.invoke("evolve", "--worker-env", "--profile", "bridge")
        self.assertEqual(code, 0)
        self.assertIn("export RSI_NATIVE_CORE=0\n", out)
        self.assertIn("export STEWARD_EGO_ENGINE=bridge\n", out)
        self.assertNotIn("private", out)

    def test_universal_profiles_have_distinct_policy_access_and_historical_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for profile in ("lite", "research"):
                env = evolution.worker_settings(profile, 3, "off")
                self.assertEqual(env["STEWARD_EGO_ENGINE"], "universal")
                self.assertEqual(env["RSI_LITE_BIDIRECTIONAL"], "1")
                self.assertEqual(env["RSI_NATIVE_CORE"], "1" if profile == "research" else "0")
                for engine in ("universal", "universal_lite"):
                    protocol = dict(engine=engine, research=env["RSI_RESEARCH"] == "1")
                    (root / "protocol.json").write_text(json.dumps(protocol))
                    self.assertEqual(evolution.report(root)["profile"], profile)

    def test_native_requires_research_and_explicit_budget(self):
        for args in (("--profile", "lite", "--backend", "native"), ("--rounds", "100"), ("--rounds", "0")):
            with patch.object(evolution.subprocess, "run") as run:
                self.assertEqual(self.invoke("evolve", "--state-dir", "unused", *args)[0], 1)
                run.assert_not_called()

    def test_fresh_runtime_clears_an_inherited_revision_and_baseline(self):
        with patch.dict(os.environ, RSI_CASE="private", RSI_BASELINE="old", RSI_REV="stale"), \
                patch.object(evolution.subprocess, "run") as run:
            run.return_value.returncode = 12
            status, _ = self.invoke("evolve", "--state-dir", "unused", "--dry-run", "--profile", "research")
        self.assertEqual(status, 12)
        env = run.call_args.kwargs["env"]
        self.assertFalse({"RSI_REV", "RSI_CASE", "RSI_BASELINE"}.intersection(env))
        self.assertEqual(env["STEWARD_EGO_ENGINE"], "universal")
        self.assertEqual(env["RSI_NATIVE_CORE"], "1")
        self.assertEqual(env["RSI_CONTROL_VOTES"], "3")
        self.assertIn("--dry-run", run.call_args.args[0])

    def test_memory_uses_real_cards_and_detects_a_changed_library(self):
        with patch.dict(os.environ, RSI_WORLD_ICL="v0"):
            pinned = evolution.memory_spec()
            text, evidence = evolution.memory_context("libero", "pick and place the bowl", pinned)
            self.assertTrue(text)
            self.assertTrue(evidence["cards"])
            with patch.object(evolution, "BUNDLED_LIBRARY", Path(evolution.__file__)):
                with self.assertRaisesRegex(ValueError, "changed"):
                    evolution.memory_context("libero", "pick and place the bowl", pinned)

    def test_report_does_not_confuse_confirmation_with_first_pass_or_leak_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "protocol.json").write_text('{"control_votes":3}')
            (root / "baseline.json").write_text('{"passed":5,"count":10,"scores":"PRIVATE"}')
            transfer = dict(count=10, parent=5, candidate=4, repeated=["PRIVATE"], repeated_losses=[],
                            stable_net=1, net_gain=-1)
            decision = dict(promoted=True, candidate="PRIVATE", audit="PRIVATE", transfer=transfer,
                            promotion_route="performance")
            file = root / "r02-decision.json"
            file.write_text(json.dumps(decision))
            status, text = self.invoke("report", directory)
            self.assertEqual(status, 0)
            self.assertNotIn("PRIVATE", text)
            row = json.loads(text)["rounds"][0]
            self.assertEqual((row["first_net"], row["stable_net"]), (-1, 1))
            self.assertEqual((row["route"], row["candidate_rate"]), ("performance", .4))
            transfer["stable_net"] = 2
            file.write_text(json.dumps(decision))
            self.assertEqual(self.invoke("report", directory)[0], 1)

    def test_private_or_invalid_replay_never_starts_a_worker(self):
        with patch.object(evolution.subprocess, "run") as run:
            for tag in ("h-b-libero-1", "../b-libero-1", "unknown"):
                self.assertEqual(self.invoke("replay", tag, "1")[0], 1)
            self.assertEqual(self.invoke("replay", "b-libero-1", "0")[0], 1)
            run.assert_not_called()
