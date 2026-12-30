"""Offline controller budget checks with a synthetic public task and no worker calls."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import campaign96 as controller


class RoundLimit(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, STEWARD_EGO_ENGINE="bridge"))
        os.environ.pop("RSI_ROUND_LIMIT", None)
        self.manifest = self.root / "protocol.json"
        panel = {("libero", 1234): dict(success=False)}
        self.enterContext(patch.multiple(
            controller, STATE=self.root, base={}, panel=panel,
            path=lambda n, kind: self.root / f"r{n:02d}-{kind}.json",
            policysha=lambda _: "frozen", endpoint=lambda _: None, note=lambda *args: None,
            controls_private=lambda: self.fail("No terminal tasks in a budget test"),
        ))
        self.discovery = self.enterContext(patch.object(controller, "discovery", return_value=panel))
        self.worker = self.enterContext(patch.object(controller, "call"))
        self.run_round = self.enterContext(patch.object(controller, "decision", side_effect=self.draft))

    @staticmethod
    def draft(n, history, baseline):
        return dict(round=n, stage="draft", outcome="synthetic")

    def test_limits_and_terminal_stop(self):
        for value in ("1", "2", "15", "30", "99"):
            with self.subTest(value=value):
                os.environ["RSI_ROUND_LIMIT"] = value
                self.assertEqual(controller.round_limit(), int(value))
        self.run_round.side_effect = None
        self.run_round.return_value = dict(round=1, stage="candidate", outcome="done", closed=True)
        controller.campaign()
        self.assertEqual(controller.load(self.manifest)["round_limit"], 99)
        self.assertEqual(self.run_round.call_count, 1)

    def test_invalid_values_fail_before_dispatch_or_protocol_write(self):
        for value in ("", "0", "-1", "01", "100", "３", " 4", "3.0", "1e1", "true", "9\n"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "RSI_ROUND_LIMIT"):
                os.environ["RSI_ROUND_LIMIT"] = value
                controller.campaign()
        self.assertFalse(self.manifest.exists())
        self.discovery.assert_not_called()
        self.worker.assert_not_called()

    def test_resume_without_variable_uses_pinned_budget_and_existing_decisions(self):
        os.environ["RSI_ROUND_LIMIT"] = "2"
        self.run_round.side_effect = [self.draft(1, [], {}), InterruptedError()]
        with self.assertRaises(InterruptedError):
            controller.campaign()
        before = self.manifest.read_bytes()
        self.assertEqual(controller.load(self.manifest)["round_limit"], 2)
        self.run_round.reset_mock()
        self.run_round.side_effect = self.draft
        os.environ["RSI_ROUND_LIMIT"] = "3"
        with self.assertRaisesRegex(ValueError, "frozen protocol"):
            controller.campaign()
        self.run_round.assert_not_called()
        del os.environ["RSI_ROUND_LIMIT"]
        controller.campaign()
        self.assertEqual([call.args[0] for call in self.run_round.call_args_list], [2])
        os.environ["RSI_ROUND_LIMIT"] = "2"
        self.assertEqual(controller.round_limit(), 2)
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_legacy_campaign_keeps_default_and_existing_continuation(self):
        controller.campaign()
        self.assertEqual(self.run_round.call_count, 3)
        self.assertNotIn("round_limit", controller.load(self.manifest))
        before = self.manifest.read_bytes()
        os.environ["RSI_ROUND_LIMIT"] = "3"
        with self.assertRaisesRegex(ValueError, "frozen protocol"):
            controller.campaign()
        del os.environ["RSI_ROUND_LIMIT"]
        controller.save(self.root / "r03-input.json", {})
        controller.save(self.root / "continuation.json", dict(
            resume_round=3, additional_rounds=2, baseline="frozen"))
        controller.campaign()
        self.assertEqual(self.run_round.call_count, 5)
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_no_continuation_before_or_after_pinning(self):
        os.environ["RSI_ROUND_LIMIT"] = "1"
        continuation = self.root / "continuation.json"
        controller.save(continuation, {})
        with self.assertRaisesRegex(ValueError, "continuation"):
            controller.campaign()
        self.assertFalse(self.manifest.exists())
        continuation.unlink()
        controller.campaign()
        self.assertEqual(self.run_round.call_count, 1)
        del os.environ["RSI_ROUND_LIMIT"]
        controller.save(continuation, {})
        with self.assertRaisesRegex(ValueError, "continuation"):
            controller.campaign()

    def test_corrupt_frozen_budget_fails_closed(self):
        for value in (None, False, True, 1.0, 0, "4", 100):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "protocol.json"):
                controller.save(self.manifest, dict(round_limit=value))
                controller.campaign()
        self.discovery.assert_not_called()
