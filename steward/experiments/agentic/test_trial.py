"""Offline checks for engine dispatch, policy identity and the episode protocol."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import trial


class TestTrial(unittest.TestCase):
    def test_rsi_requires_bridge(self):
        for engine in ("universal_lite", "universal_plus", "unknown"):
            with patch.dict(os.environ, {"STEWARD_EGO_ENGINE": engine, "RSI_REV": "base"}, clear=True):
                with self.assertRaises(ValueError):
                    trial.engine_name()

    def test_shared_helpers_are_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            rev = work / "candidate"
            rev.mkdir()
            (rev / "guidance.txt").write_text("Use rsi_scale when appropriate.")
            (rev / "helpers.py").write_text("def rsi_scale(value): return value * 2")
            with patch.dict(os.environ, {"RSI_REV": str(rev)}, clear=True):
                controller = Mock(out_dir=work)
                no_call = {"source": "result = 'rsi_scale'"}
                self.assertIs(trial.Bridge.with_shared(controller, no_call, "helpers.py"), no_call)
                call = {"source": "result = rsi_scale(3)"}
                composed = trial.Bridge.with_shared(controller, call, "helpers.py")
                self.assertTrue(composed["source"].startswith("def rsi_scale("))
                self.assertNotIn("def ", call["source"])
                _, before = trial.policy()
                (rev / "helpers.py").write_text("def rsi_scale(value): return value * 3")
                _, after = trial.policy()
                self.assertNotEqual(before["policySha256"], after["policySha256"])
                self.assertEqual(before["sources"], after["sources"])

    def test_dispatch_and_independent_score(self):
        for engine in trial.PROMPTS:
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp:
                self.simulate(Path(tmp), engine, True)
        with tempfile.TemporaryDirectory() as tmp:
            self.simulate(Path(tmp), "bridge", False)

    def simulate(self, root, engine, passed):
        sam = root / "sam" / "0"
        sam.mkdir(parents=True)
        (sam / "services.toml").touch()

        def start(d, group, i, device, port):
            (d / "port").mkdir()
            trial.save(d / "selector.json", dict(body="test", task="fake", split="validation"))
            trial.save(d / "port/eval.json", dict(steps=0, success=False))
            return Mock()

        def launch(d, *args):
            trial.save(d / "port/eval.json", dict(steps=1, success=passed))
            for name, data in {
                "actor": [
                    {"type": "tool_call", "tool": "ego_predict"},
                    {"type": "final", "text": "TASK_COMPLETE"},
                ],
                "cells": [{"ok": True, "sam": True}],
                "npu_frames": [
                    {"card": 0, "group": "libero", "backend": "npu_tex", "device": "npu:0", "batch": 1}
                ],
            }.items():
                (d / (name + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in data))
            return Mock(**{"poll.return_value": 0}), Mock(), 1.0

        rt = Mock(objects={}, segmentation={}, last_error="", engine_name=engine)
        rt.control.return_value = {"engine": engine}
        rt.hooks.status.return_value = {"stats": {"on_estimate": 1, "on_motion": 1, "on_plan": 1}}
        rt.corrections.snapshot.return_value = {}
        rt.busy.return_value = rt.binding.busy.return_value = False
        with (
            patch.dict(os.environ, {"STEWARD_EGO_ENGINE": engine}, clear=True),
            patch.object(trial, "ROOT", root),
            patch.object(trial, "Bridge", return_value=rt) as bridge,
            patch.object(trial, "ThreadingHTTPServer"),
            patch.object(trial.socket, "socket"),
            patch.object(trial, "credential"),
            patch.object(trial, "start", start),
            patch.object(trial, "stop"),
            patch.object(trial, "ready", return_value={"embodiment": "test"}),
            patch.object(trial, "precheck"),
            patch.object(trial, "launch_agent", launch),
            patch.object(trial, "_classify_port_end", return_value="agent_done"),
            patch("steward.ego.segmenter.Segmenter.from_files"),
            patch("steward.cli._start_ego", return_value=(rt, Mock())) as native,
        ):
            report = trial.episode("libero", 1, 0, 18000, "fake")
        self.assertEqual(report["engine"], engine)
        self.assertEqual(report["success"], passed, report)
        self.assertEqual(report["false_completion"], not passed)
        self.assertEqual(bridge.called, engine == "bridge")
        self.assertEqual(native.called, engine != "bridge")


if __name__ == "__main__":
    unittest.main()
