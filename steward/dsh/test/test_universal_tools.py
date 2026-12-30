"""Offline cases for the Universal request verifier. No model, simulator, or installed harness required."""

import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_universal_tools as check


def tools(explicit=True, locate=False):
    names = check.NATIVE | (check.ATOMIC if explicit else set()) | ({"ego_locate"} if locate else set())
    return [dict(name=name, description="Offline fixture", input_schema={"type": "object"}) for name in sorted(names)]


class UniversalRequestTests(unittest.TestCase):
    def test_experiment_and_formal_profiles_have_the_same_reviewed_definitions(self):
        # Importing the experiment launcher here would require the simulator's Python dependencies.
        path = check.DSH.parent / "experiments/agentic/check_request.py"
        snapshots = next(
            ast.literal_eval(line.value) for line in ast.parse(path.read_bytes()).body
            if isinstance(line, ast.Assign) and isinstance(line.targets[0], ast.Name) and line.targets[0].id == "SNAPSHOTS"
        )
        for explicit in (False, True):
            self.assertEqual(snapshots["universal", explicit], (len(tools(explicit)), check.EXPECTED[explicit, False]))

    def test_missing_robot_tools_are_identified_even_with_an_unexpected_replacement(self):
        for name in ["ego_run_python", "ego_plugin_install", "ego_predict", "ego_base_delta", "ego_locate"]:
            with self.subTest(name=name):
                actual = tools(locate=True)
                next(t for t in actual if t["name"] == name)["name"] = "run_code"
                with self.assertRaisesRegex(ValueError, name):
                    check.summarize(actual, True, True)

    def test_capabilities_are_not_interchangeable(self):
        for explicit, locate in check.EXPECTED:
            with self.subTest(explicit=explicit, locate=locate):
                with self.assertRaisesRegex(ValueError, "ego_locate"):
                    check.summarize(tools(explicit, not locate), explicit, locate)
                with self.assertRaisesRegex(ValueError, "ego_gripper"):
                    check.summarize(tools(not explicit, locate), explicit, locate)

    def test_full_report_is_utf8_even_with_a_different_terminal_encoding(self):
        baseline = tools()
        baseline[0]["description"] = "转动 ±π/2"
        digest = hashlib.sha256(check.canonical(baseline).encode()).hexdigest()
        argv = ["check", "--profile-dir", ".", "--explicit", "--definitions"]
        with (patch.dict(check.EXPECTED, {(True, False): digest}),
              patch.object(check, "capture", return_value=baseline),
              patch.object(sys, "argv", argv),
              patch.object(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="ascii")) as output):
            check.main()
            raw = output.buffer.getvalue().decode("utf8")
        self.assertEqual(json.loads(raw)["definitions"], baseline)

    def test_only_ordered_definitions_contribute_to_a_report(self):
        baseline = tools()
        digest = hashlib.sha256(check.canonical(baseline).encode()).hexdigest()
        with patch.dict(check.EXPECTED, {(True, False): digest}):
            reordered = [dict(reversed(list(tool.items()))) for tool in baseline]
            report = check.summarize(reordered, True, False)
            self.assertEqual((report["count"], report["sha256"]), (32, digest))
            self.assertNotIn("definitions", report)
            self.assertEqual(check.summarize(baseline, True, False, True)["definitions"], baseline)
            for key, value in [("description", "changed"), ("input_schema", {"type": "string"})]:
                changed = copy.deepcopy(baseline)
                changed[0][key] = value
                with self.assertRaisesRegex(ValueError, "definitions"):
                    check.summarize(changed, True, False)
            with self.assertRaisesRegex(ValueError, "order"):
                check.summarize(baseline[::-1], True, False)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                check.summarize([*baseline, baseline[0]], True, False)
            with self.assertRaisesRegex(ValueError, "format"):
                check.summarize({"tools": baseline, "messages": ["private"]}, True, False)


if __name__ == "__main__":
    unittest.main()
