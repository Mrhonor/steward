"""Synthetic functions only. No Steward runtime, model or task required."""

import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import research_trace as trace

NAME = "src/steward/ego/example.py"


class TestTrace(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.enterContext(patch.object(trace, "_ROOT", self.root))
        self.addCleanup(sys.settrace, sys.gettrace())
        self.addCleanup(threading.settrace, threading.gettrace())

    def load(self, old, new, name=NAME, config=None):
        if config is None:
            config = trace.build(self.root, {name: old}, {name: new})
        (self.root / "trace.json").write_text(json.dumps(config))
        trace.start()
        ns = {}
        exec(compile(new, str(self.root / name), "exec"), ns)
        return ns

    def test_execution_rule_must_change_the_decision(self):
        src = (Path(__file__).resolve().parents[2] / trace._EXECUTION).read_text(encoding="utf8")
        new = src.rsplit("return False", 1)[0] + "return distance_mm > 30 or angle_deg > 15\n"
        rule = self.load(src, new, trace._EXECUTION)["report"]
        key = trace._EXECUTION + "@report"
        self.assertFalse(rule(10., 0., False, False))
        self.assertEqual(trace.hits(), {key + "[evaluated]": 1})
        self.assertTrue(rule(50., 0., False, False))
        self.assertEqual(trace.hits(), {key + "[evaluated]": 2, key: 1})

    def test_budget_threshold_counts_only_actual_display_changes(self):
        src = (Path(__file__).resolve().parents[2] / trace._EXECUTION).read_text(encoding="utf8")
        head, rest = src.split("def report_budget(")
        new = head + "def report_budget(" + rest.replace(
            "return False", "return remaining_steps*5 <= horizon_steps or remaining_seconds <= 120", 1)
        rule = self.load(src, new, trace._EXECUTION)["report_budget"]
        key = trace._EXECUTION + "@report_budget"
        self.assertFalse(rule(121,600,121))
        self.assertTrue(rule(120,600,121))
        self.assertTrue(rule(121,600,120))
        self.assertEqual(trace.hits(), {key + "[evaluated]": 3, key: 2})

    def test_predicate_compares_squared_millimetres_with_python_semantics(self):
        src = (Path(__file__).resolve().parents[2] / trace._EXECUTION).read_text(encoding="utf8")
        old = src.rsplit("return False", 1)[0] + "return distance_mm * distance_mm > 900\n"
        rule = self.load(old, src, trace._EXECUTION)["report"]
        key = trace._EXECUTION + "@report"
        self.assertFalse(rule(1200., 0., False, False))
        self.assertEqual(trace.hits(), {key + "[evaluated]": 1, key: 1})

    def test_conditional_repeated_calls_from_other_threads(self):
        source = """class Reader:
    def measure(self, active):
        if active:
            return 2
        return 0
"""
        r = self.load(source, source.replace("return 2", "return 3"))["Reader"]()
        self.assertEqual(r.measure(False), 0)
        self.assertEqual(trace.hits(), {})
        self.assertEqual(r.measure(True), 3)
        t = threading.Thread(target=r.measure, args=(True,))
        t.start()
        t.join()
        self.assertEqual(trace.hits(), {NAME + "@Reader.measure": 2})

    def test_one_line_branch_utf8_and_unused_operand(self):
        source = "def choose(x):\n    if x: return '书'\n    return '灯'\n"
        f = self.load(source, source.replace("书", "桌"))["choose"]
        self.assertEqual(f(False), "灯")
        self.assertEqual(trace.hits(), {})
        self.assertEqual(f(True), "桌")
        self.assertEqual(trace.hits(), {NAME + "@choose": 1})

    def test_import_format_signature_and_unknown_files_do_not_count(self):
        old = "import json\ndef f(x):\n    return x + 1\n"
        new = "import os\ndef f(x: int):\n    'doc'\n    import sys\n    return x+1  # text\n"
        self.assertEqual(trace.build(self.root, {NAME: old}, {NAME: new, "scratch/test.py": new}), {})

    def test_weak_deletion_not_claimed_as_strong_hit(self):
        source = "def f(x):\n    x = x + 3\n    return x\n\ndef gone():\n    return 1\n"
        ns = self.load(source, "def f(x):\n    return x\n")
        self.assertFalse(trace.hits())
        ns["f"](3)
        self.assertEqual(trace.hits(), {NAME + "@f[deletion]": 1})

    def test_config_requires_actual_consumer_invocation(self):
        source = "class Segmenter:\n    def segment(self):\n        return True\n"
        config = trace.build(self.root, {trace._SEG: "x=1"}, {trace._SEG: "x=2"})
        s = self.load(source, source, trace._CONSUMER, config)["Segmenter"]()
        self.assertFalse(trace.hits())
        s.segment()
        self.assertEqual(trace.hits(), {trace._SEG + "@Segmenter.segment[usage]": 1})

    def test_new_sibling_module_and_removal(self):
        source = "import os\ndef new_filter(x):\n    return x + 2\n"
        self.assertEqual(trace.build(self.root, {NAME: source}, {}), {})
        cfg = trace.build(self.root, {}, {NAME: source})
        f = self.load(None, source, config=cfg)["new_filter"]
        self.assertFalse(trace.hits())
        self.assertEqual(f(2), 4)
        self.assertEqual(trace.hits(), {NAME + "@new_filter": 1})

    def test_fallback_to_frozen_file_and_nested_function(self):
        source = "def outer():\n    def f():\n        return 7\n    return f\n"
        path = self.root / NAME
        path.parent.mkdir(parents=True)
        path.write_text(source)
        cfg = trace.build(self.root, {NAME: source.replace("7", "8")}, {})
        f = self.load(None, source, config=cfg)["outer"]()
        self.assertFalse(trace.hits())
        self.assertEqual(f(), 7)
        self.assertEqual(trace.hits(), {NAME + "@outer.f": 1})


if __name__ == "__main__":
    unittest.main()
