"""The public ARM breakdown requires all stages, and missing counts leave the verdict intact."""

from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import gate_stats
import jobs
import worker


OUTPUT = b"""MuJoCo EGL rendering passed
8 passed in 10.34s
============================== 1 passed in 0.10s ===============================
138 passed, 412 deselected in 412.47s (0:06:52)
330 passed in 65.77s (0:01:05)
13 passed in 0.49s
"""
COUNTS = {"usd": 8, "sam": 1, "core": 138, "toy": 330, "texture": 13}
SUMMARY = "490 passed | USD 8 | SAM 1 | Core 138 | Toy 330 | Texture 13 | EGL OK"
FALLBACK = "Steward core, USD, toy, live SAM and texture checks passed"


class GateStatsTests(unittest.TestCase):
    def test_quiet_and_centered_pytest_results_in_run_order(self):
        self.assertEqual(gate_stats.parse(OUTPUT), COUNTS)
        self.assertEqual(gate_stats.summary(COUNTS), SUMMARY)
        changed = OUTPUT.replace(b"330 passed", b"334 passed, 2 warnings")
        counts = gate_stats.parse(changed.replace(b"\n", b"\r\n"))
        self.assertEqual(counts, dict(COUNTS, toy=334))
        self.assertEqual(gate_stats.summary(counts), SUMMARY.replace("490", "494").replace("330", "334"))

    def test_partial_or_ambiguous_output_does_not_invent_results(self):
        lines = OUTPUT.splitlines(keepends=True)
        for i in range(len(lines)):
            with self.subTest(omitted=i):
                self.assertEqual(gate_stats.parse(b"".join(lines[:i] + lines[i+1:])), {})
        for data in (lines[0] + OUTPUT, lines[1] + OUTPUT, OUTPUT + lines[-1],
                     OUTPUT.replace(lines[2], b"1 passed in 0.10s\n"),
                     OUTPUT.replace(lines[1], lines[2]),
                     OUTPUT.replace(b"8 passed", b"8 passed, 1 failed"),
                     OUTPUT.replace(b"13 passed", b"0 passed"),
                     OUTPUT.replace(b"13 passed", b"1" * 5000 + b" passed"),
                     OUTPUT.replace(b"0.49s", b"0.49s private output")):
            self.assertEqual(gate_stats.parse(data), {})

    def test_invalid_stored_counts_use_the_original_success_summary(self):
        for counts in (None, {}, dict(COUNTS, usd=True), dict(COUNTS, core="private"),
                       dict(COUNTS, toy=-1), dict(COUNTS, texture=1_000_000), dict(COUNTS, extra=1)):
            self.assertEqual(gate_stats.summary(counts), FALLBACK)
        self.assertLessEqual(len(gate_stats.summary(dict.fromkeys(COUNTS, 999_999))), 140)


class WorkerStatsTests(unittest.TestCase):
    def execute(self, code, output):
        row = dict(id="a" * 64, sha="b" * 40, created=time.time())
        with TemporaryDirectory() as folder, patch.object(worker, "WORK", Path(folder)), \
                patch.object(worker, "download", return_value=Path(folder) / "source.tar.gz"), \
                patch.object(worker.sam, "fetch", side_effect=lambda p: p.write_bytes(b"{}")), \
                patch.object(worker, "docker", side_effect=[b"", code, output, b""]):
            result = worker.execute(row)
            self.assertEqual((Path(folder) / (row["id"] + ".log")).read_bytes(), output + b"\n")
            return result

    @patch.object(jobs, "save_gate_counts")
    def test_only_known_counts_leave_the_worker_after_a_successful_exit(self, save):
        output = OUTPUT + b"\xffprivate log text\n"
        self.assertEqual(self.execute(b"0", output), ("success", SUMMARY))
        save.assert_called_once_with("a" * 64, COUNTS)
        save.reset_mock()
        for code, expected in ((b"1", "failure"), (b"78", "error")):
            self.assertEqual(self.execute(code, output)[0], expected)
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.execute(b"0", b"unexpected output"), ("success", FALLBACK))
        save.assert_not_called()

    @patch.object(jobs, "save_gate_counts", side_effect=sqlite3.OperationalError("private error"))
    def test_count_storage_failure_preserves_the_arm_verdict(self, save):
        with self.assertLogs(level="WARNING") as logs:
            self.assertEqual(self.execute(b"0", OUTPUT), ("success", SUMMARY))
        save.assert_called_once()
        self.assertNotIn("private error", "".join(logs.output))
