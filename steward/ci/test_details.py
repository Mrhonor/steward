"""Exercise HTML, legacy content negotiation and immutable per-run scores without external requests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import api
import details
import jobs


class DetailsTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        database = patch.object(jobs, "ROOT", Path(folder.name))
        database.start()
        self.addCleanup(database.stop)
        jobs.init()
        self.client = api.create_app(b"x" * 32, 12).test_client()
        self.job = jobs.submit("delivery", 8, "1" * 40, report=True)
        self.page = "/reports/" + self.job
        self.raw = "/jobs/" + self.job
        self.html = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}
        self.counts = dict(usd=8, sam=1, core=5, toy=6, texture=3)

    def test_legacy_links_open_the_matching_section_without_changing_api_responses(self):
        for suffix, fragment in [("", ""), ("/extensions", "#extensions")]:
            original = self.raw + suffix
            data = self.client.get(original).json
            self.assertEqual(data["id"], self.job)
            for accept in ("*/*", "application/json", "text/html;q=0.2,application/json"):
                self.assertEqual(self.client.get(original, headers={"Accept": accept}).json, data)
            self.assertEqual(self.client.get(original + "?format=json", headers=self.html).json, data)
            response = self.client.get(original, headers=self.html)
            self.assertEqual(response.status_code, 302)
            self.assertEqual(response.location, jobs.PUBLIC_BASE + self.page[1:] + fragment)
            self.assertIn("Accept", response.vary)

    def test_queued_and_partial_results_refresh_and_do_not_claim_a_final_score(self):
        jobs.claim_extension()
        jobs.update_extension(self.job, "running", "Running libero/1 (7/18)", [
            dict(benchmark="robotwin", index=0, task="first", status="agent_done", steps=0, deepseek=2, sam=0),
            dict(benchmark="libero", index=1, task="second", status="error")])
        response = self.client.get(self.page)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.cache_control.no_store)
        self.assertIn("default-src 'none'", response.headers["Content-Security-Policy"])
        page = response.get_data(as_text=True)
        self.assertIn('http-equiv="refresh"', page)
        self.assertIn("Running libero/1 (7/18)", page)
        self.assertIn("已返回 2/18", page)
        self.assertIn("SAM 响应 0 次（1 项有记录）", page)
        self.assertNotIn("成功率", page)
        self.assertIn("0 / —", page)

    def test_totals_are_unchanged_by_filters_and_missing_counts_do_not_become_zero(self):
        jobs.claim()
        jobs.save_gate_counts(self.job, self.counts)
        jobs.finish(self.job, "success", "Passed")
        jobs.claim_extension()
        rows = [dict(benchmark=group, index=index, task=task, status="passed", sam=2, deepseek=1)
                for group, entries in details.CASES.items() for index, task in entries.items()]
        rows[0].update(status="horizon_done", steps=100, limit=100)
        rows[-1] = dict(benchmark="robocasa", index=48, task="missing", status="error", seed=4)
        jobs.update_extension(self.job, "error", "Finished", rows)
        page = self.client.get(self.page + "?benchmark=robocasa&outcome=error").get_data(as_text=True)
        for expected in ("23 项测试通过", "成功率 88.9%", "显示 1 / 18 项", "种子 4",
                         "DeepSeek 响应 17 次（17 项有记录）", "missing", "<td>—</td>"):
            self.assertIn(expected, page)
        self.assertNotIn('http-equiv="refresh"', page)
        self.assertNotIn("click_bell", page)
        self.assertIn("达到步数上限", self.client.get(self.page).get_data(as_text=True))
        self.assertIn("不阻塞合并", page)
        self.assertEqual(self.client.get(self.raw).json["state"], "success")
        self.assertEqual(jobs.extension_result(self.job)["cases"], rows)

    def test_escape_display_text_and_exclude_private_fields_and_invalid_inputs(self):
        jobs.claim_extension()
        jobs.update_extension(self.job, "error", "Unavailable", [
            dict(benchmark="robotwin", index=0, task="<script>bad()</script>", status="error", log="secret-log")])
        page = self.client.get(self.page).get_data(as_text=True)
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("<script>", page)
        self.assertNotIn("secret-log", page)
        for path in ("/reports/bad", "/reports/" + "0" * 64, "/reports/../secrets"):
            self.assertEqual(self.client.get(path).status_code, 404)
        for query in ("?benchmark=unknown", "?outcome=unknown"):
            self.assertEqual(self.client.get(self.page + query).status_code, 400)

    def test_no_report_for_missing_matrix_and_no_breakdown_for_unsuccessful_gate(self):
        jobs.claim()
        jobs.finish(self.job, "success", "Old result")
        group = jobs.submit("merge", None, "2" * 40, report=True)
        jobs.claim()
        with self.assertRaises(ValueError):
            jobs.save_gate_counts(group, dict(self.counts, core=True))
        jobs.save_gate_counts(group, self.counts)
        jobs.finish(group, "failure", "ARM64 tests failed")
        page = self.client.get("/reports/" + group).get_data(as_text=True)
        self.assertIn("ARM64 tests failed", page)
        self.assertNotIn("项测试通过", page)
        self.assertNotIn("Steward extensions", page)
        self.assertEqual(self.client.get("/jobs/" + group + "/extensions", headers=self.html).status_code, 404)
        self.assertIn("Old result", self.client.get(self.page).get_data(as_text=True))

    def test_repeated_migration_and_pruning_keep_counts_attached_to_one_delivery(self):
        jobs.claim()
        jobs.finish(self.job, "success", "Passed")
        jobs.save_gate_counts(self.job, self.counts)
        jobs.init()
        self.assertEqual(jobs.report_data(self.job)["counts"], self.counts)
        jobs.claim_extension()
        jobs.update_extension(self.job, "error", "Unavailable", [])
        with jobs.transaction() as db:
            db.execute("UPDATE jobs SET created=0")
            db.execute("UPDATE extensions SET updated=0")
        newer = jobs.submit("new-delivery", 8, "1" * 40, report=True)
        self.assertIsNone(jobs.report_data(self.job))
        self.assertFalse(jobs.report_data(newer)["counts"])
        with jobs.transaction() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM gate_counts").fetchone()[0], 0)

    def test_partial_matrix_keeps_the_original_diagnostic(self):
        self.assertEqual(details.extension_summary([], "Missing key"), "Missing key")
