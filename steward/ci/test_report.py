"""Check GitHub status destinations, recovery and stale completion without outbound traffic."""

import json
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import jobs
import report

SHA = "a" * 40


class StatusTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = patch.object(jobs, "ROOT", Path(directory.name))
        root.start()
        self.addCleanup(root.stop)
        jobs.init()
        clock = patch.object(report, "time")
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.clock.time.return_value = int(time.time())
        https = patch.object(report, "HTTPSConnection")
        self.client = https.start()
        self.addCleanup(https.stop)
        self.connection = self.client.return_value
        self.response = self.connection.getresponse.return_value.__enter__.return_value
        self.response.status = 201
        self.token = secrets.token_hex(24)
        self.app = Mock(spec=report.GitHubApp)
        self.app.token.return_value = self.token

    def payloads(self):
        return [json.loads(call.args[2]) for call in self.connection.request.call_args_list]

    def test_pending_then_terminal_only_once_on_the_exact_commit(self):
        job = jobs.submit("delivery", 42, SHA, report=True)
        self.assertTrue(report.publish_next(self.app))
        self.client.assert_called_once_with("api.github.com", timeout=15)
        method, endpoint, _, headers = self.connection.request.call_args.args
        self.assertEqual((method, endpoint), ("POST", f"/repos/{jobs.REPO}/statuses/{SHA}"))
        self.assertEqual(headers["Authorization"], "Bearer " + self.token)
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(self.payloads(), [{
            "context": "steward checks passed", "state": "pending",
            "target_url": jobs.PUBLIC_BASE + "reports/" + job,
            "description": jobs.get(job)["summary"],
        }])
        self.assertEqual(jobs.claim()["id"], job)
        self.assertFalse(report.publish_next(self.app))
        jobs.finish(job, "success", "x" * 200)
        self.assertTrue(report.publish_next(self.app))
        self.assertEqual(self.payloads()[-1]["state"], "success")
        self.assertEqual(self.payloads()[-1]["description"], "x" * 140)
        self.assertFalse(report.publish_next(self.app))
        self.assertEqual(self.connection.close.call_count, 2)

    def test_retries_latest_verdict_after_non_201_without_leaking_credentials(self):
        job = jobs.submit("delivery", 42, SHA, report=True)
        jobs.claim()
        self.response.status = 403
        with self.assertLogs(level="ERROR") as logs:
            self.assertTrue(report.publish_next(self.app))
        self.assertNotIn(self.token, str(logs.output))
        self.assertIn("HTTP 403", str(logs.output))
        self.app.invalidate.assert_not_called()
        self.assertFalse(report.publish_next(self.app))
        jobs.finish(job, "failure", "Tests failed")
        self.clock.time.return_value += 10
        self.response.status = 201
        self.assertTrue(report.publish_next(self.app))
        self.assertFalse(report.publish_next(self.app))
        self.assertEqual([p["state"] for p in self.payloads()], ["pending", "failure"])

    def test_unauthorized_retries_the_same_extension_status_with_a_new_token(self):
        jobs.submit("delivery", 42, SHA, report=True)
        replacement = secrets.token_hex(24)
        self.app.token.side_effect = [self.token, replacement]
        self.connection.getresponse.return_value.__enter__.side_effect = [Mock(status=401), self.response]
        self.assertTrue(report.publish_next(self.app, extensions=True))
        self.assertFalse(report.publish_next(self.app, extensions=True))
        self.app.invalidate.assert_called_once_with()
        first, second = self.connection.request.call_args_list
        self.assertEqual(first.args[:3], second.args[:3])
        self.assertEqual(first.args[3]["Authorization"], "Bearer " + self.token)
        self.assertEqual(second.args[3]["Authorization"], "Bearer " + replacement)
        self.assertEqual(self.payloads()[0]["context"], "Steward extensions")

    def test_second_unauthorized_waits_for_queue_retry(self):
        job = jobs.submit("delivery", 42, SHA, report=True)
        self.response.status = 401
        with self.assertLogs(level="ERROR") as logs:
            self.assertTrue(report.publish_next(self.app))
        self.assertIn("HTTP 401", str(logs.output))
        self.assertFalse(report.publish_next(self.app))
        self.assertEqual(self.app.invalidate.call_count, 2)
        self.assertEqual(self.connection.request.call_count, 2)
        jobs.claim()
        jobs.finish(job, "success", "Tests passed")
        self.clock.time.return_value += 10
        self.response.status = 201
        self.assertTrue(report.publish_next(self.app))
        self.assertEqual(self.payloads()[-1]["state"], "success")

    def test_refresh_failure_preserves_the_queue_without_logging_secrets(self):
        jobs.submit("delivery", 42, SHA, report=True)
        self.app.token.side_effect = [self.token, RuntimeError(self.token), self.token]
        self.response.status = 401
        with self.assertLogs(level="ERROR") as logs:
            self.assertTrue(report.publish_next(self.app))
        self.assertNotIn(self.token, str(logs.output))
        self.app.invalidate.assert_called_once_with()
        self.connection.request.assert_called_once()
        self.assertFalse(report.publish_next(self.app))
        self.clock.time.return_value += 10
        self.response.status = 201
        self.assertTrue(report.publish_next(self.app))

    def test_invalid_credentials_clear_stale_readiness_before_authentication(self):
        heartbeat = jobs.ROOT / "reporter"
        self.app.token.side_effect = RuntimeError(self.token)
        for constructor_error in [RuntimeError(self.token), None]:
            with self.subTest(constructor_error=constructor_error is not None):
                heartbeat.touch()
                with patch.dict(os.environ, CREDENTIALS_DIRECTORY=str(jobs.ROOT)), \
                        patch.object(report, "GitHubApp", return_value=self.app, side_effect=constructor_error), \
                        patch.object(Path, "touch") as touch, self.assertRaises(SystemExit) as failure:
                    report.main()
                self.assertNotIn(self.token, str(failure.exception))
                touch.assert_not_called()
                self.assertFalse(heartbeat.exists())
                self.client.assert_not_called()

    def test_idle_readiness_requires_an_installation_token_and_disappears_on_refresh_failure(self):
        heartbeat = jobs.ROOT / "reporter"
        self.app.token.side_effect = [self.token, RuntimeError(self.token)]
        observed = []
        self.clock.sleep.side_effect = lambda _: observed.append(heartbeat.exists())
        with patch.dict(os.environ, CREDENTIALS_DIRECTORY=str(jobs.ROOT)), \
                patch.object(report, "GitHubApp", return_value=self.app) as auth, \
                self.assertRaises(SystemExit) as failure:
            report.main()
        auth.assert_called_once_with(jobs.ROOT, jobs.REPO, jobs.REPOSITORY_ID)
        self.clock.sleep.assert_called_once_with(3)
        self.assertEqual(observed, [True])
        self.assertNotIn(self.token, str(failure.exception))
        self.assertFalse(heartbeat.exists())

    def test_delayed_publication_and_stale_completion_cannot_suppress_new_attempt(self):
        old = jobs.submit("first", 42, SHA, report=True)
        jobs.claim()
        jobs.finish(old, "success", "Old verdict")

        def replace_during_post(*args):
            jobs.submit("newer", 42, SHA, report=True)

        self.connection.request.side_effect = replace_during_post
        self.assertTrue(report.publish_next(self.app))
        self.connection.request.side_effect = None
        newer = jobs.claim()["id"]
        self.assertTrue(report.publish_next(self.app))
        newest = jobs.submit("newest", 42, SHA, report=True)
        jobs.finish(newer, "failure", "Stale verdict")
        self.assertTrue(report.publish_next(self.app))
        self.assertTrue(self.payloads()[-1]["target_url"].endswith(newest))
        self.assertEqual(jobs.claim()["id"], newest)
        jobs.finish(newest, "success", "New verdict")
        self.assertTrue(report.publish_next(self.app))
        self.assertFalse(report.publish_next(self.app))
        self.assertEqual([p["state"] for p in self.payloads()], ["success", "pending", "pending", "success"])

    def test_queue_deadline_reports_error_and_local_jobs_do_not_publish(self):
        jobs.submit("local", 42, "b" * 40)
        job = jobs.submit("group", None, SHA, report=True)
        with jobs.transaction() as db:
            db.execute("UPDATE jobs SET created=created-? WHERE id=?", (jobs.MAX_AGE + 1, job))
        self.assertEqual(jobs.claim()["source"], "local")
        self.assertTrue(report.publish_next(self.app))
        self.assertEqual(self.payloads()[-1]["state"], "error")
        self.assertFalse(report.publish_next(self.app))

    def test_rejects_redirects_and_invalid_destinations(self):
        job = {"sha": SHA, "id": "b" * 64, "state": "pending", "summary": "Waiting"}
        for invalid in ({**job, "sha": "../master"}, {**job, "id": ".."}):
            with self.assertRaises(ValueError):
                report.post(self.token, invalid)
        self.client.assert_not_called()
        for status in (200, 302, 500):
            self.response.status = status
            with self.assertRaises(RuntimeError):
                report.post(self.token, job)
        self.assertEqual(self.connection.request.call_count, 3)
