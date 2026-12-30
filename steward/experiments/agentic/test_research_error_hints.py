"""Only synthetic public records. Error delivery is separate from policy scoring."""

import json
import unittest

import research_evidence as ev
import research_session as session
import round_review as review
import test_research_failed_reply as fixtures
from test_round_review import changed


TAG = "x0800-libero-52"


def access(delivered=1, partial=False, **overrides):
    counts = dict(verified_errors=1, delivered=delivered, followups=0, same_error=0, next_ok=0, unknown=0)
    return dict(partial=partial, python_error_hints=dict(counts, **overrides))


class ErrorHintReview(unittest.TestCase):
    def test_probe_keeps_validated_counts_when_both_text_previews_are_clipped(self):
        sample = access(2, verified_errors=3, followups=2, next_ok=1, same_error=1,
                        first_tool=8, first_cell=5, calls_at_reply=8)
        run = dict(instruction="x" * 13000, explorer_access=sample, cells=8, cells_ok=5)
        result = {TAG: run}
        sample["python_error_hints"]["extra"] = "never-export-this"
        sample["arbitrary"] = "never-export-this"
        measurement = session._probe_measurement(TAG, result)
        self.assertNotIn("python_error_hints", measurement["result"])
        self.assertNotIn("never-export-this", json.dumps(measurement))
        self.assertFalse(measurement["scored"])
        lab = session.Lab.__new__(session.Lab)
        lab.tests = lambda files: [measurement]
        approved = lab.evidence_for_review({})[0]
        hints = approved["explorer_access"]["python_error_hints"]
        self.assertEqual((hints["delivered"], hints["next_ok"], hints["first_tool"]), (2, 1, 8))
        probe = review._probe(measurement, dict(result=session._clip(result, 12000)))
        totals = review._access([probe])
        self.assertEqual(totals["python_error_hints"], {k: hints[k] for k in ev.ERROR_HINT_COUNTS})
        self.assertNotIn("first_tool", str(totals))
        self.assertIsNone(review._probe(dict(measurement, tag="h-" + TAG), {}))
        self.assertIsNone(review._probe(dict(measurement, tag="x0801-libero-52"), {}))
        self.assertIsNone(review._probe(dict(measurement, scored=True), {}))
        self.assertIsNone(review._probe(measurement, dict(result=json.dumps({"other": run}))))
        with self.assertRaises(ValueError):
            session._probe_measurement("h-" + TAG, result)

    def test_inconsistent_or_unbounded_counts_do_not_establish_delivery(self):
        for invalid in (dict(delivered=True), dict(verified_errors=0), dict(followups=-1),
                        dict(unknown=2048), dict(next_ok=1), dict(followups=1, same_error=1),
                        dict(followups=1, next_ok=1, same_error=1),
                        dict(first_cell=1), dict(first_cell=1, first_tool=2, calls_at_reply=1)):
            with self.subTest(invalid=invalid):
                data = {TAG: dict(explorer_access=access(**invalid))}
                self.assertNotIn("explorer_access", session._probe_measurement(TAG, data))
        self.assertIsNone(ev.error_hint_access(dict(explorer_access=access(), cells=1, cells_ok=1)))
        measurement = session._probe_measurement(TAG, {TAG: dict(explorer_access=access())})
        measurement["explorer_access"] = access(0)
        self.assertNotIn("python_error_hints", review._access([review._probe(measurement, {})]))

    def test_only_explicit_zero_can_establish_no_failures(self):
        sample = fixtures.FailedPythonReply()
        sample.setUp()
        self.addCleanup(sample.doCleanups)
        sample.add(None)
        self.assertNotIn("python_error_hints", sample.access())
        self.assertNotIn("python_error_hints", sample.access(cells_ok=0))
        self.assertEqual(sample.access(cells_ok=1)["python_error_hints"], dict.fromkeys(ev.ERROR_HINT_COUNTS, 0))
        sample.events.pop()
        self.assertNotIn("python_error_hints", sample.access(cells_ok=1))

    def test_delivery_and_repeated_success_are_separate(self):
        data = changed()
        first = data["training"]["candidate"]["r01-robotwin-6"]
        repeat = next(iter(data["repeat"].values()))
        zero = access(0, verified_errors=0)
        for a, b, expected in (
            (access(), access(), "both"),
            (access(partial=True), access(0), "one_only"),
            (zero, access(), "one_only"),
            (zero, access(0), "neither"),
            (access(), None, "unknown"),
            (access(), dict(partial=False), "unknown"),
            (access(), access(0, partial=True), "unknown"),
            (zero, access(0, unknown=1), "unknown"),
            (access(), access(0, next_ok=1), "unknown"),
        ):
            with self.subTest(expected=expected, a=a, b=b):
                first["explorer_access"], repeat["explorer_access"] = a, b
                pilot = review._pilot(data)
                self.assertEqual(pilot["stable_net"], 1)
                self.assertEqual(pilot["repeat_error_hints"][expected], 1)
                self.assertEqual(sum(pilot["repeat_error_hints"].values()), 1)
                self.assertEqual(pilot["repeat_delivery"]["both"], 0)
                self.assertEqual(pilot["repeat_waypoint_budget"]["both"], 0)
                self.assertEqual(pilot["candidate_access"]["python_error_hint_runs"], 1)
                self.assertEqual(pilot["candidate_access"]["python_error_hint_unknown_runs"], 3)
                actions = review.next_checks(dict(protected_edits=0), pilot, None, True, {})
                self.assertEqual("only one of two attempts" in str(actions), expected == "one_only")
