"""Incomplete Python call evidence cannot establish delivery or the absence of a hint."""

import json
import unittest

import research_evidence as ev
import research_session as session
import round_review as review
import test_research_failed_reply as fixtures


class HintDelivery(unittest.TestCase):
    def setUp(self):
        self.sample = fixtures.FailedPythonReply()
        self.sample.setUp()
        self.addCleanup(self.sample.doCleanups)

    def test_missing_or_unparsable_program_does_not_verify_either_outcome(self):
        folder = self.sample.add()
        call, event = self.sample.events
        source = call["input"]["source"]
        pid = "prog_" + "3" * 32
        observation = folder / "observation.json"
        saved = json.loads(observation.read_bytes())
        for reused in (False, True):
            observation.write_bytes(ev._dump(dict(saved, reused_program_id=pid) if reused else saved))
            for args in (None, {}, "invalid JSON", {"source": None}, {"reuse": ""},
                         {"source": source, "reuse": pid}):
                for hinted in (False, True):
                    with self.subTest(reused=reused, args=args, hinted=hinted):
                        if args is None:
                            call.pop("input", None)
                        else:
                            call["input"] = args
                        if hinted:
                            event["result"]["hint"] = fixtures.HINT
                        else:
                            event["result"].pop("hint", None)
                        access = self.sample.access(cells_ok=0)
                        counts = access["python_error_hints"]
                        self.assertEqual((counts["verified_errors"], counts["delivered"], counts["unknown"]),
                                         (0, 0, 1))
                        self.assertIsNone(review._hint_delivery(access))
        call["input"] = json.dumps({"reuse": pid})
        self.assertEqual(self.sample.access(cells_ok=0)["python_error_hints"]["delivered"], 1)

    def test_unbound_success_is_not_a_verified_followup(self):
        self.sample.add()
        self.sample.add(None)
        call = self.sample.events[2]
        args = call.pop("input")
        hints = self.sample.access(cells_ok=1)["python_error_hints"]
        self.assertEqual((hints["delivered"], hints["followups"], hints["next_ok"]), (1, 0, 0))
        call["input"] = json.dumps(args)
        hints = self.sample.access(cells_ok=1)["python_error_hints"]
        self.assertEqual((hints["delivered"], hints["followups"], hints["next_ok"]), (1, 1, 1))

    def test_missing_cell_is_not_an_explicit_zero(self):
        self.sample.add()
        self.sample.rows.clear()
        reply = self.sample.events[1]["result"]
        for frame in (reply["frame_id"], None):
            with self.subTest(frame=frame):
                if frame is None:
                    reply.pop("frame_id")
                access = self.sample.access(cells_ok=0)
                self.assertTrue(access["partial"])
                self.assertNotIn("python_error_hints", access)
                run = dict(cells=0, cells_ok=0, explorer_access=access)
                tag = "x0901-libero-52"
                measurement = session._probe_measurement(tag, {tag: run})
                self.assertNotIn("explorer_access", measurement)
                self.assertIsNone(review._hint_delivery(ev.error_hint_access(review._probe(measurement, {}))))

    def test_known_failure_plus_unlinked_hint_is_not_a_verified_absence(self):
        self.sample.add(hint=None)
        self.sample.add()
        self.sample.rows.pop()
        access = self.sample.access(cells_ok=0)
        counts = access["python_error_hints"]
        self.assertEqual((counts["verified_errors"], counts["delivered"]), (1, 0))
        self.assertTrue(access["partial"])
        row = dict(cells=1, cells_ok=0, explorer_access=access)
        self.assertIsNone(review._hint_delivery(ev.error_hint_access(row)))
        self.assertEqual(review._paired_error_hints({1: row}, {1: row})["unknown"], 1)

    def test_validation_error_does_not_create_a_failure_cell(self):
        self.sample.add(None)
        self.sample.events.extend([
            dict(type="tool_call", callId="invalid", tool="ego_run_python", input={}),
            dict(type="tool_result", callId="invalid", status="failed",
                 result=dict(error="provide exactly one of source or reuse")),
        ])
        access = self.sample.access(cells_ok=1)
        self.assertFalse(access["partial"])
        self.assertEqual(access["python_error_hints"], dict.fromkeys(ev.ERROR_HINT_COUNTS, 0))
