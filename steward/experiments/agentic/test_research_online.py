"""Exercise the online experiment gate without issuing commands or calling models."""

import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from link96 import load, save
import research_session as research
import roles96 as roles
import test_research_session as fx
from test_research_session import DRAFT, REVISION, MODULE, RUN, WRITE, INSPECT, SUBMIT
from test_research_session import action, assessment, batch, review


def patch_draft(code):
    return [INSPECT, assessment(), batch(action("write", MODULE, code), WRITE, RUN, SUBMIT)]


def choose(decision):
    return "evolver-direction", dict(
        decision=decision,
        evidence="The trigger was unobserved.",
        reason="Missing transcript cannot resolve impact.",
        next_question="Measure query changes on distinct prompts and duplicate controls.",
    )


KEEP = [INSPECT, assessment(), batch(action("submit", "keep", "Preserve the current behavior."))]


class OnlineResearch(unittest.TestCase):
    def setUp(self):
        self.lab = fx.TestResearchSession()
        self.addCleanup(self.lab.doCleanups)
        self.lab.setUp()
        self.enterContext(patch.dict(os.environ, RSI_RESEARCH_PROBES="2"))

    def test_explicit_conditional_exit_after_two_unchanged_rewrites_is_resumable(self):
        self.lab.replies = [
            *patch_draft(DRAFT), review(False), *KEEP, choose("revise_once"), *KEEP,
        ]
        candidate, audit = self.lab.propose()
        self.assertEqual(candidate["robot"], self.lab.parent["robot"])
        self.assertEqual(audit["decision"], "keep")
        self.assertEqual(audit["checks"], [])
        self.assertEqual(audit["evolver_direction"]["if_unchanged"], "next_round")
        self.assertEqual(audit["evolver_direction"], load(roles.path(1, "rewrite-direction")))
        self.assertIn("Measure query changes", self.lab.prompts[-3][1]["feedback"])
        self.assertFalse(roles.path(1, "rewrite-03-proposal").exists())
        self.assertEqual((candidate, audit), self.lab.propose())
        self.assertFalse(self.lab.replies)

    def test_changed_submission_resets_conditional_exit_and_requires_review(self):
        self.lab.replies = [
            *patch_draft(DRAFT), review(False), *KEEP, choose("revise_once"),
            *patch_draft(REVISION), review(False), *KEEP, choose("next_round"),
        ]
        _, audit = self.lab.propose()
        self.assertEqual(audit["decision"], "keep")
        self.assertEqual(audit["evolver_direction"]["decision"], "next_round")
        self.assertEqual([r for r, *_ in self.lab.prompts].count("verifier"), 2)
        self.assertFalse(self.lab.replies)

    def test_actual_revision_can_reach_trial_without_any_preexisting_live_gain(self):
        self.lab.replies = [
            *patch_draft(DRAFT), review(False), *KEEP, choose("revise_once"),
            *patch_draft(REVISION), review(),
        ]
        candidate, audit = self.lab.propose()
        self.assertEqual(audit["decision"], "trial")
        self.assertIn("transfer", [x["kind"] for x in audit["checks"]])
        self.assertEqual([t["kind"] for t in candidate["research"]["tests"]], ["diagnostic"])
        self.assertFalse(self.lab.replies)

    def test_unchanged_policy_probe_requires_diagnostic_and_verifier(self):
        lab = research.Lab(1, 0, self.lab.parent, self.lab.parent, self.lab.base, {},
                           [dict(benchmark="libero", index=85)], [])
        probe = action("explore", text="Compare duplicated and unique prompts.", tag="libero-85")
        collect = Mock()
        with patch.dict(sys.modules, experiment96=SimpleNamespace(collect=collect)):
            with self.assertRaisesRegex(ValueError, "offline diagnostic"):
                lab.probe(probe, {})
            lab.log = [dict(op="run", policy=research.policysha(lab.files()),
                            measurement=dict(kind="diagnostic", ok=True))]
            self.lab.replies = [("verifier", dict(allow=False, reason="Insufficient control."))]
            self.assertFalse(lab.probe(probe, {})["allow"])
            collect.assert_not_called()

    def ready(self):
        lab = research.Lab(1, 0, self.lab.parent, self.lab.parent, self.lab.base, {},
                           [dict(benchmark="libero", index=85), dict(benchmark="robotwin", index=28)], [])
        lab.assessment = assessment()[1]
        if not lab.log:
            lab.log.append(dict(key="develop-0-0", op="run", policy=research.policysha(lab.files()),
                                measurement=dict(kind="diagnostic", ok=True)))
            save(lab.journal, lab.log)
        return lab

    @staticmethod
    def collect(n, revisions, cases, label):
        rev, = revisions
        case, = cases
        return {rev: {case: {"tag": f"{rev}-{case[0]}-{case[1]}"}}}

    def sandbox(self, decisions, collect=None):
        explorer = SimpleNamespace(collect=Mock(side_effect=collect or self.collect),
                                   summarize=lambda rows: {"attempts":len(rows)})
        self.enterContext(patch.dict(sys.modules, experiment96=explorer))
        ask = self.enterContext(patch.object(research.roles, "_ask", side_effect=decisions))
        return ask, explorer.collect

    def test_refusal_and_batch_barrier_preserve_both_approved_slots(self):
        lab = self.ready()
        denied = dict(allow=False, reason="Control missing")
        allowed = dict(allow=True, reason="Control supplied")
        ask, collect = self.sandbox([denied, allowed, allowed])
        first = action("explore", text="Try a change", tag="libero-85")
        control = action("explore", text="Check an unaffected task", tag="robotwin-28")
        lab.execute_batch("develop", 1, batch(first, control)[1], "submit")
        self.assertTrue(lab.log[-1]["blocked"])
        self.assertEqual(lab.log[-2]["probe_stage"], "denied")
        self.assertFalse((lab.root/"x0100.json").exists())
        self.assertEqual(lab.probes_used(), 0)
        collect.assert_not_called()
        lab = self.ready()
        lab.execute_batch("develop", 2, batch(first)[1], "submit")
        self.assertTrue(lab.log[-1]["review_reused"])
        self.assertEqual(ask.call_count, 1)
        lab.execute_batch("develop", 3, batch(dict(first, text="Compare the effect against the control."), control)[1],
                          "submit")
        self.assertEqual([r["probe_revision"] for r in lab.log[-2:]], ["x0100", "x0101"])
        self.assertTrue(all(r["measurement"]["scored"] is False for r in lab.log[-2:]))
        self.assertEqual(self.ready().probes_used(), 2)
        with self.assertRaisesRegex(ValueError, "budget"):
            self.ready().probe(first, {})
        self.assertEqual((ask.call_count, collect.call_count), (3, 2))
        self.assertEqual(len(list((lab.root/"reviews").glob("*.json"))), 3)

    def test_review_failure_and_unconfirmed_dispatch_are_distinct(self):
        lab = self.ready()
        ask, collect = self.sandbox([RuntimeError("review timed out"), {"allow": "true"},
                                     dict(allow=True, reason="acceptable")], RuntimeError("lost after submit"))
        probe = action("explore", text="Look for a specific trigger.", tag="libero-85")
        for i, expected in enumerate((0, 0, 1), 1):
            lab.execute_batch("develop", i, batch(probe)[1], "submit")
            self.assertTrue(lab.log[-1]["error"])
            self.assertEqual(self.ready().probes_used(), expected)
        self.assertEqual((ask.call_count, collect.call_count), (3, 1))
        self.assertEqual(lab.log[-1]["probe_stage"], "authorized")
        self.assertTrue(load(lab.root/"x0100-audit.json")["allow"])

    def test_interrupted_dispatch_uses_one_immutable_tag_and_one_review(self):
        lab = self.ready()
        ask, collect = self.sandbox([dict(allow=True, reason="approved")], KeyboardInterrupt())
        probe = action("explore", text="Measure adoption.", tag="libero-85")
        with self.assertRaises(KeyboardInterrupt):
            lab.execute_batch("develop", 1, batch(probe)[1], "submit")
        lab = self.ready()
        with self.assertRaisesRegex(ValueError, "immutable"):
            lab.probe(dict(probe, tag="robotwin-28"), dict(key="develop-1-0"))
        with self.assertRaisesRegex(ValueError, "immutable"):
            lab.probe(probe, dict(key="develop-2-0"))
        collect.side_effect = self.collect
        lab.execute_batch("develop", 1, batch(probe)[1], "submit")
        self.assertEqual(lab.probes_used(), 1)
        self.assertEqual(ask.call_count, 1)
        self.assertEqual([list(c.args[1]) for c in collect.call_args_list], [["x0100"], ["x0100"]])
        self.assertTrue(lab.log[-1]["review_reused"])
        self.ready().execute_batch("develop", 1, batch(probe)[1], "submit")
        self.assertEqual(collect.call_count, 2)

    def test_old_journals_keep_consumed_ordinals(self):
        lab = self.ready()
        lab.log.extend([dict(op="explore", error=True), dict(op="explore", blocked=True, error=True)])
        self.assertEqual(lab.probes_used(), 1)
        self.sandbox([dict(allow=True, reason="approved")])
        row = dict(key="develop-2-0")
        lab.probe(action("explore", text="retry", tag="robotwin-28"), row)
        self.assertEqual(row["probe_revision"], "x0101")

    def test_audit_write_failure_resumes_same_approved_action(self):
        lab = self.ready()
        ask, collect = self.sandbox([dict(allow=True, reason="checked")])
        probe = action("explore", text="Test the revised trigger", tag="libero-85")
        def interrupted(path, data):
            if path.name == "x0100-audit.json":
                raise OSError("write interrupted")
            return save(path, data)
        with patch.object(research, "save", side_effect=interrupted), self.assertRaises(OSError):
            lab.execute_batch("develop", 1, batch(probe)[1], "submit")
        collect.assert_not_called()
        self.assertTrue((lab.root/"x0100.json").is_file())
        self.assertEqual(load(lab.journal)[-1]["key"], "develop-0-0")
        lab = self.ready()
        lab.execute_batch("develop", 1, batch(probe)[1], "submit")
        self.assertTrue(load(lab.root/"x0100-audit.json")["allow"])
        self.assertEqual((ask.call_count, collect.call_count, lab.probes_used()), (1, 1, 1))

    def test_old_pending_spec_keeps_ordinal_on_review_timeout(self):
        lab = self.ready()
        self.sandbox([RuntimeError("review timed out")])
        probe = action("explore", text="Legacy request", tag="libero-85")
        record = dict(revision="x0100", case=["libero",85], policy=research.policysha(lab.files()),
                      hypothesis=probe["text"])
        save(lab.root/"x0100.json", record)
        lab.execute_batch("develop", 1, batch(probe)[1], "submit")
        self.assertEqual(self.ready().probes_used(), 1)
        self.assertEqual(load(lab.root/"x0100.json"), record)
        self.assertFalse((lab.root/"x0100-audit.json").exists())
