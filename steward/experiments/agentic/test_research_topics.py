"""Public, synthetic question selection. Neither role calls an external model."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import research_topics as topics


class Survey:
    live = 2

    def __init__(self):
        self.log = [
            dict(phase="investigate", tag="b-libero-12", result="empty grasp"),
            dict(phase="develop", tag="x1100-libero-12", result="later trial"),
        ]

    def context(self):
        return self.log


def option(name, episode):
    return dict(question=f"Check {name}", episode=episode, observation="gripper empty",
                decision="inspect before lifting", subtraction="remove unconditional retry",
                intervention=f"recheck {name}", prediction="target changes",
                comparison="same camera and pose", negative_control="confirmed grasp",
                falsifier="same target after check", transfer="placing another object",
                cost="one observation")


def review(ids):
    return dict(assessments=[dict(option=i, evidence="observed", impact="changes grasp",
                                  transfer="another skill", cost="one frame", challenge="occlusion")
                             for i in ids],
                selected=ids[-1], mode="measure_first", reason="observable difference",
                first_measurement="jaw gap", stop_if="no visibility")


def alternatives(options):
    return [dict(row, scope="capability" if i else "local",
                 prototype="reconstruct contact" if i else "drop duplicate masks",
                 action_delta="reobserve before closing" if i else "keep the last verified target",
                 fallback_experiment="inspect another view" if i else "rank masks by depth")
            for i, row in enumerate(options)]


def comparison(*paths):
    verdict = review("ABC"[:len(paths)])
    verdict["mode"] = "experiment" if set(paths) != {"blocked"} else "measure_first"
    for assessment, path in zip(verdict["assessments"], paths):
        assessment["test_path"] = path
    return verdict


class TestResearchTopics(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, RSI_TOPIC_REVIEW="1", RSI_TOPIC_REVIEW_FROM="11"))
        self.lab = Survey()
        self.parent = "a" * 64
        self.history = [dict(round=n, stage="draft", comparison=dict(parent=1, candidate=1),
                             replicated=[], candidate="private implementation", extra="h-r01-libero-8")
                        for n in range(7, 11)]
        self.evidence = {"b-libero-12": {"success": False}, "b-robotwin-3-try2": {"success": True}}
        self.options = [option("depth", "b-libero-12"), option("contact", "b-robotwin-3-try2")]
        self.ask = self.enterContext(patch.object(topics.actors, "_ask"))

    def path(self, n, slot):
        return self.root / f"r{n:02d}-{slot}.json"

    def checkpoint(self, n, slot, fn, args, history):
        path = self.path(n, slot)
        if not path.exists():
            record = fn(*args, history)
            path.write_text(json.dumps(record), encoding="utf8")
        return json.loads(path.read_text(encoding="utf8"))

    def choose(self, n=11):
        return topics.choose(n, self.lab, self.evidence, self.parent, self.history, self.checkpoint, self.path)

    def test_redesign_competes_with_local_and_preserves_independent_choice(self):
        self.lab.log[0]["topic_history_version"] = 2
        rows = alternatives(self.options)
        for n, winner in ((11, "B"), (12, "A")):
            self.ask.reset_mock()
            verdict = dict(comparison("replay", "public_probe"), selected=winner)
            self.ask.side_effect = [dict(options=rows), verdict]
            chosen = self.choose(n)
            self.assertEqual(chosen["question"], rows["AB".index(winner)])
            self.assertEqual(chosen["mode"], "experiment")
            self.assertEqual(topics.focus(chosen), topics.CAPABILITY_FOCUS)
            self.assertEqual(self.choose(n), chosen)
            self.assertEqual([c.args[1] for c in self.ask.call_args_list],
                             [topics.CAPABILITY_OPTIONS, topics.CAPABILITY_JUDGE])

    def test_no_all_local_slate_or_duplicate_fallback(self):
        self.lab.log[0]["topic_history_version"] = 2
        a, b = alternatives(self.options)
        for pair in ([a, dict(b, scope="local")], [dict(a, scope="capability"), b],
                     [a, dict(b, fallback_experiment=b["prototype"])]):
            self.ask.return_value = dict(options=pair)
            with self.assertRaises(ValueError):
                self.choose()
            self.assertFalse(self.path(11, "topic-options").exists())

    def test_no_automatic_abstention_or_approval(self):
        self.lab.log[0]["topic_history_version"] = 2
        self.lab.live = 0
        opts = dict(options=alternatives(self.options))
        for n, bad in enumerate((comparison("replay", "blocked"), comparison("blocked", "public_probe"),
                                 dict(comparison("blocked", "replay"), mode="measure_first"),
                                 dict(comparison("blocked", "blocked"), mode="experiment")), 11):
            self.ask.side_effect = [opts, bad]
            with self.assertRaises(ValueError):
                self.choose(n)
            self.assertFalse(self.path(n, "topic-review").exists())
        self.ask.side_effect = [opts, comparison("blocked", "blocked")]
        self.assertEqual(self.choose(15)["mode"], "measure_first")

    def test_two_or_three_options_are_compared_once_by_an_independent_role(self):
        for n, ids in ((11, "AB"), (12, "ABC")):
            with self.subTest(ids=ids):
                if n == 12:
                    self.options.append(option("occlusion", "b-libero-12"))
                verdict = review(ids)
                if n == 11:
                    verdict["selected"] = "A"
                else:
                    verdict.update(selected="B", mode="experiment")
                    verdict["assessments"].append(verdict["assessments"].pop(0))
                self.ask.reset_mock()
                self.ask.side_effect = [dict(options=self.options), verdict]
                result = self.choose(n)
                self.assertEqual(self.ask.call_count, 2)
                propose, judge = [c.args for c in self.ask.call_args_list]
                self.assertEqual(propose[:2], ("evolver-topics", topics.OPTIONS))
                self.assertEqual(judge[:2], ("verifier-topics", topics.JUDGE))
                self.assertNotIn("options", propose[2])
                self.assertEqual(judge[2]["options"], dict(zip(ids, self.options)))
                for call in (propose, judge):
                    self.assertIsNone(call[4])
                    packet = call[2]
                    self.assertEqual(packet["investigation"], self.lab.log[:1])
                    self.assertEqual(packet["evidence"], self.evidence)
                    self.assertEqual(packet["unscored_probes_per_draft"], 2)
                    self.assertEqual([r["round"] for r in packet["prior_public_outcomes"]], [8, 9, 10])
                    self.assertNotRegex(json.dumps(call), r"x1100-|h-r01-|private implementation|later trial")
                self.assertEqual(result["question"], self.options[ids.index(verdict["selected"])])
                self.assertEqual(result["assessment"]["option"], verdict["selected"])
                self.assertEqual(result["mode"], verdict["mode"])
                self.assertEqual(result["review_sha256"], topics._digest(verdict))
                self.assertEqual(len(self.lab.log), 2)

    def test_both_roles_get_the_same_bounded_public_diagnosis(self):
        self.lab.log[0]["topic_history_version"] = 1
        self.history[0]["diagnosis"] = dict(round=7, development=dict(protected_edits=99))
        self.history[1]["diagnosis"] = dict(round=9, pilot=dict(stable_net=1))
        self.history[-1]["diagnosis"] = dict(
            round=10, next_checks=["do not forward"], development=dict(probe_denied=1),
            pilot=dict(pairs=5, confirmed_gains=0, stable_net=-1, complete_access_logs=True,
                       unexposed=-1, partial_pairs=10**9, confirmed_losses="1"),
            public_panel=dict(count=48, stable_net=1, repeat_error_hints=dict(both=0, unknown=8),
                              exposure_check=dict(status="verified", field_visits_by_outcome=dict(
                                  repeated=dict(missed=dict(unknown=1, tag="h-r01-libero-8")),
                                  unexposed=dict(visited=dict(visited=7))))),
            verifier_only=dict(score=1))
        self.ask.side_effect = [dict(options=self.options), review("AB")]
        selected = self.choose()
        for call in self.ask.call_args_list:
            data = call.args[2]
            self.assertIn("Missing counts", data["diagnosis_guide"])
            rows = data["prior_public_outcomes"]
            self.assertEqual([r["round"] for r in rows], [8, 9, 10])
            self.assertTrue(all("diagnosis" not in r for r in rows[:-1]))
            self.assertEqual(rows[-1]["diagnosis"], dict(
                development=dict(probe_denied=1), pilot=dict(pairs=5, confirmed_gains=0, stable_net=-1),
                public_panel=dict(count=48, stable_net=1, repeat_error_hints=dict(both=0, unknown=8),
                                  exposure_status="verified", repeated_field_sites=dict(missed=dict(unknown=1)))))
        self.assertEqual(self.choose(), selected)
        self.history[-1]["diagnosis"]["pilot"]["confirmed_gains"] = 1
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.choose()
        self.assertEqual(self.ask.call_count, 2)

    def test_legacy_survey_resumes_without_appending_diagnostics(self):
        self.ask.side_effect = [dict(options=self.options), TimeoutError(), review("AB")]
        with self.assertRaises(TimeoutError):
            self.choose()
        self.history[-1]["diagnosis"] = dict(round=10, pilot=dict(pairs=4))
        self.choose()
        self.assertEqual(self.ask.call_count, 3)
        for call in self.ask.call_args_list:
            self.assertNotIn("diagnosis", json.dumps(call.args[2]))
        self.lab.log[0]["topic_history_version"] = 88
        with self.assertRaisesRegex(ValueError, "version"):
            self.choose()

    def test_interrupted_verifier_and_rewrites_reuse_the_original_investigation(self):
        self.ask.side_effect = [dict(options=self.options), TimeoutError(), review("AB")]
        with self.assertRaises(TimeoutError):
            self.choose()
        self.assertTrue(self.path(11, "topic-options").exists())
        self.assertFalse(self.path(11, "topic-review").exists())
        os.environ["RSI_TOPIC_REVIEW"] = "0"
        self.lab.log.append(dict(phase="develop", tag="x1110-libero-12", result="rewrite"))
        self.assertTrue(topics.enabled(11, self.path))
        result = self.choose()
        self.assertEqual(self.choose(), result)
        self.assertEqual([c.args[0] for c in self.ask.call_args_list],
                         ["evolver-topics", "verifier-topics", "verifier-topics"])
        self.assertNotIn("x1110-", json.dumps(self.ask.call_args.args))

    def test_reject_changed_inputs_and_receipts_without_regenerating(self):
        self.ask.side_effect = [dict(options=self.options), review("AB")]
        self.choose()
        for source, field, value in ((self.evidence["b-libero-12"], "success", True),
                                     (self.lab.log[0], "result", "another observation"),
                                     (self.history[-1], "stage", "keep")):
            with self.subTest(field=field), patch.dict(source, {field: value}), self.assertRaises(ValueError):
                self.choose()
        with patch.object(self, "parent", "b" * 64), self.assertRaises(ValueError):
            self.choose()
        for slot in ("topic-options", "topic-review"):
            path = self.path(11, slot)
            saved = json.loads(path.read_text(encoding="utf8"))
            for field in ("input_sha256", "output_sha256"):
                path.write_text(json.dumps(dict(saved, **{field: "0" * 64})), encoding="utf8")
                with self.subTest(slot=slot, field=field), self.assertRaises(ValueError):
                    self.choose()
            altered = json.loads(json.dumps(saved))
            if slot == "topic-options":
                altered["result"]["options"][0]["question"] = "Another question"
            else:
                altered["result"]["selected"] = "A"
            path.write_text(json.dumps(altered), encoding="utf8")
            with self.subTest(slot=slot, field="result"), self.assertRaises(ValueError):
                self.choose()
            path.write_text(json.dumps(saved), encoding="utf8")
        # Even a syntactically valid replacement of the options must not reuse the old verdict.
        path = self.path(11, "topic-options")
        record = json.loads(path.read_text(encoding="utf8"))
        record["result"]["options"][0]["cost"] = "ten frames"
        record["output_sha256"] = topics._digest(record["result"])
        path.write_text(json.dumps(record), encoding="utf8")
        with self.assertRaises(ValueError):
            self.choose()
        path.unlink()
        with self.assertRaises(ValueError):
            self.choose()
        self.assertEqual(self.ask.call_count, 2)

    def test_no_empty_nontraining_or_private_input_reaches_either_role(self):
        self.ask.side_effect = AssertionError("Nontraining evidence reached a role")
        for evidence in ({}, {"h-r01-libero-8": {}}, {"x1100-libero-12": {}},
                         {"r11-libero-12": {}}, {"b-libero-12-repeat": {}},
                         {"b-libero-12": {"verifier_only": [{"score": True}]}}):
            with self.subTest(evidence=evidence), patch.object(self, "evidence", evidence), self.assertRaises(ValueError):
                self.choose()
        self.ask.assert_not_called()

    def test_private_tag_values_are_rejected_before_either_model_is_called(self):
        self.ask.side_effect = AssertionError("Private trial label reached a role")
        for row in (self.lab.log[0], self.evidence["b-libero-12"]):
            with patch.dict(row, tag="h-r01-libero-8"), self.assertRaises(ValueError):
                self.choose()
        self.ask.assert_not_called()

    def test_public_investigation_references_are_not_fresh_trial_citations(self):
        self.lab.log.extend(dict(phase="investigate", tag=tag, result="archived public observation")
                            for tag in ("x0900-libero-12", "r09-libero-12"))
        self.ask.side_effect = [dict(options=self.options), review("AB")]
        self.choose()
        for call in self.ask.call_args_list:
            visible = [row["tag"] for row in call.args[2]["investigation"]]
            self.assertEqual(visible, ["b-libero-12", "x0900-libero-12", "r09-libero-12"])
        schema = self.ask.call_args_list[0].args[3]
        citations = schema["properties"]["options"]["items"]["properties"]["episode"]["enum"]
        self.assertEqual(citations, sorted(self.evidence))

    def test_reject_unsupported_duplicated_or_forged_options(self):
        a, b = self.options
        for rows in ([a], [a, b, a, b], [a, dict(b, episode="b-libero-999")],
                     [a, dict(b, episode="x1100-libero-12")], [a, dict(b, question=" CHECK   DEPTH ")],
                     [a, dict(b, intervention="RECHECK depth")], [a, dict(b, prediction=" ")],
                     [a, dict(b, cost="x" * 601)], [a, dict(b, selected="B")]):
            self.ask.return_value = dict(options=rows)
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.choose()
            self.assertFalse(self.path(11, "topic-options").exists())
        self.assertEqual({c.args[0] for c in self.ask.call_args_list}, {"evolver-topics"})

    def test_reject_incomplete_or_repeated_comparisons_and_invalid_selection(self):
        verdict = review("AB")
        a, b = verdict["assessments"]
        invalid = [dict(verdict, selected="C"), dict(verdict, mode="promote"),
                   dict(verdict, assessments=[a]), dict(verdict, assessments=[a, a]),
                   dict(verdict, assessments=[b, dict(a, challenge=" ")]),
                   dict(verdict, first_measurement=" "), dict(verdict, promotion=True)]
        self.ask.side_effect = [dict(options=self.options), *invalid]
        for reply in invalid:
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                self.choose()
            self.assertFalse(self.path(11, "topic-review").exists())
        self.assertEqual(self.ask.call_count, 1 + len(invalid))

    def test_saved_comparison_is_validated_even_with_a_matching_digest(self):
        self.ask.side_effect = [dict(options=self.options), review("AB")]
        self.choose()
        path = self.path(11, "topic-review")
        saved = json.loads(path.read_text(encoding="utf8"))
        for bad in (dict(saved["result"], selected="Z"), review("AA")):
            record = dict(saved, result=bad, output_sha256=topics._digest(bad))
            path.write_text(json.dumps(record), encoding="utf8")
            with self.assertRaises(ValueError):
                self.choose()
        self.assertEqual(self.ask.call_count, 2)

    def test_round_switch_never_retrofits_work_in_progress(self):
        self.assertFalse(topics.enabled(10, self.path))
        self.assertTrue(topics.enabled(11, self.path))
        for slot in ("subtraction", "proposal", "decision"):
            self.path(11, slot).touch()
            self.assertFalse(topics.enabled(11, self.path))
            self.path(11, slot).unlink()
        os.environ["RSI_TOPIC_REVIEW"] = "invalid"
        with self.assertRaises(ValueError):
            topics.enabled(11, self.path)


if __name__ == "__main__":
    unittest.main()
