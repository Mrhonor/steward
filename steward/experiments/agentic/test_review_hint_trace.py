"""A changed instruction can run without producing a new hint. CPU-only synthetic reports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import round_review as review
from test_research_error_hints import access
from test_round_review import changed, episode


METHOD = "src/steward/ego/perception_python.py@PythonPerception._run"


def sample(count, hints):
    return dict(source_hits={METHOD: count}, explorer_access=hints)


class HintTrace(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def put(self, name, data):
        path = self.root / (name + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf8")

    def test_counts_runs_and_hits_separately_with_negative_controls(self):
        rows = [sample(4, access(partial=True)), sample(4, access(0)),
                sample(3, access(0, verified_errors=0)), sample(3, access(0, partial=True))]
        result = review._access(rows)
        self.assertEqual(result["python_hint_trace"], dict(
            runs=4, source_hits=14, delivered=1, absent=2, unknown=1, absent_no_error=1,
            hits_by_delivery=dict(delivered=4, absent=7, unknown=3)))
        self.assertEqual(result["python_error_hints"]["delivered"], 1)

    def test_incomplete_and_inconsistent_evidence_remains_unknown(self):
        for row in (dict(source_hits={METHOD: 3}), sample(3, None), sample(3, access(0, unknown=1)),
                    sample(3, access(0, partial=True, verified_errors=0)), sample(3, access(2)),
                    dict(sample(3, access(0)), cells=2, cells_ok=2)):
            with self.subTest(row=row):
                trace = review._access([row])["python_hint_trace"]
                self.assertEqual((trace["unknown"], trace["absent"], trace["absent_no_error"]), (1, 0, 0))

    def test_only_exact_positive_counts_and_same_episode(self):
        rows = [sample(count, access()) for count in (True, 0, -1, "1", 2.5, None)]
        rows += [dict(source_hits={key: 2}, explorer_access=access())
                 for key in (METHOD + "[deletion]", METHOD + "[reference]", "other/" + METHOD, METHOD + "_x")]
        rows += [dict(explorer_access=access()), dict(source_hits=3, explorer_access=access())]
        self.assertNotIn("python_hint_trace", review._access(rows))
        trace = review._access(rows + [sample(5, access(0))])["python_hint_trace"]
        self.assertEqual((trace["runs"], trace["source_hits"], trace["delivered"]), (1, 5, 0))

    def test_pilot_same_pair_only_and_unchanged_score(self):
        data = changed()
        first = data["training"]["candidate"]
        first["r01-robotwin-6"].update(sample(2, access(0)))
        first["r01-robotwin-6"]["source_hits"]["other_method"] = 1
        first["r01-robotwin-28"].update(sample(7, access()))
        again = next(iter(data["repeat"].values()))
        for count, hints, expected in ((4, access(0), 1), (4, access(0, partial=True), 0),
                                       (4, None, 0), (4, access(), 0), (0, access(0), 1)):
            with self.subTest(count=count, hints=hints):
                again.update(sample(count, hints))
                again["source_hits"]["other_method"] = 1
                self.put("r01-pilot-results", data)
                report = review.diagnose(self.root, 1)
                pilot = report["pilot"]
                self.assertEqual(pilot["stable_net"], 1)
                pairs = pilot["repeat_hint_pairs"]
                self.assertEqual(pairs["neither_with_hit"], expected)
                self.assertEqual(pairs["neither_both_hit"], expected if count else 0)
                self.assertEqual(pairs["neither_no_error"], 0)
                self.assertEqual("Neither attempt received" in str(report["next_checks"]), bool(expected))
                self.assertIn("inherited or removed", str(report["next_checks"]))
        first["r01-robotwin-6"]["source_hits"][METHOD] = 0
        self.put("r01-pilot-results", data)
        report = review.diagnose(self.root, 1)
        self.assertEqual(report["pilot"]["repeat_error_hints"]["neither"], 1)
        self.assertNotIn("repeat_hint_pairs", report["pilot"])
        self.assertNotIn("Neither attempt received", str(report["next_checks"]))

    def test_repeated_gain_absent_then_unknown_and_recovered_loss_stay_separate(self):
        data = changed()
        first = data["training"]["candidate"]
        first["r01-robotwin-6"].update(sample(6, access(0)))
        next(iter(data["repeat"].values())).update(sample(6, access(0, partial=True)))
        loss = first["r01-robotwin-28"]
        loss.update(sample(7, access()), success=False, official_success=False)
        key = ["robotwin", 28]
        data["comparison"].update(losses=[key], candidate=2)
        data["recheck"].update(recovered=[key])
        data["repeat"]["r01-robotwin-28-repeat"] = dict(
            loss, success=True, official_success=True, explorer_access=access(0))
        self.put("r01-pilot-results", data)
        result = review.diagnose(self.root, 1)
        pilot = result["pilot"]
        self.assertEqual(pilot["stable_net"], 1)
        self.assertEqual(pilot["hint_delivery_by_outcome"], {
            "repeated": {"absent": {"unknown": 1}}, "recovered": {"received": {"absent": 1}}})
        self.assertIn("A replicated gain or loss", str(result["next_checks"]))
        first["r01-robotwin-6"]["source_hits"] = {"other_method": 1}
        data["repeat"]["r01-robotwin-6-repeat-try2"]["source_hits"]["other_method"] = 1
        self.put("r01-pilot-results", data)
        result = review.diagnose(self.root, 1)
        self.assertEqual(result["pilot"]["replicated_python_hits_missing_hint"], 0)
        self.assertNotIn("A replicated gain or loss", str(result["next_checks"]))

    def test_ordered_unknown_pairs_and_unexposed_do_not_change_eligibility(self):
        choices = [(None, "unknown"), (access(0), "absent"), (access(), "received")]
        for left, a in choices:
            for right, b in choices:
                with self.subTest(a=a, b=b):
                    data = changed()
                    data["training"]["candidate"]["r01-robotwin-6"].update(sample(0, left))
                    next(iter(data["repeat"].values())).update(sample(0, right))
                    data["recheck"].update(unexposed=[["robotwin", 6]], repeated=[], stable_net=0)
                    result = review._pilot(data)
                    self.assertEqual(result["hint_delivery_by_outcome"], {"unexposed": {a: {b: 1}}})
                    self.assertEqual(result["stable_net"], 0)

    def test_development_join_stays_with_its_policy(self):
        for revision, name, policy, hints in (("x0100", "draft", "a"*64, access()),
                                               ("x0110", "rewrite", "b"*64, access(0))):
            folder = "research/r01-" + name + "/"
            tag = revision + "-libero-3"
            run = episode("libero", 3, False, **sample(6, hints))
            measure = dict(kind="exploration", tag=tag, scored=False, result=json.dumps({tag: run}))
            self.put(folder + revision, dict(revision=revision, policy=policy, case=["libero", 3]))
            self.put(folder + revision + "-audit", dict(allow=True))
            self.put(folder + "log", [dict(op="explore", policy=policy, measurement=measure)])
        dev = review.diagnose(self.root, 1)["development"]
        self.assertEqual(dev["probe_access"]["python_hint_trace"]["source_hits"], 12)
        by_policy = dev["probe_access_by_policy"]
        self.assertEqual(by_policy["a"*64]["python_hint_trace"]["delivered"], 1)
        self.assertEqual(by_policy["b"*64]["python_hint_trace"]["absent"], 1)

    def test_public_transfer_joins_candidate_and_repeat_behavior_only(self):
        design = json.loads((review.ROOT / "train_v2.json").read_bytes())
        panel = {(case["benchmark"], case["index"]): case for case in design["cases"]}
        key = next(iter(panel))
        base, version = "a"*64, "b"*64
        self.put("protocol", dict(baseline=base))
        self.put("r01-input", dict(targets=[key]))
        self.put("r01-candidate", dict(version="r01", stage="candidate", sha256=version, baseline=base))
        delta = dict(parent=0, candidate=1, gains=[key], losses=[])
        score = review.evaluate_transfer(delta, {key: True}, [key], panel)
        pairs, runs = [], dict(baseline={}, candidate={}, repeated={})
        for item, case in panel.items():
            group, idx = item
            prompt = f"Public synthetic {idx}"
            row = episode(group, idx, False, instructionSha256=review.instruction_hash(prompt),
                          cameraCalibration=None, policy_revision="base", policySha256=base,
                          sources="c"*64, npu_frames=1)
            row.update(params=case["params"], caseSha256=review.digest(case))
            runs["baseline"][f"b-{group}-{idx}"] = row
            trial = dict(row, policy_revision="r01", policySha256=version,
                         success=item == key, official_success=item == key)
            runs["candidate"][f"r01-{group}-{idx}"] = trial
            pairs.append(dict(benchmark=group, index=idx, instruction=prompt, baseline=False,
                              candidate=item == key, repeated=True if item == key else None))
            if item == key:
                runs["repeated"][f"r01-{group}-{idx}-repeat"] = dict(trial)
                pairs[-1]["behavior"] = dict(baseline=sample(8, access()),
                                             candidate=sample(2, access(0, verified_errors=0)),
                                             repeated=sample(3, access(0, verified_errors=0)))
        self.put("r01-transfer", dict(score=score, pairs=pairs, runs=runs))
        report = review.diagnose(self.root, 1)
        public = report["public_panel"]
        self.assertEqual(public["stable_net"], 1)
        self.assertEqual(public["candidate_access"]["python_hint_trace"]["source_hits"], 2)
        self.assertEqual(public["repeat_hint_pairs"]["python_hint_trace"]["source_hits"], 3)
        self.assertEqual(public["repeat_hint_pairs"]["neither_no_error"], 1)
        self.assertEqual(public["hint_delivery_by_outcome"], {"repeated": {"absent": {"absent": 1}}})
        self.assertIn("Neither attempt received", str(report["next_checks"]))


if __name__ == "__main__":
    unittest.main()
