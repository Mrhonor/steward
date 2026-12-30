"""Public diagnoses are reproducible without reading held-out results or altering eligibility."""

import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from round_review import _access, _native_summary, diagnose


def episode(group, idx, success, **extra):
    return dict(g=group, index=idx, caseSha256=f"{idx:064x}", actual_seed=None if group == "libero" else 0,
                params={"init": str(idx)}, limit=600, protocol_ok=True, infra_error=False, state="finished",
                success=success, official_success=success, **extra)


def unchanged():
    # Reduced public R01 pattern. No assets, instructions or source text needed.
    training = {"parent": {}, "candidate": {}}
    for group, idx, ok, hits in (("robotwin", 6, False, 3), ("robotwin", 28, True, 2),
                                 ("robotwin", 2, False, 3), ("libero", 85, True, 2)):
        row = episode(group, idx, ok, partial_log=idx == 6)
        training["parent"][f"b-{group}-{idx}"] = row
        training["candidate"][f"r01-{group}-{idx}"] = dict(row, source_hits={"summary": hits})
    return dict(training=training, comparison=dict(parent=2, candidate=2, gains=[], losses=[]), repeat={},
                recheck=dict(repeated=[], repeated_losses=[], unconfirmed_gains=[], recovered=[],
                             unexposed=[], stable_net=0))


def changed():
    data = unchanged()
    key = ["robotwin", 6]
    row = data["training"]["candidate"]["r01-robotwin-6"]
    row.update(success=True, official_success=True)
    data["comparison"].update(candidate=3, gains=[key])
    data["recheck"].update(repeated=[key], stable_net=1)
    data["repeat"]["r01-robotwin-6-repeat-try2"] = dict(row)
    return data


class TestRoundReview(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def put(self, name, data):
        dest = self.root / (name + ".json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(data))

    @staticmethod
    def core(calls, changed):
        return dict(estimate=dict(calls=0, changed=0), plan=dict(calls=calls, changed=changed),
                    execute=dict(calls=117, changed=0))

    def test_native_output_categories_and_missing_evidence(self):
        rows = [dict(native_core=self.core(n, m)) for n, m in (
            (0, 0), (4, 0), (2, 1), (2, 3), (True, 1), (0, -1))]
        summary = _native_summary(rows + [{}, None])
        self.assertEqual((summary["runs"], summary["unknown_runs"]), (8, 5))
        self.assertEqual(summary["functions"]["plan"], dict(calls=6, changed=1, not_called_runs=1,
                         unchanged_runs=1, changed_runs=1))
        self.assertEqual(summary["functions"]["execute"]["unchanged_runs"], 3)
        self.assertEqual(summary["functions"]["estimate"]["not_called_runs"], 3)

    def test_timed_out_probe_review_is_separate_from_an_episode(self):
        row = dict(op="explore", error=True, result="ResearchTimeout: verifier: Codex timed out after 900s")
        self.put("research/r01-draft/log", [row, dict(row,blocked=True),dict(row,measurement={}),
                                            dict(row,result=row["result"].replace("verifier","evolver"))])
        report = diagnose(self.root, 1)
        self.assertEqual(report["development"]["probe_review_timeouts"], 1)
        self.assertEqual(report["development"]["exploratory_runs"], 0)
        self.assertNotIn("probe_denied", report["development"])
        self.assertIn("review timed out", str(report["next_checks"]))

    def test_probe_preserves_noop_without_explorer_access_or_relabeling_the_parent(self):
        tag, policy = "x0101-libero-85", "d" * 64
        result = json.dumps({tag: episode("libero",85,False,native_core=self.core(4,0))})
        self.put("research/r01-draft/x0101", dict(case=["libero",85],policy=policy,revision="x0101"))
        self.put("research/r01-draft/x0101-audit", dict(allow=True))
        self.put("research/r01-draft/log", [dict(op="explore",tag="libero-85",policy=policy,
                 result=result,measurement=dict(kind="exploration",tag=tag,scored=False,result=result))])
        self.put("r01-draft", dict(sha256="f"*64))
        report = diagnose(self.root,1)
        probes = report["development"]["probe_access_by_policy"]
        self.assertEqual(list(probes),[policy])
        metric = probes[policy]["native_outputs"]
        self.assertEqual(metric["unknown_runs"],0)
        self.assertEqual(metric["functions"]["plan"]["unchanged_runs"],1)
        self.assertEqual(metric["functions"]["plan"]["changed"],0)
        self.assertIn("explicit durations", str(report["next_checks"]))
        self.assertIsNone(report["pilot"])

    def test_aggregate_interventions_are_distinct_from_paired_gains(self):
        data = changed()
        for first, second, label in ((1,1,"both"),(1,0,"first_only"),(0,1,"repeat_only"),(0,0,"neither"),
                                     (0,None,"unknown")):
            with self.subTest(label=label):
                data["training"]["candidate"]["r01-robotwin-6"]["native_core"] = self.core(4,first)
                data["repeat"]["r01-robotwin-6-repeat-try2"]["native_core"] = self.core(3,second)
                self.put("r01-pilot-results",data)
                pilot = diagnose(self.root,1)["pilot"]
                self.assertEqual(pilot["stable_net"],1)
                diff = pilot["native_outputs"]
                self.assertEqual(diff["candidate"]["runs"],4)
                self.assertEqual(diff["candidate"]["unknown_runs"],3)
                self.assertEqual(diff["repeats"]["runs"],1)
                self.assertEqual(diff["paired_changes"]["plan"][label],1)
                self.assertEqual(sum(diff["paired_changes"]["plan"].values()),1)

    def test_panel_uses_identified_runs_for_effects(self):
        _, _, data = self._panel_with_original_gain()
        data["pairs"][0]["behavior"] = {"candidate":{"native_core":self.core(99,99)}}
        data["runs"]["candidate"]["r01-robotwin-6"]["native_core"] = self.core(6,2)
        data["runs"]["repeated"]["r01-robotwin-6-repeat-try2"]["native_core"] = self.core(7,1)
        self.put("r01-transfer",data)
        metrics = diagnose(self.root,1)["public_panel"]["native_outputs"]
        self.assertEqual(metrics["candidate"]["functions"]["plan"]["calls"],6)
        self.assertEqual(metrics["candidate"]["unknown_runs"],47)
        self.assertEqual(metrics["paired_changes"]["plan"]["both"],1)

    def test_deduplicates_protection_failures_and_separates_probes(self):
        error = dict(op="diff", error=True, result="ValueError: Protected runtime decisions changed in file")
        probe = dict(op="explore", measurement=dict(kind="exploration", scored=False))
        self.put("research/r02-draft/log", [error, error, error, dict(op="reset"), probe])
        self.put("r02-decision", {"outcome": "sensitive", "private": "sensitive"})
        (self.root / "r02-private.json").write_text("must never parse this")
        result = diagnose(self.root, 2)
        self.assertNotIn("sensitive", str(result))
        self.assertEqual(result["development"]["protected_edits"], 1)
        self.assertEqual(result["development"]["exploratory_runs"], 1)
        self.assertIsNone(result["pilot"])

    def test_distinguish_refusal_retry_exhaustion_and_blocked_action(self):
        row = dict(op="explore", error=True)
        refused = dict(row, result=json.dumps(dict(allow=False, reason="private text")))
        self.put("research/r07-draft/log", [
            refused, dict(refused, blocked=True),
            dict(row, result="RuntimeError: infrastructure retry limit for public-tag"),
            dict(row, result="ValueError: other"),
        ])
        result = diagnose(self.root, 7)
        self.assertEqual(result["development"]["probe_denied"], 1)
        self.assertEqual(result["development"]["probe_infra_exhausted"], 1)
        self.assertEqual(result["development"]["exploratory_runs"], 0)
        self.assertIsNone(result["pilot"])
        self.assertNotIn("private text", str(result))
        self.assertIn("preflight", str(result["next_checks"]))

    def test_match_denominator_and_unknown(self):
        a = episode("libero", 1, False, partial_log=True)
        b = dict(a, success=True, official_success=True, source_hits={"f": 1})
        data = dict(training=dict(parent={"b-libero-1": a}, candidate={"r01-libero-1": b}),
                    comparison=dict(parent=0, candidate=1, gains=[["libero",1]], losses=[]),
                    repeat={"r01-libero-1-repeat": dict(b)},
                    recheck=dict(repeated=[], repeated_losses=[], stable_net=0, unexposed=[["libero",1]],
                                 unconfirmed_gains=[], recovered=[]))
        self.put("r01-pilot-results", data)
        self.put("r01-verdict", dict(verdicts=[dict(outcome="unknown", reason="sensitive")]))
        result = diagnose(self.root, 1)
        self.assertEqual(result["unknown"], 1)
        self.assertNotIn("sensitive", str(result))
        for key, count in dict(pairs=1, baseline=0, candidate=1, partial_pairs=1, unexposed=1,
                               stable_net=0, with_source_hits=1).items():
            self.assertEqual(result["pilot"][key], count)
        # Recorded selector initial state, no separate seed in this simulator.
        for row in (a, b, *data["repeat"].values()):
            row.update(actual_seed=None, params={"init": "0"})
        self.put("r01-pilot-results", data)
        self.assertEqual(diagnose(self.root, 1)["pilot"]["pairs"], 1)
        for field, value in (("actual_seed", 1), ("official_success", False), ("params", {"init": "1"})):
            self.put("r01-pilot-results", {**data, "training": {**data["training"],
                     "candidate": {"r01-libero-1": {**b, field: value}}}})
            self.assertIsNone(diagnose(self.root, 1)["pilot"])
        data["recheck"]["stable_net"] = 1
        self.put("r01-pilot-results", data)
        self.assertIsNone(diagnose(self.root, 1)["pilot"])
        data["recheck"]["stable_net"] = 0
        b["limit"] += 1
        self.put("r01-pilot-results", data)
        self.assertIsNone(diagnose(self.root, 1)["pilot"])

    def test_null_result_and_source_annotations_are_separate(self):
        data = unchanged()
        self.put("r01-pilot-results", data)
        pilot = diagnose(self.root, 1)["pilot"]
        self.assertEqual((pilot["pairs"], pilot["baseline"], pilot["candidate"]), (4, 2, 2))
        self.assertEqual((pilot["partial_pairs"], pilot["stable_net"], pilot["with_source_hits"]), (1, 0, 4))
        for row, hits in zip(data["training"]["candidate"].values(), [
            {"no": 0, "flag": True, "bad": -1}, {"policy[evaluated]": 8},
            {"weak[usage]": 2, "f[deletion]": 3}, {"policy": 1, "policy[evaluated]": 8},
        ]):
            row["source_hits"] = hits
        self.put("r01-pilot-results", data)
        pilot = diagnose(self.root, 1)["pilot"]
        self.assertEqual((pilot["with_source_hits"], pilot["source_annotations_only"]), (1, 2))

    def test_confirmed_gain_requires_a_matching_independent_repeat(self):
        data = changed()
        self.put("r01-pilot-results", data)
        self.assertEqual(diagnose(self.root, 1)["pilot"]["confirmed_gains"], 1)
        tag, row = next(iter(data["repeat"].items()))
        for bad in [
            {}, {"h-" + tag: row}, {tag.replace("-repeat", ""): row},
            {tag: row, tag.replace("-try2", ""): row},
            {tag: dict(row, success=False, official_success=False)},
            {tag: dict(row, state="invalid")}, {tag: dict(row, infra_error=True)},
            {tag: dict(row, protocol_ok=False)}, {tag: dict(row, limit=1200)},
            {tag: dict(row, actual_seed=3)}, {tag: dict(row, params={})},
            {tag: dict(row, caseSha256="a" * 64)}, {tag: dict(row, official_success=False)},
            {tag: {k: v for k, v in row.items() if k != "official_success"}},
        ]:
            with self.subTest(keys=list(bad)):
                self.put("r01-pilot-results", dict(data, repeat=bad))
                self.assertIsNone(diagnose(self.root, 1)["pilot"])
        for arm in ("parent", "candidate"):
            bad = deepcopy(data)
            del next(iter(bad["training"][arm].values()))["official_success"]
            self.put("r01-pilot-results", bad)
            self.assertIsNone(diagnose(self.root, 1)["pilot"])

    def test_recovered_loss_and_unconfirmed_gain_are_not_stable(self):
        data = changed()
        row = data["training"]["candidate"]["r01-robotwin-28"]
        row.update(success=False, official_success=False)
        data["comparison"].update(candidate=2, losses=[["robotwin", 28]])
        next(iter(data["repeat"].values())).update(success=False, official_success=False)
        data["repeat"]["r01-robotwin-28-repeat"] = dict(row, success=True, official_success=True)
        data["recheck"].update(stable_net=0, repeated=[], recovered=[["robotwin", 28]],
                               unconfirmed_gains=[["robotwin", 6]])
        self.put("r01-pilot-results", data)
        pilot = diagnose(self.root, 1)["pilot"]
        self.assertEqual((pilot["confirmed_gains"], pilot["confirmed_losses"], pilot["stable_net"]), (0, 0, 0))
        data["recheck"].update(recovered=[], repeated_losses=[["robotwin", 28]], stable_net=-1)
        self.put("r01-pilot-results", data)
        self.assertIsNone(diagnose(self.root, 1)["pilot"])

    def _panel_with_original_gain(self):
        import experiment96 as exp
        from evidence96 import instruction_hash
        from promotion96 import transfer

        baseline, candidate = "a" * 64, "b" * 64
        protocol = dict(baseline=baseline)
        proposal = dict(version="r01", stage="candidate", sha256=candidate, baseline=baseline)
        self.put("protocol", protocol)
        self.put("r01-input", dict(targets=[["robotwin", 6]]))
        self.put("r01-candidate", proposal)
        key = ("robotwin", 6)
        delta = dict(parent=0, candidate=1, gains=[key], losses=[])
        score = transfer(delta, {key: True}, [key], exp.panel)
        pairs = []
        runs = dict(baseline={}, candidate={}, repeated={})
        for k, case in exp.panel.items():
            g, i = k
            prompt = f"Pick up object {i}"
            pairs.append(dict(benchmark=g, index=i, instruction=prompt, baseline=False,
                              candidate=k == key, repeated=True if k == key else None))
            row = episode(g, i, False, instructionSha256=instruction_hash(prompt), cameraCalibration=None,
                          policy_revision="base", policySha256=baseline, sources="c"*64, npu_frames=1)
            row.update(params=case["params"], caseSha256=exp.sha(case))
            runs["baseline"][f"b-{g}-{i}"] = row
            trial = dict(row, policy_revision="r01", policySha256=candidate,
                         success=k == key, official_success=k == key)
            runs["candidate"][f"r01-{g}-{i}"] = trial
            if k == key:
                runs["repeated"][f"r01-{g}-{i}-repeat-try2"] = dict(trial)
        return protocol, proposal, dict(score=score, pairs=pairs, runs=runs)

    def test_panel_recalculates_using_archived_rules(self):
        protocol, proposal, current = self._panel_with_original_gain()
        # Pin the historical shape independently of the current score builder.
        legacy = dict(current, score=dict(
            eligible=False, reasons=["净收益尚未跨两类技能或两个平台", "原始样例之外缺少可复现的新增成功"],
            count=48, parent=0, candidate=1, net_gain=1, repeated=[["robotwin", 6]],
            repeated_losses=[], unconfirmed_gains=[], recovered=[], unexposed=[], stable_net=1,
            outside=[], by_skill={"单物移放": 1}, by_platform={"robotwin": 1}))
        self.assertTrue(current["score"]["eligible"])
        v3, v4, unknown = "transfer-v3", "transfer-v4", "transfer-v99"
        for recorded, proposed, accepted in (
            (None, None, current), (v4, None, current), (None, v4, current), (v4, v4, current),
            (v3, None, legacy), (None, v3, legacy), (v3, v3, legacy),
            (v3, v4, None), (v4, v3, None),
            (unknown, None, None), (None, unknown, None), (unknown, unknown, None),
        ):
            self.put("protocol", dict(protocol, rules=recorded) if recorded else protocol)
            self.put("r01-candidate", dict(proposal, rules=proposed) if proposed else proposal)
            for data in (current, legacy):
                with self.subTest(protocol=recorded, candidate=proposed, eligible=data["score"]["eligible"]):
                    self.put("r01-transfer", data)
                    self.assertEqual("public_panel" in diagnose(self.root, 1), data is accepted)

    def test_panel_claim_cannot_replace_recorded_rechecks(self):
        protocol, _, data = self._panel_with_original_gain()
        baseline = protocol["baseline"]
        score, pairs, runs = data["score"], data["pairs"], data["runs"]
        self.put("r01-transfer", data)
        self.assertEqual(diagnose(self.root, 1)["public_panel"]["stable_net"], 1)

        def unknown(bad):
            self.put("r01-transfer", bad)
            self.assertNotIn("public_panel", diagnose(self.root, 1))

        unknown(dict(score=score, pairs=pairs))
        unknown(dict(data, score=dict(score, eligible=not score["eligible"])))
        unknown(dict(data, score=dict(score, by_platform={"robotwin": 2})))
        unknown(dict(data, pairs=[dict(r, benchmark="robotwin", index=i) for i, r in enumerate(pairs)]))
        unknown(dict(data, runs=dict(runs, repeated={})))
        unknown(dict(data, runs=dict(runs, repeated={"r01-robotwin-6": next(iter(runs["repeated"].values()))})))
        for arm in ("baseline", "candidate", "repeated"):
            bad = deepcopy(data)
            next(iter(bad["runs"][arm].values())).pop("instructionSha256")
            unknown(bad)
        for attr, wrong in (("protocol_ok", False), ("official_success", False), ("caseSha256", "0"*64),
                            ("limit", 601), ("actual_seed", 1), ("instructionSha256", "d"*64),
                            ("cameraCalibration", "other"), ("params", {}), ("sources", "e"*64),
                            ("policySha256", baseline), ("policy_revision", "base"), ("npu_frames", 0)):
            with self.subTest(attr=attr):
                bad = deepcopy(data)
                next(iter(bad["runs"]["repeated"].values()))[attr] = wrong
                unknown(bad)
        for result in (False, None):
            bad = deepcopy(data)
            next(r for r in bad["pairs"] if r["repeated"] is not None)["repeated"] = result
            unknown(bad)
        self.put("r01-input", dict(targets=[["robotwin", 28]]))
        unknown(data)

    def test_one_xyz_pattern_does_not_hide_other_episodes(self):
        data = unchanged()
        first, second, *_ = data["training"]["candidate"].values()
        for row, reads in ((first, 1), (second, 0)):
            row["explorer_access"] = dict(partial=False, xyz_odom=dict(
                requests=1, verified_f0=1, read_patterns=reads, ok_with_read_pattern=reads))
        self.put("r01-pilot-results", data)
        result = diagnose(self.root, 1)
        access = result["pilot"]["candidate_access"]
        self.assertEqual(access["xyz_verified_without_read_runs"], 1)
        self.assertEqual(access["xyz_odom"]["ok_with_read_pattern"], 1)
        self.assertTrue(any("Replay" in action for action in result["next_checks"]))

    def test_legacy_absence_is_not_a_negative_grip_observation(self):
        def claim(**values):
            return dict(false_completion=True, success=False, reason="agent_done", completion_claimed=True,
                        explorer_access=dict(partial=False, **values))
        result = _access([claim(rendered={}), claim(rendered={}, grip_channels_checked=True),
                          claim(rendered={"single_grip_false": {"count": 15}}),
                          claim(rendered={"single_grip_true": {"count": False}})])
        self.assertEqual(result["false_completion_runs"], 4)
        self.assertEqual(result["false_completion_with_arm_feedback"], 1)
        self.assertEqual(result["false_completion_arm_feedback_unknown"], 2)
        self.assertEqual(result["false_completion_no_arm_feedback"], 1)

    def test_routes_separate_atomic_actions_and_rejected_programs(self):
        def row(**routes):
            return dict(explorer_access=dict(partial=True, motion_routes=routes))
        sent = dict(requests=3, receipts=2, feasible=2, jobs=1, sent=1)
        refused = dict(requests=1, receipts=1, feasible=0, jobs=0, sent=0)
        result = _access([row(program=refused, gripper=sent), row(program=sent, explicit=sent),
                          row(program=dict(sent, jobs=False)), row(explicit=dict(sent, jobs=0)),
                          row(program=refused), dict(explorer_access={})])
        self.assertEqual(result["motion_route_runs"], 3)
        self.assertEqual(result["runs_without_program_send"], 1)
        self.assertEqual(result["motion_routes"]["program"],
                         dict(requests=5, receipts=4, feasible=2, jobs=1, sent=1))
        self.assertEqual(result["motion_routes"]["explicit"], sent)
        self.assertEqual(result["motion_routes"]["gripper"], sent)

    def test_false_completion_feedback_is_diagnostic_only(self):
        data = unchanged()
        episode = data["training"]["candidate"]["r01-robotwin-6"]
        episode.update(false_completion=True, completion_claimed=True, reason="agent_done",
                       explorer_access=dict(rendered={"holding_L_only": {"count": 2}}, partial=False))
        self.put("r01-pilot-results", data)
        report = diagnose(self.root, 1)
        self.assertEqual(report["pilot"]["candidate_access"]["false_completion_with_arm_feedback"], 1)
        self.assertEqual(report["pilot"]["stable_net"], 0)
        self.assertIn("TASK_COMPLETE", str(report["next_checks"]))
        episode["completion_claimed"] = None
        self.put("r01-pilot-results", data)
        self.assertNotIn("TASK_COMPLETE", str(diagnose(self.root, 1)["next_checks"]))

    def test_repeated_score_and_observed_delivery_are_independent(self):
        data = changed()
        first = data["training"]["candidate"]["r01-robotwin-6"]
        again = next(iter(data["repeat"].values()))
        first["explorer_access"] = dict(partial=True, waypoint_budget=dict(
            registered=3, next_predict=3, budget_returned=3, budget_next_predict=3))
        for second, status in ((dict(partial=False), "one_only"), (dict(partial=True), "unknown"),
                               (first["explorer_access"], "both")):
            again["explorer_access"] = second
            self.put("r01-pilot-results", data)
            result = diagnose(self.root, 1)
            self.assertEqual(result["pilot"]["stable_net"], 1)
            self.assertEqual(result["pilot"]["repeat_delivery"][status], 1)
            self.assertEqual("just one attempt" in str(result["next_checks"]), status == "one_only")
        first["explorer_access"] = dict(partial=False)
        again["explorer_access"] = dict(partial=False, python_reply_fields={"0"*16: dict(count=2)})
        self.put("r01-pilot-results", data)
        result = diagnose(self.root, 1)
        self.assertEqual(result["pilot"]["repeat_delivery"]["one_only"], 1)
        self.assertNotIn("0"*16, str(result))

    def test_absent_and_incomplete_budget_replies_are_separate(self):
        data = changed()
        first = data["training"]["candidate"]["r01-robotwin-6"]
        again = next(iter(data["repeat"].values()))
        # Same shape as a public probe with 13 verified registrations and no clock.
        absent = dict(partial=False, waypoint_budget=dict(
            registered=13, next_predict=13, budget_returned=0, budget_next_predict=0))
        first["explorer_access"] = absent
        invalid = dict(absent, waypoint_budget=dict(absent["waypoint_budget"], registered=12))
        for second, status in ((absent, "neither"), (dict(absent, partial=True), "unknown"),
                               (None, "unknown"), (dict(partial=False), "no_paired_registration"),
                               (invalid, "unknown"), (dict(absent, waypoint_budget=None), "unknown")):
            with self.subTest(status=status):
                again["explorer_access"] = second
                self.put("r01-pilot-results", data)
                result = diagnose(self.root, 1)
                trial = result["pilot"]
                self.assertEqual(trial["stable_net"], 1)
                for channel in ("repeat_delivery", "repeat_waypoint_budget"):
                    self.assertEqual(trial[channel][status], 1)
                    self.assertEqual(sum(trial[channel].values()), 1)
                self.assertEqual("without a budget" in str(result["next_checks"]), status == "neither")

    @staticmethod
    def fields(*names):
        from hashlib import sha256
        return dict(partial=False, verified_cells=2, python_reply_fields={
            sha256(name.encode("ascii")).hexdigest()[:16]:
            dict(count=1, first_tool=3, first_cell=2, calls_at_reply=4) for name in names
        })

    def test_named_delivery_independent_of_other_fields_and_credit(self):
        data = changed()
        first = data["training"]["candidate"]["r01-robotwin-6"]
        again = next(iter(data["repeat"].values()))
        for left, right, legacy, one, two in (
            (self.fields("other"), self.fields("other"), "both", "not_observed", "not_observed"),
            (self.fields("target"), self.fields("other", "target"), "one_only", "observed", "observed"),
            (self.fields("target"), self.fields("other"), "one_only", "observed", "not_observed"),
            (self.fields("target"), dict(partial=True), "unknown", "observed", "unknown"),
            (self.fields("target"), dict(partial=False), "one_only", "observed", "unknown"),
        ):
            first["explorer_access"], again["explorer_access"] = left, right
            self.put("r01-pilot-results", data)
            original = diagnose(self.root, 1)
            trial = diagnose(self.root, 1, reply_field="target")
            report = trial["pilot"].pop("reply_field")
            self.assertEqual(trial, original)
            self.assertEqual(trial["pilot"]["repeat_delivery"][legacy], 1)
            self.assertEqual(trial["pilot"]["stable_net"], 1)
            self.assertEqual(report["by_outcome"], {"repeated": {one: {two: 1}}})
            self.assertEqual(sum(report["candidate"].values()), 4)
            self.assertEqual(report["baseline"], {"unknown": 4})

    def test_named_delivery_coverage_is_separate_from_motion(self):
        data = changed()
        row = data["training"]["candidate"]["r01-robotwin-6"]
        for partial, coverage, expected in (
            (True, True, "not_observed"), (True, False, "unknown"),
            (False, False, "unknown"), (True, 1, "unknown"), (False, "yes", "unknown"),
        ):
            row["explorer_access"] = dict(self.fields("other"), partial=partial,
                                           python_reply_fields_complete=coverage)
            self.put("r01-pilot-results", data)
            trial = diagnose(self.root, 1, reply_field="target")
            report = trial["pilot"].pop("reply_field")
            self.assertEqual(trial, diagnose(self.root, 1))
            self.assertEqual(report["candidate"].get(expected), 4 if expected == "unknown" else 1)

    def test_named_delivery_rejects_untrusted_metadata(self):
        data = changed()
        access = self.fields("target")
        first = data["training"]["candidate"]["r01-robotwin-6"]
        first["explorer_access"] = access
        item = next(iter(access["python_reply_fields"].values()))
        for name, value in (("count", True), ("first_cell", 3), ("calls_at_reply", 2), ("first_tool", 4097)):
            with patch.dict(item, {name:value}):
                self.put("r01-pilot-results", data)
                trial = diagnose(self.root, 1, reply_field="target")["pilot"]
                self.assertEqual(trial["reply_field"]["candidate"], {"unknown":4})
        for bad in ("result", "trialClock", "private-key", "password", "A"*65, ""):
            with self.assertRaises(ValueError):
                diagnose(self.root, 1, reply_field=bad)

    def test_panel_named_delivery_uses_matching_task_and_attempt(self):
        _, _, data = self._panel_with_original_gain()
        row = next(r for r in data["pairs"] if (r["benchmark"],r["index"]) == ("robotwin",6))
        row["behavior"] = {"candidate":{"explorer_access":self.fields("target")},
                           "repeated":{"explorer_access":self.fields("other")}}
        self.put("r01-transfer", data)
        old = diagnose(self.root, 1)
        new = diagnose(self.root, 1, reply_field="target")
        detail = new["public_panel"].pop("reply_field")
        self.assertEqual(detail["by_outcome"], {"repeated":{"observed":{"not_observed":1}}})
        self.assertEqual(detail["candidate"], {"unknown":47,"observed":1})
        self.assertEqual(new, old)

    def test_matching_extra_fields_do_not_hide_budget_non_delivery(self):
        data = changed()
        for row in [data["training"]["candidate"]["r01-robotwin-6"], *data["repeat"].values()]:
            row["explorer_access"] = dict(partial=False, python_reply_fields={"a"*16: dict(count=2)},
                                          waypoint_budget=dict(registered=1, next_predict=0,
                                                               budget_returned=0, budget_next_predict=0))
        self.put("r01-pilot-results", data)
        result = diagnose(self.root, 1)["pilot"]
        self.assertEqual(result["repeat_delivery"]["both"], 1)
        self.assertEqual(result["repeat_waypoint_budget"]["neither"], 1)

    def test_clock_then_direct_prediction_is_diagnostic_only(self):
        data = unchanged()
        rows = list(data["training"]["candidate"].values())
        for i, count in enumerate((1, 0, 4)):
            rows[i]["explorer_access"] = dict(partial=False, prediction_requests=dict(
                explicit=i, program=1, other=0), waypoint_budget=dict(
                registered=1, next_predict=1, budget_returned=count, budget_next_predict=count))
        self.put("r01-pilot-results", data)
        report = diagnose(self.root, 1)
        self.assertEqual(report["pilot"]["candidate_access"]["waypoint_budget"], dict(
            registered=2, next_predict=2, budget_returned=1, budget_next_predict=1))
        self.assertEqual(report["pilot"]["candidate_access"]["prediction_requests"], dict(
            explicit=3, program=3, other=0))
        self.assertEqual(report["pilot"]["stable_net"], 0)
        self.assertIn("next decision", str(report["next_checks"]))

    def test_geometry_delivery_alone_is_not_adoption_or_a_score(self):
        tag = "x0300-libero-99"
        xyz = dict(requests=6, verified_f0=6, read_patterns=0, ok_with_read_pattern=0)
        entry = dict(explorer_access=dict(xyz_odom=xyz, partial=False), source_hits={"helper": 144},
                     success=True, instruction="untrusted")
        probe = dict(op="explore", result=json.dumps({tag: entry}),
                     measurement=dict(kind="exploration", tag=tag, scored=False, result="{clipped"))
        self.put("research/r03-draft/log", [probe])
        result = diagnose(self.root, 3)
        self.assertIsNone(result["pilot"])
        self.assertNotIn("untrusted", str(result))
        self.assertEqual(result["development"]["probe_access"]["xyz_odom"], xyz)
        self.assertIn("Replay", result["next_checks"][0])
        probe["measurement"]["tag"] = "h-x0300-libero-99"
        self.put("research/r03-draft/log", [probe])
        self.assertNotIn("probe_access", diagnose(self.root, 3)["development"])

    def test_next_round_sees_only_public_diagnosis_and_resumes_without_repeating(self):
        import campaign96 as c
        import roles96
        from research_session import Lab

        self.enterContext(patch.object(c, "STATE", self.root))
        self.enterContext(patch.object(roles96, "STATE", self.root))
        panel = {("libero", 0): dict(success=False)}
        self.enterContext(patch.object(c, "base", {"robot": ""}))
        self.enterContext(patch.object(c, "policysha", return_value="p"))
        self.enterContext(patch.object(c, "panel", panel))
        self.enterContext(patch.object(c, "endpoint"))
        self.enterContext(patch.object(c, "call"))
        self.enterContext(patch.object(c, "discovery", return_value=panel))
        self.enterContext(patch.object(c, "round_limit", return_value=2))
        calls = []

        def run(n, history, baseline):
            calls.append(n)
            if n == 2:
                feedback = Lab.feedback(type("Reader", (), dict(history=history))())
                self.assertIn("diagnosis", feedback)
                self.assertIn("protected_edits", feedback)
                self.assertNotIn("private-value", feedback)
            return dict(round=n, outcome="private-value", stage="draft")

        self.enterContext(patch.object(c, "decision", run))
        c.campaign()
        self.assertEqual(calls, [1, 2])
        self.assertTrue((self.root/"r02-diagnosis.json").exists())
        self.put("progress", dict(complete=False))
        c.campaign()
        self.assertEqual(calls, [1, 2])

    def test_terminal_decision_stops_even_during_a_continuation_and_on_resume(self):
        import campaign96 as c
        import roles96

        self.enterContext(patch.object(c, "STATE", self.root))
        self.enterContext(patch.object(roles96, "STATE", self.root))
        panel = {("libero", 0): dict(success=False)}
        self.enterContext(patch.object(c, "panel", panel))
        self.enterContext(patch.object(c, "endpoint"))
        self.enterContext(patch.object(c, "call"))
        self.enterContext(patch.object(c, "discovery", return_value=panel))
        self.put("protocol", dict(rules=c.RULESET, baseline=c.policysha(c.base),
                                  engine=c.os.getenv("STEWARD_EGO_ENGINE", "bridge")))
        self.put("r01-input", {})
        self.put("continuation", dict(resume_round=1, additional_rounds=2, baseline=c.policysha(c.base)))
        run = self.enterContext(patch.object(c, "decision", return_value=dict(
            round=1, stage="candidate", closed=True, outcome="terminal")))
        c.campaign()
        self.put("progress", dict(complete=False))
        c.campaign()
        self.assertEqual(run.call_count, 1)
        self.assertFalse((self.root / "r02-decision.json").exists())

    def test_legacy_credit_is_not_independent_proof_of_exposure(self):
        data = changed()
        self.put("r01-pilot-results", data)
        audit = diagnose(self.root, 1)["pilot"]["exposure_check"]
        self.assertEqual(audit, dict(status="insufficient", checked_pairs=0, verified_stable_net=None))
        for marker in ("rule[evaluated]", "rule[usage]"):
            for row in (data["training"]["candidate"]["r01-robotwin-6"], *data["repeat"].values()):
                row["source_hits"] = {marker: 100}
            self.put("r01-pilot-results", data)
            self.assertIsNone(diagnose(self.root, 1)["pilot"])

    def _research_trial(self, first, repeat, *, deletion=False, lines=None, loss=False, exclude=False,
                        visits=None, joint_rules=None, runtime_only=False):
        import campaign96 as c
        import research_policy
        import research_workspace as workspace
        import roles96
        from round_review import _policy_digest

        name = "src/steward/ego/geometry.py"
        initial = "def f(x):\n    y = x + 1\n    return x\n"
        edited = "def f(x):\n    return x\n" if deletion else initial.replace("return x", "return y")
        if visits is not None:
            edited = ('def f(x):\n    y = x + 1\n    row = {}\n    if y > 0:\n'
                      '        row["unpublished"] = ("should not "\n'
                      '                              "be sent")\n    return row\n')
        source = workspace.patch_sha256({name: initial})
        frozen = dict(guidance="", helpers="", guards="", core="default",
                      robot=json.dumps(dict(source=source, changes={})))
        candidate = dict(frozen, robot=json.dumps(dict(source=source, changes={name: edited})))
        if runtime_only:
            from core96 import DEFAULT_SOURCE
            frozen["core"] = DEFAULT_SOURCE
            candidate = dict(frozen, guidance="@omit=recent\n")
        if joint_rules:
            candidate["guidance"] = "Check the surface before moving."
        base, trial = _policy_digest(frozen), _policy_digest(candidate)
        self.put("protocol", dict(baseline=base, research=True, rules=joint_rules or "transfer-v4"))
        self.put("r01-draft", dict(version="r01", sha256=trial, baseline=base, policy=candidate))
        case, tag = ("robotwin", 6), "r01-robotwin-6"
        control = episode(*case, loss, tag="b-robotwin-6", policySha256=base, instructionSha256="f"*64)
        if lines is not None:
            control["source_lines"] = {name: lines}
        proposed = dict(control, tag=tag, policySha256=trial, success=not loss, official_success=not loss)
        again = dict(proposed, tag=tag+"-repeat-try2")
        if runtime_only:
            for row in (control, proposed, again):
                row.update(promptSha256="1"*64, templateSha256="2"*64)
        if joint_rules:
            control.update(promptSha256="1"*64, templateSha256="2"*64)
            for row in (proposed, again):
                row.update(promptSha256="3"*64, templateSha256="4"*64)
                row["source_hits"] = {}
        for row, choice in ((proposed, first), (again, repeat)):
            if choice is not None:
                row["source_hits"] = {name + "@" + choice: 2}
        comparison = dict(parent=int(loss), candidate=int(not loss), losses=[case] if loss else [],
                          gains=[] if loss else [case])
        data = dict(candidate_policy=candidate, comparison=comparison,
                    training=dict(parent={control["tag"]:control}, candidate={tag:proposed}),
                    repeat={again["tag"]:again}, recheck=dict(
                        repeated=[case] if not loss and not exclude else [],
                        repeated_losses=[case] if loss and not exclude else [],
                        stable_net=0 if exclude else (-1 if loss else 1),
                        unexposed=[case] if exclude else [], recovered=[], unconfirmed_gains=[]))
        pair = {"base": {case:control}, "r01": {case:proposed}}
        if visits is not None:
            from campaign96 import _pilot_archive
            # The public summaries have no raw line data.
            pair["r01"][case] = dict(proposed, source_lines={name: visits[0]})
            again = dict(again, source_lines={name: visits[1]})
            data = _pilot_archive(data, pair, {case: again}, "r01")
        with (patch.object(c, "STATE", self.root), patch.object(roles96, "STATE", self.root),
              patch.object(c, "base", frozen), patch.object(c, "files", lambda x:x),
              patch.object(workspace, "readable_files", return_value=[name]),
              patch.object(research_policy, "original", return_value=initial)):
            c._archive_exposure(1, "pilot", pair, {case:again}, data)
        self.put("r01-pilot-results", data)
        report = diagnose(self.root, 1)
        self.assertNotIn("geometry.py", str(report))
        return report["pilot"]

    def test_runtime_omission_needs_delivery_evidence_even_with_matching_policy(self):
        # An unchanged prompt and three matching policy records say nothing
        # about whether Explorer ever received the altered ego_state response.
        for loss in (False, True):
            with self.subTest(loss=loss):
                pilot = self._research_trial(None, None, loss=loss, runtime_only=True)
                self.assertEqual(pilot["stable_net"], -1 if loss else 1)
                audit = pilot["exposure_check"]
                self.assertEqual(audit["status"], "insufficient")
                self.assertEqual(audit["runtime_delivery"], "unknown")
                self.assertEqual(audit["checked_pairs"], 0)
                self.assertIsNone(audit["verified_stable_net"])

    def test_joint_prompt_rerouting_is_scored_symmetrically_and_legacy_records_stay_sealed(self):
        for loss in (False, True):
            with self.subTest(loss=loss):
                audit = self._research_trial(None, None, loss=loss, joint_rules="transfer-v4")
                self.assertEqual(audit["exposure_check"]["verified_stable_net"], -1 if loss else 1)
                legacy = self._research_trial(None, None, loss=loss, joint_rules="transfer-v3", exclude=True)
                self.assertEqual(legacy["exposure_check"]["verified_stable_net"], 0)

    def test_field_coverage_is_separate_from_function_coverage_and_outcome(self):
        for loss in (False, True):
            for lines, expected in (([3, 4, 5], "visited"), ([3, 4], "missed"),
                                    ([], "unknown"), ([2], "unknown"), ([True], "unknown"),
                                    ([4, 3, 5], "unknown")):
                with self.subTest(loss=loss, lines=lines):
                    pilot = self._research_trial("f", "f", loss=loss, visits=([3, 4], lines))
                    check = pilot["exposure_check"]
                    self.assertEqual(check["literal_field_sites"], 1)
                    self.assertEqual(check["field_visits_by_outcome"], {
                        "repeated_losses" if loss else "repeated": {"missed": {expected: 1}}})
                    self.assertEqual(check["verified_stable_net"], -1 if loss else 1)
                    diagnosis = diagnose(self.root, 1)
                    self.assertIn("field assignment", str(diagnosis["next_checks"]))
                    for word in ("unpublished", "should not be sent", "geometry.py"):
                        self.assertNotIn(word, str(diagnosis))

    def test_condition_coverage_does_not_establish_body_coverage_or_change_a_score(self):
        for loss, group in ((False, "repeated"), (True, "repeated_losses")):
            for other, visit in (([3, 4, 5], "body_visited"), ([4], "condition_only"),
                                 ([5], "unknown"), ([], "unknown"), ([4, 4], "unknown")):
                with self.subTest(loss=loss, lines=other):
                    audit = self._research_trial("f", "f", loss=loss, visits=([3, 4], other))
                    check = audit["exposure_check"]
                    self.assertEqual(check["guarded_sites"], 1)
                    self.assertEqual(check["guarded_visits_by_outcome"], {group: {"condition_only": {visit: 1}}})
                    self.assertEqual(check["verified_stable_net"], -1 if loss else 1)
                    self.assertIn("changed condition", str(diagnose(self.root, 1)["next_checks"]))

    def test_guarded_replacement_needs_separate_lines_and_two_changes(self):
        from round_review import _changed_methods, _guarded_sites
        from research_workspace import patch_sha256
        name = "src/steward/ego/geometry.py"
        text = "def f(x, note):\n    return note\n"

        def sites(body, before=text):
            raw = {name: before}
            def policy(changes):
                return dict(robot=json.dumps(dict(source=patch_sha256(raw), changes=changes)))
            after = policy({name: text.replace("return note", body + "\n    return note")})
            return _guarded_sites(_changed_methods(raw, policy({}), after), raw, after)

        body = 'if x:\n        note = note.replace("a",\n                            "b")'
        self.assertEqual(sites(body), {name + "@f": {(2, 3)}})
        self.assertFalse(sites(body, text.replace("return note", 'if x:\n        note = 3\n    return note')))
        for ambiguous in ('if x: note = 3', 'if x:\n        note = 3; note = 4',
                          'if (x\n        and note):\n        note = 4', 'if x:\n        pass'):
            self.assertFalse(sites(ambiguous), ambiguous)

    def test_changed_coverage_cannot_be_attached_to_a_different_attempt(self):
        self._research_trial("f", "f", visits=([3, 4], [3, 4, 5]))
        packet = json.loads((self.root / "r01-pilot-exposure.json").read_bytes())
        a, b = (packet["runs"][key] for key in ("r01-robotwin-6", "r01-robotwin-6-repeat-try2"))
        a["source_lines"] = b["source_lines"]
        self.put("r01-pilot-exposure", packet)
        self.assertIsNone(diagnose(self.root, 1)["pilot"])

    def test_inline_or_dynamic_writes_do_not_identify_a_literal_assignment_site(self):
        from round_review import _changed_methods, _literal_sites
        from research_workspace import patch_sha256
        name = "src/steward/ego/geometry.py"
        text = 'def f(row, x):\n    row["same"] = "old"\n    return row\n'
        raw = {name: text}
        def policy(changes):
            return dict(robot=json.dumps(dict(source=patch_sha256(raw), changes=changes)))
        for body in ('if x: row["flag"] = 3', 'row[x] = 4', 'row["key"] = x',
                     'row["flag"] = 3; row["alias"] = 5', 'if x:\n        row["key"] = call()'):
            after = policy({name: text.replace("return row", body + "\n    return row")})
            methods = _changed_methods(raw, policy({}), after)
            self.assertFalse(_literal_sites(methods, raw, after), body)

    def test_pilot_archive_preserves_identity_without_changing_role_input(self):
        from campaign96 import _pilot_archive

        data = changed()
        original = deepcopy(data)
        def raw(rows, rev):
            return {(r["g"], r["index"]): dict(r, tag=tag, policy_revision=rev,
                                               policySha256=("a" if rev == "base" else "b") * 64)
                    for tag, r in rows.items()}
        pair = {rev: raw(data["training"][name], rev)
                for rev, name in (("base", "parent"), ("r01", "candidate"))}
        again = raw(data["repeat"], "r01")
        archive = _pilot_archive(data, pair, again, "r01")
        self.assertEqual(data, original)
        for rev, group in (("base", archive["training"]["parent"]),
                           ("r01", archive["training"]["candidate"]), ("r01", archive["repeat"])):
            for tag, row in group.items():
                self.assertEqual(row["tag"], tag)
                self.assertEqual(row["policy_revision"], rev)
                self.assertEqual(row["policySha256"], ("a" if rev == "base" else "b") * 64)

    def test_conflicting_policy_row_cannot_inherit_credit_from_a_correct_packet(self):
        from evidence96 import digest

        self._research_trial("f", "f")
        data = json.loads((self.root / "r01-pilot-results.json").read_bytes())
        packet = json.loads((self.root / "r01-pilot-exposure.json").read_bytes())
        parent, candidate, repeat = (next(iter(group.values())) for group in
                                     (*data["training"].values(), data["repeat"]))
        def audit():
            self.put("r01-pilot-results", data)
            self.put("r01-pilot-exposure", dict(packet, measurement=digest(data)))
            return diagnose(self.root, 1)["pilot"]
        for row, other in ((parent, candidate), (candidate, parent), (repeat, parent)):
            with patch.dict(row, policySha256=other["policySha256"]):
                self.assertIsNone(audit())
            with patch.dict(row):
                del row["policySha256"]
                result = audit()
                self.assertEqual(result["stable_net"], 1)
                self.assertEqual(result["exposure_check"], dict(
                    status="insufficient", checked_pairs=0, verified_stable_net=None))
        self.assertEqual(audit()["exposure_check"]["status"], "verified")

    def test_research_credit_needs_same_changed_method_in_both_attempts(self):
        for loss in (True, False):
            pilot = self._research_trial("f", "f", loss=loss)
            self.assertEqual(pilot["exposure_check"], dict(
                status="verified", checked_pairs=1, verified_stable_net=-1 if loss else 1))
        for first, repeat in (("f", "other"), ("other", "other"), ("f", "f[evaluated]")):
            self.assertIsNone(self._research_trial(first, repeat))
        self.assertIsNone(self._research_trial("f", "f", loss=True, exclude=True))
        audit = self._research_trial("f", "f[evaluated]", exclude=True)["exposure_check"]
        self.assertEqual(audit["verified_stable_net"], 0)
        missing = self._research_trial("f", None)
        self.assertIsNone(missing["exposure_check"]["verified_stable_net"])
        self.assertEqual(missing["exposure_check"]["status"], "insufficient")
        unknown = self._research_trial("f", "f[uncomparable]", exclude=True)
        self.assertEqual(unknown["exposure_check"]["status"], "insufficient")
        self.put("public-frozen-policy", {"policy": {}, "originals": {}})
        self.assertIsNone(diagnose(self.root, 1)["pilot"])

    def test_deletion_needs_the_exact_baseline_line(self):
        def audit(lines):
            return self._research_trial("f[deletion]", "f[deletion]", deletion=True, lines=lines)

        self.assertEqual(audit([2])["exposure_check"]["verified_stable_net"], 1)
        self.assertEqual(audit(None)["exposure_check"]["status"], "insufficient")
        self.assertIsNone(audit([3]))

    def test_full_panel_exposure_uses_public_records_for_the_same_attempt(self):
        import campaign96 as c
        import experiment96 as exp
        import roles96
        from evidence96 import digest, instruction_hash
        from promotion96 import transfer

        self._research_trial("f", "f", loss=True)
        draft = json.loads((self.root / "r01-draft.json").read_bytes())
        frozen = json.loads((self.root / "public-frozen-policy.json").read_bytes())
        self.put("r01-candidate", dict(draft, stage="candidate"))
        key = ("robotwin", 6)
        self.put("r01-input", dict(targets=[key]))
        delta = dict(parent=1, candidate=0, gains=[], losses=[key])
        score = transfer(delta, {key: False}, [key], exp.panel)
        runs = dict(baseline={}, candidate={}, repeated={})
        pair, repeats, pairs = {"base": {}, "r01": {}}, {}, []
        for k, case in exp.panel.items():
            g, idx = k
            text = f"Public test {idx}"
            control = episode(g, idx, k == key, instructionSha256=instruction_hash(text),
                              sources="a"*64, npu_frames=1, cameraCalibration=None,
                              policy_revision="base", policySha256=draft["baseline"])
            control.update(params=case["params"], caseSha256=digest(case))
            proposed = dict(control, success=False, official_success=False, policy_revision="r01",
                            policySha256=draft["sha256"])
            pairs.append(dict(benchmark=g, index=idx, instruction=text, baseline=k == key,
                              candidate=False, repeated=False if k == key else None))
            for rev, arm, row in (("base", "baseline", control), ("r01", "candidate", proposed)):
                tag = exp.basename(rev, k)
                runs[arm][tag] = row
                pair[rev][k] = dict(row, tag=tag)
            if k == key:
                pair["r01"][k]["source_hits"] = {"src/steward/ego/geometry.py@f": 1}
                tag = exp.basename("r01", k, repeat=True)
                runs["repeated"][tag] = dict(proposed)
                repeats[k] = dict(pair["r01"][k], tag=tag)
        data = dict(score=score, pairs=pairs, runs=runs)
        self.put("r01-transfer", data)

        def audit():
            with (patch.object(c, "STATE", self.root), patch.object(roles96, "STATE", self.root),
                  patch.object(c, "base", frozen["policy"])):
                c._archive_exposure(1, "panel", pair, repeats, data)
            return diagnose(self.root, 1).get("public_panel")

        self.assertEqual(audit()["exposure_check"]["verified_stable_net"], -1)
        repeats[key].pop("source_hits")
        self.assertEqual(audit()["exposure_check"]["status"], "insufficient")
        repeats[key]["source_hits"] = {"src/steward/ego/geometry.py@f[evaluated]": 1}
        self.assertIsNone(audit())
        repeats[key]["tag"] += "-try3"
        self.assertIsNone(audit())

    def test_same_policy_cannot_relabel_an_earlier_round_or_retry(self):
        from round_review import _pilot

        data = changed()
        training = data["training"]
        training["candidate"] = {tag.replace("r01-", "r07-"): row
                                 for tag, row in training["candidate"].items()}
        data["repeat"] = {tag.replace("r01-", "r07-"): row for tag, row in data["repeat"].items()}
        # Legacy summaries lack both fields.
        self.assertIsNotNone(_pilot(data, "r07"))
        for group, revision in ((training["parent"], "base"), (training["candidate"], "r07"),
                                (data["repeat"], "r07")):
            for tag, row in group.items():
                row.update(tag=tag, policy_revision=revision,
                           policySha256=("a" if revision == "base" else "b") * 64)
        self.assertIsNotNone(_pilot(data, "r07"))
        for group, tag, old in ((training["parent"], "b-robotwin-6", "b-robotwin-6-try2"),
                                (training["candidate"], "r07-robotwin-6", "r01-robotwin-6"),
                                (data["repeat"], "r07-robotwin-6-repeat-try2", "r07-robotwin-6-repeat")):
            for field, bad in (("tag", old), ("policy_revision", "r01"), ("policySha256", "d"*64),
                               ("tag", None), ("policy_revision", None), ("policySha256", None)):
                with self.subTest(tag=tag, field=field, value=bad), patch.dict(group[tag], {field: bad}):
                    self.assertIsNone(_pilot(data, "r07"))
