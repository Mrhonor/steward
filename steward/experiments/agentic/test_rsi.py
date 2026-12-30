"""Offline verification. No jobs launched and no external service contacted."""

from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import actors96
import campaign96
import catalog96
import evidence96
import experiment96 as exp
import link96
import live96
import roles96
import rpc96
import rsi_worker as worker
import telemetry
import promotion96
import validation_cases


def preflight(checks, decision="trial"):
    return dict(
        decision=decision,
        abstraction=dict(
            invariant="pose change", dependencies="synchronized measurements", task_independent=True
        ),
        transfer=dict(
            mechanism="relative motion", trigger="support changes", abstain="occlusion", plausible=True
        ),
        effectiveness=dict(prediction="more port successes", falsifier="no gain"),
        coaching=dict(remove="task names", replace_with="support relation", verify="measure after release"),
        feedback="Check geometry",
        checks=checks,
    )


class TestRSI(unittest.TestCase):
    def test_frozen_task_sets(self):
        self.assertEqual(len(exp.public), 337)
        self.assertEqual(catalog96.build(), exp.public)
        self.assertEqual(len(exp.panel), 48)
        reserved = exp.controls_private()
        self.assertEqual(len(reserved), 12)
        self.assertTrue(set(reserved).isdisjoint(exp.catalog))
        self.assertTrue(exp.panel.keys() <= exp.catalog.keys())
        self.assertEqual((link96.ROOT / "revisions/base/guidance.txt").read_bytes(), b"")

    def test_reviewed_labels_preserve_validation_and_reject_local_changes(self):
        taxonomy = catalog96.load_taxonomy()
        validation_cases.validate_coverage(taxonomy)
        with TemporaryDirectory() as root:
            path = Path(root) / "src/steward/world/scene_taxonomy.json"
            path.parent.mkdir(parents=True)
            taxonomy["groups"]["libero"]["train"].reverse()
            path.write_text(json.dumps(taxonomy), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Unexpected source revision"):
                catalog96.load_taxonomy(Path(root))

    def test_evidence_and_inputs_remain_public(self):
        self.assertEqual(evidence96.evidence("h-r01-libero-0"), evidence96.DENIED)
        self.assertEqual(evidence96.evidence("../outside"), evidence96.DENIED)
        for item in ({"payload": [{"verifier_only": True}]}, {"h-b-libero-1": {}}, {"split": "validation"}):
            with self.assertRaises(ValueError):
                actors96._public(item)
        with self.assertRaises(AssertionError):
            exp.summarize({next(iter(exp.panel)): {"tag": "h-b-libero-1"}})

    def test_component_restrictions(self):
        actors96._component("def rsi_check(x): return abs(x)", "rsi_check(x)")
        for source in (
            "import os",
            "def rsi_check(x): return x.method()",
            "def rsi_check(x): return y",
            "def helper(x): return x",
        ):
            with self.assertRaises(ValueError):
                actors96._component(source, "rsi_check(x)")

    def test_verifier_rejects_private_and_noncatalog_cases(self):
        check = dict(
            benchmark="libero",
            index=-1,
            risk="risk",
            trigger="trigger",
            expectation="expectation",
            failure="failure",
            inconclusive="unknown",
        )
        check["kind"] = "transfer"
        with patch.object(actors96, "_ask", return_value=preflight([check])):
            with self.assertRaises(ValueError):
                actors96.review({}, roles96.base, {}, exp.public, [])

    def test_rejects_mismatched_pair(self):
        row = dict(caseSha256="1" * 64, actual_seed=2, sources="2" * 64, limit=100, cameraCalibration="v1",
                   protocol_ok=True, instructionSha256=evidence96.instruction_hash("Pick up the cup"))
        exp.compare(row, row)
        with self.assertRaises(ValueError):
            exp.compare(row, dict(row, instructionSha256="b" * 64))
        for key, invalid in (("instructionSha256", None), ("instructionSha256", "short"),
                             ("limit", 0), ("limit", None), ("limit", True),
                             ("protocol_ok", False), ("protocol_ok", None)):
            both = dict(row, **{key: invalid})
            if invalid is None:
                del both[key]
            with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                exp.compare(both, both)
        for key in row:
            with self.subTest(key=key), self.assertRaises((AssertionError, ValueError)):
                exp.compare(row, dict(row, **{key: None}))
        special = dict(row, actual_seed=None, g="libero")
        exp.compare(special, special)
        for bad in (dict(special, g="robotwin"), {k: v for k, v in special.items() if k != "actual_seed"}):
            with self.assertRaises(ValueError):
                exp.compare(bad, bad)

    def test_endpoint_only_accepts_configured_alias(self):
        with patch.dict(os.environ, RSI_KITCHEN_HOST="kitchen", RSI_KITCHEN_DIR="/a folder"):
            host, cmd = link96.endpoint("kitchen")
            self.assertEqual(host, "kitchen")
            self.assertIn("cd '/a folder'", cmd)
            for bad in ("-v", "bad host", ""):
                os.environ["RSI_KITCHEN_HOST"] = bad
                with self.assertRaises(ValueError):
                    link96.endpoint("kitchen")

    def test_public_candidate_retains_only_covered_files_for_executed_changes(self):
        name = "src/steward/ego/perception_python.py"
        other = "src/steward/ego/lite_motion.py"
        tag = "r01-robotwin-6-repeat-try2"
        row = dict(policy_revision="r01", protocol_ok=True, infra_error=False,
                   source_hits={name + "@PythonPerception._run": 6, other + "@act": 0, "../x@a": 1},
                   source_lines={name: [137, 140, 145], other: [10], "../x": [3]})
        self.assertEqual(rpc96._candidate_lines(tag, row), {name: [137, 140, 145]})
        for invalid in ("h-" + tag, "x0100-robotwin-6", "r02-robotwin-6", "invalid"):
            self.assertEqual(rpc96._candidate_lines(invalid, row), {})
        for corrupt in ([], [True], [-1], [2, 1], [1, 1], ["1"], None):
            self.assertEqual(rpc96._candidate_lines(tag, dict(row, source_lines={name: corrupt})), {})
        self.assertEqual(rpc96._candidate_lines(tag, dict(row, infra_error=True)), {})
        self.assertEqual(rpc96._candidate_lines(tag, dict(row, protocol_ok=False)), {})

        # Exercise the actual cache and the separate diagnostic file. A repeated
        # comparison must keep both traces without adding them to the measurement.
        with TemporaryDirectory() as tmp, chdir(tmp), patch.object(rpc96, "lookup", return_value={}):
            folder = Path("runs") / tag
            folder.mkdir(parents=True)
            link96.save(folder / "result.json", row)
            record = dict(tag=tag, alive=False, state="finished", g="robotwin", index=6)
            with patch.object(telemetry, "episode", return_value=record) as build:
                observed, = rpc96.snapshot()["runs"]
                self.assertEqual([observed], rpc96.snapshot()["runs"])
                build.assert_called_once()
            self.assertEqual(observed["source_lines"], {name: [137, 140, 145]})
            first = dict(observed, tag="r01-robotwin-6", source_lines={name: [137, 140, 145, 149]})
            key = ("robotwin", 6)
            pair = {"base": {key: dict(tag="b-robotwin-6")}, "r01": {key: first}}
            Path("public-frozen-policy.json").write_text("{}")
            receipt = Path("r01-pilot-exposure.json")
            data = {"comparison": {}}
            with patch.object(campaign96, "STATE", Path(tmp)), patch.object(campaign96, "base", {"robot": ""}), \
                    patch.object(campaign96, "path", return_value=receipt):
                campaign96._archive_exposure(1, "pilot", pair, {key: observed}, data)
            archived = link96.load(receipt)["runs"]
            self.assertIn(149, archived[first["tag"]]["source_lines"][name])
            self.assertNotIn(149, archived[tag]["source_lines"][name])
            self.assertEqual(data, {"comparison": {}})

    def test_worker_role_and_cards(self):
        with patch.dict(os.environ, RSI_WORKER_ROLE="robotwin", SAM_CARDS="0,2"):
            self.assertEqual(worker.cards(), [0, 2])
            self.assertEqual(worker.groups(), ("robotwin",))
            os.environ["SAM_CARDS"] = "0,0"
            with self.assertRaises(ValueError):
                worker.cards()
            with self.assertRaises(ValueError):
                worker.validate(dict(tag="b-libero-1", g="libero", i=1, revision="base"), "base")

    def test_queue_is_idempotent_and_bound_to_revision(self):
        with TemporaryDirectory() as temp, chdir(temp), patch.dict(os.environ, RSI_WORKER_ROLE="kitchen"):
            worker.initialize()
            job = dict(tag="r01-libero-85", g="libero", i=85, revision="r01")
            req = dict(
                action="submit",
                jobs=[job],
                revision="r01",
                policy=dict(roles96.base, guidance="fresh frame"),
            )
            self.assertEqual(rpc96.dispatch(req), [job["tag"]])
            self.assertEqual(rpc96.dispatch(req), [])
            self.assertEqual(rpc96.snapshot()["pending"], [job["tag"]])
            self.assertEqual(len(list(Path("queue").iterdir())), 1)
            with self.assertRaises(AssertionError):
                rpc96.dispatch(dict(req, policy=dict(roles96.base, guidance="second")))
            for change in (dict(i=86), dict(tag="../bad"), dict(revision="r02")):
                with self.assertRaises(ValueError):
                    rpc96.dispatch(dict(req, jobs=[dict(job, **change)]))
            rpc96.dispatch(dict(action="drain"))
            with self.assertRaises(AssertionError):
                rpc96.dispatch(req)

    def test_result_mismatch_is_invalid(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            link96.save(d / "port/eval.json", dict(success=False))
            link96.save(
                d / "result.json",
                dict(official_success=True, success=True, reason="success", infra_error=False),
            )
            row = telemetry.episode(d, 1)
            self.assertEqual((row["state"], row["error"]), ("invalid", "score_mismatch"))
            self.assertIs(row["port_success"], False)
            self.assertIs(row["official_success"], True)

    def test_precheck_has_no_verdict_and_closed_scores_survive_legacy_reads(self):
        cases = (
            # reason, port, reported, accepted, infrastructure failure, error
            ("startup_error", False, None, False, True, "startup_error"),
            ("ego_startup_failed", False, None, False, True, "ego_startup_failed"),
            ("agent_done", False, False, False, False, None),
            ("success", True, True, True, False, None),
            ("success", False, True, True, False, "score_mismatch"),
            ("agent_done", True, False, False, False, "score_mismatch"),
        )
        for reason, port, reported, accepted, infra, error in cases:
            with self.subTest(reason=reason, port=port), TemporaryDirectory() as tmp, chdir(tmp):
                folder = Path("runs/r01-robocasa-1")
                link96.save(folder / "run.json", dict(group="robocasa", index=1))
                link96.save(folder / "port/eval.json", dict(success=port, trajectory="PRIVATE"))
                with patch.object(telemetry, "alive", return_value=True):
                    live = telemetry.episode(folder, 1)
                self.assertEqual(live["state"], "precheck")
                self.assertIs(live["port_success"], port)
                self.assertIsNone(live["official_success"])

                report = folder / "result.json"
                link96.save(report, dict(reason=reason, official_success=reported, success=accepted,
                                         infra_error=infra, trajectory="PRIVATE"))
                original = report.read_bytes()
                row, = rpc96.snapshot()["runs"]
                self.assertEqual(row["state"], "invalid" if error else "finished")
                self.assertEqual(row["error"], error)
                self.assertIs(row["invalid"], bool(error))
                self.assertIs(row["port_success"], port)
                self.assertIs(row["official_success"], reported)
                self.assertIs(row["success"], accepted)
                self.assertNotIn("PRIVATE", json.dumps(row))
                self.assertEqual(rpc96.snapshot()["runs"], [row])

                cache = folder / "snapshot.closed.json"
                legacy = dict(row)
                legacy["official_success"] = legacy.pop("port_success")
                link96.save(cache, legacy)
                frozen = cache.read_bytes()
                with patch.object(telemetry, "episode", side_effect=AssertionError("replayed trial")), \
                        patch.object(rpc96, "save", side_effect=AssertionError("rewrote snapshot")):
                    self.assertEqual(rpc96.snapshot()["runs"], [row])
                self.assertEqual(cache.read_bytes(), frozen)
                self.assertEqual(report.read_bytes(), original)

    def test_legacy_invalid_snapshot_does_not_guess_missing_verdict(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            folder = Path("runs/r01-libero-1")
            link96.save(folder / "snapshot.closed.json", dict(
                tag=folder.name, state="invalid", reason="startup_error", official_success=False))
            for raw in (None, b'{"official_success": "PRIVATE"}', b'{"official_success": 0}', b'{'):
                if raw is not None:
                    (folder / "result.json").write_bytes(raw)
                row, = rpc96.snapshot()["runs"]
                self.assertEqual(row["state"], "invalid")
                self.assertIs(row["port_success"], False)
                self.assertIsNone(row["official_success"])
                self.assertNotIn("PRIVATE", json.dumps(row))

    def test_isolated_execution_separates_requests_from_confirmed_archive(self):
        with TemporaryDirectory() as temp, patch.object(telemetry, "alive", return_value=True):
            path = Path(temp) / "x1010-libero-3"
            link96.save(path / "run.json", dict(group="libero", index=3, engine="universal_lite"))
            link96.save(path / "initial.json", dict(engine="universal_lite", isolated=True))
            link96.save(path / "start.json", dict(start=1))
            link96.save(path / "steps.json", dict(steps=15, limit=600))
            calls = [dict(type="tool_call", tool="ego_run_python", arguments="SECRET"),
                     dict(type="tool_result", result="SECRET"), dict(type="tool_call", tool="ego_state"),
                     dict(type="tool_call", tool="ego_run_python")]
            actor = path / "actor.jsonl"
            stream = "".join(json.dumps(x) + "\n" for x in calls)
            actor.write_text(stream, encoding="utf8")
            live = telemetry.episode(path, 8)
            self.assertTrue(live["archive_pending"])
            self.assertNotIn("SECRET", json.dumps(live))
            self.assertEqual((live["python_requests"], live["tools"], live["steps"]), (2, 3, 15))
            for field in ("cells", "cells_ok", "sam_cells", "plans", "actions", "commands", "jobs"):
                self.assertIsNone(live[field])
            self.assertIsNone(live["hooks"]["on_estimate"])
            actor.write_text(stream + "{", encoding="utf8")
            self.assertIsNone(telemetry.episode(path, 9)["python_requests"])
            actor.write_text(stream, encoding="utf8")
            (path / "cells.jsonl").write_text('{"ok":true,"sam":true}\n', encoding="utf8")
            self.assertIsNone(telemetry.episode(path, 10)["cells"])
            link96.save(path / "port/eval.json", dict(success=False))
            link96.save(path / "result.json", dict(official_success=False, success=False, reason="agent_done",
                                                   infra_error=False, cells=1))
            final = telemetry.episode(path, 12)
            self.assertEqual((final["state"], final["archive_pending"]), ("finished", False))
            self.assertEqual((final["python_requests"], final["cells"], final["cells_ok"]), (2, 1, 1))
            self.assertFalse(final["success"])

    def test_dashboard_public_rates_exclude_probes_repeats_and_private_trials(self):
        with TemporaryDirectory() as temp:
            page = Path(temp) / "test.html"
            live = dict(tag="x1010-libero-3", state="running", card=13,
                        python_requests=17, archive_pending=True, cells=None)
            cases = [("b-libero-3", True), ("r08-libero-3", False), ("r09-libero-3", False),
                     ("r09-libero-3-try2", True), ("r09-libero-4", False),
                     ("r09-libero-4-repeat", True), ("x1000-libero-3", True), ("h-r09-libero-1234", True)]
            rows = [dict(tag=t, state="finished", official_success=b) for t, b in cases]
            hidden = dict(live, tag="h-r10-libero-1234", python_requests=678)
            live96.render(page, {"kitchen": dict(runs=rows+[live, hidden])}, {})
            rendered = page.read_text("utf8")
            stats = rendered.split('<div class="stats">')[1].split('<div class="box pad">')[0]
            for expected in ("公开基线", "1 / 1", "R09 公开首测", "1 / 2", "50.0%"):
                self.assertIn(expected, stats)
            self.assertIn("开发试跑（不计分）", rendered)
            self.assertIn("X1010 · LIBERO · 3", rendered)
            self.assertIn("Python 请求 17 · 单元结果待归档", rendered)
            self.assertNotIn("LIBERO · 1234", rendered)
            self.assertNotIn("Python 请求 678", rendered)

    def test_dashboard_hides_held_out_tags(self):
        with TemporaryDirectory() as temp:
            page = Path(temp) / "test.html"
            tag = "h-r01-libero-1234"
            live96.render(
                page, {"kitchen": {"runs": [dict(tag=tag, state="running", card=0)]}}, dict(stage="<x>")
            )
            rendered = page.read_text("utf8")
            self.assertNotIn(tag, rendered)
            self.assertNotIn("<x>", rendered)

    def test_collect_finished_pair(self):
        k = next(iter(exp.panel))
        policies = {"base": roles96.base, "r01": dict(roles96.base, guidance="fresh")}
        rows = [
            dict(
                tag=exp.basename(v, k),
                policy_revision=v,
                policySha256=exp.policysha(p),
                state="finished",
                caseSha256=exp.sha(exp.panel[k]),
                instructionSha256=evidence96.instruction_hash("Pick up the cup"),
                protocol_ok=True,
                infra_error=False,
                g=k[0],
                index=k[1],
                success=False,
                official_success=False,
                npu_frames=1,
                actual_seed=1,
                sources="a" * 64,
                limit=100,
            )
            for v, p in policies.items()
        ]
        with (
            patch.object(exp, "latest", return_value={"kitchen": dict(runs=rows, pending=[])}),
            patch.object(exp, "note"),
        ):
            result = exp.collect(1, policies, [k], "pilot")
            self.assertEqual(result["r01"][k], rows[1])
            rows[1]["official_success"] = True
            with self.assertRaises(ValueError):
                exp.collect(1, policies, [k], "pilot")
            rows[1]["official_success"] = False
            del rows[1]["protocol_ok"]
            with self.assertRaises(ValueError):
                exp.collect(1, policies, [k], "pilot")
            rows[1]["protocol_ok"] = True
            rows[1]["policySha256"] = "wrong"
            with self.assertRaises(AssertionError):
                exp.collect(1, policies, [k], "pilot")

    def test_three_roles_end_to_end_with_synthetic_endpoints(self):
        """Use the real orchestration, private gate and review caches with no external calls."""
        candidate = dict(roles96.base, guidance="Reobserve after release.", rationale="synthetic policy")
        gains = {("libero", 85), ("robotwin", 28), ("robocasa", 37)}
        losses = {("libero", 86)}
        challenge = ("robotwin", 28)
        # Synthetic reserved keys keep this exercise independent of all real audit selectors.
        reserved = {("libero", i): dict(exp.panel[("libero", 85)], index=i) for i in range(1000, 1012)}
        self.enterContext(patch.object(exp, "controls_private", return_value=reserved))
        self.enterContext(patch.object(campaign96, "controls_private", return_value=reserved))
        held = list(reserved)
        check = dict(
            kind="transfer",
            benchmark=challenge[0],
            index=challenge[1],
            risk="r",
            trigger="t",
            expectation="e",
            failure="f",
            inconclusive="i",
        )
        answer = dict(
            abstraction="scope",
            transfer="different skills",
            effectiveness="net gain",
            improvement="refine trigger",
            verdicts=[dict(outcome="unknown", reason="trigger not observed")],
        )
        versions = {"base": roles96.base, "r01": candidate}
        by_tag = {}
        for selector, case in {**exp.catalog, **exp.controls_private()}.items():
            for label, policy in versions.items():
                tag = exp.basename(label, selector, selector not in exp.catalog)
                success = selector not in (gains | {held[0]} if label == "base" else losses | {held[1]})
                row = dict(
                    g=selector[0],
                    index=selector[1],
                    tag=tag,
                    policy_revision=label,
                    policySha256=exp.policysha(policy),
                    state="finished",
                    caseSha256=exp.sha(exp.onlycase(case)),
                    instructionSha256=evidence96.instruction_hash("Pick up the cup"),
                    protocol_ok=True,
                    infra_error=False,
                    npu_frames=1,
                    actual_seed=1,
                    sources="a" * 64,
                    limit=100,
                    success=success,
                    official_success=success,
                )
                by_tag[tag] = row
                if label == "r01" and selector in (gains | losses | set(held[:2])):
                    by_tag[tag + "-repeat"] = dict(row, tag=tag + "-repeat")

        def ask(role, task, inputs, schema, workdir):
            actors96._public(inputs)
            if role == "evolver":
                if not inputs["history"]:
                    return dict(candidate, guidance="Close one specific drawer")
                self.assertEqual(
                    inputs["history"][-1]["verifier"]["coaching"]["replace_with"], "support relation"
                )
                self.assertEqual(inputs["parent"]["guidance"], "Close one specific drawer")
                return candidate
            if role == "verifier":
                if not inputs["history"]:
                    return preflight([], decision="revise")
                return preflight([check])
            self.assertNotIn("approve", schema["properties"])
            self.assertNotIn("h-b-", str(inputs))
            if "public_panel" in inputs["results"]:
                self.assertNotIn("runs", inputs["results"])
                rows = inputs["results"]["public_panel"]
                self.assertEqual(len(rows), 48)
                for r in rows:
                    trace = r["behavior"]
                    self.assertNotIn("references", trace["baseline"]["shared"])
                    self.assertFalse(trace["candidate"]["false_completion"])
                    if (r["benchmark"], r["index"]) in gains | losses:
                        self.assertEqual(trace["repeated"]["shared"]["advice"], {"recheck": 1})
                    else:
                        self.assertIsNone(trace["repeated"])
            return answer

        def call(role, action, tags):
            self.assertEqual(action, "evidence")
            self.assertTrue(all(not t.startswith("h-") for t in tags))
            return {
                tag: dict(
                    **by_tag[tag],
                    instruction="Pick up the cup",
                    params=exp.catalog[by_tag[tag]["g"], by_tag[tag]["index"]]["params"],
                    false_completion=False,
                    shared=dict(advice={"recheck": 1}) if tag.endswith("-repeat") else {},
                )
                for tag in tags
            }

        def snapshots():
            return {
                role: dict(
                    pending=[], runs=[r for r in by_tag.values() if exp.host((r["g"], r["index"])) == role]
                )
                for role in link96.HOSTS
            }

        with (
            TemporaryDirectory() as temp,
            patch.object(roles96, "STATE", Path(temp)),
            patch.object(campaign96, "STATE", Path(temp)),
            patch.object(exp, "STATE", Path(temp)),
            patch.object(exp, "snapshots", snapshots),
            patch.object(exp, "call", call),
            patch.object(campaign96, "endpoint"),
            patch.object(campaign96, "call") as worker_call,
            patch.object(actors96, "_ask", side_effect=ask) as model_call,
            redirect_stdout(StringIO()),
        ):
            campaign96.campaign()
            self.assertEqual(link96.load(Path(temp) / "approved.json")["version"], "r01")
            self.assertEqual(link96.load(Path(temp) / "baseline.json")["count"], 48)
            self.assertEqual(link96.load(Path(temp) / "r01-private.json")["candidate"], 11)
            self.assertEqual(link96.load(Path(temp) / "r01-private.json")["repeated_losses"], 1)
            for stage in ("draft", "candidate"):
                self.assertEqual(link96.load(Path(temp) / f"r01-{stage}.json")["stage"], stage)
            published = link96.load(Path(temp) / "approved.json")
            self.assertEqual(published["stage"], "shared")
            self.assertEqual(published["diagnostics"]["verdicts"][0]["outcome"], "unknown")
            self.assertEqual(published["transfer"]["net_gain"], 2)
            from round_review import diagnose
            report = diagnose(temp, 1)
            self.assertEqual(report["pilot"]["pairs"], 4)
            # The synthetic endpoints below never loaded the measured native functions.
            # Missing evidence must stay separate from an unchanged output.
            def unobserved(count):
                return dict(runs=count, unknown_runs=count, functions={
                    name:dict(calls=0,changed=0,not_called_runs=0,unchanged_runs=0,changed_runs=0)
                    for name in ("estimate","plan","execute")
                })
            self.assertEqual(report["public_panel"], dict(
                count=48, parent=45, candidate=47, stable_net=2,
                native_outputs=dict(baseline=unobserved(48),candidate=unobserved(48),repeats=unobserved(4),
                                    paired_changes={name:dict(both=0,first_only=0,repeat_only=0,neither=0,unknown=4)
                                                    for name in ("estimate","plan","execute")}),
                repeat_error_hints=dict(both=0, one_only=0, neither=0, unknown=4),
                hint_delivery_by_outcome={"repeated": {"unknown": {"unknown": 3}},
                                          "repeated_losses": {"unknown": {"unknown": 1}}},
                replicated_python_hits_missing_hint=0,
            ))
            self.assertEqual(published["policy"]["guidance"], candidate["guidance"])
            self.assertEqual(worker_call.call_count, 2)
            self.assertEqual(model_call.call_count, 6)
            campaign96.campaign()
            self.assertEqual(model_call.call_count, 6)

    def test_reviewer_checks_transfer_and_regression_design(self):
        k = ("libero", 85)
        rows = promotion96.review_catalog(exp.public, [k], {k: False, ("robotwin", 28): True})

        def check(g, i, kind):
            return dict(
                benchmark=g,
                index=i,
                kind=kind,
                risk="r",
                trigger="t",
                expectation="e",
                failure="f",
                inconclusive="i",
            )

        transfer = check("robocasa", 37, "transfer")
        known = check("robotwin", 28, "regression")
        for bad in (
            [known],
            [transfer, transfer],
            [check(*k, "transfer")],
            [check("libero", 86, "transfer")],
            [transfer, check("robotwin", 5, "regression")],
        ):
            with self.subTest(bad=bad), patch.object(actors96, "_ask", return_value=preflight(bad)):
                with self.assertRaises(ValueError):
                    actors96.review({}, roles96.base, {}, rows, [])
        good = preflight([transfer, known])
        with patch.object(actors96, "_ask", return_value=good):
            self.assertEqual(actors96.review({}, roles96.base, {}, rows, [])["decision"], "trial")
            good["abstraction"]["task_independent"] = False
            self.assertEqual(actors96.review({}, roles96.base, {}, rows, [])["decision"], "revise")

    def test_stages_and_transfer(self):
        a, b, c, d, e = ("libero", 85), ("libero", 86), ("robotwin", 28), ("robocasa", 37), ("robotwin", 5)

        def result(gains, losses=()):
            return dict(parent=24, candidate=24 + len(gains) - len(losses), gains=gains, losses=losses)

        self.assertEqual(promotion96.pilot_stage(result([], [b]), []), "draft")
        self.assertEqual(promotion96.pilot_stage(result([a], [b, c]), [a]), "candidate")
        self.assertEqual(promotion96.pilot_stage(result([a]), []), "candidate")

        def score(change, stable, examples=(a,), **options):
            reruns = {k: k in stable for k in list(change["gains"]) + list(change["losses"])}
            return promotion96.transfer(change, reruns, examples, exp.panel, **options)

        # Breadth and gains outside the original examples remain visible under v4.
        self.assertEqual(promotion96.RULESET, "transfer-v4")
        same_skill = score(result([a, b]), [a, b])
        self.assertTrue(same_skill["eligible"])
        self.assertEqual(same_skill["by_platform"], {"libero": 2})
        self.assertEqual(list(same_skill["by_skill"].values()), [2])
        self.assertEqual(same_skill["outside"], [b])
        self.assertFalse(score(result([a, b]), [a, b], rules="transfer-v3")["eligible"])
        self.assertTrue(score(result([a, c]), [a, c], (a, c))["eligible"])
        self.assertFalse(score(result([a, c]), [a, c], (a, c), rules="transfer-v3")["eligible"])
        self.assertFalse(score(result([a, c], [b]), [a])["eligible"])
        self.assertFalse(score(result([a, c], [b, d]), [a, c])["eligible"])
        measured = score(result([a, b, c, d], [e]), [a, c, d])
        self.assertTrue(measured["eligible"])
        self.assertTrue(promotion96.shareable(measured, dict(stable_net=0)))
        self.assertFalse(promotion96.shareable(measured, dict(stable_net=-1)))
        with self.assertRaises(ValueError):
            promotion96.transfer(result([a, c]), {a: True, c: True, e: False}, (), exp.panel)
        with self.assertRaises(ValueError):
            score(result([a, a]), [a])
        with self.assertRaises(ValueError):
            score(result([a]), [a], rules="transfer-v99")

    def test_public_gate_requires_positive_repeated_exposed_balance(self):
        a, b, c = ("libero", 85), ("libero", 86), ("robotwin", 28)
        for gains, losses, excluded, net in (
            ([a], [], [], 1),
            ([a, b], [c], [], 1),
            ([a], [c], [], 0),
            ([a], [c], [c], 1),
            ([a], [c], [a], -1),
            ([a], [c], [a, c], 0),
        ):
            with self.subTest(gains=gains, losses=losses, unexposed=excluded):
                change = dict(parent=24, candidate=24 + len(gains) - len(losses), gains=gains, losses=losses)
                repeats = {k: k in gains for k in gains + losses}
                score = promotion96.transfer(change, repeats, gains, exp.panel, unexposed=excluded)
                self.assertEqual(score["stable_net"], net)
                self.assertEqual(score["unexposed"], sorted(excluded))
                self.assertEqual(score["outside"], [])
                self.assertIs(score["eligible"], net > 0)
                self.assertIs(promotion96.shareable(score, {"stable_net": 0}), net > 0)

    def test_only_legacy_joint_policies_require_two_balances(self):
        key = ("libero", 85)
        change = dict(parent=24, candidate=25, gains=[key], losses=[])
        for rules, expected in (("transfer-v3", False), ("transfer-v4", True)):
            with self.subTest(rules=rules):
                score = promotion96.transfer(change, {key: True}, [key], exp.panel, joint=True, rules=rules)
                self.assertIs(score["eligible"], expected)
                if rules == "transfer-v3":
                    self.assertFalse(score["joint_policy"]["eligible"])
                else:
                    self.assertNotIn("joint_policy", score)

    def test_unconfirmed_losses_do_not_affect_promotion_or_breadth(self):
        a, b, c, d = ("libero", 85), ("libero", 86), ("robotwin", 28), ("robocasa", 37)
        change = dict(parent=24, candidate=24, gains=[a, c], losses=[b, d])
        reruns = {a: True, b: True, c: True, d: True}
        score = promotion96.transfer(change, reruns, [a], exp.panel)
        self.assertTrue(score["eligible"])
        self.assertEqual(score["net_gain"], 0)
        self.assertEqual(score["stable_net"], 2)
        self.assertEqual(score["recovered"], [b, d])
        self.assertNotIn("robocasa", score["by_platform"])
        confirmed = dict(reruns)
        confirmed[b] = confirmed[d] = False
        self.assertFalse(promotion96.transfer(change, confirmed, [a], exp.panel)["eligible"])
        for bad in ({a: True, c: True}, {**reruns, b: None}):
            with self.assertRaises(ValueError):
                promotion96.reassess(change, bad)
        single = dict(parent=7, candidate=6, gains=[], losses=[b])
        for success in (True, False):
            audit = promotion96.private_totals(single, {b: success})
            self.assertEqual(promotion96.shareable(score, audit), success)
            self.assertTrue(all(type(x) is int for x in audit.values()))

    def test_unexposed_component_changes_are_neutral_in_both_directions(self):
        a, b = ("libero", 85), ("libero", 86)
        cases = dict(parent=7, candidate=7, gains=[a], losses=[b])
        old = dict(helpers="def rsi_a(x): return x\ndef rsi_b(x): return x", guards="", guidance="original")
        new = dict(old, helpers="def rsi_a(x): return x+1\ndef rsi_b(x): return x")

        def log(module, name):
            return {"injected_references": [telemetry.reference_id(module, name)]}

        records = {a: log("helpers.py", "rsi_b"), b: log("guards.py", "rsi_a")}
        repeat = {a: log("helpers.py", "rsi_a"), b: log("helpers.py", "rsi_b")}
        skipped = promotion96.no_exposure(old, new, records, records, repeat)
        self.assertEqual(skipped, {a, b})
        net = promotion96.reassess(cases, {a: True, b: False}, unexposed=skipped)
        self.assertEqual((net["repeated"], net["repeated_losses"]), ([], []))
        self.assertEqual(promotion96.pilot_stage(cases, [], unexposed=skipped), "draft")
        self.assertEqual(promotion96.no_exposure(old, new, records, repeat, repeat), {b})
        self.assertEqual(
            promotion96.no_exposure(old, dict(new, guidance="new"), records, records, repeat), set()
        )
        removed = dict(old, helpers="def rsi_b(x): return x")
        self.assertEqual(promotion96.no_exposure(old, removed, repeat, records, records), {b})
        whitespace = dict(old, helpers=old["helpers"].replace("return x", "return (x)"))
        self.assertEqual(promotion96.no_exposure(old, whitespace, repeat, repeat, repeat), {a, b})

    def test_identifier_requires_valid_host_injection_log(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "shared.jsonl"
            evt = dict(component="helpers.py", references=["rsi_a"], sha256="f" * 64)
            self.assertEqual(telemetry.injected_references(root), [])
            log.write_text(json.dumps(dict(evt, sha256="?")) + "\n")
            self.assertEqual(telemetry.injected_references(root), [])
            log.write_text((json.dumps(evt) + "\n") * 2)
            self.assertEqual(
                telemetry.injected_references(root), [telemetry.reference_id("helpers.py", "rsi_a")]
            )
            log.write_text(json.dumps(evt) + "\n{")
            self.assertEqual(telemetry.injected_references(root), [])

    def test_followup_edits_draft_but_control_stays_frozen(self):
        draft = dict(roles96.base, guidance="Track displacement")
        rewrite = dict(draft, guidance="Track relative displacement with uncertainty")
        prior = dict(
            round=1,
            targets=[["libero", 85]],
            stage="candidate",
            candidate=draft,
            verdict=dict(improvement="Measure relative displacement"),
        )
        history = [prior]
        main = ("robotwin", 28)
        rows = {main: dict(success=False)}
        with (
            TemporaryDirectory() as temp,
            patch.object(roles96, "STATE", Path(temp)),
            patch.object(campaign96, "STATE", Path(temp)),
            patch.object(campaign96, "summarize", return_value={}),
            patch.object(
                campaign96, "propose", return_value=(rewrite, preflight([], decision="revise"))
            ) as propose,
            patch.object(campaign96, "pilot") as pilot,
        ):
            item = campaign96.decision(2, history, rows)
            self.assertEqual(item["stage"], "draft")
            self.assertEqual(propose.call_args.args[1], draft)
            self.assertEqual(
                propose.call_args.args[2][-1]["verdict"]["improvement"], "Measure relative displacement"
            )
            self.assertEqual(
                link96.load(Path(temp) / "r02-draft.json")["baseline"], exp.policysha(roles96.base)
            )
            pilot.assert_not_called()
            self.assertFalse((Path(temp) / "approved.json").exists())

    def test_abstraction_repair_keeps_the_frozen_control(self):
        first = dict(roles96.base, guidance="check one named task")
        second = dict(roles96.base, guidance="check a relative constraint")
        advice = preflight([], decision="revise")
        trial = preflight([{"kind": "transfer"}])
        with (
            TemporaryDirectory() as temp,
            patch.object(roles96, "STATE", Path(temp)),
            patch.object(roles96, "model", side_effect=[first, advice, second, trial]) as steps,
            redirect_stdout(StringIO()),
        ):
            link96.save(Path(temp) / "r02-evidence.json", {})
            parent = dict(roles96.base, guidance="previous candidate")
            cand, review = roles96.propose(2, parent, [], [("libero", 85)], {("libero", 85): False})
            self.assertIs(cand, second)
            self.assertIs(review, trial)
            self.assertEqual(steps.call_args_list[2].args[3][1], first)
            self.assertEqual(steps.call_args_list[2].args[4][-1]["verifier"], advice)
            self.assertEqual(steps.call_args_list[3].args[3][1], roles96.base)

    def test_legacy_approval_cache_cannot_drive_new_review(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(campaign96, "STATE", Path(temp)),
            patch.object(campaign96, "endpoint"),
        ):
            link96.save(Path(temp) / "r01-review.json", dict(approve=True))
            with self.assertRaisesRegex(RuntimeError, "Unversioned campaign"):
                campaign96.campaign()
        item = campaign96.public_history(
            dict(round=1, stage="candidate", private={"secrets": True}, outcome="hidden")
        )
        self.assertEqual(item, dict(round=1, stage="candidate"))


class TestResearchSampling(unittest.TestCase):
    """Local public fixtures only. No dispatch, network or terminal assessment."""

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.seed = self.enterContext(patch.object(campaign96.secrets, "randbits", return_value=97))
        for module in (campaign96, roles96, exp):
            self.enterContext(patch.object(module, "STATE", self.root))
        self.enterContext(patch.object(campaign96, "base", {"robot": "base"}))
        self.enterContext(patch.object(campaign96, "policysha", side_effect=lambda p: p["robot"]))
        self.enterContext(patch.object(exp, "call", side_effect=AssertionError("unexpected RPC")))
        self.enterContext(patch.object(exp, "snapshots", side_effect=AssertionError("unexpected snapshot")))
        self.keys = list(exp.panel)
        self.controls = {k: self.row(i, "base", i >= 30) for i, k in enumerate(self.keys)}
        self.prior = {"robot": "candidate"}

    def row(self, i, rev, success, repeat=False, **kw):
        k = self.keys[i]
        result = dict(tag=exp.basename(rev, k, repeat=repeat), g=k[0], index=k[1], state="finished",
                      success=success, official_success=success, protocol_ok=True, infra_error=False,
                      npu_frames=18, policy_revision=rev, policySha256="candidate" if rev == "r01" else rev,
                      caseSha256=exp.sha(exp.panel[k]), instructionSha256="e"*64, limit=500,
                      actual_seed=12, sources="matched", cameraCalibration=None)
        result.update(kw)
        return result

    def pilot(self, formal, repeat=()):
        def indexed(rows):
            return {r["tag"]: r for r in rows}
        link96.save(roles96.path(1, "pilot-results"),
                    dict(training=dict(candidate=indexed(formal)), repeat=indexed(repeat)))

    def probe(self, i, attempt, slot, success, allow=True, executed=True):
        rev = f"x01{attempt}{slot}"
        label = "draft" if not attempt else "rewrite" if attempt == 1 else f"rewrite-{attempt:02d}"
        folder = self.root / "research" / f"r01-{label}"
        row = self.row(i, rev, success)
        link96.save(folder/f"{rev}.json", dict(revision=rev, case=list(self.keys[i]), policy=rev))
        link96.save(folder/f"{rev}-audit.json", dict(allow=allow))
        log = folder/"log.json"
        entries = link96.load(log) if log.exists() else []
        entries.append(dict(op="explore", policy=rev, measurement=dict(
            kind="exploration", scored=False, tag=row["tag"], result="truncated")))
        link96.save(log, entries)
        file = self.root/"snapshots.json"
        data = link96.load(file) if file.exists() else {"fixture": dict(runs=[])}
        if executed:
            data["fixture"]["runs"].append(row)
        link96.save(file, data)

    def draw(self, n):
        history = [] if n == 1 else [dict(round=1, candidate=self.prior)]
        targets = campaign96.choose(self.controls, history, n=n, parent=self.prior)
        pinned = link96.load(roles96.path(n, "input"))
        self.assertEqual(pinned["targets"], [list(k) for k in targets])
        selection = pinned["selection"]
        self.assertEqual(len(set(targets)), len(targets))
        self.assertEqual(len(targets) + selection["missing"], 5)
        self.assertEqual([x["key"] for x in selection["sources"]], pinned["targets"])
        return selection

    def test_first_draw_and_resume_pin_the_seed_sources_and_parent(self):
        first = self.draw(1)
        self.assertEqual([r["source"] for r in first["sources"]],
                         ["baseline_failure"]*2 + ["baseline_success"] + ["baseline_fallback"]*2)
        self.assertEqual(first["seed"], 97)
        self.controls = dict(reversed(self.controls.items()))
        self.assertEqual(first, self.draw(1))
        self.seed.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "Changed evaluation"):
            campaign96.choose(self.controls, [], n=1, parent={"robot": "changed"})

    def test_decision_reuses_the_same_five_public_evidence_keys(self):
        with (patch.object(campaign96, "propose", return_value=(self.prior, preflight([], "keep"))) as propose,
              patch.object(campaign96, "summarize", return_value={}) as summarize,
              patch.object(campaign96, "pilot", side_effect=AssertionError("no trial approved"))):
            first = campaign96.decision(1, [], self.controls)
            second = campaign96.decision(1, [], self.controls)
        self.assertEqual(first["targets"], second["targets"])
        self.assertEqual(len(set(first["targets"])), 5)
        self.assertEqual(list(summarize.call_args.args[0]), first["targets"])
        self.assertEqual(propose.call_args.args[3], first["targets"])
        self.seed.assert_called_once()
        summarize.assert_called_once()

    def test_retest_wins_over_pilot_even_when_a_previous_failure_recovers(self):
        self.probe(0, 0, 0, False)
        self.probe(7, 0, 1, False)
        self.pilot([self.row(0, "r01", False), self.row(1, "r01", True), self.row(2, "r01", False)],
                   [self.row(0, "r01", True, repeat=True), self.row(1, "r01", False, repeat=True)])
        state = self.draw(2)
        self.assertEqual({tuple(x["key"]) for x in state["sources"][3:]}, set(self.keys[1:3]))
        self.assertEqual({x["source"] for x in state["sources"][3:]}, {"formal", "repeat"})
        self.assertTrue(next(r["success"] for r in state["previous"] if r["key"] == list(self.keys[0])))
        with patch.object(campaign96, "_previous_outcomes", side_effect=AssertionError("redraw")):
            self.assertEqual(self.draw(2), state)
        self.seed.assert_called_once()

    def test_only_confirmed_public_attempts_and_latest_probe_can_fill_slots(self):
        self.probe(1, 0, 0, False)
        self.probe(1, 10, 0, True)
        self.probe(2, 0, 1, False, allow=False)
        self.probe(3, 1, 0, False, executed=False)
        self.probe(4, 1, 1, False)
        self.probe(12, 2, 0, False)
        self.probe(12, 3, 0, True, executed=False)
        self.pilot([self.row(5, "r01", False, protocol_ok=False),
                    self.row(6, "r01", False, official_success=True),
                    self.row(7, "r01", False, infra_error=True),
                    self.row(8, "r01", False, limit=499),
                    self.row(9, "r01", False, tag="h-r01-libero-0"),
                    self.row(10, "r01", False, policySha256="other"),
                    self.row(11, "r01", False, state="running")])
        state = self.draw(2)
        self.assertEqual([r["source"] for r in state["sources"][3:]], ["development", "baseline_fallback"])
        self.assertEqual(state["sources"][3]["key"], list(self.keys[4]))
        self.assertEqual(len(state["previous"]), 2)

    def test_transfer_failures_and_scarce_success_are_handled_without_duplicates(self):
        self.controls = {k: self.row(i, "base", i == 30) for i, k in enumerate(self.keys)}
        candidate = [self.row(i, "r01", False) for i in (0, 1, 30)]
        link96.save(roles96.path(1, "transfer"), dict(runs=dict(candidate={x["tag"]: x for x in candidate})))
        picks = self.draw(2)["sources"]
        self.assertEqual(picks[2]["key"], list(self.keys[30]))
        self.assertEqual({tuple(x["key"]) for x in picks[3:]}, set(self.keys[:2]))

    def test_early_stream_waits_for_four_losses_or_the_whole_panel(self):
        def snapshot(rows):
            return dict(fixture=dict(runs=list(rows.values()), pending=[
                exp.basename("base", k) for k in self.keys if k not in rows]))
        def discover(sequence, research):
            with (patch.object(exp, "latest", side_effect=sequence),
                  patch.object(exp, "note"), patch.object(exp.time, "sleep"),
                  patch.object(exp, "base", {"robot": "base"} if research else {}),
                  patch.object(exp, "policysha", return_value="base")):
                return exp.collect(1, {"base": {}}, self.keys, "test", early=True)["base"]
        small = {k: self.controls[k] for k in (self.keys[0], self.keys[-1])}
        enough = {k: self.controls[k] for k in self.keys[:4]+self.keys[-1:]}
        self.assertEqual(discover([snapshot(small)], False), small)
        self.assertEqual(discover([snapshot(small), snapshot(enough)], True), enough)
        self.assertEqual(discover([snapshot(self.controls)], True), self.controls)
        self.controls = {k: self.row(i, "base", i > 1) for i, k in enumerate(self.keys)}
        self.assertEqual(discover([snapshot(self.controls)], True), self.controls)
        self.assertEqual(self.draw(1)["missing"], 2)


if __name__ == "__main__":
    unittest.main()
