"""Offline verification. No jobs launched and no external service contacted."""

from contextlib import chdir, redirect_stdout
from io import StringIO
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

    def test_verifier_rejects_private_and_unknown_cases(self):
        check = dict(
            benchmark="libero",
            index=-1,
            risk="risk",
            trigger="trigger",
            expectation="expectation",
            failure="failure",
            inconclusive="unknown",
        )
        with patch.object(actors96, "_ask", return_value={"checks": [check]}):
            with self.assertRaises(ValueError):
                actors96.review({}, roles96.base, {}, exp.public, [])

    def test_rejects_mismatched_pair(self):
        row = dict(caseSha256="x", actual_seed=2, sources="a", limit=100, cameraCalibration="v1")
        exp.compare(row, row)
        for key in row:
            with self.subTest(key=key), self.assertRaises(AssertionError):
                exp.compare(row, dict(row, **{key: None}))

    def test_endpoint_only_accepts_configured_alias(self):
        with patch.dict(os.environ, RSI_KITCHEN_HOST="kitchen", RSI_KITCHEN_DIR="/a folder"):
            host, cmd = link96.endpoint("kitchen")
            self.assertEqual(host, "kitchen")
            self.assertIn("cd '/a folder'", cmd)
            for bad in ("-v", "bad host", ""):
                os.environ["RSI_KITCHEN_HOST"] = bad
                with self.assertRaises(ValueError):
                    link96.endpoint("kitchen")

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
                npu_frames=1,
                actual_seed=1,
                sources="same",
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
            rows[1]["policySha256"] = "wrong"
            with self.assertRaises(AssertionError):
                exp.collect(1, policies, [k], "pilot")

    def test_three_roles_end_to_end_with_synthetic_endpoints(self):
        """Use the real orchestration, private gate and review caches with no external calls."""
        candidate = dict(roles96.base, guidance="Reobserve after release.", rationale="synthetic policy")
        public_target = ("libero", 85)
        challenge = next(k for k in exp.catalog if k not in exp.panel)
        check = dict(
            benchmark=challenge[0],
            index=challenge[1],
            risk="r",
            trigger="t",
            expectation="e",
            failure="f",
            inconclusive="i",
        )
        answer = dict(approve=True, feedback="ok", verdicts=[dict(outcome="pass", reason="test")])
        versions = {"base": roles96.base, "r01": candidate}
        by_tag = {}
        for selector, case in {**exp.catalog, **exp.controls_private()}.items():
            for label, policy in versions.items():
                tag = exp.basename(label, selector, selector not in exp.catalog)
                row = dict(
                    g=selector[0],
                    index=selector[1],
                    tag=tag,
                    policy_revision=label,
                    policySha256=exp.policysha(policy),
                    state="finished",
                    caseSha256=exp.sha(exp.onlycase(case)),
                    npu_frames=1,
                    actual_seed=1,
                    sources="same",
                    limit=100,
                    success=label != "base" or selector != public_target,
                )
                by_tag[tag] = row
                if label == "r01" and selector == public_target:
                    by_tag[tag + "-repeat"] = dict(row, tag=tag + "-repeat")

        def ask(role, task, inputs, schema, workdir):
            actors96._public(inputs)
            if role == "evolver":
                return candidate
            if role == "verifier":
                return dict(approve=True, feedback="ok", checks=[check])
            return answer

        def call(role, action, tags):
            self.assertEqual(action, "evidence")
            self.assertTrue(all(not t.startswith("h-") for t in tags))
            return {tag: dict(state="finished", success=by_tag[tag]["success"]) for tag in tags}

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
            self.assertEqual(link96.load(Path(temp) / "r01-private.json")["candidate"], 12)
            self.assertEqual(worker_call.call_count, 2)
            self.assertEqual(model_call.call_count, 4)
            campaign96.campaign()
            self.assertEqual(model_call.call_count, 4)

    def test_promotion_and_rejection(self):
        for lost, unknown, approved in ((True, False, False), (False, True, False), (False, False, True)):
            with self.subTest(lost=lost, unknown=unknown), TemporaryDirectory() as temp:
                public = next(iter(exp.panel))
                private = next(iter(exp.controls_private()))
                candidate = dict(roles96.base, guidance="fresh")
                check = dict(benchmark=public[0], index=public[1])
                review = dict(approve=True, feedback="ok", checks=[check])
                pair = {"base": {public: {"success": False}}, "r01": {public: {"success": True}}}
                held = {"base": {private: {"success": True}}, "r01": {private: {"success": not lost}}}

                def collect(n, versions, targets, label, **kw):
                    return held if kw.get("private") else pair

                verdict = dict(approve=True, verdicts=[dict(outcome="unknown" if unknown else "pass")])
                with (
                    patch.object(roles96, "STATE", Path(temp)),
                    patch.object(campaign96, "STATE", Path(temp)),
                    patch.object(campaign96, "choose", return_value=[public]),
                    patch.object(campaign96, "panel", {public: exp.panel[public]}),
                    patch.object(campaign96, "controls_private", return_value={private: {}}),
                    patch.object(campaign96, "propose", return_value=(candidate, review)),
                    patch.object(campaign96, "collect", side_effect=collect),
                    patch.object(campaign96, "pilot", return_value=pair),
                    patch.object(campaign96, "paired", return_value={}),
                    patch.object(campaign96, "repeat", return_value=pair["r01"]),
                    patch.object(campaign96, "summarize", return_value={}),
                    patch.object(campaign96, "model", return_value=verdict),
                    redirect_stdout(StringIO()),
                ):
                    item = campaign96.decision(1, [], [])
                    self.assertEqual(item["promoted"], approved)
                    self.assertEqual((Path(temp) / "approved.json").exists(), approved)
                    self.assertEqual((Path(temp) / "r01-private.json").exists(), not unknown)


if __name__ == "__main__":
    unittest.main()
