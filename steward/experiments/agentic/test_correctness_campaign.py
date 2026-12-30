"""Run one real controller decision against synthetic local endpoints only."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from baseline96 import policysha
import catalog96
from core96 import DEFAULT_SOURCE, FUNCTIONS
import correctness96
from evidence96 import instruction_hash
import link96
import promotion96
import research_policy
import research_workspace


def _panel(first, count):
    return [dict(benchmark="libero", index=i, params={}, fixed=True, body="mock-arm")
            for i in range(first, first + count)]


class CorrectnessCampaign(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, STEWARD_EGO_ENGINE="universal_lite",
                                     RSI_RESEARCH="1", RSI_NATIVE_CORE="1", RSI_LITE_BIDIRECTIONAL="1"))
        self.public, self.reserved = _panel(8000, 48), _panel(9000, 12)
        self.base = dict(guidance="", helpers="", guards="", core=DEFAULT_SOURCE,
                         robot=json.dumps(dict(source="1" * 64, changes={})))
        self.changed = "src/steward/ego/geometry.py"
        self.candidate = dict(self.base, robot=json.dumps(dict(
            source="1" * 64, changes={self.changed: "def axis():\n    return 1\n"})))
        self.review = dict(
            decision="trial", abstraction=dict(task_independent=True),
            transfer=dict(plausible=True), native=dict(transferable=True),
            repair={"mode": "measure"}, checks=[
                dict(kind="transfer", benchmark="libero", index=8002),
                dict(kind="regression", benchmark="libero", index=8001),
            ])
        self.events = []
        self.loss = None
        self.gain = None
        self.reject = None
        self.certificate = dict(passed=True, proof="a" * 64, candidate=policysha(self.candidate))
        self.protocol = dict(rules="transfer-v4", correctness="invariant-v1", baseline=policysha(self.base),
                             engine="universal_lite", research=True, native_core=True)
        self.rows = {}
        # Intercept both catalog loaders before importing the controller. No role,
        # endpoint, case files or model sessions are needed for this exercise.
        roles = SimpleNamespace(
            base=self.base, public=[dict(r, instruction="Synthetic task") for r in self.public],
            path=lambda n, name: self.root / f"r{n:02d}-{name}.json", note=lambda *a: None,
            model=self._judge, propose=lambda *a: (self.candidate, self.review))
        self.enterContext(patch.dict(sys.modules, roles96=roles))
        for name in ("campaign96", "experiment96", "pilot96"):
            sys.modules.pop(name, None)
        self.enterContext(patch.object(catalog96, "panel", side_effect=self._cases))
        self.enterContext(patch.object(promotion96, "skill", return_value="synthetic"))
        self.enterContext(patch.object(research_policy, "original", return_value="def axis():\n    return 0\n"))
        self.enterContext(patch.object(research_policy, "explorer_text", return_value="Synthetic task"))
        self.enterContext(patch.object(research_workspace, "readable_files", return_value=[]))
        self.enterContext(patch.object(link96, "STATE", self.root))
        self.enterContext(patch.object(link96, "snapshots", side_effect=self._snapshots))
        self.enterContext(patch.object(link96, "call", side_effect=self._evidence))
        self.real_certify = correctness96.certify
        self.certify_mock = self.enterContext(patch("correctness96.certify", side_effect=self._certify))
        import campaign96
        import experiment96
        self.controller, self.exp = campaign96, experiment96
        self.open_terminal = self.enterContext(patch.object(
            campaign96, "controls_private", wraps=campaign96.controls_private))

    def _cases(self, folder, role, count, digest):
        if role == "train":
            self.assertEqual(count, 48)
            return self.public
        self.assertEqual((role, count), ("verifier_only", 12))
        self.events.append("terminal")
        return self.reserved

    def _certify(self, n, base, parent, cand, review, *, state):
        self.assertEqual((n, base, parent, cand, review, state),
                         (1, self.base, self.base, self.candidate, self.review, self.root))
        if not correctness96.enabled(state):
            return None
        self.assertNotIn("pilot", self.events)
        self.events.append("certified")
        return self.certificate

    def _judge(self, n, kind, fn, inputs, history):
        self.assertIn(kind, ("verdict", "confirmation"))
        self.assertNotIn("h-r01-", str(inputs))
        self.assertNotIn("h-b-", str(inputs))
        if self.certificate and self.certificate["passed"] and "certified" in self.events:
            evidence = inputs[1]["verified_repair"]
            self.assertEqual(evidence["proof"], self.certificate["proof"])
            self.assertIn("-    return 0", evidence["frozen_diff"])
            self.assertIn("+    return 1", evidence["frozen_diff"])
        else:
            self.assertNotIn("verified_repair", inputs[1])
        self.events.append(kind)
        if kind == "confirmation":
            self.assertEqual(len(inputs[1]["public_panel"]), 48)
        return dict(improvement="Keep checking the invariant",
                    verdicts=[dict(outcome="unknown", reason="trigger absent") for _ in self.review["checks"]],
                    repair_assessment=dict(approved=kind != self.reject, reason="synthetic review"))

    def _evidence(self, host, op, tags):
        self.assertEqual(op, "evidence")
        self.assertFalse(any(tag.startswith("h-") for tag in tags))
        return {tag: dict(self.rows[tag], instruction="Synthetic task", params={}, false_completion=False)
                for tag in tags}

    def _snapshots(self):
        self.events.append("pilot" if "verdict" not in self.events else "collect")
        return {"kitchen": dict(pending=[], runs=list(self.rows.values()))}

    def _run(self):
        link96.save(self.root / "protocol.json", self.protocol)
        control = {}
        for case in self.public + self.reserved:
            key = (case["benchmark"], case["index"])
            private = case["index"] >= 9000
            for rev, policy in (("base", self.base), ("r01", self.candidate)):
                tag = self.exp.basename(rev, key, private)
                passed = case["index"] % 2 == 1
                if rev == "r01" and case["index"] in (self.loss, self.gain):
                    passed = case["index"] == self.gain
                row = dict(g=key[0], index=key[1], tag=tag, policy_revision=rev, policySha256=policysha(policy),
                           state="finished", caseSha256=self.exp.sha(case), actual_seed=7, limit=100,
                           protocol_ok=True, infra_error=False, success=passed, official_success=passed,
                           templateSha256=instruction_hash("Synthetic task"), promptSha256="b" * 64,
                           instructionSha256=instruction_hash("Synthetic task"), sources="c" * 64,
                           cameraCalibration="mock", npu_frames=1,
                           native_core={k: dict(calls=1, changed=0) for k in FUNCTIONS},
                           source_hits={} if rev == "base" else {self.changed + "@axis": 1})
                self.rows[tag] = row
                if rev == "base" and not private:
                    control[key] = row
                if rev == "r01" and case["index"] in (self.loss, self.gain):
                    self.rows[tag + "-repeat"] = dict(row, tag=tag + "-repeat")
        targets = [("libero", 8000), ("libero", 8001)]
        with patch.object(self.controller, "choose", return_value=targets):
            item = self.controller.decision(1, [], control)
        self.assertEqual(item["promoted"], (self.root / "approved.json").exists())
        return item

    def test_verified_repair_can_ship_with_no_changes_in_binary_outcomes(self):
        item = self._run()
        self.assertEqual(item["stage"], "shared")
        self.assertTrue(item["closed"])
        self.assertEqual(self.events.count("certified"), 1)
        self.open_terminal.assert_called_once_with()
        self.assertLess(self.events.index("confirmation"), self.events.index("terminal"))
        self.assertEqual(item["replicated"], [])
        score = link96.load(self.root / "r01-transfer.json")["score"]
        self.assertEqual((score["count"], score["stable_net"], score["eligible"]), (48, 0, False))
        audit = link96.load(self.root / "r01-private.json")
        self.assertEqual((audit["parent"], audit["candidate"], audit["stable_net"]), (6, 6, 0))
        published = link96.load(self.root / "approved.json")
        self.assertEqual(published["promotion_route"], "correctness")
        self.assertEqual(published["verified_repair"], self.certificate)
        self.assertTrue(published["pilot_assessment"]["approved"])
        self.assertTrue(published["diagnostics"]["repair_assessment"]["approved"])
        self.assertEqual(published["sha256"], policysha(self.candidate))
        self.assertEqual(published["transfer"], score)

    def test_approval_without_proof_does_not_expand(self):
        self.certificate = None
        self.assertFalse(self._run()["promoted"])
        self.assertNotIn("confirmation", self.events)
        self.assertNotIn("terminal", self.events)

    def test_synthetic_measurement_through_controller_and_offline_audit(self):
        # Simulate the RPC boundary only. Exercise real worker result formatting, the
        # certificate, both review seals, the independent gate and the offline reader.
        from research_diagnostic import _result
        program = ("import json\nfrom geometry import axis\n"
                   "print(json.dumps(dict(observed=[axis()],reference=[1],control=[abs(-2)],control_reference=[2])))")
        self.review["repair"].update(program=program,
                                     frames=[], tag="", reason="synthetic contract", tolerance=0)
        def rpc(host, action, **params):
            if action != "diagnose":
                return self._evidence(host, action, **params)
            self.assertNotIn("pilot", self.events)
            payload = dict(observed=[int(bool(params["robot"]))], reference=[1], control=[2], control_reference=[2])
            row = _result(0, json.dumps(payload).encode(), b"", "finished")
            return dict(row, image="sha256:"+"e"*64, evidence=None, index_sha256=None, selected=[],
                        robot_sha256=research_workspace.patch_sha256(params["robot"]),
                        program_sha256=correctness96._hash(params["program"].encode()))

        def certify(*args, **kwargs):
            self.certificate = self.real_certify(*args, **kwargs)
            self.assertTrue(self.certificate["passed"])
            self.events.append("certified")
            return self.certificate

        def judge(n, kind, *args):
            return link96.save(self.root / f"r{n:02d}-{kind}.json", self._judge(n, kind, *args))

        self.certify_mock.side_effect = certify
        link96.save(self.root/"r01-input.json", dict(parent=policysha(self.base)))
        with patch.object(link96, "call", side_effect=rpc), patch.object(self.controller, "model", side_effect=judge), \
             patch.object(correctness96, "decode", side_effect=lambda text: json.loads(text)["changes"]):
            record = self._run()
        link96.save(self.root/"r01-decision.json", record)
        self.assertEqual(record["promotion_route"], "correctness")
        self.assertEqual(correctness96.audit(self.root, 1), self.certificate)
        tampered = link96.load(self.root/"r01-confirmation.json")
        tampered["repair_assessment"]["reason"] = "different"
        link96.save(self.root/"r01-confirmation.json", tampered)
        with self.assertRaises(ValueError):
            correctness96.audit(self.root, 1)

    def test_repair_cannot_reopen_a_used_terminal_audit(self):
        with patch.object(self.controller, "terminal_used", return_value=True):
            self.assertFalse(self._run()["promoted"])
        self.assertIn("confirmation", self.events)
        self.open_terminal.assert_not_called()
        self.assertNotIn("terminal", self.events)

    def test_failed_certificate_does_not_expand(self):
        self.certificate["passed"] = False
        self.assertFalse(self._run()["promoted"])
        self.assertNotIn("confirmation", self.events)
        self.assertNotIn("terminal", self.events)

    def test_repeated_gain_still_uses_the_performance_route_without_a_proof(self):
        self.certificate = None
        self.gain = 8000
        item = self._run()
        self.assertEqual(item["stage"], "shared")
        self.assertEqual(item["transfer"]["stable_net"], 1)
        self.assertTrue(item["transfer"]["eligible"])
        self.assertEqual(link96.load(self.root / "approved.json")["promotion_route"], "performance")

    def test_certificate_for_another_revision_does_not_expand(self):
        self.certificate["candidate"] = "f" * 64
        self.assertFalse(self._run()["promoted"])
        self.assertNotIn("confirmation", self.events)
        self.assertNotIn("terminal", self.events)

    def test_pilot_reviewer_can_decline_the_repair(self):
        self.reject = "verdict"
        self.assertFalse(self._run()["promoted"])
        self.assertNotIn("confirmation", self.events)
        self.assertNotIn("terminal", self.events)

    def test_repeated_loss_outside_pilot_blocks_the_repair(self):
        self.loss = 8011
        item = self._run()
        self.assertFalse(item["promoted"])
        self.assertEqual(item["transfer"]["stable_net"], -1)
        self.assertNotIn("terminal", self.events)

    def test_confirmation_required_before_terminal(self):
        self.reject = "confirmation"
        self.assertFalse(self._run()["promoted"])
        self.assertIn("confirmation", self.events)
        self.assertNotIn("terminal", self.events)

    def test_public_tie_with_confirmed_loss_cannot_use_correctness(self):
        self.gain, self.loss = 8010, 8011
        item = self._run()
        self.assertEqual(item["transfer"]["stable_net"], 0)
        self.assertTrue(item["transfer"]["repeated_losses"])
        self.assertFalse(item["promoted"])
        self.assertNotIn("terminal", self.events)

    def test_terminal_tie_with_confirmed_loss_cannot_use_correctness(self):
        self.gain, self.loss = 9000, 9001
        item = self._run()
        self.assertTrue(item["closed"])
        self.assertFalse(item["promoted"])
        audit = link96.load(self.root / "r01-private.json")
        self.assertEqual((audit["stable_net"], audit["repeated_losses"]), (0, 1))

    def test_repeated_terminal_loss_closes_without_promotion(self):
        self.loss = 9001
        item = self._run()
        self.assertTrue(item["closed"])
        self.assertFalse(item["promoted"])
        self.open_terminal.assert_called_once_with()
        self.assertEqual(link96.load(self.root / "r01-private.json")["stable_net"], -1)

    def test_previous_protocol_cannot_receive_a_retroactive_approval(self):
        del self.protocol["correctness"]
        self.assertFalse(self._run()["promoted"])
        self.assertNotIn("certified", self.events)
        self.assertNotIn("terminal", self.events)

    def test_legacy_protocol_cannot_receive_a_retroactive_approval(self):
        self.protocol["rules"] = "transfer-v3"
        self.assertFalse(self._run()["promoted"])
        self.assertNotIn("certified", self.events)
        self.assertNotIn("terminal", self.events)
