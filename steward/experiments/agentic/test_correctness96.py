"""Synthetic public measurements only. No model, worker, simulator or assigned tasks."""
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import actors96
import correctness96 as gate
import link96
from baseline96 import policysha
from core96 import DEFAULT_SOURCE
from research_workspace import patch_sha256


def measured(observed):
    return dict(observed=observed, reference=[0, 2], control=[1], control_reference=[1])


def receipt(robot, challenge, values):
    raw = json.dumps(values)
    packet = dict(ok=True, exit_code=0, reason="finished", timed_out=False, truncated=False, stderr="",
                  stdout=raw, stdout_sha256=gate._hash(raw.encode()), stderr_sha256=gate._hash(b""))
    return dict(packet, sha256=gate.digest(packet), evidence=None, image="sha256:"+"b"*64,
                program_sha256=gate._hash(challenge["program"].encode()), robot_sha256=patch_sha256(robot),
                selected=[], index_sha256=None)


class Certificate(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, STEWARD_EGO_ENGINE="universal_lite", RSI_RESEARCH="1",
                                      RSI_NATIVE_CORE="1", RSI_LITE_BIDIRECTIONAL="1"))
        self.frozen = dict(core=DEFAULT_SOURCE, guidance="", guards="", helpers="",
                           robot=json.dumps(dict(changes={})))
        self.path = "src/steward/ego/geometry.py"
        self.patch = {self.path: "def scale():\n    return 2\n"}
        self.new = dict(self.frozen, robot=json.dumps(dict(changes=self.patch)))
        self.check = dict(mode="measure", tag="", frames=[], reason="Check scale", program="print('demo')",
                          tolerance=0.0)
        self.review = dict(repair=self.check, decision="trial", abstraction=dict(task_independent=True),
                           transfer=dict(plausible=True), native=dict(transferable=True))
        self.enterContext(patch.object(gate, "decode", side_effect=lambda s: json.loads(s)["changes"]))
        self.protocol = dict(rules="transfer-v4", correctness=gate.VERSION, baseline=policysha(self.frozen))
        link96.save(self.root / "protocol.json", self.protocol)
        self.old = receipt({}, self.check, measured([0, 0]))
        self.fixed = receipt(self.patch, self.check, measured([0, 2]))
        self.rpc = self.enterContext(patch.object(link96, "call", side_effect=[self.old, self.fixed]*2))

    def certify(self):
        return gate.certify(1, self.frozen, self.frozen, self.new, self.review, state=self.root)

    def test_verified_replays_are_bound_to_public_proposal_and_resumable(self):
        result = self.certify()
        self.assertTrue(result["passed"])
        actors96._public({"verified_repair": result})
        self.assertEqual(self.certify(), result)
        self.assertEqual(self.rpc.call_count, 4)
        self.assertEqual([c.args for c in self.rpc.call_args_list], [("kitchen", "diagnose")]*4)
        self.assertEqual([c.kwargs["robot"] for c in self.rpc.call_args_list], [{}, self.patch]*2)
        link96.save(self.root/"r01-input.json", dict(parent=policysha(self.frozen)))
        link96.save(self.root/"r01-decision.json", dict(review=self.review))
        link96.save(self.root/"r01-draft.json", dict(sha256=policysha(self.new), policy=self.new))
        self.assertEqual(gate.audit(self.root,1),result)
        link96.save(self.root/"r01-repair-run-1.json",dict(self.fixed, stdout="{}"))
        with self.assertRaises(ValueError):
            self.certify()
        with self.assertRaises(ValueError):
            gate.audit(self.root,1)
        self.check["program"] = "print(0)"
        with self.assertRaises(ValueError):
            self.certify()

    def test_old_campaigns_and_ordinary_edits_never_run_extra_programs(self):
        link96.save(self.root/"protocol.json",dict(rules="transfer-v4"))
        self.assertIsNone(self.certify())
        link96.save(self.root/"protocol.json",dict(self.protocol, rules="transfer-v3"))
        self.assertIsNone(self.certify())
        link96.save(self.root/"protocol.json",self.protocol)
        self.check["mode"]="none"
        self.assertIsNone(self.certify())
        self.rpc.assert_not_called()

    def test_cached_verifier_is_bound_to_measurements_inputs_and_actual_response(self):
        cert = self.certify()
        def write(key, value):
            return link96.save(self.root / ("r01-" + key + ".json"), value)
        write("input", dict(parent=policysha(self.frozen)))
        write("decision", dict(review=self.review))
        write("draft", dict(sha256=policysha(self.new), policy=self.new))
        for phase, archive in (("verdict", "pilot-results"), ("confirmation", "transfer")):
            data = dict(verified_repair=cert, rows=["initial"])
            write(archive, dict(rows=data["rows"]))
            vote = dict(repair_assessment=dict(approved=True, reason="independent audit"))
            def assess():
                return gate.assessment(self.root, 1, phase, (self.review, data),
                                       lambda: write(phase, vote))
            self.assertEqual(assess(), vote)
            self.assertEqual(assess(), vote)
            self.assertEqual(gate.audit(self.root, 1), cert)
            data["rows"] = ["changed"]
            with self.assertRaises(ValueError):
                assess()
            data["rows"] = ["initial"]
            vote["repair_assessment"]["approved"] = False
            with self.assertRaises(ValueError):
                assess()
            with self.assertRaises(ValueError):
                gate.audit(self.root, 1)
            vote["repair_assessment"]["approved"] = True
            write(phase, vote)
            write(archive, dict(rows=["different"]))
            with self.assertRaises(ValueError):
                gate.audit(self.root, 1)
            write(archive, dict(rows=["initial"]))

    def test_cannot_attach_existing_vote_or_switch_frozen_source(self):
        data = dict(verified_repair=self.certify())
        link96.save(self.root/"r01-pilot-results.json", {})
        link96.save(self.root/"r01-verdict.json", {})
        with self.assertRaises(ValueError):
            gate.assessment(self.root, 1, "verdict", (self.review, data), lambda: self.fail())
        link96.save(self.root/"protocol.json",dict(self.protocol, baseline="a"*64))
        with self.assertRaises(ValueError):
            self.certify()

    def test_public_frame_evidence_must_stay_identical_on_all_four_replays(self):
        tag = "b-libero-2"
        self.check.update(tag=tag, frames=[1])
        link96.save(self.root/"r01-evidence.json",{tag:{}})
        for record in self.old, self.fixed:
            record.update(index_sha256="f"*64,selected=[1],evidence="evidence/"+tag)
        self.assertTrue(self.certify()["passed"])
        self.assertEqual([c.kwargs["tag"] for c in self.rpc.call_args_list], [tag]*4)
        changed = dict(self.fixed,index_sha256="e"*64)
        with self.assertRaises(ValueError):
            gate.evaluate(self.check, [{},self.patch], [self.old,self.fixed,self.old,changed])
        with self.assertRaises(ValueError):
            gate.measurement(dict(self.fixed,evidence="evidence/b-libero-3"),self.patch,self.check)

    def test_scope_and_late_nomination(self):
        for k in ("core", "guards", "helpers", "guidance"):
            with self.subTest(key=k), self.assertRaises(ValueError):
                gate._prepare(self.frozen, self.frozen, dict(self.new, **{k:"new"}), self.review, self.root, 1)
        with self.assertRaises(ValueError):
            gate._prepare(self.frozen, self.new, self.new, self.review, self.root, 1)
        link96.save(self.root/"r01-plan.json",{})
        with self.assertRaises(ValueError):
            self.certify()
        self.rpc.assert_not_called()

    def test_private_or_missing_evidence_is_not_a_measurement(self):
        self.check.update(tag="h-b-libero-5", frames=[1])
        link96.save(self.root/"r01-evidence.json",{self.check["tag"]: {}})
        self.assertFalse(self.certify()["passed"])
        self.rpc.assert_not_called()

    def test_rebased_edit_in_same_file_can_remove_parent_strategy(self):
        prior = dict(self.new, robot=json.dumps(dict(changes={self.path: "def scale(): return 5"})))
        self.assertTrue(gate.certify(1, self.frozen, prior, self.new, self.review, state=self.root)["passed"])
        extra = dict(self.new, robot=json.dumps(dict(changes={**self.patch, "other.py":"x = 0"})))
        with self.assertRaises(ValueError):
            gate._prepare(self.frozen, self.new, extra, self.review, self.root, 1)

    def test_diagnostic_transport_stall_is_sealed_without_blocking_performance(self):
        for n, exc in enumerate([OSError("transport"), subprocess.TimeoutExpired("ssh", 150)], start=1):
            self.rpc.side_effect = exc
            for _ in range(2):
                result = gate.certify(n, self.frozen, self.frozen, self.new, self.review, state=self.root)
                self.assertFalse(result["passed"])
                self.assertEqual(result["reason"], type(exc).__name__)
            self.assertEqual(self.rpc.call_count, n)
        with patch.object(link96, "save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            gate.certify(3, self.frozen, self.frozen, self.new, self.review, state=self.root)

    def test_error_and_unavailable_controls_cannot_authorize_tie(self):
        self.rpc.side_effect=RuntimeError("diagnostic unavailable")
        self.assertFalse(self.certify()["passed"])
        self.assertFalse(self.certify()["passed"])
        self.assertEqual(self.rpc.call_count, 1)

    def test_wrong_inputs_outputs_and_tautologies_fail_closed(self):
        def check(a,b,c,d):
            with self.assertRaises((ValueError,TypeError)):
                gate.evaluate(self.check, [{},self.patch], [a,b,c,d])
        a,b=self.old,self.fixed
        for edits in [dict(truncated=True),dict(ok=False),dict(timed_out=True),dict(program_sha256="x"),
                      dict(stdout="bad"), dict(stderr="warning"), dict(robot_sha256="x"),
                      dict(image="sha256:"+"c"*64),dict(selected=[1]),dict(index_sha256="d"*64),
                      dict(sha256="e"*64)]:
            with self.subTest(edits=edits):
                check(a,b,a,dict(b,**edits))
        for changes in [dict(reference=[0,1]),dict(control=[8],control_reference=[8]),
                        dict(control=[-1]),dict(observed=[0,True]),dict(observed=[0,float("nan")]),
                        dict(observed=[]),dict(observed=[0,3])]:
            item=receipt(self.patch,self.check,dict(measured([0,2]),**changes))
            check(a,item,a,item)
        old=receipt({},self.check,measured([0,2]))
        check(old,b,old,b)
        check(old,b,a,b)
        check(a,b,receipt({},self.check,measured([1,2])),b)
        self.check["tolerance"]=2
        check(a,b,a,b)
