"""Offline integration of roles96.propose with the real research journal and policy checks."""

from __future__ import annotations

import hashlib
import json
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import actors96 as actors
import baseline96
import promotion96
import research_policy as policy
import research_session as research
from research_workspace import patch_sha256
from link96 import load, save
import roles96 as roles
from test_subtractive import audit, verdict

MODULE = "src/steward/ego/segmenter.py"
FROZEN = "def prompts(words):\n    return words[:1]\n"
PARENT = FROZEN.replace("[:1]", "[:2]")
DRAFT = FROZEN.replace("[:1]", "")
REVISION = DRAFT.replace("return words", "return list(dict.fromkeys(words))")
SCRIPT = "scratch/check.py"
PROGRAM = "from steward.ego.segmenter import prompts\nprint(prompts(['a', 'b', 'c', 'b']))\n"
TAG = "b-libero-85"
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB" "AScY42YAAAAASUVORK5CYII="


class ResearchRetry(unittest.TestCase):
    def test_timeout_retries_the_unsaved_request_only(self):
        role = "evolver-research"
        args = (role, "survey", {"phase": "investigate"}, {}, None, actors.role_model(role))
        response = {"actions": [{"op": "ready"}]}
        attempts = [actors.ResearchTimeout(), actors.ResearchTimeout(), response]
        with patch.object(actors, "_request_once", side_effect=attempts) as request, \
                patch.object(actors.time, "sleep") as delay, redirect_stdout(StringIO()):
            self.assertEqual(actors._request(*args, images=("frame.png",)), response)
            self.assertEqual(request.call_count, 3)
            self.assertEqual(request.call_args_list, [request.call_args] * 3)
            self.assertEqual([call.args for call in delay.call_args_list], [(15,), (30,)])

    def test_timeouts_are_bounded_and_do_not_retry_reviews_or_invalid_replies(self):
        for role, error, count in (("evolver-research", actors.ResearchTimeout, 3),
                                   ("evolver-research", ValueError, 1), ("verifier", actors.ResearchTimeout, 1)):
            with self.subTest(role=role, error=error), patch.object(actors.time, "sleep"), \
                    patch.object(actors, "_request_once", side_effect=error) as request, redirect_stdout(StringIO()):
                with self.assertRaises(error):
                    actors._request(role, "survey", {}, {}, None, actors.role_model(role), images=())
                self.assertEqual(request.call_count, count)


def action(op, path="", text="", **fields):
    return dict(dict(op=op, path=path, text=text, old="", start=0, limit=0, tag="", frames=[]), **fields)


def batch(*actions):
    return "evolver-research", dict(finding="Test coverage and duplicated queries.", actions=list(actions))


def assessment():
    return "evolver-subtraction", dict(
        audit("simplify"),
        native=dict(
            estimate="Prompt cap discards evidence.",
            plan="No change.",
            execute="No change.",
            priority="Remove the prompt cap before adding another filter.",
        ),
    )


def review(trial=True):
    result = dict(
        verdict(trial),
        native=dict(
            diff="prompt cap",
            trigger_evidence="missing third prompt",
            counterexample="duplicate words",
            transferable=True,
        ),
    )
    result["feedback"] = "Check duplicate words."
    return "verifier", result


INSPECT = batch(action("read", MODULE), action("ready"))
WRITE = action("write", SCRIPT, PROGRAM)
RUN = action("run", SCRIPT, tag=TAG, frames=[1])
SUBMIT = action("submit", "simplify", "Remove truncation. Check unique query coverage and restore on loss.")


class TestResearchSession(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.source, self.state = self.tmp / "steward", self.tmp / "state"
        (self.source / MODULE).parent.mkdir(parents=True)
        (self.source / MODULE).write_bytes(FROZEN.encode())
        self.enterContext(
            patch.dict(
                os.environ,
                STEWARD_EGO_ENGINE="universal_lite",
                RSI_RESEARCH="1",
                RSI_NATIVE_CORE="1",
                RSI_LITE_BIDIRECTIONAL="1",
                STEWARD_LITE_LEGACY_SKILLS="0",
                RSI_RESEARCH_PROBES="0",
                RSI_RESEARCH_INSPECT="4",
                RSI_RESEARCH_TURNS="6",
            )
        )
        os.environ.pop("RSI_BASELINE", None)
        # Use the installed core interpreter. Project only the synthetic robot source.
        for owner in (research, policy):
            self.enterContext(patch.object(owner, "source", return_value=self.source))
        self.base = baseline96.load_baseline()
        self.parent = dict(self.base, robot=policy.encode({MODULE: PARENT}))
        self.enterContext(patch.object(roles, "base", self.base))
        for owner in (research, roles):
            self.enterContext(patch.object(owner, "STATE", self.state))
        public = [
            dict(benchmark="libero", index=85, body="arm", instruction="inspect originals"),
            dict(benchmark="robotwin", index=28, body="dual", instruction="inspect transfer"),
        ]
        self.enterContext(patch.object(roles, "public", public))
        self.enterContext(patch.object(promotion96, "skill", side_effect=lambda r: r["instruction"]))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(roles.time, "sleep"))
        save(roles.path(1, "evidence"), dict(reason="missing third prompt", tag=TAG))
        self.replies, self.prompts, self.diagnostics = [], [], []
        self.outcomes = []
        self.enterContext(patch.object(actors, "_ask", side_effect=self.ask))
        self.enterContext(patch.object(research, "call", side_effect=self.rpc))

    def ask(self, role, task, inputs, schema, workdir, *, images=()):
        self.assertTrue(self.replies, f"Unexpected role invocation: {role}")
        wanted, response = self.replies.pop(0)
        self.assertEqual(role, wanted)
        data = policy.compact(inputs)
        actors._public(data)
        self.prompts.append((role, data, [p.read_bytes() for p in images]))
        if isinstance(response, Exception):
            raise response
        self.assertEqual(set(response), set(schema["required"]))
        if role == "evolver-research":
            self.assertTrue(1 <= len(response["actions"]) <= schema["properties"]["actions"]["maxItems"])
            for item in response["actions"]:
                self.assertEqual(set(item), set(research._ACTION["required"]))
        return response

    def rpc(self, host, operation, **request):
        self.assertEqual((host, operation), ("kitchen", "diagnose"))
        self.assertEqual((request["tag"], request["frames"], request["program"]), (TAG, [1], PROGRAM))
        changes = request["robot"]
        self.diagnostics.append(changes)
        result = dict(
            ok=True,
            exit_code=0,
            program_sha256=hashlib.sha256(PROGRAM.encode()).hexdigest(),
            robot_sha256=patch_sha256(changes),
            stdout="control result",
            png=PNG,
        )
        if self.outcomes:
            result.update(self.outcomes.pop(0))
        result.update(reason="finished", stderr="", truncated=False, timed_out=False,
                      stderr_sha256=hashlib.sha256(b"").hexdigest(),
                      stdout_sha256=hashlib.sha256(result["stdout"].encode()).hexdigest())
        return result

    def propose(self):
        return roles.propose(1, self.parent, [], [("libero", 85)], {("libero", 85): False})

    def directory(self, attempt="draft"):
        return self.state / "research" / ("r01-" + attempt)

    def test_fetch_shows_selected_cells_before_truncated_index_and_ignores_stale_results(self):
        import test_research_evidence as evidence

        fixture = evidence.ResearchEvidence()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        lab = research.Lab(1, 0, self.parent, self.parent, self.base, {}, [], [])
        fixture.log("cells", *[{} for _ in range(150)], fixture.row, dict(fixture.row, ok=False))
        fetch = action("fetch", tag=fixture.tag, frames=[152, 151])
        with patch.object(research, "call", return_value=fixture.collect(fetch["frames"])):
            previous = lab.act(fetch, {})
        self.assertIn("result.json", previous["selected_cells"][0]["files"])
        (fixture.cell / "result.json").unlink()
        (fixture.cell / "error.txt").write_text("KeyError: 'missing'")
        current = fixture.collect(fetch["frames"])
        with patch.object(research, "call", return_value=current):
            lab.execute_batch("investigate", 0, batch(fetch)[1], "ready")
            with self.assertRaisesRegex(ValueError, "selection"):
                lab.act(action("fetch", tag=fixture.tag, frames=[151]), {})
        reply = json.loads(lab.context()[0]["result"])
        self.assertEqual(next(iter(reply)), "selected_cells")
        self.assertIn("[truncated", reply["index"])
        self.assertEqual(reply["selected_cells"], [
            dict(n=152, status="failed", files=["f0.npz", "program.py", "view.png"], has_exception=True,
                 same_rgbd_as=151),
            dict(n=151, status="ok", files=["f0.npz", "program.py", "view.png"], has_exception=False),
        ])
        self.assertTrue((lab.ws.root / "evidence" / fixture.tag / "frames/152/result.json").is_file())

    def test_joint_draft_from_workspace_to_verifier_and_resume(self):
        path = self.source / policy.EXPLORER_PROMPT
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"Inspect the first two masks.\n")
        self.base = baseline96.load_baseline()
        self.parent = dict(self.base, robot=policy.encode({MODULE: PARENT}))
        self.enterContext(patch.object(roles, "base", self.base))
        self.replies = [
            INSPECT, assessment(),
            batch(action("edit", MODULE, "", old="[:2]"),
                  action("edit", policy.EXPLORER_PROMPT, "all masks", old="the first two masks"),
                  action("policy", "guidance", "Compare masks before selecting a target."),
                  WRITE, RUN, action("diff")),
            batch(SUBMIT), review(),
        ]
        candidate, _ = self.propose()
        self.assertEqual(self.diagnostics, [{MODULE: DRAFT, policy.EXPLORER_PROMPT: "Inspect all masks.\n"}])
        reviewed = self.prompts[-1][1]
        for line in ("Inspect all masks.", "Compare masks before selecting a target."):
            self.assertIn(line, reviewed["robot_diff"]["round_parent"])
            self.assertIn(line, reviewed["explorer_instructions"]["candidate"])
        self.assertTrue(reviewed["explorer_instructions"]["changed_from_frozen"])
        self.assertEqual(candidate, self.propose()[0])
        self.assertEqual(path.read_bytes(), b"Inspect the first two masks.\n")

    def test_real_rewrite_reaudits_source_remeasures_and_resumes(self):
        self.replies = [
            batch(
                action("ready"),
                action("edit", MODULE, "", old="[:2]"),
                action("fetch", tag="h-r01-libero-85"),
                action("search", text="words[:2]"),
                action("read", MODULE),
                action("ready"),
            ),
            assessment(),
            batch(action("edit", MODULE, "", old="[:2]"), WRITE, action("diff"), RUN),
            batch(SUBMIT),
            review(False),
            INSPECT,
            assessment(),
            batch(
                action("edit", MODULE, "return list(dict.fromkeys(words))", old="return words"),
                WRITE,
                action("diff"),
                RUN,
            ),
            batch(SUBMIT),
            review(),
        ]
        candidate, checked = self.propose()
        self.assertEqual(checked, review()[1])
        self.assertEqual(candidate["research"]["sha256"], baseline96.policysha(candidate))
        self.assertEqual(policy.decode(candidate["robot"]), {MODULE: REVISION})
        self.assertEqual(self.diagnostics, [{MODULE: DRAFT}, {MODULE: REVISION}])
        self.assertFalse(self.replies)
        self.assertEqual((self.source / MODULE).read_bytes(), FROZEN.encode())
        self.assertEqual(
            [entry[0] for entry in self.prompts],
            ["evolver-research", "evolver-subtraction", "evolver-research", "evolver-research", "verifier"]
            * 2,
        )
        journal = load(self.directory() / "log.json")
        self.assertTrue(all(row.get("error") for row in journal[:3]))
        self.assertIn("words[:2]", journal[4]["result"])
        self.assertIn("Check duplicate words.", self.prompts[5][1]["feedback"])
        inherited = self.prompts[5][1]["previous_investigation"]
        self.assertEqual(inherited["previous_checks"][0]["output"], "control result")
        self.assertEqual(self.prompts[6][1]["history"][-1]["previous_investigation"], inherited)
        self.assertNotIn("previous_investigation", str(self.prompts[9][1]))
        for offset, attempt, ancestor, revised in [
            (0, "draft", PARENT, DRAFT),
            (5, "rewrite", DRAFT, REVISION),
        ]:
            previous = self.prompts[offset + 1][1]["history"][-1]["investigation"]
            self.assertIn(ancestor.strip(), next(row["result"] for row in previous if row["op"] == "read"))
            self.assertEqual(self.prompts[offset + 2][1]["assessment"], assessment()[1])
            self.assertEqual(len(self.prompts[offset + 3][2]), 1)
            data = self.prompts[offset + 4][1]
            self.assertIn("-    return words[:2]", data["robot_diff"]["round_parent"])
            self.assertIn("-    return words[:1]", data["robot_diff"]["frozen"])
            self.assertIn("+" + revised.splitlines()[-1], data["robot_diff"]["round_parent"])
            tests = data["candidate"]["research"]["tests"]
            self.assertEqual([t["robot_sha256"] for t in tests], [patch_sha256({MODULE: revised})])
            self.assertEqual(tests[0]["program"], PROGRAM)
            self.assertEqual(
                (self.directory(attempt) / "change.diff").read_text(), data["robot_diff"]["round_parent"]
            )
        files = {
            p: p.read_bytes() for p in self.state.rglob("*") if p.is_file() and p.name != "progress.json"
        }
        self.assertEqual(self.propose(), (candidate, checked))
        self.assertEqual(len(self.prompts), 10)
        self.assertEqual(len(self.diagnostics), 2)
        self.assertEqual(files, {p: p.read_bytes() for p in files})

    def test_submission_requires_successful_diagnostic_on_identical_source(self):
        self.outcomes = [
            {},
            {"robot_sha256": "different"},
            {"program_sha256": "different"},
            {"ok": False, "exit_code": 1},
            {},
        ]
        self.replies = [
            INSPECT,
            assessment(),
            batch(
                WRITE, action("write", MODULE, DRAFT), SUBMIT, RUN, action("write", MODULE, REVISION), SUBMIT
            ),
            batch(RUN, SUBMIT, RUN, SUBMIT, RUN, SUBMIT),
            batch(RUN, SUBMIT),
            review(),
        ]
        candidate, checked = self.propose()
        self.assertEqual(checked["decision"], "trial")
        journal = load(self.directory() / "log.json")
        submits = [r for r in journal if r["op"] == "submit"]
        self.assertEqual([bool(r.get("error")) for r in submits], [True] * 5 + [False])
        self.assertTrue(all("diagnostic" in r["result"] for r in submits[:-1]))
        self.assertEqual(sum("different code" in r["result"] for r in journal), 2)
        self.assertEqual(len(self.diagnostics), 5)
        self.assertEqual(policy.decode(candidate["robot"]), {MODULE: REVISION})
        self.assertTrue(candidate["research"]["tests"][-1]["ok"])

    def test_public_probe_review_precedes_collection_and_cannot_replace_a_diagnostic(self):
        events = []

        def collect(n, revisions, cases, label):
            self.assertEqual([r for r, *_ in self.prompts][-1], "verifier")
            self.assertEqual(self.diagnostics, [{MODULE: DRAFT}])
            revision, files = next(iter(revisions.items()))
            self.assertEqual((n, cases), (1, [("libero", 85)]))
            self.assertEqual(policy.decode(files["robot"]), {MODULE: DRAFT})
            events.append(revision)
            return {revision: {cases[0]: {"tag": f"{revision}-libero-85"}}}

        explorer = SimpleNamespace(collect=collect, summarize=lambda results: {"attempted": len(results)})
        probe = action("explore", text="Check general query coverage.", tag="libero-85")
        self.replies = [
            INSPECT,
            assessment(),
            batch(WRITE, action("write", MODULE, DRAFT), RUN, probe),
            ("verifier", {"allow": True, "reason": "Public development case."}),
            batch(action("write", MODULE, REVISION), SUBMIT, RUN, SUBMIT),
            review(),
        ]
        with patch.dict(os.environ, RSI_RESEARCH_PROBES="1"), patch.dict(sys.modules, experiment96=explorer):
            candidate, checked = self.propose()
            self.assertEqual((candidate, checked), self.propose())
        self.assertEqual(events, ["x0100"])
        self.assertEqual(checked["decision"], "trial")
        journal = load(self.directory() / "log.json")
        test = next(row["measurement"] for row in journal if row["op"] == "explore")
        self.assertEqual((test["tag"], test["scored"]), ("x0100-libero-85", False))
        self.assertTrue(next(row for row in journal if row["op"] == "submit")["error"])
        self.assertEqual([t["kind"] for t in candidate["research"]["tests"]], ["diagnostic"])

    def test_deleting_inherited_code_is_visible_to_probe_and_formal_review(self):
        # FROZEN -> PARENT changes the slice. The candidate restores the
        # frozen slice while keeping another edit, hence the two diffs differ.
        restored = FROZEN + "\ndef passthrough(words):\n    return list(words)\n"
        item = dict(image="sha256:"+"e"*64, selected=[1], index_sha256="a"*64)
        self.outcomes = [dict(item, stdout="before"), dict(item, stdout="after")]
        self.replies = [
            INSPECT, assessment(),
            batch(WRITE, action("write", MODULE, restored), dict(RUN, old="parent"), RUN,
                  action("explore", text="Probe restored slice.", tag="libero-85")),
            ("verifier", {"allow": False, "reason": "Not enough evidence."}),
            batch(SUBMIT), review(),
        ]
        explorer = SimpleNamespace(collect=lambda *args: self.fail("refused probe dispatched"))
        with patch.dict(os.environ, RSI_RESEARCH_PROBES="1"), patch.dict(sys.modules, experiment96=explorer):
            candidate, _ = self.propose()
        probe, = [data for role, data, _ in self.prompts if role == "verifier" and "question" in data]
        self.assertIn("-    return words[:2]", probe["robot_diff"]["round_parent"])
        self.assertNotIn("words[:2]", probe["robot_diff"]["frozen"])
        self.assertEqual(probe["comparisons"]["round_parent"], research.policysha(self.parent))
        self.assertEqual(probe["comparisons"]["candidate"], candidate["research"]["sha256"])
        comparison, = probe["matched_diagnostics"]
        self.assertEqual(comparison["round_parent"]["stdout"], "before")
        self.assertEqual(comparison["candidate"]["stdout"], "after")
        self.assertEqual(candidate["research"]["matched_diagnostics"], [comparison])
        self.assertEqual([t["stdout"] for t in probe["tests"]], ["after"])
        lab = research.Lab.__new__(research.Lab)
        lab.parent, lab.frozen, lab.log = self.parent, self.base, load(self.directory() / "log.json")
        record = next(r for r in lab.log if r.get("measurement", {}).get("revision") == "parent")
        for field, bad in (("index_sha256","f"*64), ("image","other"), ("tag","b-libero-99"),
                           ("selected",[2]), ("program","wrong"), ("program_sha256","bad"),
                           ("ok",False), ("robot_sha256","bad"), ("stdout","altered"),
                           ("stderr_sha256","bad"), ("timed_out",True), ("truncated",True)):
            with self.subTest(field=field), patch.dict(record["measurement"], {field:bad}):
                self.assertFalse(lab.parent_comparisons(candidate))

    def test_formal_review_keeps_earlier_three_way_controls_and_probes(self):
        item = dict(image="sha256:"+"e"*64, selected=[1], index_sha256="a"*64,
                    estimate_inputs=["source_list_omitted"])
        outputs = ["parent", "frozen", "begin" + "x"*3000 + "boundary"]
        self.outcomes = [dict(item, stdout=v) for v in outputs]
        self.replies = [INSPECT, assessment(),
                        batch(WRITE, action("write", MODULE, DRAFT), dict(RUN, old="parent"),
                              dict(RUN, old="frozen"), RUN),
                        batch(RUN, RUN, RUN, SUBMIT), review()]
        candidate, _ = self.propose()
        formal, = [d for role,d,_ in self.prompts if role == "verifier"]
        info = formal["candidate"]["research"]
        self.assertEqual([t["stdout"] for t in info["tests"]], ["control result"]*3)
        comparison, = info["matched_diagnostics"]
        self.assertEqual(comparison["estimate_inputs"],["source_list_omitted"])
        self.assertEqual(comparison["program"], PROGRAM)
        self.assertFalse(comparison["program_clipped"])
        for name,value in zip(("round_parent","frozen","candidate"), outputs):
            self.assertEqual(comparison[name]["stdout"], value)
            self.assertFalse(comparison[name]["review_clipped"])
        lab = research.Lab.__new__(research.Lab)
        lab.parent, lab.frozen, lab.log = self.parent, self.base, load(self.directory() / "log.json")
        logged = [r for r in lab.log if r.get("measurement",{}).get("image")]
        self.assertEqual(len(logged), 3)
        with patch.dict(logged[0]["measurement"], estimate_inputs=["missing"]):
            pair, = lab.parent_comparisons(candidate)
            self.assertNotIn("estimate_inputs", pair)
        with patch.dict(logged[1]["measurement"], index_sha256="b"*64):
            pair, = lab.parent_comparisons(candidate)
            self.assertNotIn("frozen", pair)
        long_output = "start" + "x"*6000 + "end"
        with patch.dict(logged[2]["measurement"], stdout=long_output,
                        stdout_sha256=hashlib.sha256(long_output.encode()).hexdigest()):
            pair, = lab.parent_comparisons(candidate)
            shown = pair["candidate"]
            self.assertTrue(shown["review_clipped"])
            self.assertFalse(shown["truncated"])
            self.assertTrue(shown["stdout"].startswith("start") and shown["stdout"].endswith("end"))
            self.assertLess(len(shown["stdout"]), len(long_output))
        with patch.dict(logged[0]["measurement"], tag="h-b-libero-85"):
            self.assertEqual(lab.parent_comparisons(candidate), [])
        def probe(tag):
            return dict(policy=research.policysha(candidate),
                        measurement=dict(kind="exploration", scored=False, tag=tag))
        lab.log[:0] = [probe("x0100-libero-85"), probe("x0101-robotwin-0")]
        recent = lab.evidence_for_review(candidate)
        self.assertEqual([r["tag"] for r in recent[:2]], ["x0100-libero-85", "x0101-robotwin-0"])
        self.assertEqual(len(recent), 5)
        lab.log.append(dict(logged[2], measurement=dict(logged[2]["measurement"], ok=False)))
        self.assertEqual(lab.parent_comparisons(candidate), [])

    def test_guidance_probe_separates_current_edit_from_inherited_robot(self):
        lab = research.Lab.__new__(research.Lab)
        lab.parent, lab.frozen, lab.log = self.parent, self.base, []
        candidate = dict(self.parent, guidance="Check the target reference before releasing.")
        result = lab.probe_evidence(candidate, {})
        self.assertEqual(result["change_scope"], dict(
            changed_from_parent=["guidance"], inherited_from_parent=["robot"],
            cpu_robot_comparison="unchanged_robot"))
        self.assertEqual(result["matched_diagnostics"], [])
        self.assertIn("guidance.txt", result["robot_diff"]["round_parent"])
        self.assertNotIn(MODULE, result["robot_diff"]["round_parent"])
        self.assertIn(MODULE, result["robot_diff"]["frozen"])
        self.assertTrue(result["explorer_instructions"]["changed_from_parent"])
        self.assertIn(candidate["guidance"], result["explorer_instructions"]["candidate"])
        self.assertEqual(result["tests"], [])
        self.assertNotIn("allow", result)
        restored = lab.comparison_evidence(self.base)
        self.assertEqual(restored["change_scope"]["changed_from_parent"], ["robot"])
        self.assertEqual(restored["change_scope"]["cpu_robot_comparison"], "applicable")
        self.assertEqual(restored["matched_diagnostics"], [])
        mixed = lab.comparison_evidence(dict(candidate, robot=policy.encode({MODULE: DRAFT})))
        self.assertEqual(mixed["change_scope"]["changed_from_parent"], ["guidance", "robot"])
        self.assertEqual(mixed["change_scope"]["inherited_from_parent"], [])

    def test_public_controls_share_space_and_disclose_omissions(self):
        sample = dict(image="sha256:"+"e"*64, selected=[1], index_sha256="a"*64, stdout="observed")
        self.outcomes = [sample.copy() for _ in range(3)]
        self.replies = [INSPECT, assessment(),
                        batch(WRITE, action("write", MODULE, DRAFT), dict(RUN, old="parent"),
                              dict(RUN, old="frozen"), RUN, SUBMIT), review()]
        candidate, _ = self.propose()
        lab = research.Lab.__new__(research.Lab)
        lab.parent, lab.frozen = self.parent, self.base
        logged = [r for r in load(self.directory() / "log.json") if r.get("measurement",{}).get("image")]
        self.assertEqual(len(logged), 3)

        def triple(tag, frame, long=False):
            for row in logged:
                m = dict(row["measurement"], tag=tag, selected=[frame])
                if long:
                    for key, n in (("program", 10000), ("stdout", 4096), ("stderr", 1024)):
                        m[key] = "a"*n
                        m[key+"_sha256"] = hashlib.sha256(m[key].encode()).hexdigest()
                yield dict(row, measurement=m)

        tags = ["b-robotwin-31", "b-robotwin-28", "x1010-libero-3"]
        lab.log = [r for t in tags for r in triple(t, 1)]
        info = lab.comparison_evidence(candidate)
        self.assertEqual([p["tag"] for p in info["matched_diagnostics"]], tags[::-1])
        self.assertNotIn("matched_diagnostics_omitted", info)
        for n in range(2, 8):
            lab.log.extend(triple(tags[-1], n))
        probe = lab.probe_evidence(candidate, {})
        self.assertEqual(probe["matched_diagnostics_omitted"], 3)
        self.assertEqual([p["tag"] for p in probe["matched_diagnostics"][:3]], tags[::-1])
        self.assertEqual(probe["matched_diagnostics"][0]["selected"], [7])
        lab.log = [r for i,t in enumerate([tags[0], tags[2], tags[2]]) for r in triple(t, i+1, True)]
        values = lab.comparison_evidence(candidate)
        self.assertEqual(values["matched_diagnostics_omitted"], 1)
        self.assertEqual([p["tag"] for p in values["matched_diagnostics"]], [tags[2], tags[0]])
        self.assertLessEqual(sum(len(json.dumps(p,ensure_ascii=False)) for p in values["matched_diagnostics"]), 56000)

    def test_parent_control_cannot_replace_candidate_diagnostic(self):
        self.replies = [
            INSPECT,
            assessment(),
            batch(WRITE, action("write", MODULE, DRAFT), dict(RUN, old="parent"), SUBMIT),
            batch(RUN, SUBMIT),
            review(),
        ]
        candidate, checked = self.propose()
        journal = load(self.directory() / "log.json")
        self.assertEqual([bool(r.get("error")) for r in journal if r["op"] == "submit"], [True, False])
        self.assertEqual(candidate["research"]["tests"][0]["revision"], "current")
        self.assertEqual(checked["decision"], "trial")

    def test_returned_code_can_be_reviewed_again_with_new_controls_only(self):
        control = dict(image="sha256:"+"e"*64, selected=[1], index_sha256="a"*64)
        self.outcomes = [control.copy() for _ in range(6)]
        self.replies = [
            INSPECT, assessment(),
            batch(WRITE, action("write", MODULE, DRAFT), dict(RUN, old="parent"), RUN, SUBMIT),
            review(False),
            INSPECT, assessment(),
            batch(WRITE, SUBMIT),  # no fresh diagnostic
            batch(dict(RUN, old="parent"), RUN, SUBMIT),  # identical comparison
            batch(dict(RUN, old="frozen"), SUBMIT),  # new third arm on the same input
            review(),
        ]
        candidate, checked = self.propose()
        self.assertEqual(checked["decision"], "trial")
        first = load(self.directory() / "submission.json")
        self.assertEqual(first["research"]["sha256"], candidate["research"]["sha256"])
        self.assertNotIn("evidence_only", first["research"])
        self.assertEqual(candidate["research"]["evidence_only"],
                         dict(previous="r01-draft", new_controls=1, new_probes=0))
        journal = load(self.directory("rewrite") / "log.json")
        submitted = [r for r in journal if r["op"] == "submit"]
        self.assertEqual([bool(r.get("error")) for r in submitted], [True, True, False])
        self.assertIn("No new evidence", submitted[1]["result"])
        reviews = [data for role,data,_ in self.prompts if role == "verifier"]
        self.assertEqual(len(reviews), 2)
        self.assertEqual(reviews[-1]["candidate"]["research"], candidate["research"])
        self.assertEqual(self.propose(), (candidate, checked))
        self.assertFalse(roles.path(2, "input").exists())
        lab = research.Lab.__new__(research.Lab)
        lab.n, lab.attempt, lab.root = 1, 1, self.directory("rewrite")
        lab.parent, lab.frozen = self.parent, self.base
        lab.history = [dict(draft=first, verifier=dict(decision="reject"))]
        files = {k:candidate[k] for k in self.base}
        info = candidate["research"]
        with self.assertRaisesRegex(ValueError, "returned draft"):
            lab.evidence_revision(files, info)
        lab.history[-1]["verifier"]["decision"] = "revise"
        probe = dict(kind="exploration", tag="x0110-libero-85", scored=False)
        fresh = dict(info, matched_diagnostics=[], tests=[probe])
        self.assertEqual(lab.evidence_revision(files, fresh)["new_probes"], 1)
        for tag in ("x0100-libero-85", "x0210-libero-85", "h-x0110-libero-85"):
            with patch.dict(probe, tag=tag), self.assertRaisesRegex(ValueError, "No new evidence"):
                lab.evidence_revision(files, fresh)

    def test_repeated_return_pauses_and_resumes_same_round(self):
        def draft(version):
            return [INSPECT, assessment(), batch(action("write", MODULE, version), WRITE, RUN, SUBMIT)]

        after = REVISION.replace("list(dict.fromkeys(words))", "sorted(set(words))")
        self.replies = [*draft(DRAFT), review(False), *draft(REVISION), review(False)]
        with patch.dict(os.environ, RSI_RESEARCH_REVISIONS="1"):
            with self.assertRaisesRegex(RuntimeError, "Same-round revision paused"):
                self.propose()
        self.assertFalse(self.replies)
        self.assertFalse(roles.path(2, "input").exists())
        self.assertFalse(roles.path(1, "decision").exists())
        self.replies = [*draft(after), review()]
        candidate, checked = self.propose()
        self.assertEqual(checked["decision"], "trial")
        self.assertEqual(policy.decode(candidate["robot"]), {MODULE: after})
        self.assertEqual(self.diagnostics, [{MODULE: DRAFT}, {MODULE: REVISION}, {MODULE: after}])
        self.assertTrue(roles.path(1, "rewrite-02-subtraction").exists())
        self.assertTrue(self.directory("rewrite-02").is_dir())
        self.assertEqual(self.propose(), (candidate, checked))
        self.assertFalse(roles.path(2, "input").exists())

    def test_image_from_ready_batch_reaches_first_development_request(self):
        self.replies = [
            batch(action("read", MODULE), WRITE, RUN, action("ready")),
            assessment(),
            batch(action("submit", "keep", "Preserve the existing implementation.")),
        ]
        self.propose()
        self.assertEqual(len(self.prompts[2][2]), 1)

    def test_rejection_does_not_discard_later_investigation_of_restored_source(self):
        keep = batch(action("submit", "keep", "Restore the round parent."))
        def choose(decision):
            return "evolver-direction", dict(decision=decision, evidence="No repeated failure",
                                              reason="Check another function", next_question="Check inputs")

        self.replies = [
            INSPECT, assessment(), batch(action("write", MODULE, DRAFT), WRITE, RUN, SUBMIT),
            ("verifier", dict(review(False)[1], decision="reject")),
            INSPECT, assessment(), keep, choose("revise"),
            INSPECT, assessment(), keep, choose("next_round"),
        ]
        self.propose()
        self.assertEqual(self.prompts[4][1]["previous_investigation"], {})
        self.assertEqual(self.prompts[8][1]["previous_investigation"]["notebook"], "r01-rewrite")

    def test_only_evolver_can_leave_returned_question_without_trial(self):
        def choose(direction):
            return "evolver-direction", dict(
                decision=direction,
                evidence="No repeated failure",
                reason="Inspect another boundary",
                next_question="Check applicability",
            )

        keep = batch(action("submit", "keep", "Restore the round parent."))
        self.replies = [
            INSPECT,
            assessment(),
            batch(action("write", MODULE, DRAFT), WRITE, RUN, SUBMIT),
            review(False),
            INSPECT,
            assessment(),
            keep,
            choose("revise"),
            INSPECT,
            assessment(),
            keep,
            choose("next_round"),
        ]
        candidate, checked = self.propose()
        self.assertFalse(self.replies)
        self.assertEqual(checked["decision"], "keep")
        self.assertEqual(checked["evolver_direction"]["decision"], "next_round")
        self.assertEqual(candidate["robot"], self.parent["robot"])
        self.assertEqual(load(roles.path(1, "rewrite-direction"))["decision"], "revise")
        self.assertEqual(load(roles.path(1, "rewrite-02-direction"))["decision"], "next_round")
        self.assertEqual(self.propose(), (candidate, checked))
        self.assertFalse(roles.path(1, "plan").exists())

    def test_unapproved_subtraction_cannot_ship_and_keep_restores_parent(self):
        role, audit_result = assessment()
        audit_result["subtraction"]["feasible"] = False
        audit_result["recommendation"] = "keep"
        self.replies = [
            INSPECT,
            (role, audit_result),
            batch(
                WRITE,
                action("write", MODULE, DRAFT),
                RUN,
                SUBMIT,
                action("submit", "keep", "Keep the original protection."),
            ),
        ]
        candidate, checked = self.propose()
        self.assertEqual(checked["decision"], "keep")
        self.assertEqual(candidate["robot"], self.parent["robot"])
        self.assertNotIn("verifier", [r for r, *_ in self.prompts])
        journal = load(self.directory() / "log.json")
        rejected = next(row for row in journal if row["op"] == "submit")
        self.assertTrue(rejected["error"])
        self.assertIn("unsupported", rejected["result"])

    def test_interruption_between_diagnostic_and_submission_replays_only_missing_turn(self):
        self.replies = [
            INSPECT,
            assessment(),
            batch(WRITE, action("write", MODULE, DRAFT), RUN),
            ("evolver-research", InterruptedError("fixture interruption")),
        ]
        with self.assertRaises(InterruptedError):
            self.propose()
        self.assertFalse(roles.path(1, "proposal").exists())
        self.replies = [batch(SUBMIT), review()]
        candidate, checked = self.propose()
        self.assertEqual(checked["decision"], "trial")
        self.assertEqual(policy.decode(candidate["robot"]), {MODULE: DRAFT})
        self.assertEqual(self.diagnostics, [{MODULE: DRAFT}])
        self.assertEqual(sum(role == "evolver-subtraction" for role, *_ in self.prompts), 1)
        self.assertEqual(self.prompts[-2][2], self.prompts[-3][2])
        keys = [row["key"] for row in load(self.directory() / "log.json")]
        self.assertEqual(len(keys), len(set(keys)))


if __name__ == "__main__":
    unittest.main()
