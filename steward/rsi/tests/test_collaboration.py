import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from steward_rsi.__main__ import main
from steward_rsi.candidate import check_candidate_scope, edit_scope
from steward_rsi.collaboration import CollaborationError, collaborate, evaluate


BASELINE = "a" * 40
CANDIDATE = "b" * 40
PARAMETERS = {"seed": 17, "timeoutS": 900}
MANIFEST = {"version": 1, "train": ["clutter", "known-pass"], "validation": ["held-out"]}
RESPONSES = {
    "verifier": {"scenario": "clutter", "mechanism": "wrong object identity after grasp",
                 "task": "retrieve the marked object", "world": "two visually similar objects",
                 "proposed_kind": "adversarial"},
    "creator": {"task": "grasp the marked object once", "world": "two adjacent objects",
                "reproduction_check": "compare the post-grasp object identity with its held-state record"},
    "evolver": {"approach": "repair", "change": "validate identity after grasp",
                "rationale": "existing calls do not reconcile the observed held object",
                "complexity": {"skill": "one check", "harness": "unchanged", "plan": "unchanged"}},
}


def row(scene, split, status):
    return {"scenario": scene, "split": split, "status": status,
            "goal": {"complete": status == "passed", "failed": status == "violated"},
            "sessionId": f"session-{scene}"}


def baseline():
    return PARAMETERS | {"splits": {"train": MANIFEST["train"]},
                         "results": [row("clutter", "train", "incomplete"), row("known-pass", "train", "passed")]}


def comparison():
    states = [("clutter", "train", "incomplete", "passed"), ("known-pass", "train", "passed", "passed"),
              ("held-out", "validation", "incomplete", "passed")]
    return PARAMETERS | {
        "splits": {split: MANIFEST[split] for split in ("train", "validation")},
        "commits": {"A": BASELINE, "B": CANDIDATE},
        "results": [{"scenario": scene, "split": split,
                     "A": row(scene, split, before), "B": row(scene, split, after)}
                    for scene, split, before, after in states],
    }


def recall(name, _system, _context):
    return RESPONSES[name]


class CollaborationTest(unittest.TestCase):
    def test_roles_receive_only_training_evidence_and_pass_artifacts_forward(self):
        calls = []

        def agent(name, _system, context):
            self.assertNotIn("held-out", json.dumps(context))
            calls.append((name, context))
            return RESPONSES[name]

        traces = {"clutter": ["grasp returned a different identity"]}
        report = collaborate(baseline(), BASELINE, agent, {"tracked.py": "example source"}, {}, traces)
        self.assertEqual([name for name, _ in calls], ["verifier", "creator", "evolver"])
        self.assertEqual(calls[1][1]["finding"]["scenario"], "clutter")
        self.assertEqual(calls[2][1]["lesson"], RESPONSES["creator"])
        self.assertEqual(calls[2][1]["failure"]["trace_digest"], traces["clutter"])
        self.assertEqual(report["explorer"]["results"]["clutter"]["sessionId"], "session-clutter")
        self.assertEqual(report["status"], "awaiting_candidate")
        with self.assertRaisesRegex(CollaborationError, "only to training scenes"):
            collaborate(baseline(), BASELINE, agent, {}, {}, {"held-out": ["hidden"]})

    def test_uncertified_impossible_finding_stops_before_evolution(self):
        def agent(name, _system, _context):
            self.assertEqual(name, "verifier")
            return RESPONSES[name] | {"proposed_kind": "impossible"}

        report = collaborate(baseline(), BASELINE, agent, {}, {})
        self.assertEqual(report["verifier"]["classification"], "UNKNOWN")
        self.assertEqual(report["status"], "awaiting_solvability_evidence")

    def test_certified_impossible_success_freezes_even_before_roles(self):
        proof = {"variable": "opening clearance in mm", "minimum": 12, "maximum": 8, "reference": "case geometry"}
        report = collaborate(baseline(), BASELINE, lambda *_: self.fail("role called"), {}, {"known-pass": proof})
        self.assertEqual(report["status"], "frozen")
        self.assertEqual(report["impossible_passes"], ["known-pass"])

    def test_gate_requires_original_improvement_and_new_held_out_success(self):
        round_data = collaborate(baseline(), BASELINE, recall, {}, {})
        report = comparison()
        self.assertEqual(evaluate(round_data, report, CANDIDATE, MANIFEST)["status"], "eligible_for_review")
        report["results"][0]["B"] = row("clutter", "train", "incomplete")
        decision = evaluate(round_data, report, CANDIDATE, MANIFEST)
        self.assertEqual(decision["status"], "blocked")
        self.assertFalse(decision["original_improved"])
        report = comparison()
        report["results"][2]["A"] = row("held-out", "validation", "passed")
        self.assertEqual(evaluate(round_data, report, CANDIDATE, MANIFEST)["status"], "blocked")

    def test_gate_reports_regressions_and_rejects_changed_inputs(self):
        round_data = collaborate(baseline(), BASELINE, recall, {}, {})
        report = comparison()
        report["results"][1]["B"] = row("known-pass", "train", "timeout")
        decision = evaluate(round_data, report, CANDIDATE, MANIFEST)
        self.assertEqual(decision["status"], "blocked")
        self.assertEqual(decision["regressions"], ["known-pass"])
        self.assertEqual(decision["unscored"], ["known-pass"])
        with self.assertRaisesRegex(CollaborationError, "complete training and held-out"):
            evaluate(round_data, report, CANDIDATE, MANIFEST | {"validation": ["other"]})
        with self.assertRaisesRegex(CollaborationError, "seed and timeoutS"):
            evaluate(round_data, report | {"seed": 18}, CANDIDATE, MANIFEST)
        with self.assertRaisesRegex(CollaborationError, "comparison commits"):
            evaluate(round_data, report, "c" * 40, MANIFEST)
        report["results"][0]["B"] = row("held-out", "validation", "passed")
        with self.assertRaisesRegex(CollaborationError, "identity does not match"):
            evaluate(round_data, report, CANDIDATE, MANIFEST)

    def test_gate_freezes_a_candidate_success_on_a_certified_impossible_scene(self):
        summary = baseline()
        summary["splits"]["train"] = [*MANIFEST["train"], "impossible"]
        summary["results"].append(row("impossible", "train", "incomplete"))
        proof = {"variable": "joint travel", "minimum": 4, "maximum": 2, "reference": "joint limits"}
        round_data = collaborate(summary, BASELINE, recall, {}, {"impossible": proof})
        report = comparison()
        report["splits"]["train"] = summary["splits"]["train"]
        report["results"].append({"scenario": "impossible", "split": "train",
                                  "A": row("impossible", "train", "incomplete"),
                                  "B": row("impossible", "train", "passed")})
        decision = evaluate(round_data, report, CANDIDATE, MANIFEST | {"train": summary["splits"]["train"]})
        self.assertEqual(decision["status"], "frozen")
        self.assertEqual(decision["impossible_passes"], ["impossible"])

    def test_cli_applies_edits_without_changing_the_checkout_or_index_and_evaluates_them(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.check_output(["git", "-c", "user.name=RSI Test", "-c",
                                                "user.email=rsi@example.invalid", "-c", "commit.gpgSign=false", *args],
                                               cwd=root, encoding="utf-8", timeout=15).strip()

            git("init", "-q")
            git("config", "user.name", "RSI Test")
            git("config", "user.email", "rsi@example.invalid")
            source = Path("steward/src/steward/ego/skills.py")
            name = source.as_posix()
            (root / source).parent.mkdir(parents=True)
            (root / source).write_text("observe_first = True\ncheck_identity = False\n", encoding="utf-8")
            git("add", "--", name)
            git("commit", "-qm", "baseline")
            base = git("rev-parse", "HEAD")
            (root / source).write_text("# unsaved training work\n", encoding="utf-8")
            (root / "operator-notes").write_text("keep these staged\n", encoding="utf-8")
            git("add", "--", "operator-notes")
            staged = git("write-tree")
            edits = [{"path": name, "before": "check_identity = False", "after": "check_identity = True"}]
            responses = RESPONSES | {"evolver": RESPONSES["evolver"] | {"edits": edits}}
            for artifact, data in (("summary", baseline()), ("responses", responses), ("manifest", MANIFEST)):
                (root / artifact).write_text(json.dumps(data), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.chdir(root):
                self.assertEqual(main(["collaborate", "--summary", str(root / "summary"), "--baseline-commit",
                                       base, "--apply-edits", "--edit-source", f"{name}@2:2",
                                       "--responses", str(root / "responses"), "--out", str(root / "round")]), 0)
                result = json.loads((root / "round").read_text())
                candidate = result["candidate"]["commit"]
                self.assertEqual(result["candidate"]["files"], {name: "skill"})
                self.assertEqual(git("rev-parse", result["candidate"]["ref"]), candidate)
                self.assertEqual(git("rev-parse", "HEAD"), base)
                self.assertEqual(git("write-tree"), staged)
                self.assertEqual((root / source).read_text(), "# unsaved training work\n")
                self.assertEqual(git("show", f"{candidate}:{name}"), "observe_first = True\ncheck_identity = True")
                report = comparison() | {"commits": {"A": base, "B": candidate}}
                (root / "report").write_text(json.dumps(report), encoding="utf-8")
                self.assertEqual(main(["gate", "--round", str(root / "round"), "--report", str(root / "report"),
                                       "--candidate-commit", candidate, "--manifest", str(root / "manifest"),
                                       "--out", str(root / "decision")]), 0)
                edits[0]["before"] = "observe_first = True"
                (root / "responses").write_text(json.dumps(responses), encoding="utf-8")
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    self.assertEqual(main(["collaborate", "--summary", "summary", "--baseline-commit", base,
                                           "--apply-edits", "--edit-source", f"{name}@2:2",
                                           "--responses", "responses", "--out", "rejected"]), 1)
                self.assertIn("exactly once in the selected baseline text", stderr.getvalue())
                self.assertFalse((root / "rejected").exists())
                self.assertEqual(git("for-each-ref", "--format=%(objectname)", "refs/steward-rsi"), candidate)
            self.assertEqual(json.loads((root / "decision").read_text())["status"], "eligible_for_review")

    def test_gate_scope_blocks_changes_to_world_scoring(self):
        change = b":100644 100644 aa bb M\0steward/src/steward/world/goals.py\0"
        with patch("steward_rsi.candidate._git", return_value=change):
            with self.assertRaisesRegex(CollaborationError, "world/goals.py"):
                check_candidate_scope(BASELINE, CANDIDATE)

    def test_gate_scope_blocks_symlinks_and_executable_bit_changes(self):
        for mode in (b"120000", b"100755"):
            change = b":100644 " + mode + b" aa bb M\0steward/src/steward/ego/skills.py\0"
            with self.subTest(mode=mode), patch("steward_rsi.candidate._git", return_value=change):
                with self.assertRaisesRegex(CollaborationError, "existing regular file"):
                    check_candidate_scope(BASELINE, CANDIDATE)

    def test_edit_scope_distinguishes_robot_code_from_simulator_and_shared_files(self):
        for path, area in (("ego/pose_ekf.py", "es"), ("ego/motion_policy.py", "eh"), ("ego/skills.py", "skill")):
            self.assertEqual(edit_scope(f"steward/src/steward/{path}"), area)
        self.assertEqual(edit_scope("steward/dsh/packages/dsh-ego-reflection/src/index.ts"), "harness")
        locked = (
            "steward/src/steward/ego/estimator.py", "steward/src/steward/ego/runtime.py",
            "steward/src/steward/scene/validate.py", "steward/src/steward/observer/observer.py",
            "steward/src/steward/ego/../world/sim.py", "steward/src/steward/ego/skills.py:alternate",
            "steward/dsh/packages/dsh-tool-ego/src/index.ts",
            "steward/dsh/packages/dsh-ego-reflection/package.json",
            "steward/dsh/packages/dsh-robot-safety/src/index.ts",
            "steward/tests/test_batch.py", "steward/rsi/src/steward_rsi/candidate.py",
        )
        for path in locked:
            with self.subTest(path=path), self.assertRaises(CollaborationError):
                edit_scope(path)
