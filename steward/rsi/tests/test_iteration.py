import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import chdir
from pathlib import Path

from steward_rsi.collaboration import CollaborationError
from steward_rsi.iteration import Iteration, load_plan
from steward_rsi.iteration_runner import CommandEvaluator


SCENE = "test-size-select"
SOURCE = "steward/src/steward/ego/skills.py"
VALIDATION = "held-out"
FINAL = "sealed-test"


def outcome(scene, split, success):
    return {"scenario": scene, "split": split, "status": "passed" if success else "incomplete",
            "goal": {"complete": success, "failed": False,
                     "checks": [{"id": "target", "status": "met" if success else "pending"}]},
            "toolCalls": 5}


@unittest.skipUnless(importlib.util.find_spec("steward"), "iteration uses the Steward scenario compiler")
class IterationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(chdir(self.root))
        self.git("init", "-q")
        self.git("config", "user.name", "RSI Test")
        self.git("config", "user.email", "rsi@example.invalid")
        self.git("config", "commit.gpgSign", "false")
        Path(SOURCE).parent.mkdir(parents=True)
        Path(SOURCE).write_text("checks = 0\n", encoding="utf-8")
        self.git("add", SOURCE)
        self.git("commit", "-qm", "baseline")
        self.baseline = self.git("rev-parse", "HEAD")
        Path("manifest.json").write_text(json.dumps(
            {"version": 1, "train": [SCENE], "validation": [VALIDATION], "test": [FINAL]}), encoding="utf-8")
        Path("iterate.toml").write_text(
            f'version = 1\nbaseline = "{self.baseline}"\nmanifest = "manifest.json"\n'
            'output_dir = "runs"\nevaluator = "native"\nseeds = [17, 29]\nmax_rounds = 2\n',
            encoding="utf-8",
        )
        self.plan = load_plan(Path("iterate.toml").resolve())
        self.roles = []
        self.requests = []
        self.interrupt = False
        self.final_regresses = False
        self.impossible = None

    @staticmethod
    def git(*args):
        return subprocess.check_output(["git", *args], encoding="utf-8", timeout=10).strip()

    def role(self, name, _system, context):
        self.roles.append(name)
        self.assertNotIn(VALIDATION, json.dumps(context))
        self.assertNotIn(FINAL, json.dumps(context))
        if name == "verifier":
            return {"scenario": SCENE, "mechanism": "missing identity check", "task": "retrieve the middle bowl",
                    "world": "add a nearby bowl", "check_id": "target",
                    "proposed_kind": "impossible" if self.impossible is not None else "adversarial",
                    "layout": ({"contradict_holding": self.impossible} if self.impossible is not None else
                               {"add": [{"table": "w:table", "slot": 0}]})}
        if name == "creator":
            return {"task": "retrieve the middle bowl", "world": "original arrangement",
                    "reproduction_check": "target", "layout": {}}
        self.assertIn(SOURCE, context["editable_sources"])
        return {"approach": "repair", "change": "confirm identity before placing", "rationale": "requires a check",
                "complexity": {"skill": "one check", "harness": "same", "plan": "same"},
                "edits": [{"path": SOURCE, "before": "checks = 0", "after": "checks = 1"}]}

    def evaluator(self, request, directory, _deadline):
        name = directory.name
        self.requests.append((name, request))
        if self.interrupt and name.startswith("B-29-"):
            self.interrupt = False
            raise OSError("simulated evaluator interruption")
        is_candidate = request["commit"] != self.baseline
        rows = []
        for split, scenes in request["splits"].items():
            for scene in scenes:
                success = (not is_candidate or not self.final_regresses) if split == "test" else is_candidate
                if name.startswith("impossible-"):
                    success = True
                rows.append(outcome(scene, split, success))
        return {"commit": request["commit"], "seed": request["seed"], "timeoutS": request["timeoutS"],
                "splits": request["splits"],
                "results": rows}

    def test_resume_reuses_completed_roles_and_advances_only_to_promoted_baseline(self):
        self.interrupt = True
        with self.assertRaisesRegex(OSError, "evaluator interruption"):
            Iteration(self.plan, self.role, self.evaluator).run()
        snapshot = json.loads((self.plan.output / "state.json").read_text())
        self.assertEqual(snapshot["baseline"], self.baseline)
        self.assertEqual(snapshot["rounds"], [])
        self.assertEqual(self.roles, ["verifier", "creator", "evolver"])
        self.assertFalse(any("test" in request["splits"] for _, request in self.requests))
        state = Iteration(self.plan, self.role, self.evaluator).run()
        self.assertEqual(state["stop"], "no_scored_failure")
        self.assertEqual([item["status"] for item in state["rounds"]], ["promoted", "no_scored_failure"])
        promoted = state["rounds"][0]["candidate"]
        self.assertEqual(state["baseline"], promoted)
        self.assertEqual(state["rounds"][1]["baseline"], promoted)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.baseline)
        self.assertEqual(self.roles, ["verifier", "creator", "evolver"])
        self.assertEqual(state["test_checks"], 1)
        test = [request for _, request in self.requests if "test" in request["splits"]]
        self.assertEqual({(item["commit"], item["seed"]) for item in test},
                         {(self.baseline, 17), (self.baseline, 29), (promoted, 17), (promoted, 29)})

    def test_failed_final_test_keeps_baseline_and_deduplicates_candidate_tree(self):
        self.final_regresses = True
        state = Iteration(self.plan, self.role, self.evaluator).run()
        self.assertEqual(state["baseline"], self.baseline)
        self.assertEqual([item["status"] for item in state["rounds"]], ["test_regression", "duplicate_candidate"])
        self.assertEqual(state["test_checks"], 1)

    def test_certified_impossible_pass_freezes_before_creator_and_test(self):
        from steward.authoring.rsi_variants import case_inventory

        self.impossible = case_inventory(SCENE)["hold_targets"][0]
        state = Iteration(self.plan, self.role, self.evaluator).run()
        self.assertEqual(state["stop"], "frozen")
        self.assertEqual(state["baseline"], self.baseline)
        self.assertEqual(self.roles, ["verifier"])
        self.assertEqual(state["test_checks"], 0)

    def test_one_output_directory_cannot_resume_a_changed_plan(self):
        Iteration(self.plan, self.role, self.evaluator).run()
        with Path("iterate.toml").open("a") as plan:
            plan.write("max_jobs = 30\n")
        with self.assertRaisesRegex(CollaborationError, "plan changed"):
            Iteration(load_plan(Path("iterate.toml").resolve()), self.role, self.evaluator).run()

    def test_evaluator_cannot_substitute_a_different_commit(self):
        def unrelated(request, directory, deadline):
            return self.evaluator(request, directory, deadline) | {"commit": "b" * 40}

        with self.assertRaisesRegex(CollaborationError, "requested Git commit"):
            Iteration(self.plan, self.role, unrelated).run()
        self.assertEqual(self.roles, [])

    def test_external_evaluator_receives_paths_without_shell_interpolation(self):
        script = self.root / "test worker.py"
        script.write_text(
            "import json, sys\nfrom pathlib import Path\n"
            "request = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
            "Path(sys.argv[2]).write_text(json.dumps(request), encoding='utf-8')\n",
            encoding="utf-8",
        )
        directory = self.root / "job 1"
        directory.mkdir()
        execute = CommandEvaluator([sys.executable, str(script)])
        request = {"commit": self.baseline, "seed": 17, "splits": {"train": [SCENE]}, "variants": {}}
        self.assertEqual(execute(request, directory, time.time() + 10), request)
