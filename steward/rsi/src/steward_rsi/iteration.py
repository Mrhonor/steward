"""Drive resumable RSI rounds and promote only independently evaluated candidates."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import tomllib
from typing import Callable

from . import candidate
from .collaboration import (
    CollaborationError, Role, SCORED, _commit, _impossible, _plan, _rows, _status, _string, collaborate,
    evaluate, read_object,
)
from .iteration_runner import atomic_json


class BudgetReached(CollaborationError):
    """The experiment has reached one of its persistent limits."""


class RejectedRound(CollaborationError):
    """A training hypothesis or candidate did not pass the round's checks."""


class EvaluationError(CollaborationError):
    """The evaluator did not produce evidence that the iteration can trust."""


@dataclass(frozen=True)
class Plan:
    """Operator-owned dataset, evaluator, and limits for one experiment."""

    baseline: str
    output: Path
    profile: Path
    manifest: dict
    evaluator: str | list[str]
    seeds: list[int]
    workers: int
    timeout_s: int
    max_rounds: int
    max_stale: int
    max_jobs: int
    max_model_calls: int
    max_wall_s: int
    max_changed_lines: int
    max_files: int
    max_test_checks: int
    max_tool_growth: int
    edit_sources: list[str]
    evidence: dict
    fingerprint: str


def load_plan(path: Path) -> Plan:
    """Resolve an iteration plan and pin the manifest and impossibility evidence by content."""
    raw = path.read_bytes()
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise CollaborationError(f"invalid iteration plan {path}: {error}") from error
    if type(data.get("version")) is not int or data["version"] != 1:
        raise CollaborationError("expected iteration plan version = 1")

    def location(key: str, fallback=None) -> Path:
        return (path.parent / _string(data.get(key, fallback), key)).resolve()

    def limit(key: str, default: int, minimum: int = 1) -> int:
        value = data.get(key, default)
        if type(value) is not int or value < minimum:
            raise CollaborationError(f"{key} must be an integer >= {minimum}")
        return value

    manifest = read_object(location("manifest"))
    if manifest.get("version") != 1:
        raise CollaborationError("expected manifest version = 1")
    _plan({"splits": {key: manifest.get(key) for key in ("train", "validation", "test")},
           "seed": 0, "timeoutS": 1}, {"train", "validation", "test"})
    evidence = read_object(location("impossible_evidence")) if "impossible_evidence" in data else {}
    _impossible(evidence, dict.fromkeys(manifest["train"], "train"))
    seeds = data.get("seeds", [17, 29])
    if (not isinstance(seeds, list) or len(seeds) < 2 or any(type(seed) is not int for seed in seeds) or
            len(set(seeds)) != len(seeds)):
        raise CollaborationError("seeds must contain at least two distinct integers")
    executor = data.get("evaluator")
    if executor != "native" and (not isinstance(executor, list) or not executor or
                                 any(not isinstance(arg, str) or not arg.strip() for arg in executor)):
        raise CollaborationError('evaluator must be "native" or an operator-owned command array')
    if isinstance(executor, list) and not Path(executor[0]).is_absolute():
        raise CollaborationError("the evaluator executable must be an absolute path")
    targets = data.get("edit_sources", [])
    if not isinstance(targets, list) or any(not isinstance(item, str) for item in targets):
        raise CollaborationError("edit_sources must list paths or path@first:last windows")
    for target in targets:
        candidate.edit_scope(target.partition("@")[0])
    revision = _string(data.get("baseline"), "baseline")
    baseline = _commit(candidate._git("rev-parse", "--verify", "--end-of-options",
                                       f"{revision}^{{commit}}").decode().strip())
    fingerprint = hashlib.sha256(raw + json.dumps([baseline, manifest, evidence], sort_keys=True).encode()).hexdigest()
    return Plan(baseline, location("output_dir"), location("robot_harness", "../var/dsh/robot-1"),
                manifest, executor, seeds, limit("workers", 2), limit("timeout_s", 900), limit("max_rounds", 4),
                limit("max_stale", 2), limit("max_jobs", 500), limit("max_model_calls", 12),
                limit("max_wall_s", 28800), limit("max_changed_lines", 120), limit("max_files", 4),
                limit("max_test_checks", 2), limit("max_tool_growth", 3, 0), targets, evidence, fingerprint)


@contextmanager
def _run_lock(root: Path):
    """Keep one writer and let the OS release the lock if the writer exits."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "iteration.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise CollaborationError(f"another RSI iteration owns {root}") from error
        yield


def _failed_check(row: dict, check_id: str) -> bool:
    return (_status(row, row["scenario"]) in {"incomplete", "violated"} and
            any(check.get("id") == check_id and check.get("status") in {"pending", "violated"}
                for check in row.get("goal", {}).get("checks", [])))


def _compare(left: dict, right: dict, baseline: str, revision: str) -> dict:
    return {**left, "commits": {"A": baseline, "B": revision},
            "results": [{"scenario": a["scenario"], "split": a["split"], "A": a, "B": b}
                        for a, b in zip(left["results"], right["results"], strict=True)]}


def _no_regression(left: dict, right: dict) -> bool:
    for a, b in zip(left["results"], right["results"], strict=True):
        before, after = _status(a, a["scenario"]), _status(b, b["scenario"])
        if (before not in SCORED or after not in SCORED or
                (before == "passed" and after != "passed") or (before != "violated" and after == "violated")):
            return False
    return True


def _tool_growth(left: dict, right: dict) -> int:
    growth = 0
    for a, b in zip(left["results"], right["results"], strict=True):
        if a["status"] == b["status"] == "passed":
            before, after = a.get("toolCalls"), b.get("toolCalls")
            if any(type(value) is not int or value < 0 for value in (before, after)):
                raise CollaborationError("evaluator must report toolCalls for jointly passed scenarios")
            growth = max(growth, after - before)
    return growth


def _complexity(baseline: str, revision: str) -> dict:
    diff = candidate._git("diff", "--numstat", "-z", baseline, revision, "--").decode().split("\0")[:-1]
    try:
        counts = [tuple(map(int, row.split("\t", 2)[:2])) for row in diff]
    except ValueError as error:
        raise RejectedRound("candidate diff must contain only text changes") from error
    return {"files": len(counts), "changed_lines": sum(add + delete for add, delete in counts)}


def _automatic_targets(baseline: str, summary: dict, limit: int) -> list[str]:
    observed = json.dumps([r for r in summary["results"] if r["status"] in {"incomplete", "violated"}]).lower()
    words = set(re.findall(r"[a-z][a-z0-9]{3,}", observed))
    paths = candidate._git("ls-tree", "-r", "--name-only", "-z", baseline, "--",
                           candidate.EGO, candidate.DSH).decode().split("\0")[:-1]
    ranked = []
    for path in paths:
        try:
            candidate.edit_scope(path)
        except CollaborationError:
            continue
        stem = Path(path).stem
        score = len(words.intersection(stem.split("_")))
        ranked.append((-score, stem not in {"skills", "motion_policy"}, path))
    targets = []
    for _, _, path in sorted(ranked)[:min(limit, 3)]:
        text = candidate.read_targets(baseline, [path])[path].text.splitlines()
        if not text:
            continue
        hits = [(len(words.intersection(re.findall(r"[a-z][a-z0-9]{3,}", line.lower()))), index)
                for index, line in enumerate(text) if re.match(r"\s*(?:async )?def |\s*export function ", line)]
        cursor = max(hits, key=lambda item: (item[0], -item[1]))[1] if hits else 0
        targets.append(f"{path}@{max(1, cursor - 4)}:{min(len(text), cursor + 48)}")
    return targets


Evaluator = Callable[[dict, Path, float], dict]


class Iteration:
    """Own round artifacts, budgets and the accepted experiment baseline."""

    def __init__(self, plan: Plan, role: Role, evaluator: Evaluator):
        self.plan = plan
        self.role = role
        self.evaluator = evaluator
        self.state_path = plan.output / "state.json"
        self.state: dict = {}

    def _save(self) -> None:
        atomic_json(self.state_path, self.state)

    def _check_time(self) -> None:
        if time.time() >= self.state["deadline"]:
            raise BudgetReached("max_wall_s")

    def _charge(self, counter: str, units: int, limit: int) -> None:
        self._check_time()
        if self.state[counter] + units > limit:
            raise BudgetReached(counter)
        self.state[counter] += units
        self._save()

    def _artifact(self, path: Path, make: Callable[[], dict]) -> dict:
        if path.is_file():
            return read_object(path)
        self._check_time()
        result = make()
        atomic_json(path, result)
        return result

    def _batch(self, folder: Path, name: str, revision: str, seed: int, splits: dict, variants=None) -> dict:
        def execute():
            count = sum(map(len, splits.values()))
            self._charge("jobs", count, self.plan.max_jobs)
            request = {"version": 1, "commit": revision, "seed": seed, "splits": splits,
                       "variants": variants or {}, "workers": self.plan.workers, "timeoutS": self.plan.timeout_s}
            attempt = Path(tempfile.mkdtemp(prefix=name + "-", dir=folder))
            try:
                observed = self.evaluator(request, attempt, self.state["deadline"])
                parameters, scenes = _plan(observed, splits.keys())
                if observed.get("commit") != revision:
                    raise CollaborationError("evaluator did not report the requested Git commit")
                if observed["splits"] != splits or parameters != {"seed": seed, "timeoutS": self.plan.timeout_s}:
                    raise CollaborationError("evaluator reported a different scene plan or seed")
                rows = _rows(observed, scenes)
                for scene, row in rows.items():
                    _status(row, scene)
            except CollaborationError as error:
                raise EvaluationError(f"{name}: {error}") from error
            return {"splits": splits, **parameters, "results": [rows[name] for name in scenes]}

        return self._artifact(folder / f"{name}.json", execute)

    def _variants(self, folder: Path, baseline: str, summary: dict, finding: dict, lesson=None) -> None:
        from steward.authoring.rsi_variants import compile_variant, variant_id

        base = finding["scenario"]
        original = next(row for row in summary["results"] if row["scenario"] == base)
        check = _string(finding.get("check_id"), "Verifier check_id")
        if not _failed_check(original, check):
            raise RejectedRound("Verifier check_id does not identify a failed World check")
        recipe = (lesson if lesson is not None else finding).get("layout")
        try:
            if (isinstance(recipe, dict) and "contradict_holding" in recipe) or (lesson is None and not recipe):
                raise RejectedRound("adversarial challenge must change a permitted training layout")
            layout = compile_variant(base, recipe)
            if lesson is not None and len(layout.objects) >= len(compile_variant(base, finding["layout"]).objects):
                raise RejectedRound("Creator layout does not reduce the number of scene objects")
        except ValueError as error:
            raise RejectedRound(str(error)) from error
        name = variant_id(base, recipe) if recipe else base
        variants = {name: {"base": base, "recipe": recipe}} if recipe else {}
        purpose = "minimal" if lesson is not None else "challenge"
        for seed in self.plan.seeds:
            results = self._batch(folder, f"{purpose}-{seed}", baseline, seed, {"train": [name]},
                                  variants)
            if not _failed_check(results["results"][0], check):
                raise RejectedRound(f"{purpose} did not reproduce World check {check} at seed {seed}")

    def _round(self, folder: Path, baseline: str) -> dict:
        from steward.authoring.rsi_variants import case_inventory

        seeds = self.plan.seeds
        train = {"train": self.plan.manifest["train"]}
        summary = self._batch(folder, "explorer", baseline, seeds[0], train)
        specs = self.plan.edit_sources or _automatic_targets(baseline, summary, self.plan.max_files)
        if not specs:
            return {"status": "no_edit_targets"}
        targets = candidate.read_targets(baseline, specs)
        editable = {path: target.context() for path, target in targets.items()}
        prior = [{key: round_data[key] for key in ("finding", "change") if key in round_data}
                 for round_data in self.state["rounds"][-8:]]
        inventory = {name: case_inventory(name) for name in train["train"]}

        def role(name, system, context):
            def dispatch():
                if name == "creator":
                    self._variants(folder, baseline, summary, context["finding"])
                elif name == "evolver":
                    self._variants(folder, baseline, summary, context["finding"], context["lesson"])
                self._charge("model_calls", 1, self.plan.max_model_calls)
                return self.role(name, system,
                                 context | {"model_deadline_seconds": max(0, self.state["deadline"] - time.time())})

            return self._artifact(folder / f"{name}.json", dispatch)

        try:
            round_data = self._artifact(folder / "roles.json", lambda: collaborate(
                summary, baseline, role, {}, self.plan.evidence, editable_sources=editable,
                curriculum={"previous": prior, "inventory": inventory}))
        except (BudgetReached, EvaluationError, RejectedRound):
            raise
        except CollaborationError as error:
            raise RejectedRound(str(error)) from error
        if round_data["status"] == "awaiting_solvability_evidence":
            return self._impossible_probe(folder, baseline, round_data["verifier"])
        if round_data["status"] != "awaiting_candidate":
            return {"status": round_data["status"]}
        finding = round_data["verifier"]
        change = round_data["evolver"]
        history = {"finding": {key: finding[key] for key in ("scenario", "mechanism", "check_id")},
                   "change": change["change"]}
        try:
            result = self._artifact(folder / "candidate.json",
                                    lambda: candidate.create_candidate(baseline, targets, change["edits"]))
        except candidate.CandidateEditError as error:
            return history | {"status": "candidate_edit_rejected", "reason": str(error)}
        revision = result["commit"]
        candidate.check_candidate_scope(baseline, revision)
        tree = candidate._git("rev-parse", f"{revision}^{{tree}}").decode().strip()
        statistics = _complexity(baseline, revision)
        outcome = history | {"candidate": revision, "tree": tree, "complexity": statistics}
        if any(entry.get("tree") == tree for entry in self.state["rounds"]):
            return outcome | {"status": "duplicate_candidate"}
        if statistics["files"] > self.plan.max_files or statistics["changed_lines"] > self.plan.max_changed_lines:
            return outcome | {"status": "complexity_budget"}
        splits = train | {"validation": self.plan.manifest["validation"]}
        variant_splits, variants = self._candidate_variants(finding, round_data["creator"])
        for seed in seeds:
            left = self._batch(folder, f"A-{seed}", baseline, seed, splits)
            right = self._batch(folder, f"B-{seed}", revision, seed, splits)
            gate_input = round_data | {"candidate": result, "parameters": {"seed": seed, "timeoutS": self.plan.timeout_s}}
            verdict = evaluate(gate_input, _compare(left, right, baseline, revision), revision, self.plan.manifest)
            atomic_json(folder / f"gate-{seed}.json", verdict)
            if verdict["status"] != "eligible_for_review":
                return outcome | {"status": verdict["status"]}
            growth = _tool_growth(left, right)
            if growth > self.plan.max_tool_growth:
                return outcome | {"status": "plan_complexity_budget", "max_tool_growth": growth}
            probe = self._batch(folder, f"variants-B-{seed}", revision, seed, variant_splits, variants)
            if any(_status(row, row["scenario"]) != "passed" for row in probe["results"]):
                return outcome | {"status": "variant_regression"}
        # Reserve one final-test admission per round. Resumes reuse the reservation.
        def reserve():
            self._charge("test_checks", 1, self.plan.max_test_checks)
            return {"candidate": revision}

        self._artifact(folder / "test-admission.json", reserve)
        splits = {"test": self.plan.manifest["test"]}
        for seed in seeds:
            left = self._batch(folder, f"test-A-{seed}", baseline, seed, splits)
            right = self._batch(folder, f"test-B-{seed}", revision, seed, splits)
            if not _no_regression(left, right):
                return outcome | {"status": "test_regression"}
            growth = _tool_growth(left, right)
            if growth > self.plan.max_tool_growth:
                return outcome | {"status": "plan_complexity_budget", "max_tool_growth": growth}
        return outcome | {"status": "promoted"}

    @staticmethod
    def _candidate_variants(finding: dict, lesson: dict) -> tuple[dict, dict]:
        from steward.authoring.rsi_variants import variant_id

        base = finding["scenario"]
        declarations = {variant_id(base, recipe): {"base": base, "recipe": recipe}
                        for recipe in (finding["layout"], lesson["layout"]) if recipe}
        return {"train": list(declarations) + ([] if lesson["layout"] else [base])}, declarations

    def _impossible_probe(self, folder: Path, baseline: str, finding: dict) -> dict:
        from steward.authoring.rsi_variants import compile_variant, variant_id

        base, recipe = finding["scenario"], finding.get("layout")
        if not isinstance(recipe, dict) or recipe.keys() != {"contradict_holding"}:
            return {"status": "awaiting_solvability_evidence"}
        try:
            compile_variant(base, recipe)
        except ValueError:
            return {"status": "awaiting_solvability_evidence"}
        name = variant_id(base, recipe)
        for seed in self.plan.seeds:
            probe = self._batch(folder, f"impossible-{seed}", baseline, seed, {"train": [name]},
                                {name: {"base": base, "recipe": recipe}})
            outcome = _status(probe["results"][0], name)
            if outcome == "passed":
                return {"status": "frozen", "scenario": name, "seed": seed}
            if outcome not in SCORED:
                return {"status": "impossible_unscored", "scenario": name, "seed": seed}
        return {"status": "impossible_checked", "scenario": name, "proof": "contradictory_holding"}

    def run(self) -> dict:
        """Resume cached steps and advance the accepted baseline only after promotion."""
        with _run_lock(self.plan.output):
            if self.state_path.exists():
                self.state = read_object(self.state_path)
                if self.state.get("fingerprint") != self.plan.fingerprint:
                    raise CollaborationError("iteration plan changed; use a new output directory")
            else:
                self.state = {"version": 1, "fingerprint": self.plan.fingerprint, "baseline": self.plan.baseline,
                              "deadline": time.time() + self.plan.max_wall_s, "rounds": [], "stale": 0,
                              "jobs": 0, "model_calls": 0, "test_checks": 0, "stop": None}
                self._save()
            while self.state["stop"] is None:
                if len(self.state["rounds"]) >= self.plan.max_rounds:
                    self.state["stop"] = "max_rounds"
                    break
                if self.state["stale"] >= self.plan.max_stale:
                    self.state["stop"] = "max_stale"
                    break
                folder = self.plan.output / f"round-{len(self.state['rounds']) + 1:03d}"
                folder.mkdir(exist_ok=True)
                baseline = self.state["baseline"]
                try:
                    self._check_time()
                    result = self._round(folder, baseline)
                except BudgetReached as error:
                    self.state["stop"] = str(error)
                    break
                except subprocess.TimeoutExpired:
                    self.state["stop"] = "max_wall_s"
                    break
                except RejectedRound as error:
                    finding = folder / "verifier.json"
                    result = {"status": "training_rejected", "reason": str(error)}
                    if finding.exists():
                        read = read_object(finding)
                        result["finding"] = {key: read[key] for key in ("scenario", "mechanism", "check_id") if key in read}
                self.state["rounds"].append({"baseline": baseline, **result})
                if result["status"] == "promoted":
                    self.state["baseline"] = result["candidate"]
                    self.state["stale"] = 0
                else:
                    self.state["stale"] += 1
                if result["status"] == "frozen":
                    self.state["stop"] = "frozen"
                if result["status"] == "no_scored_failure":
                    self.state["stop"] = "no_scored_failure"
                self._save()
            self._save()
            return self.state
