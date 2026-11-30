"""Compare pick-height variants on the tabletop fixture or Steward dataset splits."""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


STEWARD = Path(__file__).resolve().parents[1]
SKILLS = Path("steward/src/steward/ego/skills.py")
REACH = b'        self._reach_over(plan, target["p"][:2], pick_lift)\n'
LOWERING = b'''        # Extending the arm can raise the lift for clearance.
        self._set_joint("lift", pick_lift)
        self._wait(self.config.settle_s)
        actual_lift = self._state()["joints"]["lift"]
        if abs(actual_lift - pick_lift) >= self.config.joint_tol:
            raise SkillFailed(f"grasp height for {plan['target']} did not settle at {pick_lift:.3f} m "
                              f"(measured {actual_lift:.3f} m)")
'''


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export_variant(archive: Path, checkout: Path) -> None:
    """Extract a local Git snapshot into a private simulation directory."""
    with tarfile.open(archive) as source:
        source.extractall(checkout, filter="data")


def compare_dataset(git: list[str], args: argparse.Namespace) -> int:
    """Run both pick variants with the same batch plan and pair results by scenario ID."""
    revision = subprocess.check_output([*git, "rev-parse", "--verify", "--end-of-options",
                                        f"{args.scenario_commit}^{{commit}}"], encoding="ascii").strip()
    output = args.out.resolve()
    manifest = args.manifest.resolve()
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=False)

    with tempfile.TemporaryDirectory(prefix="ab-", dir=STEWARD if args.dry_run else output) as directory:
        scratch = Path(directory)
        archive = scratch / "source.tar"
        subprocess.run([*git, "archive", "--format=tar", f"--output={archive}", revision, "steward"], check=True)
        jobs = {}
        plans = {}
        for label in ("A", "B"):
            checkout = scratch / label
            export_variant(archive, checkout)
            skills = checkout / SKILLS
            source = skills.read_bytes()
            if source.count(REACH) != 1 or LOWERING in source:
                raise SystemExit("the dataset commit must contain a single reach call without the height correction")
            if label == "B":
                corrected = source.replace(REACH, REACH + LOWERING, 1)
                compile(corrected, str(skills), "exec")
                skills.write_bytes(corrected)
            project = checkout / "steward"
            overrides = {"PYTHONPATH": str(project / "src"), "PYTHONSAFEPATH": "1"}
            command = [sys.executable, "-m", "steward.cli", "--root", str(output / label), "batch",
                       "--manifest", str(manifest), "--splits", *args.splits, "--workers", str(args.workers),
                       "--seed", str(args.seed), "--timeout-s", str(args.timeout_s)]
            plans[label] = json.loads(subprocess.check_output([*command, "--dry-run"], cwd=project,
                                                             env=os.environ | overrides, encoding="utf-8"))
            jobs[label] = command, project, overrides

        if plans["A"] != plans["B"]:
            raise SystemExit("the two versions produced different dataset plans")
        plan = {"gitCommit": revision, "variants": {"A": "baseline", "B": "post-extension height check"},
                **plans["A"]}
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0

        from steward.batch import _copy_harness
        from steward.world.chat import load_env_file

        modules = (STEWARD / "dsh/node_modules").resolve(strict=True)
        profile = args.robot_harness.resolve()
        if not (profile / "profiles/ego/package.json").is_file():
            raise SystemExit(f"Ego profile missing in {profile}")
        baseline = scratch / "harness"
        _copy_harness(profile, baseline)
        model_env = load_env_file(STEWARD / ".env")
        selected = output / "scenes.json"
        write_json(selected, {"version": 1, **plan["splits"]})
        results = {}
        codes = []
        for label, (command, project, overrides) in jobs.items():
            link = project / "dsh/node_modules"
            if os.name == "nt":
                from _winapi import CreateJunction

                CreateJunction(str(modules), str(link))
            else:
                link.symlink_to(modules, target_is_directory=True)
            command[command.index("--manifest") + 1] = str(selected)
            exit_code = subprocess.call([*command, "--robot-harness", str(baseline)], cwd=project,
                                        env=os.environ | model_env | overrides)
            if exit_code == 130:
                return exit_code
            summaries = list((output / label / "batches").glob("*/summary.json"))
            if len(summaries) != 1:
                raise SystemExit(f"batch {label} produced no final summary; see {output / label}")
            rows = json.loads(summaries[0].read_text(encoding="utf-8"))["results"]
            results[label] = {row["scenario"]: row for row in rows}
            codes.append(exit_code)

        scenes = {scene: split for split, names in plan["splits"].items() for scene in names}
        if any(rows.keys() != scenes.keys() for rows in results.values()):
            raise SystemExit("batch summaries differ from the selected dataset scenes")
        report = output / "report.json"
        write_json(report, plan | {"results": [{"scenario": scene, "split": split,
                                               **{label: rows[scene] for label, rows in results.items()}}
                                              for scene, split in scenes.items()]})
        print(report)
        return int(any(codes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the report, patch and logs")
    parser.add_argument("--corrected-commit",
                        help="local Git commit containing the height check and the tabletop test fixture")
    parser.add_argument("--dataset", action="store_true", help="run the dataset A/B instead of the tabletop fixture")
    parser.add_argument("--scenario-commit", default="HEAD", help="dataset baseline Git commit (default: HEAD)")
    parser.add_argument("--manifest", type=Path, default=STEWARD / "docs/robot-test-scenarios/scene-splits.v1.json")
    parser.add_argument("--splits", choices=("train", "validation"), nargs="+", default=("train", "validation"))
    parser.add_argument("--workers", type=int, default=2, help="concurrent scenes per batch (default: 2)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--timeout-s", type=float, default=900)
    parser.add_argument("--robot-harness", type=Path, default=STEWARD / "var/dsh/robot-1")
    parser.add_argument("--dry-run", action="store_true", help="validate the dataset plan without launching workers")
    args = parser.parse_args()
    git = ["git", "--no-replace-objects", "-C", str(STEWARD.parent)]
    if args.dataset:
        if args.corrected_commit:
            parser.error("--corrected-commit is for the tabletop fixture; use --scenario-commit for the dataset")
        raise SystemExit(compare_dataset(git, args))
    if args.dry_run or not args.corrected_commit:
        parser.error("the tabletop fixture requires --corrected-commit; --dry-run requires --dataset")
    corrected = subprocess.check_output([*git, "rev-parse", "--verify", "--end-of-options",
                                         f"{args.corrected_commit}^{{commit}}"], encoding="ascii").strip()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = {}
    with tempfile.TemporaryDirectory(prefix="ab-", dir=output) as directory:
        scratch = Path(directory)
        archive = scratch / "source.tar"
        subprocess.run([*git, "archive", "--format=tar", f"--output={archive}", corrected, "steward"], check=True)
        patch_name = "without-lowering.patch"
        for label in ("A", "B"):
            checkout = scratch / label
            export_variant(archive, checkout)
            skills = checkout / SKILLS
            source = skills.read_bytes()
            if source.count(LOWERING) != 1:
                raise SystemExit(f"{corrected} does not contain the expected pick height correction")
            if not (checkout / "steward/tests/test_skill_retry_baseline.py").is_file():
                raise SystemExit(f"{corrected} does not contain the tabletop test fixture")
            if label == "A":
                without_lowering = source.replace(LOWERING, b"", 1)
                skills.write_bytes(without_lowering)
                patch = difflib.diff_bytes(difflib.unified_diff, source.splitlines(keepends=True),
                                           without_lowering.splitlines(keepends=True),
                                           f"a/{SKILLS.as_posix()}".encode(), f"b/{SKILLS.as_posix()}".encode())
                (output / patch_name).write_bytes(b"".join(patch))
            result = output / f"{label}.json"
            project = checkout / "steward"
            env = os.environ | {
                "PYTHONPATH": os.pathsep.join(str(project / name) for name in ("src", "tests")),
                "PYTHONSAFEPATH": "1",
                "STEWARD_ASSEMBLY_PROFILE": "off",
                "STEWARD_PICK_HEIGHT_RESULT": str(result),
            }
            command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                       "--import-mode=importlib", f"{Path(__file__).resolve()}::test_measure_pick_height"]
            trial = subprocess.run(command, cwd=checkout, env=env, capture_output=True, encoding="utf-8",
                                   errors="replace", timeout=120)
            (output / f"{label}.log").write_text(trial.stdout + trial.stderr, encoding="utf-8")
            if trial.returncode:
                raise SystemExit(f"measurement {label} failed. See {output / (label + '.log')}")
            rows[label] = {"gitCommit": corrected, "patch": patch_name if label == "A" else None,
                           **json.loads(result.read_text(encoding="utf-8"))}

    report = output / "report.json"
    write_json(report, {"scenario": "tabletop puzzle piece", "seed": 3, "trials": rows})
    print(report)
    a, b = rows["A"], rows["B"]
    if (a["state"] != "failed" or a["heldTarget"] or b["state"] != "succeeded" or not b["heldTarget"]
            or a["closeCount"] != 1 or b["closeCount"] != 1
            or not math.isclose(a["plannedLiftM"], b["plannedLiftM"], abs_tol=1e-6)
            or a["closeLiftM"][0] - a["plannedLiftM"] <= a["jointToleranceM"]
            or abs(b["closeLiftM"][0] - b["plannedLiftM"]) > b["jointToleranceM"]):
        raise SystemExit("the two runs did not reproduce the expected height and grasp outcomes")


if __name__ == "__main__":
    main()
else:
    import pytest
    from test_skill_retry_baseline import TARGET, _attempt, _track, workbench

    @pytest.mark.parametrize("workbench", ["board"], indirect=True)
    def test_measure_pick_height(workbench, monkeypatch):
        runtime, link, _ = workbench
        close_lift = []
        reach_lift = []
        command = link.command
        reach_over = runtime.executor._reach_over

        def observe_close(cmd):
            grip = cmd.get("gripper")
            if grip == "close" or isinstance(grip, dict) and "close" in grip.values():
                close_lift.append(link.sensors()["joints"]["lift"])
            command(cmd)

        def observe_extension(*args):
            reach_over(*args)
            reach_lift.append(link.sensors()["joints"]["lift"])

        monkeypatch.setattr(link, "command", observe_close)
        monkeypatch.setattr(runtime.executor, "_reach_over", observe_extension)
        result = _attempt(workbench, "pick", {"target": _track(runtime, "puzzle_piece")})
        write_json(Path(os.environ["STEWARD_PICK_HEIGHT_RESULT"]), {
            "job": result["job"],
            "state": result["state"],
            "message": result["message"],
            "plannedLiftM": result["plan"]["lift"],
            "liftAfterExtensionM": reach_lift,
            "closeLiftM": close_lift,
            "jointToleranceM": runtime.executor.config.joint_tol,
            "closeCount": result["closes"],
            "heldTarget": result["actualHeld"] == TARGET,
            "simSeconds": result["simSeconds"],
        })
