"""Compare two Git-pinned pick implementations on one low tabletop puzzle piece."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the report, patch and logs")
    parser.add_argument("--corrected-commit", required=True,
                        help="local Git commit containing the height check and the tabletop test fixture")
    args = parser.parse_args()
    git = ["git", "--no-replace-objects", "-C", str(STEWARD.parent)]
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
            with tarfile.open(archive) as source_archive:
                source_archive.extractall(checkout, filter="data")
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
