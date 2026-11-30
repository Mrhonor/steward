"""Compare two committed Steward runtimes on the same training and validation scenes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import tomllib

from steward.batch import MANIFEST, STEWARD_DIR, _copy_harness, _write_json
from steward.world.chat import load_env_file


def register_batch_ab(subparsers) -> None:
    """Register the TOML-driven dataset comparison command."""
    parser = subparsers.add_parser("batch-ab", help="compare two Git commits on dataset scenes")
    parser.add_argument("--config", type=Path, required=True, help="TOML comparison configuration")
    parser.add_argument("--dry-run", action="store_true", help="validate both plans without running scenes")
    parser.set_defaults(fn=cmd_batch_ab)


def _git(*args: str) -> str:
    return subprocess.check_output(["git", "--no-replace-objects", "-C", str(STEWARD_DIR.parent), *args],
                                   encoding="utf-8").strip()


def _configuration(path: Path) -> tuple[dict, dict[str, str]]:
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    if type(config.get("version")) is not int or config["version"] != 1:
        raise ValueError("expected version = 1")
    splits = config.get("splits", ["train", "validation"])
    if not isinstance(splits, list) or not splits or any(split not in ("train", "validation") for split in splits):
        raise ValueError("splits must select train, validation, or both")
    for name in ("manifest", "robot_harness"):
        if name in config and (not isinstance(config[name], str) or not config[name]):
            raise ValueError(f"{name} must be a path string")
    commits = {}
    for label in ("a", "b"):
        entry = config.get(label)
        commit = entry.get("commit") if isinstance(entry, dict) else None
        if not isinstance(commit, str) or not commit.strip():
            raise ValueError(f"[{label}] must specify a Git commit")
        commits[label.upper()] = _git("rev-parse", "--verify", "--end-of-options", f"{commit}^{{commit}}")
    if len(set(commits.values())) != 2:
        raise ValueError("A and B must specify different commits")
    config["splits"] = splits
    return config, commits


def _extract(commit: str, scratch: Path, label: str) -> Path:
    tar_path = scratch / f"{label}.tar"
    checkout = scratch / label
    _git("archive", "--format=tar", f"--output={tar_path}", commit, "steward")
    with tarfile.open(tar_path) as archive:
        archive.extractall(checkout, filter="data")
    tar_path.unlink()
    return checkout / "steward"


def _link_modules(project: Path, modules: Path) -> None:
    link = project / "dsh/node_modules"
    if os.name == "nt":
        from _winapi import CreateJunction

        CreateJunction(str(modules), str(link))
    else:
        link.symlink_to(modules, target_is_directory=True)


def cmd_batch_ab(args: argparse.Namespace) -> int:
    """Validate identical scene plans, then pair the two batch summaries in report.json."""
    path = args.config.resolve()
    try:
        config, commits = _configuration(path)
        return _run_comparison(Path(args.root).resolve(), path, config, commits, args.dry_run)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"steward batch-ab: {exc}") from None


def _run_comparison(root: Path, path: Path, config: dict, commits: dict[str, str], dry_run: bool) -> int:
    manifest = (path.parent / config["manifest"]).resolve() if "manifest" in config else MANIFEST
    common = ["batch", "--manifest", str(manifest), "--splits", *config["splits"],
              "--workers", str(config.get("workers", 2)), "--seed", str(config.get("seed", 17)),
              "--timeout-s", str(config.get("timeout_s", 900))]

    with tempfile.TemporaryDirectory(prefix="steward-ab-") as directory:
        scratch = Path(directory)
        jobs, plans = {}, {}
        for label, commit in commits.items():
            project = _extract(commit, scratch, label)
            env = {"PYTHONPATH": str(project / "src"), "PYTHONSAFEPATH": "1"}
            command = [sys.executable, "-m", "steward.cli"]
            plans[label] = json.loads(subprocess.check_output([*command, *common, "--dry-run"], cwd=project,
                                                             env=os.environ | env, encoding="utf-8"))
            jobs[label] = command, project, env
        if plans["A"] != plans["B"]:
            raise ValueError("A and B produced different dataset plans")
        plan = {"config": str(path), "commits": commits, **plans["A"]}
        if dry_run:
            print(json.dumps(plan, indent=2))
            return 0

        # The two Python runtimes use one installed Ego Harness build.
        harness_tree = _git("rev-parse", "HEAD:steward/dsh")
        if any(_git("rev-parse", f"{commit}:steward/dsh") != harness_tree for commit in commits.values()):
            raise ValueError("both commits must match the installed checkout's steward/dsh tree")
        _git("diff", "--exit-code", "HEAD", "--", "steward/dsh")
        modules = (STEWARD_DIR / "dsh/node_modules").resolve(strict=True)
        launcher = modules / ".bin" / ("dsh.CMD" if os.name == "nt" else "dsh")
        if not launcher.is_file():
            raise ValueError(f"DSH launcher missing at {launcher}; set up the Ego Harness first")
        profile = ((path.parent / config["robot_harness"]).resolve() if "robot_harness" in config
                   else STEWARD_DIR / "var/dsh/robot-1")
        if not (profile / "profiles/ego/package.json").is_file():
            raise ValueError(f"Ego profile missing in {profile}")
        baseline = scratch / "harness"
        _copy_harness(profile, baseline)
        model_env = load_env_file(STEWARD_DIR / ".env")
        runs = root / "ab"
        runs.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="comparison-", dir=runs))
        selected = output / "scenes.json"
        _write_json(selected, {"version": 1, **plan["splits"]})
        common[common.index("--manifest") + 1] = str(selected)
        results, codes = {}, []
        for label, (command, project, env) in jobs.items():
            _link_modules(project, modules)
            case_root = output / label
            code = subprocess.call([*command, "--root", str(case_root), *common, "--robot-harness", str(baseline)],
                                   cwd=project, env=os.environ | model_env | env)
            if code == 130:
                return code
            summaries = list((case_root / "batches").glob("*/summary.json"))
            if len(summaries) != 1:
                raise ValueError(f"batch {label} produced no final summary; see {case_root}")
            rows = json.loads(summaries[0].read_text(encoding="utf-8"))["results"]
            results[label] = {row["scenario"]: row for row in rows}
            codes.append(code)

        scenes = {scene: split for split, names in plan["splits"].items() for scene in names}
        if any(rows.keys() != scenes.keys() for rows in results.values()):
            raise ValueError("batch summaries differ from the selected scenes")
        report = output / "report.json"
        _write_json(report, plan | {"results": [{"scenario": scene, "split": split,
                                                **{label: rows[scene] for label, rows in results.items()}}
                                               for scene, split in scenes.items()]})
        print(report)
        return int(any(codes))
