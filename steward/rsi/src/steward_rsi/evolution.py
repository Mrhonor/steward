"""Universal RSI campaign entry points. Keep the hardware runtime out of the portable CLI."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

from .config import BUNDLED_LIBRARY, ConfigError, WorldIclConfig


def memory_spec() -> str:
    """Pin the retrieval code and library, including changes without a library version bump."""
    mode = os.getenv("RSI_WORLD_ICL", "off")
    if mode == "off":
        return mode
    if mode != "v0":
        raise ValueError("RSI_WORLD_ICL must be off or v0")
    src = Path(__file__).parent
    digest = hashlib.sha256()
    for path in [Path(__file__), src / "config.py", src / "bench_runner.py",
                 *sorted((src / "world_icl").rglob("*.py")), BUNDLED_LIBRARY]:
        digest.update(path.relative_to(src).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return "v0:" + digest.hexdigest()


def memory_context(benchmark: str, instruction: str, expected: str) -> tuple[str, dict]:
    """Reuse the benchmark runner's read-only World-ICL retrieval, without a rehearsal ledger."""
    if expected != memory_spec():
        raise ValueError("World-ICL source or library changed")
    if expected == "off":
        return "", {}
    from .bench_runner import BenchmarkEpisodePlan, _resolve_world_icl_overlay
    from .world_icl.library import WorkflowLibraryStore

    library = WorkflowLibraryStore(BUNDLED_LIBRARY, bootstrap_foundation=False).load()
    plan = BenchmarkEpisodePlan(0, 0, 0, benchmark, "", 0, "native", Path(), 0,
                                {"STEWARD_RSI_INSTRUCTION": instruction}, "")
    overlay, version, cards = _resolve_world_icl_overlay(
        SimpleNamespace(world_icl=WorldIclConfig()), plan, None, library
    )
    return overlay, dict(library=version, cards=list(cards), sha256=hashlib.sha256(overlay.encode()).hexdigest())


def worker_settings(profile: str, controls: int, memory: str) -> dict[str, str]:
    """Return only protocol switches. Each worker supplies its own credentials and paths."""
    lite = profile != "bridge"
    research = profile == "research"
    return dict(
        STEWARD_EGO_ENGINE="universal_lite" if lite else "bridge",
        STEWARD_LITE_LEGACY_SKILLS="0",
        RSI_LITE_BIDIRECTIONAL=str(int(lite)),
        RSI_NATIVE_CORE=str(int(research)),
        RSI_RESEARCH=str(int(research)),
        RSI_CONTROL_VOTES=str(controls),
        RSI_WORLD_ICL=memory,
    )


def _runtime(args, script, *extra, settings=None):
    from .bench_driver import resolve_repo_root

    source = resolve_repo_root(args.repo_root) / "steward"
    root = source / "experiments" / "agentic"
    if not (root / script).is_file():
        raise ConfigError("Universal RSI evolution requires a Steward checkout. Set --repo-root.")
    env = os.environ.copy()
    for key in ("RSI_REV", "RSI_CASE", "RSI_BASELINE", "RSI_ROUND_LIMIT", "RSI_STATE_DIR"):
        env.pop(key, None)
    paths = [source / "src", source / "rsi/src", source, source / "npu/src"]
    env.update(STEWARD_SOURCE=str(source), PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONUTF8="1")
    env.update(settings or {})
    return subprocess.run([sys.executable, "-B", "-u", str(root / script), *extra], cwd=root, env=env).returncode


def evolve(args):
    switches = worker_settings(args.profile, args.controls, args.memory)
    if args.backend == "native" and args.profile != "research":
        raise ConfigError("The native Evolver requires --profile research")
    if args.worker_env:
        for name, value in switches.items():
            print(f"export {name}={value}")
        return 0
    if args.state_dir is None:
        raise ConfigError("Supply --state-dir for the campaign protocol and decisions")
    if not 1 <= args.rounds <= 99:
        raise ConfigError("Choose 1 to 99 rounds")
    switches.update(RSI_STATE_DIR=str(args.state_dir.resolve()), RSI_ROUND_LIMIT=str(args.rounds),
                    RSI_EVOLVER_BACKEND=args.backend)
    if args.baseline:
        switches["RSI_BASELINE"] = str(args.baseline.resolve(strict=True))
    return _runtime(args, "campaign96.py", *(["--dry-run"] if args.dry_run else []), settings=switches)


def replay(args):
    """Only recorded public cells can enter the worker's existing diagnostic sandbox."""
    if args.cell <= 0 or (args.packet is not None and args.packet <= 0):
        raise ConfigError("Cell numbers must be positive")
    if not re.fullmatch(r"(?:b|r\d{2}|x\d{4,})-(?:libero|robocasa|robotwin)-[0-9]+(?:-repeat)?(?:-try[23])?",
                        args.tag, re.ASCII):
        raise ConfigError("Supply a public episode tag")
    cells = [str(args.cell)] + ([] if args.packet is None else [str(args.packet)])
    return _runtime(args, "replay96.py", args.tag, *cells)


def _count(record, field):
    value = record[field]
    if type(value) is not int or value < 0:
        raise ValueError(f"Bad count for {field}")
    return value


def report(state: Path) -> dict:
    """Only publish aggregate public scores. Never forward a proposal, a task or verifier data."""
    def read(name):
        return json.loads((state / name).read_bytes())

    protocol = read("protocol.json")
    rows = []
    votes = protocol.get("control_votes", 1)
    if type(votes) is not int or votes not in (1, 3):
        raise ValueError("Invalid control votes")
    profile = ("research" if protocol.get("research") is True else
               "lite" if protocol.get("engine") == "universal_lite" else "bridge")
    summary = dict(profile=profile, controls=votes, memory="v0" if protocol.get("world_icl") else "off",
                   rounds=rows)
    if (state / "baseline.json").exists():
        baseline = read("baseline.json")
        passed, count = _count(baseline, "passed"), _count(baseline, "count")
        if not count or passed > count:
            raise ValueError("Inconsistent baseline")
        summary["baseline"] = dict(passed=passed, count=count, rate=passed / count)
    for path in sorted(state.glob("r[0-9][0-9]-decision.json")):
        decision = read(path.name)
        row = dict(round=int(path.name[1:3]), promoted=decision["promoted"] is True)
        if row["promoted"]:
            route = decision.get("promotion_route", "legacy")
            if route not in ("legacy", "performance", "correctness"):
                raise ValueError("Invalid promotion route")
            row["route"] = route
        if "transfer" in decision:
            score = decision["transfer"]
            count, parent, candidate = (_count(score, name) for name in ("count", "parent", "candidate"))
            if any(type(score[name]) is not list for name in ("repeated", "repeated_losses")):
                raise ValueError("Invalid confirmations")
            gains, losses = len(score["repeated"]), len(score["repeated_losses"])
            if (not count or max(parent, candidate) > count or gains > min(count - parent, candidate)
                    or losses > min(parent, count - candidate) or score["stable_net"] != gains - losses
                    or score["net_gain"] != candidate - parent):
                raise ValueError("Inconsistent public counts")
            row.update(count=count, baseline=parent, candidate=candidate, first_net=candidate - parent,
                       baseline_rate=parent / count, candidate_rate=candidate / count,
                       repeated_gains=gains, repeated_losses=losses, stable_net=gains - losses)
        rows.append(row)
    return summary


def _print_report(args):
    try:
        summary = report(args.state_dir)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ConfigError("Invalid campaign summary or protocol") from error
    print(json.dumps(summary, indent=2))
    return 0


def register(sub):
    p = sub.add_parser("evolve", help="Run Explorer, Evolver and Verifier on a frozen benchmark panel")
    p.add_argument("--repo-root", type=Path)
    p.add_argument("--state-dir", type=Path)
    p.add_argument("--profile", choices=("research", "lite", "bridge"), default="research")
    p.add_argument("--controls", type=int, choices=(1, 3), default=3, help="Public baseline votes per case")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--memory", choices=("off", "v0"), default="off")
    p.add_argument("--baseline", type=Path, help="Approved policy from a previous campaign")
    p.add_argument("--backend", choices=("broker", "native"), default="broker")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--worker-env", action="store_true", help="Print non-secret switches for both workers")
    action.add_argument("--dry-run", action="store_true", help="Check public panel, baseline and protocol offline")
    p.set_defaults(fn=evolve)
    p = sub.add_parser("report", help="Read aggregate public results from an evolution campaign")
    p.add_argument("state_dir", type=Path)
    p.set_defaults(fn=_print_report)
    p = sub.add_parser("replay", help="Replay a public Explorer cell against recorded worker sensors")
    p.add_argument("--repo-root", type=Path)
    p.add_argument("tag")
    p.add_argument("cell", type=int)
    p.add_argument("--packet", type=int, help="Use another recorded cell's sensor packet")
    p.set_defaults(fn=replay)
