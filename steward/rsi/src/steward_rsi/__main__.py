"""Run Steward RSI episode evaluation and four-role collaboration."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import candidate, collaboration, providers
from .iteration import BudgetReached, Iteration, load_plan
from .iteration_runner import CommandEvaluator, NativeEvaluator
from .config import Config, ConfigError, load, resolve_api_key
from .review import review
from .runner import RoundExistsError, dry_run_text, execute, plan
from .scene import load_goal, load_spec
from .score import find_runs, score_runs
from .start_state import save_start


def _cfg(args) -> Config:
    return load(args.config)


def _advisor(cfg: Config) -> providers.Provider:
    key, _ = resolve_api_key(cfg.advisor)
    return providers.make(cfg.advisor, key)


# ------------------------------------------------------------------ check
def controller_checks(cfg: Config, environ=None) -> list[tuple[str, str, str]]:
    """Checks for the controller model (the robot's Ego Harness). No value of any key is returned."""
    environ = os.environ if environ is None else environ
    out = []
    env_file = cfg.steward_dir / ".env"
    in_file = False
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, _, value = line.strip().removeprefix("export ").partition("=")
            if key.strip() == "DEEPSEEK_API_KEY" and value.strip().strip("'\""):
                in_file = True
    if in_file:
        out.append(("OK", "controller key", "DEEPSEEK_API_KEY is set in steward/.env"))
    elif environ.get("DEEPSEEK_API_KEY"):
        out.append(("WARN", "controller key", "DEEPSEEK_API_KEY is only in this shell's environment; "
                    "steward up passes it on, but steward/.env is the documented place"))
    else:
        out.append(("FAIL", "controller key", "no DEEPSEEK_API_KEY in steward/.env or the environment"))
    profile = cfg.run.robot_harness_template / "profiles" / "ego"
    if not profile.is_dir():
        out.append(("FAIL", "controller profile", f"{profile} is missing; run steward/scripts/setup-dsh-profiles.sh"))
    else:
        patch = profile / "cordis.patch.yml"
        model = None
        if patch.is_file():
            match = re.search(r"id:\s*agent-default-model\s*\n(?:\s+.*\n)*?\s+model:\s*['\"]?([\w.\-/]+)",
                              patch.read_text(encoding="utf-8"))
            model = match.group(1) if match else None
        detail = (f"model {model} set in {patch}" if model else
                  "no agent-default-model override in the profile; the Harness default applies "
                  "(deepseek-official / deepseek-flash in the shipped templates)")
        out.append(("OK", "controller profile", f"{profile}; {detail}"))
    return out


def _port_free(port: int) -> bool:
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def cmd_check(args) -> int:
    rows: list[tuple[str, str, str]] = []
    try:
        cfg = _cfg(args)
    except ConfigError as error:
        print(f"FAIL config: {error}")
        return 1
    rows.append(("OK", "config", f"{cfg.path} (advisor={cfg.advisor.name}, backend={cfg.machine.backend}, "
                                  f"task={cfg.task.name}, devices={cfg.machine.devices})"))
    service = cfg.repo_root / "steward" / "src" / "steward" / "authoring" / "service.py"
    rows.append(("OK" if service.is_file() else "FAIL", "repository", str(cfg.repo_root)))
    try:
        goal, source = load_goal(cfg.repo_root)
        rows.append(("OK", "scene goal", f"{len(goal['constraints'])} constraints from {source}"))
        spec, source = load_spec(cfg.repo_root)
        rows.append(("OK", "scene definition", f"{len(spec['entities'])} entities from {source}"))
    except (LookupError, ValueError, SyntaxError) as error:
        rows.append(("FAIL", "scene goal", str(error)))
    rows.append(("OK" if cfg.task.task_file.is_file() else "FAIL", "task file", str(cfg.task.task_file)))
    if cfg.task.start_state_dir:
        missing = [s for s in cfg.task.seeds if not (cfg.task.start_state_dir / f"{s}.json").is_file()]
        rows.append(("WARN" if missing else "OK", "start state",
                     f"{cfg.task.start_state_dir}" + (f"; no file for seeds {missing} (they start from scratch)"
                                                       if missing else "")))
    module = "steward_npu" if cfg.machine.backend == "npu" else "steward.cli"
    if Path(cfg.machine.python).exists() or "/" not in cfg.machine.python:
        probe = subprocess.run([cfg.machine.python, "-c", f"import importlib.util,sys; "
                                f"sys.exit(0 if importlib.util.find_spec('{module.split('.')[0]}') else 3)"],
                               capture_output=True, text=True, cwd=cfg.steward_dir, timeout=120)
        rows.append(("OK" if probe.returncode == 0 else "FAIL", "simulation python",
                     f"{cfg.machine.python} finds {module}" if probe.returncode == 0
                     else f"{cfg.machine.python} cannot import {module}: {probe.stderr.strip()[-300:]}"))
    else:
        rows.append(("FAIL", "simulation python", f"{cfg.machine.python} does not exist"))
    perception = cfg.steward_dir / "config" / "perception-services.toml"
    rows.append(("OK" if perception.is_file() else "WARN", "perception config",
                 f"{perception} (run `steward services` to test reachability)"))
    rows += controller_checks(cfg)
    slots = len(cfg.machine.devices) * cfg.machine.episodes_per_device
    busy = [cfg.machine.base_port + 10 * s + k for s in range(slots) for k in range(3)
            if not _port_free(cfg.machine.base_port + 10 * s + k)]
    rows.append(("WARN" if busy else "OK", "ports", f"busy: {busy}" if busy else
                 f"{slots} slots from {cfg.machine.base_port} are free"))
    try:
        key, origin = resolve_api_key(cfg.advisor)
        rows.append(("OK", "advisor key", f"{cfg.advisor.name} key read from {origin}"))
    except ConfigError as error:
        rows.append(("FAIL", "advisor key", str(error)))
        key = None
    if key is not None and not args.offline:
        try:
            t0 = time.time()
            reply = providers.make(cfg.advisor, key).complete("Reply with the single word OK.", "ping")
            rows.append(("OK", "advisor request", f"{cfg.advisor.name} {reply.model} answered "
                         f"{reply.text.strip()[:40]!r} in {time.time() - t0:.1f}s"))
        except providers.ProviderError as error:
            rows.append(("FAIL", "advisor request", str(error)))
    for status, name, detail in rows:
        print(f"{status:4} {name}: {detail}")
    return 1 if any(r[0] == "FAIL" for r in rows) else 0


# ------------------------------------------------------------------ run / score / review
def _round_dir(cfg: Config, name: str | None) -> Path:
    return cfg.output_dir / (name or time.strftime("round-%Y%m%d-%H%M%S"))


def cmd_run(args) -> int:
    cfg = _cfg(args)
    round_dir = _round_dir(cfg, args.name)
    plans = plan(cfg, round_dir)
    if args.dry_run:
        sys.stdout.write(dry_run_text(cfg, plans))
        return 0
    execute(cfg, plans, round_dir)
    print(f"round directory: {round_dir}")
    return 0


def _score(cfg: Config, dirs: list[Path], out_dir: Path) -> dict:
    goal, _ = load_goal(cfg.repo_root)
    spec, _ = load_spec(cfg.repo_root)
    results, summary = score_runs(dirs, goal, spec, cfg.task.name, cfg.task.threshold_mm, cfg.task.strict_mm,
                                  cfg.task.kit_body, out_dir)
    print((out_dir / "funnel.md").read_text())
    return summary


def cmd_score(args) -> int:
    cfg = _cfg(args)
    dirs = [Path(d) for d in args.runs]
    out = Path(args.out) if args.out else (dirs[0] if len(dirs) == 1 else Path.cwd()) / "score"
    _score(cfg, dirs, out)
    print(f"wrote {out / 'score.json'} and {out / 'funnel.md'}")
    return 0


def _review(cfg: Config, score_dir: Path, run_paths: list[Path]) -> Path:
    run_dirs = {p.name: p for p in find_runs(run_paths)}
    task_text = cfg.task.task_file.read_text(encoding="utf-8")
    advice = review(score_dir / "score.json", run_dirs, _advisor(cfg), task_text, cfg.language, score_dir)
    print(advice.read_text())
    return advice


def cmd_review(args) -> int:
    cfg = _cfg(args)
    score_dir = Path(args.score)
    runs = [Path(r) for r in args.runs] if args.runs else [score_dir.parent]
    advice = _review(cfg, score_dir, runs)
    print(f"wrote {advice}")
    return 0


def cmd_save_start(args) -> int:
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    if seeds is None:
        seeds = _cfg(args).task.seeds
    written, warnings, source = save_start(Path(args.run), Path(args.out), seeds, args.at, args.with_robot)
    for w in warnings:
        print(f"WARN {w}")
    print(f"exported {source} to {', '.join(str(p) for p in written)}")
    print(f"use: STEWARD_START_STATE_DIR={Path(args.out).resolve()} (or [task].start_state_dir in rsi.toml)")
    return 0


def cmd_round(args) -> int:
    cfg = _cfg(args)
    round_dir = _round_dir(cfg, args.name)
    plans = plan(cfg, round_dir)
    if args.dry_run:
        sys.stdout.write(dry_run_text(cfg, plans))
        return 0
    execute(cfg, plans, round_dir)
    _score(cfg, [round_dir], round_dir / "score")
    if args.no_review:
        return 0
    _review(cfg, round_dir / "score", [round_dir])
    return 0


def _role_runner(args) -> collaboration.Role:
    """Create the bounded advisor or the local replay reader used by RSI roles."""
    if args.max_tokens < 1 or args.max_input_chars < 1:
        raise collaboration.CollaborationError("role budgets must be positive")
    replay = collaboration.read_object(args.responses) if args.responses else None
    advisor = None

    def role(name: str, system: str, evidence: dict) -> dict:
        nonlocal advisor
        prompt = dict(evidence)
        remaining = prompt.pop("model_deadline_seconds", None)
        context = json.dumps(prompt, ensure_ascii=False)
        if len(system) + len(context) > args.max_input_chars:
            raise collaboration.CollaborationError(f"{name} input exceeds --max-input-chars")
        if replay is None:
            if advisor is None:
                cfg = _cfg(args)
                advisor = _advisor(replace(cfg, advisor=replace(cfg.advisor, max_retries=0)))
            provider = advisor
            if remaining is not None:
                if remaining <= 0:
                    raise BudgetReached("max_wall_s")
                cfg = replace(advisor.cfg, timeout_s=min(advisor.cfg.timeout_s, remaining))
                provider = providers.make(cfg, advisor.key)
            raw = provider.complete(system, context, max_tokens=min(args.max_tokens, provider.cfg.max_tokens)).text.strip()
            if raw.startswith("```json\n") and raw.endswith("\n```"):
                raw = raw[len("```json\n"):-len("\n```")]
            try:
                response = json.loads(raw)
            except json.JSONDecodeError as error:
                raise collaboration.CollaborationError(f"{name} must return a JSON object") from error
        else:
            response = replay.get(name)
        if not isinstance(response, dict):
            raise collaboration.CollaborationError(f"{name} must return a JSON object")
        return response

    return role


def cmd_collaborate(args) -> int:
    """Run a single role round against a Steward training summary."""
    if args.apply_edits != bool(args.edit_source):
        raise collaboration.CollaborationError("--apply-edits and at least one --edit-source must be used together")
    if args.out.exists():
        raise collaboration.CollaborationError(f"output already exists: {args.out}")
    summary = collaboration.read_object(args.summary)
    evidence = collaboration.read_object(args.impossible_evidence) if args.impossible_evidence else {}
    traces = collaboration.read_object(args.trace_digests) if args.trace_digests else {}
    sources = collaboration.read_sources(args.baseline_commit, args.source, args.max_input_chars)
    targets = candidate.read_targets(args.baseline_commit, args.edit_source)
    role = _role_runner(args)
    editable = {path: target.context() for path, target in targets.items()}
    result = collaboration.collaborate(summary, args.baseline_commit, role, sources, evidence, traces, editable)
    if args.apply_edits and result["status"] == "awaiting_candidate":
        result["candidate"] = candidate.create_candidate(args.baseline_commit, targets, result["evolver"]["edits"])
    try:
        collaboration.write_artifact(args.out, result)
    except OSError as error:
        if "candidate" in result:
            raise collaboration.CollaborationError(
                f"{error}; candidate is retained at {result['candidate']['ref']}"
            ) from error
        raise
    print(f"{result['status']}: {args.out}")
    if "candidate" in result:
        print(f"candidate {result['candidate']['commit']}")
    return 2 if result["status"] == "frozen" else 0


def cmd_iterate(args) -> int:
    """Run or resume the four-role experiment and print its accepted baseline."""
    from hashlib import sha256

    plan = load_plan(args.plan)
    if plan.evaluator == "native":
        from steward.authoring.service import BUILTIN_SCENARIOS

        names = {name for split in ("train", "validation", "test") for name in plan.manifest[split]}
        if missing := sorted(names - BUILTIN_SCENARIOS.keys()):
            raise collaboration.CollaborationError(f"unknown native scenarios: {', '.join(missing)}")
    if args.dry_run:
        print(json.dumps({"baseline": plan.baseline, "output_dir": str(plan.output), "seeds": plan.seeds,
                          "max_rounds": plan.max_rounds, "max_jobs": plan.max_jobs,
                          "scene_counts": {name: len(plan.manifest[name]) for name in
                                           ("train", "validation", "test")}}, indent=2))
        return 0
    role = _role_runner(args)
    if args.responses:
        identity = sha256(args.responses.read_bytes()).hexdigest()
    else:
        advisor = _cfg(args).advisor
        identity = [advisor.name, advisor.model, advisor.base_url, advisor.timeout_s, advisor.max_tokens, advisor.effort]
    fingerprint = json.dumps([plan.fingerprint, identity, args.max_tokens, args.max_input_chars])
    plan = replace(plan, fingerprint=sha256(fingerprint.encode()).hexdigest())
    evaluator = (NativeEvaluator(Path.cwd(), plan.output, plan.profile) if plan.evaluator == "native"
                 else CommandEvaluator(plan.evaluator))
    state = Iteration(plan, role, evaluator).run()
    print(json.dumps({key: state[key] for key in ("baseline", "stop", "jobs", "model_calls", "test_checks")}))
    return 2 if state["stop"] == "frozen" else 0


def cmd_gate(args) -> int:
    """Evaluate the candidate without sending A/B results to a role."""
    round_data = collaboration.read_object(args.round)
    result = collaboration.evaluate(round_data, collaboration.read_object(args.report),
                                    args.candidate_commit, collaboration.read_object(args.manifest))
    if result["status"] != "frozen":
        candidate.check_candidate_scope(round_data["baseline_commit"], args.candidate_commit)
    collaboration.write_artifact(args.out, result)
    print(f"{result['status']}: {args.out}")
    return 0 if result["status"] == "eligible_for_review" else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m steward_rsi", description=__doc__)
    parser.add_argument("--config", default=os.environ.get("STEWARD_RSI_CONFIG", "rsi.toml"),
                        help="configuration file (default: ./rsi.toml or $STEWARD_RSI_CONFIG)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check", help="validate configuration, keys and the advisor connection")
    p.add_argument("--offline", action="store_true", help="do not send the advisor test request")
    p.set_defaults(fn=cmd_check)
    for name, fn, text in (("run", cmd_run, "start a batch of whole episodes"),
                           ("round", cmd_round, "run, score and review in one go")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--name", help="round directory name under [paths].output_dir")
        p.add_argument("--dry-run", action="store_true", help="print commands and environment; start nothing")
        if name == "round":
            p.add_argument("--no-review", action="store_true", help="stop after scoring")
        p.set_defaults(fn=fn)
    p = sub.add_parser("score", help="score episode directories and write the funnel")
    p.add_argument("runs", nargs="+", help="a round directory or episode directories")
    p.add_argument("--out", help="output directory (default: <run>/score)")
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("review", help="send the funnel and question sheet to the advisor")
    p.add_argument("score", help="directory holding score.json and funnel.md")
    p.add_argument("--runs", nargs="*", help="episode or round directories (default: parent of the score dir)")
    p.set_defaults(fn=cmd_review)
    p = sub.add_parser("save-start", help="export an intermediate state for STEWARD_START_STATE_DIR")
    p.add_argument("run", help="episode directory")
    p.add_argument("--out", required=True, help="directory to write <seed>.json into")
    p.add_argument("--at", type=float, help="seconds after the task was sent (default: final state)")
    p.add_argument("--seeds", help="comma-separated seeds (default: [task].seeds)")
    p.add_argument("--with-robot", action="store_true", help="also export robot base pose and joint values")
    p.set_defaults(fn=cmd_save_start)
    p = sub.add_parser("collaborate", help="run Explorer, Verifier, Creator and Evolver on training evidence")
    p.add_argument("--summary", type=Path, required=True, help="training-only steward batch summary.json")
    p.add_argument("--baseline-commit", required=True, help="full Git hash of the runtime that ran the batch")
    p.add_argument("--source", action="append", default=[], help="tracked Skill or Harness file to give the roles")
    p.add_argument("--apply-edits", action="store_true", help="create an isolated Git candidate from Evolver edits")
    p.add_argument("--edit-source", action="append", default=[], metavar="PATH[@FIRST:LAST]",
                   help="allow Evolver to replace text in this baseline file or line window")
    p.add_argument("--impossible-evidence", type=Path, help="trusted interval certificates keyed by scenario ID")
    p.add_argument("--trace-digests", type=Path, help="optional execution trace digests keyed by training scenario ID")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--use-advisor", action="store_true", help="send scoped training evidence to the configured advisor")
    mode.add_argument("--responses", type=Path, help="replay role responses from local JSON without an advisor")
    p.add_argument("--max-tokens", type=int, default=2048, help="maximum output tokens per advisor request")
    p.add_argument("--max-input-chars", type=int, default=48000, help="maximum prompt characters per role")
    p.add_argument("--out", type=Path, required=True, help="new JSON file for the role outputs")
    p.set_defaults(fn=cmd_collaborate)
    p = sub.add_parser("gate", help="apply the candidate gate to a trusted steward batch-ab report")
    p.add_argument("--round", type=Path, required=True, help="collaborate output")
    p.add_argument("--report", type=Path, required=True, help="steward batch-ab report.json")
    p.add_argument("--manifest", type=Path, required=True, help="trusted dataset split manifest")
    p.add_argument("--candidate-commit", required=True, help="full Git hash of the Evolver candidate")
    p.add_argument("--out", type=Path, required=True, help="new JSON file for the gate decision")
    p.set_defaults(fn=cmd_gate)
    p = sub.add_parser("iterate", help="run or resume a bounded multi-round RSI experiment")
    p.add_argument("--plan", type=Path, required=True, help="iteration TOML with dataset and budgets")
    p.add_argument("--responses", type=Path, help="replay role responses instead of calling the advisor")
    p.add_argument("--max-tokens", type=int, default=4096, help="maximum output tokens per advisor request")
    p.add_argument("--max-input-chars", type=int, default=48000, help="maximum prompt characters per role")
    p.add_argument("--dry-run", action="store_true", help="validate the plan without starting an experiment")
    p.set_defaults(fn=cmd_iterate)
    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except KeyboardInterrupt:
        if args.cmd != "iterate":
            raise
        print("iteration interrupted; rerun the same plan to resume", file=sys.stderr)
        return 130
    except (ConfigError, providers.ProviderError, RoundExistsError, FileNotFoundError, LookupError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except (collaboration.CollaborationError, json.JSONDecodeError, OSError, UnicodeError,
            subprocess.TimeoutExpired) as error:
        if args.cmd not in {"collaborate", "gate", "iterate"}:
            raise
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
