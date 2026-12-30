"""Read-only Bridge monitor. Run python -B telemetry.py next to runs/.

Output: {"ts": unix_seconds, "counts": {state: count}, "runs": [episode, ...]}.
actions counts logged samples. commands counts before_command samples only and
is a lower bound if a command completed without a subsequent measurement.
Closed Lite jobs also report sent_commands and unsampled_commands when the
native ledger supports them. Sending does not establish goal completion.
npu_frames counts batches after precheck, npu_views counts their camera views.
python_requests counts issued calls. Isolated robot counters are unknown until close.
port_success is the current port flag, which can be false even before startup.
official_success is the terminal report's verdict, or null when unavailable.
Only state=finished is scoreable.
"""

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

GROUPS = ("robotwin", "libero", "robocasa")
END = {"success", "agent_done", "horizon_done", "timeout"}
INVALID = {
    "cancelled",
    "startup_error",
    "runtime_error",
    "driver_error",
    "port_startup_failed",
    "ego_startup_failed",
    "port_crash",
    "ego_crash",
    "dsh_crash",
    "worker_error",
    "missing_report",
    "interrupted",
}
HOOKS = ("on_estimate", "on_plan", "on_motion", "errors")


def integer(*values):
    return next((v for v in values if type(v) is int and 0 <= v < 2**63), None)


def number(v):
    if type(v) in (float, int) and 0 <= v < 1e12 and math.isfinite(v):
        return v
    return None


def flag(v):
    return v if type(v) is bool else None


def obj(v):
    return v if isinstance(v, dict) else {}


def safe_file(p):
    return not p.is_symlink() and not p.parent.is_symlink() and p.is_file()


def read(p, issues, *, cell_result=False):
    try:
        if safe_file(p):
            item = json.loads(p.read_bytes())
            if isinstance(item, dict):
                return item
            # Python cells may legitimately return null, text, lists or numbers.
            # They have no named output fields. Malformed/missing files stay unknown.
            if cell_result and p.name == "result.json":
                return {}
            issues.add(p.name)
        elif cell_result:
            issues.add(p.name)
    except (OSError, ValueError, RecursionError):
        issues.add(p.name)
    return {}


def events(p, issues):
    """Ignore incomplete writes and bound a scan to the current log size."""
    try:
        if not safe_file(p):
            return
        with p.open("rb") as fh:
            end = os.fstat(fh.fileno()).st_size
            while fh.tell() < end:
                line = fh.readline(end - fh.tell())
                if not line.endswith(b"\n"):
                    issues.add(p.name)
                    break
                try:
                    item = json.loads(line)
                except (ValueError, RecursionError):
                    issues.add(p.name)
                    continue
                if isinstance(item, dict):
                    yield item
                else:
                    issues.add(p.name)
    except OSError:
        issues.add(p.name)


def alive(pid, marker):
    """Linux process state. Reject zombies and PIDs reused after the marker."""
    if not pid or not Path("/proc/uptime").is_file():
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(errors="replace").rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return False
    except (OSError, IndexError):
        return None
    try:
        if fields[0] in ("Z", "X", "x"):
            return False
        started = int(fields[19]) / os.sysconf("SC_CLK_TCK")
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        return time.time() - uptime + started <= marker.stat().st_mtime + 1
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def child_alive(p):
    try:
        if safe_file(p):
            return alive(integer(int(p.read_bytes()[:24])), p)
    except (OSError, ValueError):
        pass
    return None


def reference_id(component, name):
    return hashlib.sha256(f"{component}:{name}".encode()).hexdigest()


def injected_references(d):
    """Record module-qualified identifiers, never program source or returned data."""
    issues = set()
    refs = set()
    for event in events(d / "shared.jsonl", issues):
        component = event.get("component")
        names = event.get("references")
        if (
            component not in ("helpers.py", "guards.py")
            or not re.fullmatch("[0-9a-f]{64}", str(event.get("sha256", "")))
            or not isinstance(names, list)
        ):
            continue
        refs.update(
            reference_id(component, name)
            for name in names
            if isinstance(name, str) and re.fullmatch(r"rsi_[A-Za-z0-9_]{1,36}", name)
        )
    return [] if issues else sorted(refs)


def _lite_counts(d, report, issues, dispatched, samples, jobs, commands, complete):
    """Reconcile completed Lite jobs without inferring sends from plans or ticks."""
    unknown = (None, None)
    if (not complete or not safe_file(d / "native_hooks.jsonl")
            or len(dispatched) != jobs or integer(report.get("jobs", jobs)) != jobs
            or not samples.keys() <= dispatched.keys() or sum(samples.values()) != commands):
        return unknown
    sent = sum(count for count, _ in dispatched.values())
    if integer(report.get("sent_commands", sent)) != sent:
        return unknown
    if "actions.jsonl" in issues or (sent and not safe_file(d / "actions.jsonl")):
        # A complete terminal ledger still establishes sends, not the size of the sampling gap.
        return sent, None
    if integer(report.get("commands", commands)) != commands:
        return unknown
    for key, (count, state) in dispatched.items():
        # Lite logs the first sample only after the wait. A failure can leave
        # only its final accepted command without one, never an earlier waypoint.
        gap = count - samples[key]
        if gap not in (0, 1) or (gap and state == "succeeded"):
            return unknown
    missing = sent - commands
    if integer(report.get("unsampled_commands", missing)) != missing:
        return unknown
    return sent, missing


def motion_stats(d, issues, report, *, closed=True, on_command=None):
    """Read one engine's motion ledger. Return only counts and fixed terminal labels."""
    engine = report.get("engine")
    native = engine in ("universal", "universal_lite", "universal_plus") or (
        not engine and safe_file(d / "native_hooks.jsonl")
    )
    plan_file = "native_hooks.jsonl" if native else "plans.jsonl"
    job_file = "native_hooks.jsonl" if native else "jobs.jsonl"

    def ledger():
        if native:
            for row in events(d / job_file, issues):
                yield row.get("event"), row
        else:
            for row in events(d / plan_file, issues):
                yield "predict", row
            for row in events(d / job_file, issues):
                yield "job", row

    started, completed, programs = set(), set(), set()
    states = Counter()
    dispatched, samples = {}, Counter()
    reconcile = engine in ("universal", "universal_lite") and closed
    actions = commands = plans = rejected = jobs = program_jobs = program_plans = 0
    last_port_end = False
    for row in events(d / "actions.jsonl", issues):
        actions += 1
        execution = obj(row.get("execution"))
        if reconcile:
            key = execution.get("job")
            first = execution.get("stage") == "before_command"
            if (not isinstance(key, str) or not key or
                    (not first and execution.get("stage") != "tracking")):
                reconcile = False
            else:
                # Only the first post-send sample contributes. Later tracking
                # rows belong to that same waypoint. Reject duplicates and gaps.
                index = samples[key] if first else samples[key] - 1
                if index < 0 or integer(execution.get("waypoint")) != index:
                    reconcile = False
                samples[key] += int(first)
        if execution.get("stage") == "before_command":
            commands += 1
            if on_command is not None:
                on_command(obj(execution.get("command")))
            if isinstance(execution.get("job"), str):
                started.add(execution["job"])
    for kind, row in ledger():
        if reconcile and kind not in ("predict", "job"):
            reconcile = False
        if kind == "predict":
            receipt = obj(row.get("receipt"))
            plans += 1
            rejected += receipt.get("feasible") is False
            if flag(receipt.get("feasible")) is None:
                issues.add(plan_file)
            if "program_id" in obj(receipt.get("params")):
                program_plans += 1
                if isinstance(receipt.get("id"), str):
                    programs.add(receipt["id"])
        elif kind in ("job", "atomic"):
            job = obj(row.get("job"))
            jobs += 1
            state = job.get("state")
            if reconcile:
                key = job.get("id")
                count = integer(row.get("commands"))
                post = obj(job.get("postcondition"))
                if (not isinstance(key, str) or not key or key in dispatched
                        or count is None or count != integer(post.get("commands"))
                        or ("ticks" in post and "ticks" in row and
                            (integer(row["ticks"]) is None or row["ticks"] != integer(post["ticks"])))):
                    reconcile = False
                else:
                    dispatched[key] = count, state
            last_port_end = (state == "failed" and isinstance(job.get("message"), str)
                             and job["message"].startswith("Robot port request ended"))
            if state in ("succeeded", "failed", "stopped"):
                states[state] += 1
            else:
                # Old Universal atomic events contain no terminal verdict.
                issues.add(job_file)
            if isinstance(job.get("id"), str):
                key = job["id"]
                if key in completed:
                    issues.add(job_file)
                completed.add(key)
                if key in started and isinstance(job.get("receipt"), str) and job["receipt"] in programs:
                    program_jobs += 1

    expected = integer(report.get("jobs"), jobs)
    predicted = integer(report.get("predictions"), plans)
    if closed and (started - completed or jobs != expected or
                   ("reason" in report and "jobs" not in report and not safe_file(d / job_file))):
        issues.add(job_file)
    if closed and plans != predicted:
        issues.add(plan_file)
    complete = job_file not in issues and sum(states.values()) == expected
    if not jobs and expected:
        # Older Bridge archives can retain the aggregate after logs were removed.
        saved = obj(report.get("job_states"))
        for key in ("succeeded", "failed", "stopped"):
            if integer(saved.get(key)):
                states[key] = saved[key]
        complete = sum(states.values()) == expected
    sent, missing = _lite_counts(d, report, issues, dispatched, samples, jobs, commands,
                                complete and reconcile and jobs == expected)
    return dict(
        predictions=predicted,
        rejections=integer(report.get("rejections"), rejected if predicted == plans else None),
        program_predictions=integer(report.get("program_predictions"), program_plans),
        program_jobs=integer(report.get("program_jobs"), program_jobs),
        executed_jobs=integer(report.get("executed_jobs"), len(started)),
        commands=integer(report.get("commands"), commands), actions=actions,
        sent_commands=sent, unsampled_commands=missing,
        jobs=expected, job_states=dict(states), failed_jobs=states["failed"] if complete else None,
        last_job_port_ended=last_port_end if jobs and complete else None,
    )


def episode(d, now):
    issues = set()

    def get(name):
        return read(d / (name + ".json"), issues)

    def rows(name):
        return events(d / (name + ".jsonl"), issues)

    run, start, service = get("run"), get("start"), get("service-start")
    result, terminal = get("result"), get("terminal")
    ev, progress = get("port/eval"), get("steps")
    driver = alive(integer(run.get("pid")), d / "run.json")
    actor, port = child_alive(d / "actor.pid"), child_alive(d / "port.pid")
    group = run.get("group", result.get("group"))
    raw = result.get("reason") or terminal.get("reason")
    reason = raw if isinstance(raw, str) and raw in END | INVALID else ("other" if raw else None)
    score = flag(ev.get("success"))
    recorded = flag(result.get("official_success"))
    infra = flag(result.get("infra_error"))
    error = None
    if result:
        if infra or reason in INVALID or result.get("error") or ev.get("infra_error"):
            error = reason if reason in INVALID else "infra_error"
        elif score is None or recorded is None or infra is None or reason not in END:
            error = "incomplete_report"
        elif score != recorded or score != flag(result.get("success")):
            error = "score_mismatch"
        state = "invalid" if error else "finished"
    elif driver is False:
        state, error = "interrupted", "driver_exited_without_result"
        reason = reason or "interrupted"
    elif terminal:
        state = "finalizing"
    elif driver is None:
        state = "unknown" if run else "initializing"
    else:
        state = "running" if start else "precheck"

    ts = number(start.get("start"))
    stop = number(terminal.get("wall"))
    if not stop and (driver is False or result):
        times = []
        for name in (
            "run.json",
            "start.json",
            "steps.json",
            "actor.jsonl",
            "cells.jsonl",
            "actions.jsonl",
            "port/eval.json",
        ):
            try:
                if safe_file(d / name):
                    times.append((d / name).stat().st_mtime)
            except OSError:
                issues.add(name)
        stop = min(now, max(times, default=now))
    seconds = number(result.get("seconds"))
    if seconds is None:
        seconds = round(max(0, (stop or now) - ts), 1) if ts else 0
    tools = actor_errors = python_requests = cells = cells_ok = sams = 0
    for a in rows("actor"):
        tools += a.get("type") == "tool_call"
        python_requests += a.get("type") == "tool_call" and a.get("tool") == "ego_run_python"
        actor_errors += a.get("type") == "error"
    for c in rows("cells"):
        cells += 1
        cells_ok += c.get("ok") is True
        sams += c.get("ok") is True and c.get("sam") is True
    motion = motion_stats(d, issues, {"engine": run.get("engine"), **result}, closed=bool(result))
    hooks = Counter()
    for h in rows("hooks"):
        if h.get("event") == "runtime_fault":
            hooks["errors"] += 1
        elif h.get("event") == "runtime":
            phase = obj(h.get("decision")).get("phase")
            if phase in ("on_plan", "on_motion"):
                hooks["on_estimate"] += 1
                hooks[phase] += 1
    totals = obj(result.get("hooks"))
    pre = integer(service.get("npu_precheck"))
    nf = views = 0
    for batch in rows("npu_frames"):
        nf += 1
        if ts and pre is not None and nf > pre:
            views += integer(batch.get("batch"), 0)
    frames = integer(result.get("npu_frames")) if ts else 0
    if frames is None and pre is not None:
        frames = max(nf - pre, 0)
    # IsolatedRobot.close() copies these logs only after the process exits.
    # The host can already confirm tool requests, port steps and rendered frames.
    pending = not result and get("initial").get("isolated") is True
    row = dict(
        tag=d.name,
        g=group if group in GROUPS else None,
        index=integer(run.get("index"), result.get("index")),
        card=integer(run.get("npu"), result.get("device")),
        state=state,
        reason=reason,
        error=error,
        invalid=state in ("invalid", "interrupted"),
        infra_error=infra,
        port_success=score,
        official_success=recorded,
        success=flag(result.get("success")),
        injected_references=injected_references(d),
        alive=driver,
        actor_alive=actor,
        port_alive=port,
        seconds=seconds,
        steps=integer(ev.get("steps"), ev.get("take_action_cnt"), result.get("steps"), progress.get("steps")),
        limit=integer(
            ev.get("horizon_steps"), ev.get("step_lim"), result.get("limit"), progress.get("limit")
        ),
        tools=integer(result.get("tools"), tools),
        python_requests=(python_requests if "actor.jsonl" not in issues and safe_file(d / "actor.jsonl") else None),
        archive_pending=pending,
        actor_errors=actor_errors,
        cells=integer(result.get("cells"), cells),
        cells_ok=cells_ok,
        sam_cells=integer(result.get("sam_cells"), sams),
        location_results=integer(result.get("location_results"),sum(1 for _ in rows("locations"))),
        locate_calls=integer(result.get("locate_calls")),
        plans=motion["predictions"],
        rejected=motion["rejections"],
        jobs=motion["jobs"],
        failed_jobs=motion["failed_jobs"],
        job_states=motion["job_states"],
        last_job_port_ended=motion["last_job_port_ended"],
        actions=motion["actions"],
        commands=motion["commands"],
        sent_commands=motion["sent_commands"],
        unsampled_commands=motion["unsampled_commands"],
        hooks={k: integer(totals.get(k), hooks[k]) for k in HOOKS},
        npu_frames=frames,
        npu_views=views,
        npu_precheck=pre,
        npu_total=nf,
        read_issues=sorted(issues),
    )
    if pending:
        for key in ("cells", "cells_ok", "sam_cells", "location_results", "locate_calls", "plans",
                    "rejected", "jobs", "failed_jobs", "job_states", "last_job_port_ended", "actions",
                    "commands", "sent_commands", "unsampled_commands", "injected_references"):
            row[key] = None
        row["hooks"] = dict.fromkeys(HOOKS)
    return row


def snapshot(root):
    now = time.time()
    base = root / "runs"
    runs = []
    if base.is_dir() and not base.is_symlink():
        for d in sorted(base.iterdir()):
            if d.is_dir() and not d.is_symlink() and re.fullmatch("[a-zA-Z0-9_-]+", d.name):
                runs.append(episode(d, now))
    return dict(ts=round(now, 3), counts=dict(Counter(r["state"] for r in runs)), runs=runs)


if __name__ == "__main__":
    print(json.dumps(snapshot(Path(__file__).resolve().parent), allow_nan=False, separators=(",", ":")))
