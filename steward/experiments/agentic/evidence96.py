"""Bounded public training evidence for explicitly named, closed Bridge runs.

No directory enumeration or simulator evaluation reads. Extra controller cases
must match the pinned public catalog. A shared reference means source injection.
An output marker is a report by a cell, not proof of a Python call or causation.
"""

from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import re
import sys

from telemetry import END, INVALID, events, flag, integer, motion_stats, number, obj, read, safe_file

ROOT = Path(__file__).resolve().parent
PANEL_SHA = "1a26e0fe5529a77fa9fa9a734d5cbe766c160ed4a5713f01e7b5014086f6bd08"
CATALOG_SHA = "d1d1795cfb0ba03f659670459e5bbb3f833fc599a072dba82040073304cc70f9"
FIELDS = ("benchmark", "index", "body", "fixed", "params")
TAG = re.compile(r"[A-Za-z0-9_-]{1,120}")
FRAME = re.compile(r"obs_[0-9a-f]{32}")
FUNCTION = re.compile(r"rsi_[A-Za-z0-9_]{1,36}")
DENIED = {"error": "not_public_or_incomplete"}
CATEGORIES = (
    END
    | INVALID
    | {
        "missing_protocol",
        "false_completion",
        "invalid_tool_json",
        "agent_done_without_success",
        "incomplete_evidence",
    }
)
DECISIONS = {
    "supported",
    "contradicted",
    "unknown",
    "confirmed",
    "unconfirmed",
    "uncertain",
    "pass",
    "fail",
    "ok",
    "inconclusive",
    "complete",
    "incomplete",
    "done",
    "reobserve",
    "remeasure",
    "recheck",
    "inspect",
    "verify",
    "retry",
    "correct",
    "adjust",
    "replan",
    "continue",
    "proceed",
    "pause",
    "stop",
    "abort",
    "reject",
    "request_agent",
    "hold",
    "accept",
    "allow",
    "blocked",
    "unsafe",
    "safe",
}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def catalog_match(case):
    """Verify the exact public catalog bytes before checking the five port fields."""
    path = ROOT / "public_catalog.json"
    try:
        if not safe_file(path):
            return False
        raw = path.read_bytes()
    except OSError:
        return False
    if hashlib.sha256(raw).hexdigest() != CATALOG_SHA:
        return False
    return any(all(row[k] == case[k] for k in FIELDS) for row in json.loads(raw))


def public_case(report, issues):
    panel = read(ROOT / "train_v2.json", issues)
    if (
        digest(panel) != PANEL_SHA
        or type(report.get("index")) is not int
        or report.get("trainSha256") != PANEL_SHA
        or report.get("split") != "train"
        or report.get("splitVersion") != "v2"
        or report.get("manifestSha256") != panel["manifestSha256"]
    ):
        return False
    case = {k: report.get(k) for k in FIELDS}
    if report.get("group") != case["benchmark"] or digest(case) != report.get("caseSha256"):
        return False
    if report.get("selection") == "panel":
        return case in panel["cases"]
    return report.get("selection") == "controller" and catalog_match(case)


def marker(result):
    """Expose only short, predefined decision labels under an RSI key."""
    for key, value in result.items():
        if key != "rsi" and not FUNCTION.fullmatch(key):
            continue
        for v in [
            value,
            *(
                obj(value).get(k)
                for k in ("advice", "recommendation", "decision", "action", "verdict", "status", "next")
            ),
        ]:
            if isinstance(v, str) and v.strip().lower() in DECISIONS:
                return v.strip().lower()
    return None


def shared_cells(d, issues):
    sources = {}
    counts = Counter()
    for event in events(d / "shared.jsonl", issues):
        component = event.get("component")
        refs = event.get("references")
        if component not in ("helpers.py", "guards.py") or not isinstance(refs, list):
            continue
        names = {f for f in refs if isinstance(f, str) and FUNCTION.fullmatch(f)}
        counts.update(names)
        sha = event.get("sha256")
        if component == "helpers.py" and isinstance(sha, str) and names:
            sources[sha] = sorted(names)
    reported, advice = 0, Counter()
    matched = failed = outputs = single = 0
    last = deque(maxlen=4)
    parent = d / "perception-python"
    for i, row in enumerate(events(d / "cells.jsonl", issues), 1):
        name = row.get("frame")
        if not isinstance(name, str) or not FRAME.fullmatch(name):
            continue
        frame = parent / name
        if parent.is_symlink() or frame.is_symlink():
            continue
        sha = read(frame / "manifest.json", issues).get("program_sha256")
        linked = isinstance(sha, str) and sha in sources
        if row.get("ok") is not True:
            failed += linked
            continue
        value = read(frame / "result.json", issues, cell_result=True)
        wp = value.get("waypoints")
        if isinstance(wp, list) and wp:
            outputs += 1
            single += len(wp) == 1
        if not linked:
            continue
        matched += 1
        label = marker(value)
        if label:
            advice[label] += 1
        if any(k == "rsi" or FUNCTION.fullmatch(k) for k in value):
            reported += 1
        last.append(dict(cell=i, advice=label, waypoints=len(wp) if isinstance(wp, list) else 0))
    return dict(
        references=dict(counts.most_common(6)),
        helper_cells_ok=matched,
        helper_cells_failed=failed,
        reported_cells=reported,
        advice=dict(advice.most_common(6)),
        last_helper_cells=list(last),
        waypoint_cells=outputs,
        single_point_cells=single,
    )


def actions(d, issues, report=None):
    kinds, interventions = Counter(), Counter()
    last = deque(maxlen=6)

    def record(cmd):
        parts = [key for key in ("base", "tcp", "joints") if key in cmd]
        # Distinguish gripper actions from arm motion and never infer active sides from the task.
        joints = obj(cmd.get("joints"))
        for side, prefix in (("L", "fl"), ("R", "fr")):
            if any(type(x := joints.get(f"{p}_joint{i}")) in (int, float) and -1e12 < x < 1e12
                   for p in (prefix, side) for i in range(1, 7)):
                parts.append(side + "-arm")
        if "gripper" in cmd:
            g = cmd["gripper"]
            if isinstance(g, dict):
                for arm in ("L", "R"):
                    if arm in g:
                        parts.append(arm + "-" + (g[arm] if g[arm] in ("open", "close") else "grip"))
            else:
                parts.append(g if g in ("open", "close") else "grip")
        kinds.update(parts)
        last.append("+".join(parts) or "other")

    motion = motion_stats(d, issues, report or {}, on_command=record)
    motion["plans"] = motion.pop("predictions")
    motion["rejected"] = motion.pop("rejections")
    for row in events(d / "hooks.jsonl", issues):
        decision = obj(row.get("decision"))
        if row.get("event") != "runtime":
            continue
        proposal = obj(decision.get("proposal"))
        if decision.get("phase") == "on_plan" and proposal.get("reject"):
            interventions["veto"] += 1
        if decision.get("phase") == "on_motion" and proposal.get("action") in ("pause", "request_agent"):
            interventions[proposal["action"]] += 1
    return dict(
        command_parts=dict(kinds),
        last_commands=list(last),
        interventions=dict(interventions),
        **motion,
    )


def operator_text(d, expected):
    """Return only a verified public task, never a prompt suffix, guide or model response."""
    path = d / "task.txt"
    if not safe_file(path) or not expected:
        return None
    try:
        with path.open(encoding="utf8") as stream:
            start = stream.read(2400)
        prefix = "操作员任务："
        if not start.startswith(prefix):
            return None
        text, boundary, _ = start[len(prefix):].partition("\n")
        if (not boundary or not text.strip() or len(text.encode("utf8")) > 2048
                or not text.isprintable() or instruction_hash(text) != expected or re.search(
                    r"(?i)api[-_ ]?key|password|authorization|bearer |access[-_ ]?token|secret[-_ ]?key|"
                    r"\bsk-[a-z0-9_-]{12,}|[a-z]:[/\\]|/(?:home|root|mnt|etc)/", text)):
            return None
        return text
    except (ValueError, OSError, RecursionError):
        return None


def instruction_hash(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest() if isinstance(text, str) and text else None


def completion_flags(records, reason, score, valid, issues):
    """Only an intact actor final's first line can make a completion claim."""
    fragments = []
    for record in records:
        if record.get("type") != "final":
            continue
        text = record.get("text")
        if not isinstance(text, str) or record.get("truncated"):
            issues.add("actor.jsonl")
        else:
            fragments.append(text)
    partial = "actor.jsonl" in issues
    final = "" if partial else "".join(fragments).strip()
    first = final.splitlines()[0].strip() if final else ""
    claim = {"TASK_COMPLETE": True, "TASK_UNCONFIRMED": False}.get(first)
    early = valid and reason == "agent_done" and score is False
    return dict(
        agent_done_without_success=early,
        final_present=None if partial else bool(final),
        completion_claimed=claim,
        false_completion=early and claim if valid and claim is not None else None,
    )


def evidence(tag, *, root=None):
    """Return one approved public training summary, or a uniform denial."""
    if not isinstance(tag, str) or not TAG.fullmatch(tag) or tag.lower().startswith("h-"):
        return DENIED.copy()
    d = (ROOT if root is None else root) / "runs" / tag
    if d.parent.is_symlink() or d.is_symlink():
        return DENIED.copy()
    issues = set()
    r = read(d / "result.json", issues)
    if not r or not public_case(r, issues):
        return DENIED.copy()
    out = dict(g=r["group"], index=r["index"], seconds=number(r.get("seconds")))
    out["params"] = r["params"]
    out["caseSha256"] = r["caseSha256"]
    out["actual_seed"] = integer(r.get("actual_seed"))
    for key in ("reason", "category"):
        text = r.get(key)
        out[key] = text if isinstance(text, str) and text in CATEGORIES else "other"
    for key in (
        "success",
        "official_success",
        "infra_error",
        "protocol_ok",
        "completion_claimed",
        "final_present",
        "false_completion",
        "invalid_tool_json",
    ):
        out[key] = flag(r.get(key))
    valid = (
        out["infra_error"] is False
        and out["official_success"] is not None
        and out["reason"] in END
        and out["success"] == out["official_success"]
    )
    out["state"] = "finished" if valid else "invalid"
    if valid:
        spoken = operator_text(d, r.get("instructionSha256"))
        out.update(instruction=spoken, instructionSha256=instruction_hash(spoken))
    # Old native reports hardcoded false_completion=False without parsing the final.
    # Recover flags for public evidence only. Do not reclassify archived runs.
    if valid and "completion_claimed" not in r:
        actor = d / "actor.jsonl"
        if not safe_file(actor):
            issues.add(actor.name)
        out.update(completion_flags(events(actor, issues), out["reason"], out["official_success"], valid, issues))
    elif out["completion_claimed"] is None:
        out["false_completion"] = None
    for key in (
        "steps",
        "limit",
        "tools",
        "cells",
        "cells_ok",
        "sam_cells",
        "locate_calls",
        "location_results",
        "actor_errors",
        "tool_errors",
        "hook_faults",
        "hook_validation_errors",
    ):
        out[key] = integer(r.get(key))
    out["hooks"] = {
        k: integer(obj(r.get("hooks")).get(k), 0) for k in ("on_estimate", "on_plan", "on_motion", "errors")
    }
    if "native_core" in r:
        from core96 import counters
        out["native_core"] = counters(r["native_core"])
    out["shared"] = shared_cells(d, issues)
    out.update(actions(d, issues, r))
    out["partial_log"] = bool(issues) or r.get("partial_log") is True
    for section, key in (
        (out["shared"], "last_helper_cells"),
        (out, "last_commands"),
        (out["shared"], "references"),
        (out, "command_parts"),
        (out["shared"], "advice"),
        (out, "job_states"),
        (out, "hooks"),
    ):
        if len(json.dumps(out)) <= 2200:
            break
        out["truncated"] = True
        section.pop(key, None)
    if valid and "source_hits" in r:
        from research_evidence import verifier_access
        out["explorer_access"] = verifier_access(d, r)
    return out


if __name__ == "__main__":
    tags = sys.argv[1:]
    if not tags or any(not TAG.fullmatch(tag) for tag in tags):
        raise SystemExit("Usage: python -B evidence96.py TAG [TAG ...]")
    print(json.dumps({tag: evidence(tag) for tag in tags}, allow_nan=False, separators=(",", ":")))
