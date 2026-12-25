"""Public, aggregate counts for the optional validation matrix and the two status links."""

from collections import Counter

from cases import CASES

BENCHMARKS = {"robotwin": "RoboTwin", "libero": "LIBERO", "robocasa": "RoboCasa"}
TOTAL = sum(len(group) for group in CASES.values())
INCOMPLETE = {"agent_done", "horizon_done", "timeout"}
REASONS = {
    "passed": "通过", "agent_done": "智能体结束", "horizon_done": "模拟器结束",
    "timeout": "任务超时", "infrastructure_timeout": "容器超时", "error": "执行异常",
    "missing_live_response": "缺少模型响应", "dependency_mismatch": "依赖不匹配",
}


def category(status):
    """Match the extension worker's three verdict categories."""
    if status == "passed":
        return "passed"
    return "incomplete" if status in INCOMPLETE else "error"


def statistics(rows):
    """Keep missing provider counts distinct from zero and unrun cases distinct from failures."""
    totals = Counter(category(row["status"]) for row in rows)
    scores = []
    for group, name in BENCHMARKS.items():
        results = [row for row in rows if row["benchmark"] == group]
        scores.append({"name": name, "total": len(CASES[group]), "done": len(results),
                       "passed": sum(row["status"] == "passed" for row in results)})
    usage = []
    for key, name in (("deepseek", "DeepSeek"), ("sam", "SAM")):
        values = [row[key] for row in rows if type(row.get(key)) is int]
        usage.append({"name": name, "total": sum(values) if values else None, "recorded": len(values)})
    return {"passed": totals["passed"], "incomplete": totals["incomplete"], "errors": totals["error"],
            "done": len(rows), "total": TOTAL, "scores": scores, "usage": usage}


def extension_summary(rows, fallback):
    """Keep infrastructure messages for interrupted runs and never publish task text."""
    if len(rows) != TOTAL:
        return fallback
    stats = statistics(rows)
    scores = [f"{entry['name']} {entry['passed']}/{entry['total']}" for entry in stats["scores"]]
    errors = stats["errors"]
    return " | ".join([f"{stats['passed']}/{TOTAL} passed", *scores,
                       f"{stats['incomplete']} incomplete", f"{errors} error{'s' if errors != 1 else ''}"])


def visible_rows(rows, benchmark, result):
    """Filter the task table without changing the overall scores."""
    for row in rows:
        group = row["benchmark"]
        status = row["status"]
        kind = category(status)
        if (benchmark and benchmark != group) or (result and result != kind):
            continue
        reason = REASONS.get(status, REASONS["error"])
        if status == "horizon_done" and row.get("steps") is not None and row["steps"] == row.get("limit"):
            reason = "达到步数上限"
        yield {**row, "dataset": BENCHMARKS.get(group, group), "kind": kind, "reason": reason}
