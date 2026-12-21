"""Three bounded nominations against the frozen baseline. Finish on first promotion."""

import os
from actors96 import final
from experiment96 import (
    collect,
    compare,
    controls_private,
    delta,
    files,
    index,
    latest,
    paired,
    panel,
    policysha,
    summarize,
)
from link96 import HOSTS, STATE, call, endpoint, load, save
from pilot96 import pilot
from roles96 import base, model, note, path, propose
import traceback
from contextlib import contextmanager


@contextmanager
def exclusive():
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "campaign.lock", "a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def rows_for(rev):
    result = {}
    for r in index(latest()).values():
        k = r["g"], r["index"]
        if (
            k in panel
            and r.get("policy_revision") == rev
            and r["state"] == "finished"
            and "-repeat" not in r["tag"]
        ):
            result[k] = r
    return result


def choose(n, history):
    if n == 1:
        return [("robocasa", 37), ("libero", 85), ("libero", 86)]
    baseline = rows_for("base")
    used = {tuple(k) for h in history for k in h.get("targets", [])}
    losses = [k for k in panel if k in baseline and not baseline[k]["success"]]
    ranked = sorted(losses, key=lambda k: (k in used, baseline[k]["category"] != "false_completion"))
    if not ranked:
        raise RuntimeError("no observed failure to target")
    target = ranked[0]
    guards = [k for k in panel if k in baseline and baseline[k]["success"]]
    return [target] + sorted(guards, key=lambda k: (k[0] != target[0], k in used))[:2]


def repeat(n, v, cand, gains, paired_rows):
    if not gains:
        return {}
    measured = collect(n, {v: cand}, gains, "增益复测", repeat=True)[v]
    for k in gains:
        compare(paired_rows[v][k], measured[k])
    return measured


def decision(n, history, inherited):
    version = f"r{n:02d}"
    plan = path(n, "plan")
    targets = [tuple(k) for k in load(plan)["targets"]] if plan.exists() else choose(n, history)
    if not path(n, "evidence").exists():
        rows = collect(n, {"base": base}, targets, "候选基线")["base"]
        save(path(n, "evidence"), summarize(rows))
    if path(n, "review").exists():
        cand, review = load(path(n, "proposal")), load(path(n, "review"))
    else:
        cand, review = propose(n, base, history)
    item = dict(
        round=n,
        targets=targets,
        candidate=cand,
        feedback=review["feedback"],
        promoted=False,
        checks=inherited,
    )
    if not review["approve"]:
        return dict(item, outcome="预审驳回")
    checks = list(inherited)
    for c in review["checks"]:
        if c not in checks:
            checks.append(c)
    assert len(checks) > len(inherited)
    item["checks"] = checks
    versions = {"base": base, version: cand}
    pair = pilot(n, "base", base, checks, cand, targets)
    keys = list(pair["base"])
    changed = delta(pair, keys)
    gains = [k for k in changed["gains"] if k in panel]
    again = repeat(n, version, cand, gains, pair)
    data = dict(
        candidate_policy=cand, training=paired(pair, keys), comparison=changed, repeat=summarize(again)
    )
    save(path(n, "pilot-results"), data)
    note(n, f"第 {n} 轮 · Verifier 复核配对证据")
    judged = model(n, "verdict", final, (dict(review, checks=checks), data), history)
    item.update(verdict=judged, comparison=changed, replicated=[k for k in gains if again[k]["success"]])
    if changed["losses"]:
        return dict(item, outcome="训练或反例出现回退")
    if not gains or any(not x["success"] for x in again.values()):
        return dict(item, outcome="缺少可复现的训练增益")
    if not judged["approve"] or any(x["outcome"] != "pass" for x in judged["verdicts"]):
        return dict(item, outcome="存在未通过或未判定的反例")
    wide = collect(n, versions, list(panel), "全量训练对照")
    delta48 = delta(wide, panel)
    item["public48"] = delta48
    if delta48["losses"] or not delta48["gains"]:
        return dict(item, outcome="全量未通过")
    repeats = repeat(n, version, cand, delta48["gains"], wide)
    if not all(r["success"] for r in repeats.values()):
        return dict(item, outcome="全量增益未复现")
    full = dict(data, full_comparison=delta48, repeat=summarize(repeats))
    note(n, f"第 {n} 轮 · Verifier 复核全量结果")
    last = model(n, "confirmation", final, (dict(review, checks=checks), full), history)
    if not last["approve"] or any(x["outcome"] != "pass" for x in last["verdicts"]):
        return dict(item, outcome="全量复核未通过")
    private = controls_private()
    paired_private = collect(n, versions, list(private), "独立终审", private=True)
    audit = delta(paired_private, private)
    save(path(n, "private"), audit)
    if audit["losses"]:
        return dict(item, outcome="终审未通过")
    save(
        STATE / "approved.json",
        dict(version=version, policy=files(cand), sha256=policysha(cand), checks=checks),
    )
    return dict(item, promoted=True, outcome="完成晋升")


def campaign():
    for role in HOSTS:
        endpoint(role)
    status = STATE / "progress.json"
    if status.exists() and load(status).get("complete"):
        print("Campaign is complete. Use fresh state and worker directories for a new run.")
        return
    history = []
    inherited = []
    for n in range(1, 4):
        f = path(n, "decision")
        if not f.exists():
            item = decision(n, history, inherited)
            save(f, item)
        else:
            item = load(f)
        note(n, f"第 {n} 轮 · {item['outcome']}")
        if item["promoted"]:
            break
        if n < 3 and not any(not r["success"] for r in rows_for("base").values()):
            rows = collect(n, {"base": base}, list(panel), "补齐训练基线")["base"]
            if all(r["success"] for r in rows.values()):
                break
        inherited = item["checks"]
        history.append({k: v for k, v in item.items() if k not in ("checks", "public48")})
        history[-1]["inherited"] = inherited
    note(n, f"第 {n} 轮 · {item['outcome']}，等待基线收齐")
    baseline = collect(n, {"base": base}, list(panel), "基线收尾")["base"]
    save(
        STATE / "baseline.json",
        dict(count=len(baseline), passed=sum(v["success"] for v in baseline.values())),
    )
    for h in HOSTS:
        call(h, "drain")
    note(n, f"本批已结束 · {n} 轮，" + ("完成晋升" if item["promoted"] else "保留基线"), True)


if __name__ == "__main__":
    with exclusive():
        try:
            campaign()
        except Exception:
            traceback.print_exc()
            current = STATE / "progress.json"
            note(load(current)["round"] if current.exists() else 0, "控制器已暂停，请核对运行日志")
            raise
