"""Pair trials by the verified v2 case, initial state, Bridge revision and named policy."""

import hashlib, json, os, re, time
from evidence96 import instruction_hash
from roles96 import base, note, public
from baseline96 import policysha
from link96 import ROOT, STATE, call, load, save, snapshots
from collections import defaultdict
from catalog96 import panel as checked_panel

DESIGN = ROOT


def key(c):
    return (c["benchmark"], c["index"])


def host(k):
    return "robotwin" if k[0] == "robotwin" else "kitchen"


def onlycase(c):
    return {k: c[k] for k in ("benchmark", "index", "params", "fixed", "body")}


def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def files(p):
    return {k: p[k] for k in base}


catalog = {key(c): c for c in public}
panel = {
    key(c): c
    for c in checked_panel(
        DESIGN, "train", 48, "34bf436a7a4630c73cc7f010c76b5e48d5ae5483e5e1f53aa9c355586d73c422"
    )
}
assert len(panel) == 48 and all(onlycase(catalog[k]) == c for k, c in panel.items())


def controls_private():
    cases = checked_panel(
        DESIGN, "verifier_only", 12, "f58ce9b4c8dc23f8f10cad30bb1b1f1877a7c5d21e8d87752250675c131475ca"
    )
    rows = {key(r): r for r in cases}
    assert len(rows) == 12 and not rows.keys() & catalog.keys()
    return rows


def latest():
    snap = STATE / "snapshots.json"
    if not snap.exists() or time.time() - snap.stat().st_mtime > 60:
        return snapshots()
    return load(snap)


def index(s):
    return {r["tag"]: r for h in s.values() for r in h["runs"]}


def basename(rev, k, private=False, repeat=False):
    return (
        ("h-" if private else "")
        + ("b" if rev == "base" else rev)
        + f"-{k[0]}-{k[1]}"
        + ("-repeat" if repeat else "")
    )


def compare(a, b):
    """Fail closed on unverified inputs, even for two equally incomplete snapshots."""
    if (not a.get("caseSha256") or not a.get("sources") or
            any(a.get(k) != b.get(k) for k in ("caseSha256", "actual_seed", "sources", "cameraCalibration"))):
        raise ValueError("Mismatched case, initial state, source or camera")
    for row in (a, b):
        if type(row.get("limit")) is not int or row["limit"] <= 0 or row["limit"] != a["limit"]:
            raise ValueError("Missing or inconsistent action budget")
        if "actual_seed" not in row or (type(row["actual_seed"]) is not int and
                                        not (row.get("g") == "libero" and row["actual_seed"] is None)):
            raise ValueError("Missing or invalid initial state")
        if row.get("protocol_ok") is not True:
            raise ValueError("Unverified trial protocol. Preserve the result and do not score the pair.")
    task = a.get("instructionSha256")
    if not isinstance(task, str) or not re.fullmatch("[0-9a-f]{64}", task) or task != b.get("instructionSha256"):
        raise ValueError("Operator tasks differ or one is unverified. Do not score the pair.")


def memory_spec():
    """Allow legacy controllers to run without installing the optional package."""
    if os.getenv("RSI_WORLD_ICL", "off") == "off":
        return "off"
    from steward_rsi.evolution import memory_spec as pinned_memory
    return pinned_memory()


def control_votes():
    value = os.getenv("RSI_CONTROL_VOTES", "1")
    if value not in ("1", "3"):
        raise ValueError("RSI_CONTROL_VOTES must be 1 or 3")
    return int(value)


def majority(start, rows):
    """Select a real episode in fixed slot order. Never synthesize a trajectory."""
    if len(rows) != 3 or len({r["tag"] for r in rows}) != 3:
        raise ValueError("Require three independent controls")
    for row in rows:
        compare(rows[0], row)
        if row.get("promptSha256") != rows[0].get("promptSha256"):
            raise ValueError("Control prompts differ")
    passed = sum(row["success"] for row in rows) >= 2
    selected = next(row for row in rows if row["success"] == passed)
    receipt = dict(selected=selected["tag"], votes=[
        dict(tag=r["tag"], success=r["success"], sources=r["sources"], policy=r["policySha256"])
        for r in rows])
    path = STATE / "control-votes" / (start + ".json")
    if path.exists():
        if load(path) != receipt:
            raise ValueError("Frozen control votes changed")
    else:
        save(path, receipt)
    return selected


def collect(n, versions, targets, label, private=False, repeat=False, early=False):
    if early and (set(versions) != {'base'} or private or repeat):
        raise ValueError('Only public baseline discovery can stream')
    votes = 1 if private else control_votes()
    memory = memory_spec()
    source = controls_private() if private else catalog
    required = list(dict.fromkeys(targets))
    assert all(k in source for k in required)
    templates = {}
    for rev, payload in versions.items():
        if "robot" in payload:
            from research_policy import explorer_text
            templates[rev] = hashlib.sha256(explorer_text(payload).encode()).hexdigest()
    previous = None
    stalled = {}
    while True:
        snap = latest()
        for worker in snap.values():
            if worker.get("world_icl", "off") != memory:
                raise ValueError("Controller and worker World-ICL libraries differ")
        done = index(snap)
        pending = {t for s in snap.values() for t in s["pending"]}
        waiting = set()
        batch = defaultdict(list)
        results = {rev: {} for rev in versions}
        for rev, p in versions.items():
            for k in required:
                start = basename(rev, k, private, repeat)
                needed = votes if rev == "base" and not repeat else 1
                attempts = ("", "-try2", "-try3")
                if needed == 3:
                    attempts += ("-repeat", "-repeat-try2", "-repeat-try3")
                valid, outstanding = [], 0
                for suffix in attempts:
                    if len(valid) + outstanding == needed:
                        break
                    t = start + suffix
                    r = done.get(t)
                    if r and r["state"] == "finished":
                        assert r["policy_revision"] == rev and r["policySha256"] == policysha(p)
                        if rev in templates and (r.get("templateSha256") != templates[rev]
                                or not re.fullmatch("[a-f0-9]{64}", r.get("promptSha256") or "")):
                            raise ValueError("Missing or stale Explorer launch evidence")
                        if "core" in p:
                            from core96 import counters
                            counts = counters(r.get("native_core"))
                            if not counts or (rev == "base" and any(v["changed"] for v in counts.values())):
                                raise ValueError("Missing or inconsistent native decision counters")
                        assert r["caseSha256"] == sha(onlycase(source[k])) and r["npu_frames"] > 0
                        if (
                            type(r.get("success")) is not bool
                            or r.get("official_success") is not r["success"]
                        ):
                            raise ValueError("A measured pair requires a matching independent port score")
                        compare(r, r)  # Also applies to streamed controls before the first paired comparison.
                        if memory != "off" and not re.fullmatch("[a-f0-9]{64}", r.get("promptSha256") or ""):
                            raise ValueError("Missing memory launch evidence")
                        if r.get("world_icl", "off") != memory:
                            raise ValueError("Stale trial memory")
                        valid.append(r)
                        continue
                    if t in pending or (r and r["alive"]):
                        waiting.add(host(k))
                        outstanding += 1
                        continue
                    if r and r["invalid"]:
                        continue
                    if r:
                        raise RuntimeError("unsettled episode " + t)
                    job = dict(tag=t, g=k[0], i=k[1], revision=rev)
                    if k not in panel:
                        job["case"] = onlycase(source[k])
                    batch[host(k), rev].append(job)
                    outstanding += 1
                if len(valid) == needed:
                    results[rev][k] = valid[0] if needed == 1 else majority(start, valid)
                elif len(valid) + outstanding < needed:
                    raise RuntimeError("infrastructure retry limit for " + start)
        count = sum(map(len, results.values()))
        total = len(versions) * len(required)
        if count != previous:
            note(n, f"第 {n} 轮 · {label} {count}/{total}")
        previous = count
        for (h, rev), jobs in batch.items():
            call(
                h,
                "submit",
                jobs=jobs,
                revision=rev,
                policy=files(versions[rev]),
                baseSha256=policysha(base),
            )
        if early and votes == 1:
            # The first research draw may need two fallback failures in
            # addition to its two regular failures. Exhausted panels still
            # finish below, even when one class has fewer cases than requested.
            outcomes = [r["success"] for r in results["base"].values()]
            if any(outcomes) and outcomes.count(False) >= (4 if "robot" in base else 1):
                return results
        if count == total:
            for k in required:
                for v in results.values():
                    compare(v[k], next(iter(results.values()))[k])
            return results
        for role, status in snap.items():
            # Workers are often started in stages. Require evidence that a previously
            # registered supervisor is gone, with no other live lane in this role.
            lost = status.get("lost_lanes", [])
            if (role in waiting and lost and set(lost) == set(status["lanes"])
                    and not any(row.get("alive") for row in status["runs"])):
                now = time.monotonic()
                if now - stalled.setdefault(role, now) >= 180:
                    raise RuntimeError(f"{role} has queued work but no live supervisor on cards {lost}. "
                                       "Check lane logs and resume the allocated lanes.")
            else:
                stalled.pop(role, None)
        time.sleep(21)


def summarize(rows):
    tags = defaultdict(list)
    for k, r in rows.items():
        assert k in catalog and not r["tag"].startswith("h-")
        tags[host(k)].append(r["tag"])
    data = {}
    for h, items in tags.items():
        data.update(call(h, "evidence", tags=items))
    for k, r in rows.items():
        x = data[r["tag"]]
        assert x["state"] == "finished" and x["success"] == r["success"]
        x["catalog_description"] = catalog[k]["instruction"]
        if (not r.get("instructionSha256") or r["instructionSha256"] != x.get("instructionSha256")
                or r["instructionSha256"] != instruction_hash(x.get("instruction")) or x.get("protocol_ok") is not True):
            raise ValueError("Public operator task cannot be verified against the recorded port and prompt")
        if "source_hits" in r:
            x["source_hits"] = r["source_hits"]
        for field in ("promptSha256", "templateSha256"):
            if r.get(field):
                x[field] = r[field]
    return data


def paired(pair, keys):
    a, b = pair.values()
    return dict(parent=summarize({k: a[k] for k in keys}), candidate=summarize({k: b[k] for k in keys}))


def delta(pair, keys):
    a, b = pair.values()
    return dict(
        gains=[k for k in keys if not a[k]["success"] and b[k]["success"]],
        losses=[k for k in keys if a[k]["success"] and not b[k]["success"]],
        parent=sum(a[k]["success"] for k in keys),
        candidate=sum(b[k]["success"] for k in keys),
    )
