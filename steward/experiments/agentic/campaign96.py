"""Refine candidates against one frozen baseline. Open the private panel at most once."""

import os
import json
import sys
import random
import re
import secrets
from actors96 import final
from lite_policy import experiment_engine
from experiment96 import (
    collect,
    control_votes,
    memory_spec,
    compare,
    controls_private,
    delta,
    files,
    catalog,
    paired,
    panel,
    policysha,
    summarize,
)
from link96 import HOSTS, STATE, call, endpoint, load, save
from pilot96 import pilot
import correctness96
from roles96 import base, model, note, path, propose
from promotion96 import (
    RULESET,
    promotion_rules,
    pilot_stage,
    transfer,
    shareable,
    skill,
    no_exposure,
    prompt_change,
    reassess,
    private_totals,
)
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


SAMPLING = "public-random-2-fail-1-pass-2-previous-v1"


def _previous_outcomes(n, baseline, candidate):
    """Last verified public observation per case, in development -> trial -> retest order."""
    version = f"r{n:02d}"
    outcomes = {}

    def record(tag, row, rev, policy, kind):
        k = row.get("g"), row.get("index")
        if (type(k[1]) is not int or k not in baseline or k not in panel or
                row.get("tag", tag) != tag or row.get("state") != "finished" or
                row.get("policy_revision") != rev or row.get("policySha256") != policy or
                row.get("infra_error") is not False or row.get("protocol_ok") is not True or
                type(row.get("success")) is not bool or row["success"] is not row.get("official_success")):
            return
        suffix = "-repeat" if kind == "repeat" else ""
        if tag not in {f"{rev}-{k[0]}-{k[1]}{suffix}{retry}" for retry in ("", "-try2", "-try3")}:
            return
        control = baseline[k]
        fields = ("caseSha256", "actual_seed", "limit", "instructionSha256")
        if any(field not in row or field not in control or type(row[field]) is not type(control[field])
               or row[field] != control[field] for field in fields):
            return
        # Pilot summaries are written only after collect() independently verifies
        # NPU, source and calibration. Snapshot/transfer records carry those fields.
        if kind == "development" or "sources" in row:
            if type(row.get("npu_frames")) is not int or row["npu_frames"] <= 0:
                return
            try:
                compare(control, row)
            except ValueError:
                return
        outcomes[k] = dict(key=list(k), tag=tag, source=kind, success=row["success"], policy=policy)

    # A proposal, preflight approval or clipped notebook string is not a score.
    # Join the approved exploration to its completed public worker snapshot.
    snapshots = STATE / "snapshots.json"
    if snapshots.exists() and (STATE / "research").is_dir():
        runs = {r["tag"]: r for host in load(snapshots).values() for r in host["runs"]
                if r["tag"].startswith(f"x{n:02d}")}
        probes = []
        for root in (STATE / "research").glob(f"{version}-*"):
            label = re.fullmatch(r"draft|rewrite(?:-([0-9]+))?", root.name[4:])
            if not label or not (root / "log.json").is_file():
                continue
            attempt = 0 if root.name.endswith("-draft") else int(label[1] or 1)
            for entry in load(root / "log.json"):
                m = entry.get("measurement") or {}
                tag = m.get("tag", "")
                if (entry.get("op") != "explore" or entry.get("error") or entry.get("blocked")
                        or m.get("kind") != "exploration" or m.get("scored") is not False):
                    continue
                rev = tag.split("-", 1)[0]
                if not re.fullmatch(f"x{n:02d}{attempt}[01]", rev):
                    continue
                spec, audit = root / f"{rev}.json", root / f"{rev}-audit.json"
                if not spec.is_file() or not audit.is_file() or load(audit).get("allow") is not True:
                    continue
                trial = load(spec)
                k = tuple(trial["case"])
                if k in baseline and trial["revision"] == rev and trial["policy"] == entry.get("policy"):
                    probes.append((attempt, int(rev[-1]), tag, rev, trial["policy"], k))
        for _, _, tag, rev, policy, k in sorted(probes):
            # A stale dashboard must never resurrect an earlier failed attempt.
            outcomes.pop(k, None)
            row = runs.get(tag)
            if row and (row.get("g"), row.get("index")) == k:
                record(tag, row, rev, policy, "development")

    trial = path(n, "pilot-results")
    data = load(trial) if trial.exists() else {}
    transfer_file = path(n, "transfer")
    wide = load(transfer_file).get("runs", {}) if transfer_file.exists() else {}
    policy = policysha(candidate) if data or wide else None
    for kind, group in (
        ("formal", data.get("training", {}).get("candidate", {})),
        ("formal", wide.get("candidate", {})),
        ("repeat", data.get("repeat", {})),
        ("repeat", wide.get("repeated", {})),
    ):
        for tag, row in group.items():
            if tag.startswith(version + "-"):
                record(tag, row, version, policy, kind)
    return [outcomes[k] for k in sorted(outcomes)]


def _sample(baseline, seed, previous):
    """Reserve previous failures first so the initial random draw cannot consume them."""
    rng = random.Random(seed)
    failed = sorted(k for k, r in baseline.items() if r["success"] is False)
    passed = sorted(k for k, r in baseline.items() if r["success"] is True)
    carried = []
    for development in (False, True):
        pool = [r for r in previous if (r["source"] == "development") == development
                and r["success"] is False]
        rng.shuffle(pool)
        for row in pool:
            k = tuple(row["key"])
            if len(carried) == 2:
                break
            if k in failed and len(failed) > 2:
                failed.remove(k)
            elif k in passed and len(passed) > 1:
                passed.remove(k)
            else:
                continue
            carried.append(row)
    rng.shuffle(failed)
    rng.shuffle(passed)

    def control(k, source):
        return dict(key=list(k), source=source, success=baseline[k]["success"], tag=baseline[k]["tag"])

    picks = [control(k, "baseline_failure") for k in failed[:2]]
    picks += [control(k, "baseline_success") for k in passed[:1]]
    picks += carried
    needed = 2 - len(carried)
    picks += [control(k, "baseline_fallback") for k in failed[2:2 + needed]]
    return dict(rule=SAMPLING, seed=seed, previous=previous, sources=picks, missing=5 - len(picks))


def choose(baseline, history, *, n=None, parent=None):
    """Pin the research draw alongside its parent. Keep the small legacy sampler unchanged."""
    if "robot" in base and n is not None:
        file = path(n, "input")
        if file.exists():
            saved = load(file)["selection"]
            seed, previous = saved["seed"], saved["previous"]
        else:
            seed = secrets.randbits(53)
            previous = _previous_outcomes(n - 1, baseline, history[-1]["candidate"]) if n > 1 else []
        selection = _sample(baseline, seed, previous)
        targets = [item["key"] for item in selection["sources"]]
        checkpoint(file, dict(targets=targets, parent=policysha(parent), selection=selection))
        return [tuple(k) for k in targets]

    used = {tuple(k) for h in history for k in h["targets"]}
    losses = [k for k, row in baseline.items() if not row["success"]]
    target = min(losses, key=lambda k: (k in used, baseline[k].get("category") != "false_completion"))
    controls = [k for k in baseline if baseline[k]["success"]]
    return [target] + sorted(controls, key=lambda k: (k in used, k[0] != target[0]))[:2]


def repeat(n, version, cand, change, paired_rows, *, private=False):
    keys = change["gains"] + change["losses"]
    if not keys:
        return {}, {}, set()
    label = "独立终审复测" if private else "新增与退步对称复测"
    measured = collect(n, {version: cand}, keys, label, repeat=True, private=private)[version]
    for k in keys:
        compare(paired_rows[version][k], measured[k])
    results = {k: r["success"] for k, r in measured.items()}
    excluded = no_exposure(base, cand, paired_rows["base"], paired_rows[version], measured,
                           rules=campaign_rules())
    return measured, results, excluded


def checkpoint(file, expected):
    """Do not silently resume a different evaluation protocol or proposal."""
    if file.exists():
        if load(file) != expected:
            raise RuntimeError(f"Changed evaluation inputs in {file.name}. Use fresh RSI state.")
    else:
        save(file, expected)


def campaign_rules():
    manifest = STATE / "protocol.json"
    if not manifest.exists():
        return RULESET
    record = load(manifest)
    if "rules" not in record:
        raise ValueError("Campaign protocol lacks a promotion rule")
    return promotion_rules(record)


def artifact(version, candidate, stage):
    return dict(
        version=version,
        stage=stage,
        policy=files(candidate),
        sha256=policysha(candidate),
        baseline=policysha(base),
        rules=campaign_rules(),
    )


def public_history(item):
    # No holdout scores, task IDs, or gate outcomes go to a role.
    fields = (
        "round",
        "targets",
        "candidate",
        "review",
        "verdict",
        "comparison",
        "replicated",
        "confirmation",
        "transfer",
        "stage",
    )
    public = {k: item[k] for k in fields if k in item}
    if item.get("closed") or item.get("stage") == "shared":
        public["stage"] = "candidate"
    return public


def _fixed_round_limit():
    """An explicit round budget is a creation-time choice, never an extension."""
    requested = os.getenv("RSI_ROUND_LIMIT")
    if requested is not None:
        if not re.fullmatch(r"[1-9][0-9]?", requested):
            raise ValueError("RSI_ROUND_LIMIT must be a decimal integer from 1 to 99")
        requested = int(requested)
    manifest = STATE / "protocol.json"
    if manifest.exists():
        record = load(manifest)
        frozen = record.get("round_limit")
        if "round_limit" in record and (type(frozen) is not int or not 1 <= frozen <= 99):
            raise ValueError("Invalid round_limit in protocol.json")
        if requested is not None and requested != frozen:
            raise ValueError("RSI_ROUND_LIMIT conflicts with the frozen protocol. Use fresh RSI state.")
        requested = frozen
    if requested is not None and (STATE / "continuation.json").exists():
        raise ValueError("RSI_ROUND_LIMIT cannot be combined with continuation.json")
    return requested


def round_limit():
    """Resume from the recorded round, without adding another extension on restart."""
    fixed = _fixed_round_limit()
    if fixed is not None:
        return fixed
    file = STATE / "continuation.json"
    if not file.exists():
        return 3
    plan = load(file)
    start, extra = plan["resume_round"], plan["additional_rounds"]
    if (type(start) is not int or type(extra) is not int or min(start, extra) < 1
            or start + extra > 99 or start + extra < 3
            or plan["baseline"] != policysha(base) or not path(start, "input").exists()):
        raise ValueError("Continuation does not match the frozen campaign")
    return start + extra


def terminal_used(n):
    # Never open another evaluation after the first terminal audit. A restart of
    # the same round uses the same tags and pinned candidates.
    return any(path(i, "private").exists() for i in range(1, n))


def _coverage_receipt(row):
    from evidence96 import digest
    from core96 import counters
    receipt = {}
    if "source_lines" in row:
        receipt["source_lines_sha256"] = digest(row["source_lines"])
    native = counters(row.get("native_core"))
    if native:
        receipt["native_core"] = native
    return receipt


def public_behavior(rows, ledger=None):
    """Keep episode IDs and input digests in the public archive, separate from the Verifier prompt."""
    summaries = summarize(rows)
    traces = {}
    common = ("g", "index", "state", "success", "official_success", "infra_error",
              "protocol_ok", "caseSha256", "instructionSha256", "actual_seed", "limit")
    for k, row in rows.items():
        summary = summaries[row["tag"]]
        # Missing or inconsistent historical data cannot prove a match. It may
        # not change a score or stop a running campaign during diagnostics.
        if ledger is not None and all(
            key in summary and key in row and type(summary[key]) is type(row[key]) and summary[key] == row[key]
            for key in common
        ):
            ledger[row["tag"]] = {
                **{key: row[key] for key in common},
                **_coverage_receipt(row),
                **{key: row.get(key) for key in ("policy_revision", "policySha256", "sources",
                                                "templateSha256", "promptSha256",
                                                "npu_frames", "cameraCalibration")},
                "params": summary.get("params"),
            }
        shared = summary.get("shared", {})
        trace = {
            field: summary[field]
            for field in (
                "reason",
                "instruction",
                "instructionSha256",
                "steps",
                "limit",
                "false_completion",
                "commands",
                "sent_commands",
                "unsampled_commands",
                "locate_calls",
                "location_results",
                "native_core",
                "source_hits",
                "explorer_access",
                "last_job_port_ended",
                "interventions",
                "partial_log",
                "truncated",
            )
            if field in summary
        }
        trace["shared"] = {
            field: shared[field]
            for field in ("references", "helper_cells_ok", "helper_cells_failed", "advice")
            if field in shared
        }
        traces[k] = trace
    return traces


def _pilot_archive(data, pair, repeats, version):
    """Record which policy ran each public attempt without changing the Verifier input."""
    def identified(group, rows):
        raw = {r["tag"]: r for r in rows.values()}
        # Do not replace a conflicting summary. The offline audit must see the conflict.
        return {tag: {**{k: raw[tag][k] for k in ("tag", "policy_revision", "policySha256",
                                                 "templateSha256", "promptSha256")
                         if tag in raw and k in raw[tag]}, **_coverage_receipt(raw.get(tag, {})), **summary}
                for tag, summary in group.items()}

    groups = data["training"]
    training = dict(groups, parent=identified(groups["parent"], pair["base"]),
                    candidate=identified(groups["candidate"], pair[version]))
    return dict(data, training=training, repeat=identified(data["repeat"], repeats))


def _archive_exposure(n, phase, pair, repeats, data):
    """Retain public inputs for retrospective credit checks, outside all model prompts."""
    if "robot" not in base or not repeats:
        return
    from evidence96 import digest
    from research_policy import original, source
    from research_workspace import readable_files

    # Keep one allowlisted source projection per campaign. Offline auditing
    # must never resolve paths supplied by an archived program against the host.
    frozen = STATE / "public-frozen-policy.json"
    if not frozen.exists():
        save(frozen, dict(policy=files(base), originals={k: original(k) for k in readable_files(source())}))
    version = f"r{n:02d}"
    runs = {}
    for arm in (pair["base"], pair[version], repeats):
        for key in repeats:
            row = arm[key]
            tag = row["tag"]
            if tag.startswith("h-"):
                raise ValueError("Only public comparisons can be archived")
            runs[tag] = {field: row[field] for field in (
                "policySha256", "caseSha256", "instructionSha256", "actual_seed", "limit", "success",
                "source_hits", "source_lines", "native_core", "injected_references", "templateSha256", "promptSha256",
            ) if field in row}
    save(path(n, phase + "-exposure"), dict(measurement=digest(data), runs=runs))


def decision(n, history, baseline):
    version = f"r{n:02d}"
    # A new draft can improve the previous nomination. Only the frozen baseline
    # supplies the actual arm of the paired experiment.
    prior = history[-1] if history else None
    parent = files(prior["candidate"]) if prior and prior["stage"] != "rejected" else base
    targets = choose(baseline, history, n=n, parent=parent)
    if "robot" not in base:
        checkpoint(path(n, "input"), dict(targets=[list(k) for k in targets], parent=policysha(parent)))
    if not path(n, "evidence").exists():
        save(path(n, "evidence"), summarize({k: baseline[k] for k in targets}))
    cand, review = propose(n, parent, history, targets, {k: r["success"] for k, r in baseline.items()})
    checks = review["checks"]
    item = dict(
        round=n,
        targets=targets,
        candidate=cand,
        review=review,
        promoted=False,
        stage="draft",
        checks=checks,
        parent=policysha(parent),
    )
    if review["decision"] in ("keep","rollback"):
        return dict(item, stage=review["decision"], outcome=review["feedback"])
    if review["decision"] == "reject":
        return dict(item, stage="rejected", outcome="违规提案退回")
    save(path(n, "draft"), artifact(version, cand, "draft"))
    if review["decision"] != "trial":
        return dict(item, outcome="保留草稿，继续抽象与修订")

    certificate = None
    if "robot" in base and correctness96.enabled(STATE):
        certificate = correctness96.certify(n, base, parent, cand, review, state=STATE)
        if certificate:
            item["repair"] = certificate
    versions = {"base": base, version: cand}
    pair = pilot(n, "base", base, checks, cand, targets)
    keys = list(pair["base"])
    changed = delta(pair, keys)
    again, results, excluded = repeat(n, version, cand, changed, pair)
    pilot_check = reassess(changed, results, unexposed=excluded)
    replicated = pilot_check["repeated"]
    data = dict(
        candidate_policy=cand,
        training=paired(pair, keys),
        comparison=changed,
        repeat=summarize(again),
        recheck=pilot_check,
    )
    archive = _pilot_archive(data, pair, again, version)
    save(path(n, "pilot-results"), archive)
    _archive_exposure(n, "pilot", pair, again, archive)
    note(n, f"第 {n} 轮 · Verifier 评估迁移实效并给出下一版修改建议")
    if certificate and certificate.get("passed") is True:
        from research_policy import diff
        data["verified_repair"] = dict(certificate, frozen_diff=diff(base, cand))
    def assess(kind, observations):
        inputs = review, observations
        return correctness96.assessment(STATE, n, kind, inputs, lambda: model(n, kind, final, inputs, history))

    judged = assess("verdict", data)
    repair_pilot = correctness96.approved(certificate, policysha(cand), judged, pilot_check)
    item.update(
        verdict=judged,
        comparison=changed,
        replicated=replicated,
        stage="candidate" if repair_pilot else pilot_stage(changed, replicated, unexposed=excluded),
    )
    if item["stage"] == "draft":
        return dict(item, outcome="保留草稿，尚无接触改动的新增成功")
    save(
        path(n, "candidate"),
        dict(
            artifact(version, cand, "candidate"),
            comparison=changed,
            replicated=replicated,
            guidance_for_revision=judged["improvement"],
        ),
    )
    if not replicated and not repair_pilot:
        return dict(item, outcome="保留候选，试点新增成功尚未复现")

    wide = collect(n, versions, list(panel), "候选全量配对")
    delta48 = delta(wide, panel)
    repeats, results, excluded = repeat(n, version, cand, delta48, wide)
    examples = targets + [k for old in history for k in old["targets"]]
    joint = prompt_change(base, cand) == "joint"
    score = transfer(delta48, results, examples, panel, unexposed=excluded, joint=joint,
                     rules=campaign_rules())
    item.update(public48=delta48, transfer=score)
    # Keep the 48-task denominator fixed. No extra credit for selected pilot
    # counterexamples, repeat runs or infrastructure retries.
    runs = dict(baseline={}, candidate={}, repeated={})
    control_trace = public_behavior(wide["base"], runs["baseline"])
    candidate_trace = public_behavior(wide[version], runs["candidate"])
    repeat_trace = public_behavior(repeats, runs["repeated"])
    measured = [
        dict(
            benchmark=k[0],
            index=k[1],
            skill=skill(panel[k]),
            instruction=control_trace[k].pop("instruction", None),
            catalog_description=catalog[k]["instruction"],
            baseline=wide["base"][k]["success"],
            candidate=wide[version][k]["success"],
            repeated=repeats[k]["success"] if k in repeats else None,
            behavior=dict(
                baseline=control_trace[k], candidate=candidate_trace[k], repeated=repeat_trace.get(k)
            ),
        )
        for k in panel
    ]
    full = dict(data, public_panel=measured, transfer=score)
    transfer_data = dict(score=score, pairs=measured, runs=runs)
    save(path(n, "transfer"), transfer_data)
    _archive_exposure(n, "panel", wide, repeats, transfer_data)
    note(n, f"第 {n} 轮 · Verifier 复核跨技能收益和适用边界")
    item["confirmation"] = assess("confirmation", full)
    repair_panel = (not score["eligible"] and correctness96.approved(
        certificate, policysha(cand), item["confirmation"], score)
        and correctness96.endorsed(certificate, policysha(cand), judged))
    if not score["eligible"] and not repair_panel:
        return dict(item, outcome="保留候选，" + "，".join(score["reasons"]))

    if terminal_used(n):
        return dict(item, outcome="保留候选，本批独立终审已使用，本轮仅报告公开结果")
    private = controls_private()
    pairs = collect(n, versions, list(private), "独立终审", private=True)
    raw = delta(pairs, private)
    _, results, excluded = repeat(n, version, cand, raw, pairs, private=True)
    audit = private_totals(raw, results, unexposed=excluded)
    if "joint_policy" in score:
        audit["joint_stable_net"] = private_totals(raw, results)["stable_net"]
    save(path(n, "private"), audit)
    if repair_panel:
        if audit["stable_net"] < 0 or audit["repeated_losses"]:
            return dict(item, outcome="保留候选，正确性修复未通过独立终审", closed=True)
    elif not shareable(score, audit):
        return dict(item, outcome="保留候选，独立留出复现退步超过复现收益", closed=True)
    route = "correctness" if repair_panel else "performance"
    item["promotion_route"] = route
    save(
        STATE / "approved.json",
        dict(
            artifact(version, cand, "shared"),
            transfer=score,
            checks=checks,
            diagnostics=item["confirmation"],
            promotion_route=route,
            **({"verified_repair": certificate, "pilot_assessment": judged["repair_assessment"]}
               if repair_panel else {}),
        ),
    )
    return dict(item, promoted=True, stage="shared",
                outcome="正确性修复晋升，未计新增成功" if repair_panel else "晋升共享基线", closed=True)


def discovery(n):
    """Pin each discovery snapshot for deterministic recovery while lanes keep running."""
    f = path(n, "discovery")
    if os.getenv("RSI_LITE_BIDIRECTIONAL") != "1":
        return collect(n, {"base":base}, list(panel), "冻结基线")["base"]
    keys = list(panel)
    if f.exists():
        keys = [tuple(x["key"]) for x in load(f)]
        if len(keys) != len(set(keys)) or not set(keys) <= panel.keys():
            raise ValueError("Discovery must contain only public panel tasks")
    rows = collect(n, {"base": base}, keys, "首批有效成败样本" if n == 1 else "刷新已完成基线",
                   early=not f.exists())["base"]
    checkpoint(f, [dict(key=list(k), tag=r["tag"], success=r["success"],
                        sources=r["sources"], case=r["caseSha256"], policy=r["policySha256"])
                   for k, r in rows.items()])
    return rows


def protocol_spec(fixed):
    """Build the same immutable settings for preflight, first run and resume."""
    manifest = STATE / "protocol.json"
    spec = dict(rules=campaign_rules(), baseline=policysha(base), engine=experiment_engine())
    if fixed is not None:
        spec["round_limit"] = fixed
    if "robot" in base:
        spec.update(research=True, sampling=SAMPLING,
                    probes_per_draft=min(2,max(0,int(os.getenv("RSI_RESEARCH_PROBES","1")))),
                    explorer_prompt="editable-v1-source-and-whole-policy",
                    source_exposure="same-function-twice-or-control-deleted-line-and-function-twice",
                    public_probes="xNNNN")
        if not manifest.exists() or "correctness" in load(manifest):
            spec["correctness"] = correctness96.VERSION
        from evolver_codex import enabled, auth_mode
        if enabled():
            from native_research import protocol
            spec["native_evolver"] = protocol()
        elif auth_mode() == "api_key":
            spec["evolver_auth"] = "api_key"
    if "core" in base:
        spec.update(native_core=True, native_exposure="same-function-effective-output-both-attempts")
    votes, memory = control_votes(), memory_spec()
    if votes != 1:
        spec["control_votes"] = votes
    if memory != "off":
        spec["world_icl"] = memory
    return spec


def preflight():
    spec = protocol_spec(_fixed_round_limit())
    manifest = STATE / "protocol.json"
    if manifest.exists():
        checkpoint(manifest, spec)
    elif any(STATE.glob("r??-*.json")) or (STATE / "approved.json").exists():
        raise RuntimeError("Unversioned campaign. Use fresh state.")
    print(json.dumps(dict(protocol=spec, public_tasks=len(panel)), indent=2))


def campaign():
    fixed = _fixed_round_limit()
    status = STATE / "progress.json"
    if status.exists() and load(status).get("complete"):
        print("Campaign is complete. Use fresh state and worker directories for a new run.")
        return
    for role in HOSTS:
        endpoint(role)
    manifest = STATE / "protocol.json"
    if not manifest.exists() and (any(STATE.glob("r??-*.json")) or (STATE / "approved.json").exists()):
        raise RuntimeError("Unversioned campaign, use fresh state and worker directories.")
    spec = protocol_spec(fixed)
    checkpoint(manifest, spec)
    # Allow discovery on the earliest validated successes and failures.
    # The shared gate still requires every matched baseline and candidate.
    limit = round_limit()
    baseline = discovery(1)
    history = []
    n = 0
    outcome = "基线已全部通过"
    if not all(r["success"] for r in baseline.values()):
        for n in range(1, limit + 1):
            f = path(n, "decision")
            if not f.exists():
                if n > 1:
                    baseline = discovery(n)
                save(f, decision(n, history, baseline))
            item = load(f)
            public = public_history(item)
            if "robot" in base:
                from round_review import diagnose
                report = path(n, "diagnosis")
                if not report.exists():
                    save(report, diagnose(STATE, n))
                public["diagnosis"] = load(report)
            outcome = item["outcome"]
            note(n, f"第 {n} 轮 · {outcome}")
            # A continuation can extend the research budget, never the terminal audit.
            if item.get("closed"):
                break
            history.append(public)
    if len(baseline) != len(panel):
        baseline = collect(n, {"base": base}, list(panel), "完整基线收尾")["base"]
    checkpoint(
        STATE / "baseline.json",
        dict(
            count=len(baseline),
            passed=sum(v["success"] for v in baseline.values()),
            scores=[dict(benchmark=g, index=i, success=r["success"]) for (g, i), r in baseline.items()],
        ),
    )
    for h in HOSTS:
        call(h, "drain")
    note(n, f"本批已结束 · {n} 轮，{outcome}", True)


if __name__ == "__main__":
    if sys.argv[1:]:
        if sys.argv[1:] != ["--dry-run"]:
            sys.exit("Use python -m steward_rsi evolve --help for campaign options")
        try:
            preflight()
        except (ValueError, RuntimeError, FileNotFoundError) as error:
            sys.exit(f"Preflight failed: {error}")
        sys.exit(0)
    with exclusive():
        try:
            campaign()
        except Exception:
            traceback.print_exc()
            current = STATE / "progress.json"
            note(load(current)["round"] if current.exists() else 0, "控制器已暂停，请核对运行日志")
            raise
