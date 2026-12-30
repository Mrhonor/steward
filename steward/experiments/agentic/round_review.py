"""Round-level diagnostics from public experiment artifacts, independent of the promotion gate."""

import ast
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import re

from evidence96 import PANEL_SHA, ROOT, digest, instruction_hash
from promotion96 import reassess, transfer as evaluate_transfer
from research_evidence import ERROR_HINT_COUNTS, error_hint_access
from telemetry import read as read_record


def _read(path, default):
    return json.loads(path.read_bytes()) if path.is_file() else default


def _routes(known):
    """Omit unverifiable ledgers. Count per-run coverage before pooling events."""
    names = {"program", "explicit", "gripper", "base_delta", "move_tcp_delta", "other"}
    fields = ("requests", "receipts", "feasible", "jobs", "sent")

    def valid(v):
        return (isinstance(v, dict) and all(type(v.get(k)) is int for k in fields)
                and 4096 >= v["requests"] >= v["receipts"] >= v["feasible"] >= v["jobs"] >= 0
                and 0 <= v["sent"] <= 40 * v["jobs"])

    routes = [d for r in known if isinstance(d := r.get("motion_routes"), dict)
              and d.keys() <= names and all(valid(x) for x in d.values())]
    if not routes:
        return {}
    totals = {}
    for key in sorted(names):
        entries = [d[key] for d in routes if key in d]
        if entries:
            totals[key] = {k: sum(e[k] for e in entries) for k in fields}
    return dict(motion_routes=totals, motion_route_runs=len(routes),
                runs_without_program_send=sum(
                    any(v["sent"] for v in d.values()) and not d.get("program", {}).get("sent")
                    for d in routes))


def _hint_delivery(access):
    """One verified delivery establishes presence. Only complete records can establish absence."""
    if access:
        hints = access["python_error_hints"]
        if hints["delivered"]:
            return True
        if not access["partial"] and not hints["unknown"]:
            return False
    return None


def _hint_totals(rows):
    checked = [error_hint_access(row) for row in rows]
    summaries = [entry["python_error_hints"] for entry in checked if entry]
    if not summaries:
        return {}
    return dict(python_error_hints={k: sum(h[k] for h in summaries) for k in ERROR_HINT_COUNTS},
                python_error_hint_runs=len(summaries),
                python_error_hint_unknown_runs=sum(_hint_delivery(x) is None for x in checked))


def _python_run_hits(row):
    # Annotations (especially [deletion]) are not executions of the edited instructions.
    hits = row.get("source_hits") if isinstance(row, dict) else None
    if isinstance(hits, dict):
        count = hits.get("src/steward/ego/perception_python.py@PythonPerception._run")
        if type(count) is int and count > 0:
            return count
    return None


def _hint_trace(rows):
    """Join only within an episode. Neither a hit nor a reply establishes a causal link."""
    counts = dict(delivered=0, absent=0, unknown=0)
    hits = counts.copy()
    no_error = 0
    for row in rows:
        count = _python_run_hits(row)
        if count is None:
            continue
        access = error_hint_access(row)
        status = {True: "delivered", False: "absent", None: "unknown"}[_hint_delivery(access)]
        counts[status] += 1
        hits[status] += count
        if status == "absent" and not access["python_error_hints"]["verified_errors"]:
            no_error += 1
    if not sum(counts.values()):
        return {}
    return dict(python_hint_trace=dict(runs=sum(counts.values()), source_hits=sum(hits.values()),
                                      **counts, absent_no_error=no_error, hits_by_delivery=hits))


def _repeat_hint_trace(first, repeats):
    """Require the hit and the two complete negatives to refer to the same changed case."""
    pairs = dict(neither_with_hit=0, neither_both_hit=0, neither_no_error=0)
    for key, repeated in repeats.items():
        rows = first.get(key), repeated
        hits = [_python_run_hits(row) for row in rows]
        if not any(hits):
            continue
        access = [error_hint_access(row) for row in rows]
        if all(_hint_delivery(entry) is False for entry in access):
            pairs["neither_with_hit"] += 1
            pairs["neither_both_hit"] += int(all(hits))
            pairs["neither_no_error"] += int(all(not entry["python_error_hints"]["verified_errors"]
                                                 for entry in access))
    trace = _hint_trace(repeats.values())
    if not trace and not pairs["neither_with_hit"]:
        return {}
    return dict(repeat_hint_pairs=dict(**trace, **pairs))


def _paired_error_hints(first, repeats):
    """Separate from successful extensions, waypoint registration and the promotion calculation."""
    if not repeats:
        return {}
    counts = dict(both=0, one_only=0, neither=0, unknown=0)
    for key, repeated in repeats.items():
        left = _hint_delivery(error_hint_access(first.get(key)))
        right = _hint_delivery(error_hint_access(repeated))
        if left is None or right is None:
            counts["unknown"] += 1
        elif left != right:
            counts["one_only"] += 1
        else:
            counts["both" if left else "neither"] += 1
    return counts


def _hint_outcomes(first, repeats, score):
    """Join the verified direction to the two delivery states of that exact public case.

    Rows are the first observation, columns are the repeat. A received hint
    might be inherited. Neither its version nor its effect follows from this table.
    """
    if not repeats:
        return {}
    states = {True: "received", False: "absent", None: "unknown"}
    table = {}
    missing = 0
    for group in ("repeated", "repeated_losses", "unconfirmed_gains", "recovered", "unexposed"):
        for key in sorted(_keys(score[group])):
            left, right = first.get(key), repeats.get(key)
            a, b = (states[_hint_delivery(error_hint_access(row))] for row in (left, right))
            counts = table.setdefault(group, {}).setdefault(a, {})
            counts[b] = counts.get(b, 0) + 1
            if (group in ("repeated", "repeated_losses") and "absent" in (a, b)
                    and _python_run_hits(left) and _python_run_hits(right)):
                missing += 1
    return dict(hint_delivery_by_outcome=table, replicated_python_hits_missing_hint=missing)


def _native_summary(rows):
    """Effective policy outputs versus the frozen functions on the same inputs.

    These counters may include a rejected prediction. They say nothing about
    whether the action ran or the Explorer used the result.
    """
    from core96 import FUNCTIONS, counters
    rows = list(rows)
    valid = [counts for row in rows if isinstance(row, dict)
             and (counts := counters(row.get("native_core")))]
    functions = {}
    for name in FUNCTIONS:
        values = [item[name] for item in valid]
        functions[name] = dict(
            calls=sum(v["calls"] for v in values),
            changed=sum(v["changed"] for v in values),
            not_called_runs=sum(v["calls"] == 0 for v in values),
            unchanged_runs=sum(v["calls"] > 0 and not v["changed"] for v in values),
            changed_runs=sum(v["changed"] > 0 for v in values),
        )
    return dict(runs=len(rows), unknown_runs=len(rows) - len(valid), functions=functions)


def _native_comparison(baseline, first, repeated):
    """Separate candidate first attempts from repeats. Never pool their denominators."""
    from core96 import FUNCTIONS, counters
    pairs = {name: dict(both=0, first_only=0, repeat_only=0, neither=0, unknown=0)
             for name in FUNCTIONS}
    for key, rerun in repeated.items():
        a, b = (counters(row.get("native_core")) for row in (first[key], rerun))
        for name, stats in pairs.items():
            if not a or not b:
                stats["unknown"] += 1
                continue
            left, right = a[name]["changed"] > 0, b[name]["changed"] > 0
            label = "both" if left and right else "first_only" if left else "repeat_only" if right else "neither"
            stats[label] += 1
    return dict(baseline=_native_summary(baseline.values()), candidate=_native_summary(first.values()),
                repeats=_native_summary(repeated.values()), paired_changes=pairs)


def _access(rows):
    """Count what was actually delivered separately from source-level references."""
    rows = list(rows)
    known = [row["explorer_access"] for row in rows if isinstance(row.get("explorer_access"), dict)]
    if not known:
        return _hint_trace(rows)
    counters = dict(observed_runs=len(known), partial_runs=sum(r.get("partial") is not False for r in known))
    claims = [r for r in rows if r.get("false_completion") is True and r.get("success") is False
              and r.get("reason") == "agent_done" and r.get("completion_claimed") is True]
    if claims:
        counters["false_completion_runs"] = len(claims)
        seen = unknown = 0
        for r in claims:
            access = r.get("explorer_access")
            access = access if isinstance(access, dict) else {}
            signals = access.get("rendered")
            if isinstance(signals, dict) and any(
                    isinstance(value := signals.get(label), dict)
                    and type(value.get("count")) is int and value["count"] > 0
                    for label in ("holding_L_only", "holding_R_only", "holding_both", "holding_neither",
                                  "single_grip_true", "single_grip_false")):
                seen += 1
            elif not isinstance(signals, dict) or access.get("grip_channels_checked") is not True:
                unknown += 1
        counters.update(false_completion_with_arm_feedback=seen,
                        false_completion_arm_feedback_unknown=unknown,
                        false_completion_no_arm_feedback=len(claims) - seen - unknown)
    counters.update(_routes(known))
    counters.update(_hint_totals(rows))
    counters.update(_hint_trace(rows))
    fields = ("requests", "verified_f0", "read_patterns", "ok_with_read_pattern")
    xyz = [v for r in known if isinstance(v := r.get("xyz_odom"), dict)
           and all(type(v.get(k)) is int and v[k] >= 0 for k in fields)
           and v["ok_with_read_pattern"] <= min(v["verified_f0"], v["read_patterns"])]
    if xyz:
        counters["xyz_odom"] = {k: sum(r[k] for r in xyz) for k in fields}
        counters["xyz_verified_without_read_runs"] = sum(
            r["verified_f0"] > 0 and r["ok_with_read_pattern"] == 0 for r in xyz
        )
    fields = ("registered", "next_predict", "budget_returned", "budget_next_predict")
    budgets = [v for r in known if isinstance(v := r.get("waypoint_budget"), dict)
               and all(type(v.get(k)) is int and 0 <= v[k] <= 4096 for k in fields)
               and v["budget_next_predict"] <= min(v["budget_returned"], v["next_predict"])
               and v["next_predict"] + v["budget_returned"] - v["budget_next_predict"] <= v["registered"]]
    if budgets:
        counters["waypoint_budget"] = {k: sum(r[k] for r in budgets) for k in fields}
    routes = ("program", "explicit", "other")
    requests = [v for r in known if isinstance(v := r.get("prediction_requests"), dict)
                and all(type(v.get(k)) is int and 0 <= v[k] <= 4096 for k in routes)]
    if requests:
        counters["prediction_requests"] = {k: sum(r[k] for r in requests) for k in routes}
    return counters


def _paired_delivery(first, repeats, *, budget_only=False):
    """Distinguish a repeated function hit from repeated delivery to the agent.

    Require two verified registration opportunities and complete logs to
    infer paired non-delivery. Presence alone cannot prove use.
    """
    def fields(row):
        access = row.get("explorer_access")
        if not isinstance(access, dict):
            return set(), False, False
        found = set()
        budget = _access([row]).get("waypoint_budget", {})
        complete = access.get("partial") is False and ("waypoint_budget" not in access or bool(budget))
        if budget.get("budget_returned"):
            found.add("waypoint_budget")
        if not budget_only:
            extras = access.get("python_reply_fields", {})
            if isinstance(extras, dict):
                valid = {k for k, v in extras.items() if isinstance(k, str) and re.fullmatch("[a-f0-9]{16}", k)
                         and isinstance(v, dict) and type(v.get("count")) is int and v["count"] > 0}
                complete &= len(valid) == len(extras)
                found.update(valid)
            else:
                complete = False
        return found, complete, bool(budget.get("registered"))

    results = dict(both=0, one_only=0, neither=0, no_paired_registration=0, unknown=0)
    for key, repeated in repeats.items():
        left, complete_left, registered_left = fields(first[key])
        right, complete_right, registered_right = fields(repeated)
        if not (left or right):
            if not (complete_left and complete_right):
                results["unknown"] += 1
            elif registered_left and registered_right:
                results["neither"] += 1
            else:
                results["no_paired_registration"] += 1
        elif left == right:
            results["both"] += 1
        elif (left - right and complete_right) or (right - left and complete_left):
            results["one_only"] += 1
        else:
            results["unknown"] += 1
    return results if sum(results.values()) else {}


def _reply_field(name, baseline, first, repeats, score):
    """Look up a requested extension digest, independent of other envelope fields.

    A field is observed even when it carries an inconclusive measurement. Its
    presence neither proves the model used it nor changes the recorded balance.
    """
    target = sha256(name.encode("ascii")).hexdigest()[:16]

    def observation(row):
        access = row.get("explorer_access") if isinstance(row, dict) else None
        if not isinstance(access, dict):
            return "unknown"
        cells = access.get("verified_cells")
        entries = access.get("python_reply_fields", {})
        complete = access.get("python_reply_fields_complete", access.get("partial") is False)
        if (type(cells) is not int or not 1 <= cells <= 2048 or not isinstance(entries, dict)
                or len(entries) > 12 or type(access.get("partial")) is not bool or type(complete) is not bool):
            return "unknown"
        for key, item in entries.items():
            if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{16}", key) or not isinstance(item, dict):
                return "unknown"
            values = [item.get(k) for k in ("count", "first_cell", "first_tool", "calls_at_reply")]
            if any(type(v) is not int for v in values):
                return "unknown"
            count, cell, seq, issued = values
            if (not 1 <= count <= cells or not 1 <= cell <= 2048 or not cell <= seq <= issued <= 4096
                    or (complete and cell + count - 1 > cells)):
                return "unknown"
        if target in entries:
            return "observed"
        return "not_observed" if complete else "unknown"

    groups = {}
    for group in ("repeated", "repeated_losses", "unconfirmed_gains", "recovered", "unexposed"):
        for k in sorted(_keys(score[group])):
            a, b = observation(first.get(k)), observation(repeats.get(k))
            counts = groups.setdefault(group, {}).setdefault(a, {})
            counts[b] = counts.get(b, 0) + 1
    return dict(name=name, baseline=dict(Counter(map(observation, baseline.values()))),
                candidate=dict(Counter(map(observation, first.values()))), by_outcome=groups)


def _probe(measurement, row):
    from core96 import counters

    # A long measurement may have been clipped in the evidence index. Fall back
    # to the journal only if it contains a complete public exploration record.
    tag = measurement.get("tag", "")
    if measurement.get("scored") is not False or not isinstance(tag, str) or not re.fullmatch(
            r"x\d{4,}-(libero|robotwin|robocasa)-\d+(-try[23])?", tag):
        return None
    projection = error_hint_access(measurement)
    core = counters(measurement.get("native_core"))
    if core != measurement.get("native_core"):
        core = {}
    preview, journal = measurement.get("result"), row.get("result")
    marker = "\n[truncated; read a narrower slice]"
    clipped = isinstance(preview, str) and preview.startswith('{"' + tag + '":') and preview.endswith(marker)
    aligned = (not isinstance(journal, str) or not isinstance(preview, str) or journal == preview
               or (clipped and journal.startswith(preview.removesuffix(marker))))
    for raw in (preview, journal):
        if not isinstance(raw, str):
            continue
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            continue
        if isinstance(data, dict) and set(data) == {tag} and isinstance(data[tag], dict):
            full = data[tag]
            # Older complete journals have no separate projection. Never infer zero
            # when a newer projection is damaged or disagrees with the full record.
            native = counters(full.pop("native_core", None))
            if native and aligned and ("native_core" not in measurement or native == core):
                full["native_core"] = native
            if ("explorer_access" in measurement and isinstance(full.get("explorer_access"), dict)
                    and projection != error_hint_access(full)):
                # A disagreement must not turn into a positive or negative delivery claim.
                full["explorer_access"].pop("python_error_hints", None)
            return full
        return None
    if clipped and aligned and (journal is None or isinstance(journal, str) and journal.endswith(marker)):
        kept = {}
        if projection:
            kept["explorer_access"] = projection
        if core:
            kept["native_core"] = core
        return kept or None
    return None


def _probe_policy(folder, version, row, probe):
    """Bind a completed exploration to its own preflight, never to the last submitted draft."""
    from core96 import counters

    if row.get("op") != "explore" or row.get("error") or row.get("blocked"):
        return None
    policy = row.get("policy")
    if not isinstance(policy, str) or not re.fullmatch("[0-9a-f]{64}", policy):
        return None
    measured = row["measurement"]
    tag = measured["tag"]
    match = re.fullmatch(rf"x{version[1:]}(0|[1-9][0-9]*)[01]-(libero|robotwin|robocasa)"
                         r"-(0|[1-9][0-9]*)(?:-try[23])?", tag) if len(tag) <= 120 else None
    if not match:
        return None
    attempt, group, index = match.groups()
    draft = {"0": "draft", "1": "rewrite"}.get(attempt, "rewrite-" + attempt.zfill(2))
    if folder.name != f"{version}-{draft}" or row.get("tag", f"{group}-{index}") != f"{group}-{index}":
        return None
    revision = tag.split("-", 1)[0]
    spec = read_record(folder / f"{revision}.json", set())
    approval = read_record(folder / f"{revision}-audit.json", set())
    case = spec.get("case")
    if (approval.get("allow") is not True or spec.get("revision") != revision or spec.get("policy") != policy
            or case != [group, int(index)] or type(case[1]) is not int):
        return None
    # A clipped preview has only the controller's numeric projection. A full result must
    # agree with the public selector and any additional worker identity fields it carries.
    preview, full = measured.get("result"), row.get("result")
    marker = "\n[truncated; read a narrower slice]"
    clipped = isinstance(preview, str) and preview.endswith(marker)
    if isinstance(preview, str) and isinstance(full, str) and preview != full:
        if not clipped or not full.startswith(preview.removesuffix(marker)):
            return None
    if "native_core" in probe:
        native = counters(probe["native_core"])
        if not native or native != probe["native_core"]:
            return None
        if "native_core" in measured and counters(measured["native_core"]) != native:
            return None
    if probe and set(probe) <= {"explorer_access", "native_core"}:
        if (not clipped or not preview.startswith('{"' + tag + '":')
                or ("native_core" in probe and "native_core" not in measured)
                or ("explorer_access" in probe and error_hint_access(measured) != probe["explorer_access"])):
            return None
    elif (
        probe.get("g") != group or type(probe.get("index")) is not int or probe["index"] != case[1]
        or probe.get("state") != "finished" or probe.get("protocol_ok") is not True
        or probe.get("infra_error") is not False or type(probe.get("success")) is not bool
        or probe.get("official_success") is not probe["success"]
        or probe.get("tag", tag) != tag or probe.get("policy_revision", revision) != revision
        or probe.get("policySha256", policy) != policy
    ):
        return None
    return revision, policy


def _development(state, version):
    totals = dict(drafts=0, protected_edits=0, resets=0, failed_diagnostics=0, exploratory_runs=0)
    probes = []
    verified = {}
    for journal in sorted((state / "research").glob(version + "-*/log.json")):
        if not re.fullmatch(version + r"-(?:draft|rewrite(?:-\d+)?)", journal.parent.name):
            continue
        totals["drafts"] += 1
        blocked = False
        for row in _read(journal, []):
            op = row.get("op")
            if op in ("edit", "write", "reset") and not row.get("error"):
                blocked = False
                totals["resets"] += int(op == "reset")
            if row.get("error") and str(row.get("result", "")).startswith(
                "ValueError: Protected runtime decisions"
            ):
                totals["protected_edits"] += int(not blocked)
                blocked = True
            measured = row.get("measurement", {})
            totals["failed_diagnostics"] += int(op == "run" and measured.get("ok") is False)
            if op == "explore" and row.get("error") and not row.get("blocked"):
                message = str(row.get("result", ""))
                if message.startswith("RuntimeError: infrastructure retry limit for "):
                    totals["probe_infra_exhausted"] = totals.get("probe_infra_exhausted", 0) + 1
                elif (row.get("error") is True and "measurement" not in row
                      and re.fullmatch(r"ResearchTimeout: verifier: Codex timed out after [1-9][0-9]*s", message)):
                    totals["probe_review_timeouts"] = totals.get("probe_review_timeouts", 0) + 1
                else:
                    try:
                        review = json.loads(message)
                    except (ValueError, RecursionError):
                        review = None
                    if isinstance(review, dict) and review.get("allow") is False:
                        totals["probe_denied"] = totals.get("probe_denied", 0) + 1
            totals["exploratory_runs"] += int(measured.get("kind") == "exploration")
            if measured.get("kind") == "exploration":
                probe = _probe(measured, row)
                if probe:
                    probes.append(probe)
                    identity = _probe_policy(journal.parent, version, row, probe)
                    if identity:
                        revision, policy = identity
                        # A slot can have only one completed attempt, even after infrastructure retries.
                        verified[revision] = None if revision in verified else (policy, probe)
    access = _access(probes)
    if access:
        totals["probe_access"] = access
    by_policy = {}
    for item in verified.values():
        if item:
            policy, probe = item
            by_policy.setdefault(policy, []).append(probe)
    if by_policy:
        totals["probe_access_by_policy"] = {
            key: dict(runs=len(rows), native_outputs=_native_summary(rows), **_access(rows))
            for key, rows in sorted(by_policy.items())
        }
    return totals


def _key(group, index):
    if group not in ("libero", "robotwin", "robocasa") or type(index) is not int or index < 0:
        raise ValueError("Invalid public selector")
    return group, index


def _keys(entries):
    keys = {_key(*entry) for entry in entries}
    if len(keys) != len(entries):
        raise ValueError("Duplicate selector")
    return keys


def _checked_counts(a, b, repeats, recheck, comparison=None):
    """Reconcile historical scores. Check exposure separately against the public run archive."""
    scores = recheck if comparison is None else comparison
    if (not a or a.keys() != b.keys() or any(type(x) is not bool for x in (*a.values(), *b.values()))
            or type(scores["parent"]) is not int or type(scores["candidate"]) is not int
            or scores["parent"] != sum(a.values()) or scores["candidate"] != sum(b.values())):
        raise ValueError("Inconsistent paired scores")
    gains = {k for k in a if b[k] and not a[k]}
    losses = {k for k in a if a[k] and not b[k]}
    if comparison is not None and (
            _keys(comparison["gains"]) != gains or _keys(comparison["losses"]) != losses):
        raise ValueError("Inconsistent change list")
    change = dict(parent=sum(a.values()), candidate=sum(b.values()), gains=gains, losses=losses)
    derived = reassess(change, repeats, unexposed=_keys(recheck["unexposed"]))
    for name, value in derived.items():
        if isinstance(value, list):
            if set(value) != _keys(recheck[name]):
                raise ValueError("Inconsistent repeat list")
        elif type(recheck[name]) is not int or recheck[name] != value:
            raise ValueError("Inconsistent repeat count")
    return dict(pairs=len(a), baseline=sum(a.values()), candidate=sum(b.values()),
                gains=len(gains), losses=len(losses), stable_net=derived["stable_net"],
                confirmed_gains=len(derived["repeated"]), confirmed_losses=len(derived["repeated_losses"]),
                unexposed=len(derived["unexposed"]))


def _index(rows, version, repeat=False):
    selected = {}
    revision = "base" if version == "b" else version
    for tag, row in rows.items():
        group, idx = key = _key(row["g"], row["index"])
        prefix = f"{version}-{group}-{idx}" + ("-repeat" if repeat else "")
        # Older public summaries omit these fields. A supplied identity must
        # match the exact attempt, even if a later round reused its policy.
        if (tag not in (prefix, prefix + "-try2", prefix + "-try3") or key in selected
                or row.get("tag", tag) != tag or row.get("policy_revision", revision) != revision
                or row["state"] != "finished" or row["protocol_ok"] is not True or row["infra_error"] is not False
                or type(row["success"]) is not bool or row["official_success"] is not row["success"]
                or not re.fullmatch("[a-f0-9]{64}", row["caseSha256"]) or not isinstance(row["params"], dict)
                or (type(row["actual_seed"]) is not int and not (group == "libero" and row["actual_seed"] is None))
                or type(row["limit"]) is not int or row["limit"] <= 0):
            raise ValueError("Invalid episode evidence")
        selected[key] = row
    return selected


def _policy_digest(policy):
    """Reproduce the five research file hashes independently of the current launch environment."""
    files = dict(guidance="guidance.txt", helpers="helpers.py", guards="guards.py",
                 core="lite_policy_core.py", robot="robot.json")
    return digest({name: sha256(policy[k].encode()).hexdigest() for k, name in files.items()
                   if k == "guidance" or policy[k]})


def _changed_methods(originals, before, after):
    from research_trace import build
    from research_workspace import patch_sha256

    left, right = (json.loads(policy["robot"]) for policy in (before, after))
    if not left["source"] == right["source"] == patch_sha256(originals):
        raise ValueError("Unverified source projection")
    # Populate BOTH sides for every changed path. This also handles a new or
    # removed module without reading files from a different checkout.
    names = left["changes"].keys() | right["changes"].keys()
    old = {name: originals.get(name, "") for name in names}
    plans = build(ROOT, old | left["changes"], old | right["changes"])
    return {f"{name}@{fn}": spec for name, methods in plans.items() for fn, spec in methods.items()}


def _source_exposure(methods, control, first, repeat):
    """Changed instructions in the same function can come from different branches."""
    active = []
    for row in (first, repeat):
        counts = row.get("source_hits")
        if not isinstance(counts, dict) or any(
            not key or type(v) is not int or v < 0 for key, v in counts.items()
        ):
            return None
        active.append({k for k, v in counts.items() if v})
    matched = active[0] & active[1]
    direct = {key for key in matched if not key.endswith("]")}
    deletions = {key.removesuffix("[deletion]") for key in matched if key.endswith("[deletion]")}
    uncomparable = any(k.endswith("[uncomparable]") for hits in active for k in hits)
    if methods is None:
        # A legacy packet can disprove exposure when it contains only weaker
        # annotations. It cannot prove that a named function really changed.
        if any(active) and not direct and not deletions and not uncomparable:
            return False
        return None
    if any(methods.get(key, {}).get("spans") or "reference" in methods.get(key, {}) for key in direct):
        return True
    unknown = uncomparable
    for key in deletions:
        plan = methods.get(key, {})
        if not plan.get("deletion"):
            continue
        lines = control.get("source_lines")
        if not isinstance(lines, dict) or not lines:
            unknown = True
            continue
        seen = lines.get(key.split("@")[0], [])
        if not isinstance(seen, list) or any(type(line) is not int or line < 1 for line in seen):
            return None
        if set(seen).intersection(plan["removed"]):
            return True
    return None if unknown else False


def _changed_trees(methods, originals, candidate):
    """Parse only the candidate files with verified changed instructions."""
    edits = json.loads(candidate["robot"])["changes"]
    spans = {}
    for method, spec in methods.items():
        name = method.partition("@")[0]
        for position in spec.get("spans", ()):
            spans.setdefault(name, {})[tuple(position)] = method
    for name, positions in spans.items():
        text = edits.get(name, originals.get(name, ""))
        yield ast.parse(text), text.encode().split(b"\n"), positions


def _literal_sites(methods, originals, candidate):
    """Find isolated assignments of literals to named mapping keys. Never run archived code."""
    sites = {}
    for tree, lines, positions in _changed_trees(methods, originals, candidate):
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.value, ast.Constant)):
                continue
            dst = node.targets[0]
            if not (isinstance(dst, ast.Subscript) and isinstance(dst.value, ast.Name)
                    and isinstance(dst.slice, ast.Constant) and isinstance(dst.slice.value, str)):
                continue
            # Trace events precede execution. Skip inline suites and shared lines.
            if (dst.lineno != node.lineno or lines[node.lineno - 1][:node.col_offset].strip()
                    or lines[node.end_lineno - 1][node.end_col_offset:].split(b"#", 1)[0].strip()):
                continue
            for part in (node, dst, dst.slice, node.value):
                owner = positions.get((part.lineno, part.col_offset, part.end_lineno, part.end_col_offset))
                if owner:
                    sites.setdefault(owner, set()).add(node.lineno)
                    break
    return sites


def _guarded_sites(methods, originals, candidate):
    """Pair a changed single-line condition with a distinct changed first statement."""
    sites = {}
    for tree, lines, positions in _changed_trees(methods, originals, candidate):
        def owners(node):
            return {positions[pos] for n in ast.walk(node) if isinstance(n, (ast.stmt, ast.expr))
                    if (pos := (n.lineno, n.col_offset, n.end_lineno, n.end_col_offset)) in positions}

        for node in ast.walk(tree):
            if not isinstance(node, ast.If) or node.test.end_lineno != node.lineno:
                continue
            first = node.body[0]
            if (first.lineno <= node.lineno or not isinstance(first, (ast.Assign, ast.Expr, ast.Return))
                    or lines[first.lineno - 1][:first.col_offset].strip()
                    or lines[first.end_lineno - 1][first.end_col_offset:].split(b"#", 1)[0].strip()):
                continue
            owner = owners(node.test)
            if len(owner) == 1 and owner == owners(first):
                sites.setdefault(next(iter(owner)), set()).add((node.lineno, first.lineno))
    return sites


def _site_trace(methods, sites, indexed, score, *, guarded=False):
    """Compare the same candidate site on both attempts, without disclosing names or values."""
    if not sites:
        return {}

    def visit(packet, method, line):
        name = method.partition("@")[0]
        files = packet.get("source_lines")
        seen = files.get(name) if isinstance(files, dict) else None
        if (not isinstance(seen, list) or not seen or any(type(x) is not int or x < 1 for x in seen)
                or seen != sorted(set(seen))):
            return "unknown"
        if guarded:
            guard, body = line
            if guard not in seen:
                return "unknown"
            return "body_visited" if body in seen else "condition_only"
        if line in seen:
            return "visited"
        # A line from an unrelated part of the file cannot establish branch coverage.
        touched = {span[0] for span in methods[method]["spans"]}
        return "missed" if touched.intersection(seen) else "unknown"

    counts = {}
    for group in ("repeated", "repeated_losses", "unconfirmed_gains", "recovered", "unexposed"):
        for key in _keys(score[group]):
            for method, lines in sites.items():
                for line in lines:
                    a, b = (visit(indexed.get((arm, key), {}), method, line) for arm in (1, 2))
                    bucket = counts.setdefault(group, {}).setdefault(a, {})
                    bucket[b] = bucket.get(b, 0) + 1
    if guarded:
        return dict(guarded_sites=sum(map(len, sites.values())), guarded_visits_by_outcome=counts)
    return dict(literal_field_sites=sum(map(len, sites.values())), field_visits_by_outcome=counts)


def _exposure_check(state, version, phase, data, rows, score, candidate):
    """Audit differences relative to the frozen control, including negative outcomes."""
    from promotion96 import (no_exposure, policy_exposure, promotion_rules, prompt_change,
                             prompt_delivered, robot_code_changed)

    control, first, repeats = rows
    if not repeats:
        return dict(status="not_applicable", checked_pairs=0, verified_stable_net=0)
    excluded = _keys(score["unexposed"])
    stored = _read(state / f"{version}-{phase}-exposure.json", {}) if state else {}
    checked = 0
    diagnostics = {}
    if not stored:
        # Existing campaign files did not preserve all exposure evidence.
        for key in repeats:
            if key not in excluded and _source_exposure(None, control[key], first[key], repeats[key]) is False:
                raise ValueError("Incompatible recorded exposure")
    else:
        frozen = _read(state / "public-frozen-policy.json", {})
        protocol = _read(state / "protocol.json", {})
        proposal = _read(state / f"{version}-draft.json", {})
        before = frozen["policy"]
        if (stored["measurement"] != digest(data) or proposal["version"] != version
                or _policy_digest(before) != protocol["baseline"] or proposal["baseline"] != protocol["baseline"]
                or _policy_digest(candidate) != proposal["sha256"]):
            raise ValueError("Exposure archive mismatch")
        groups = ((data["training"]["parent"], data["training"]["candidate"], data["repeat"])
                  if phase == "pilot" else tuple(data["runs"][k] for k in ("baseline", "candidate", "repeated")))
        indexed = {}
        for arm, group in enumerate(groups):
            expected = proposal["sha256"] if arm else protocol["baseline"]
            for tag, row in group.items():
                key = row["g"], row["index"]
                if key not in repeats or tag not in stored["runs"]:
                    continue
                packet = stored["runs"][tag]
                if (packet["policySha256"] != expected
                        or any(packet[k] != row[k] for k in ("caseSha256", "instructionSha256", "actual_seed",
                                                            "limit", "success"))
                        or any(k in row and row[k] != packet.get(k) for k in (
                            "source_hits", "source_lines", "native_core", "templateSha256", "promptSha256"))
                        or ("source_lines_sha256" in row
                            and digest(packet.get("source_lines")) != row["source_lines_sha256"])):
                    raise ValueError("Inconsistent exposure trace")
                indexed[arm, key] = packet
        if len(indexed) != len(stored["runs"]):
            raise ValueError("Exposure trace from a different trial")
        methods = (_changed_methods(frozen["originals"], before, candidate)
                   if robot_code_changed(before, candidate) else None)
        prompt = prompt_change(before, candidate)
        rules = promotion_rules(protocol, proposal)
        for key in repeats:
            if any((arm, key) not in indexed for arm in range(3)):
                continue
            if any("policySha256" not in arm[key] for arm in rows):
                # A linked packet cannot establish which policy an unidentified
                # original summary refers to. Preserve counts without attribution.
                continue
            triple = [indexed[arm, key] for arm in range(3)]
            delivery = prompt_delivered(*triple) if prompt else None
            if prompt and (delivery is None or any(
                    not arm[key].get("templateSha256") or not arm[key].get("promptSha256") for arm in rows)):
                continue
            if policy_exposure(prompt, rules) or delivery is False:
                active = delivery
            elif methods is not None:
                active = _source_exposure(methods, *triple)
            else:
                from core96 import counters
                if before["core"] != candidate["core"]:
                    if not all(counters(r.get("native_core")) for r in triple[1:]):
                        continue
                elif prompt is None and before["guidance"] != candidate["guidance"]:
                    # Runtime-only guidance (e.g. @omit=recent) changes ego_state,
                    # not the prompt. These packets cannot prove reply delivery.
                    # Preserve the frozen score without certifying its exposure.
                    diagnostics["runtime_delivery"] = "unknown"
                    continue
                elif (prompt == "joint" or before["guidance"] == candidate["guidance"]) and not all(
                    isinstance(r.get("injected_references"), list) for r in triple
                ):
                    continue
                active = key not in no_exposure(before, candidate, *({key: r} for r in triple), rules=rules)
            if active is not None:
                if active == (key in excluded):
                    raise ValueError("Recorded exposure disagrees with paired traces")
                checked += 1
        if methods and checked == len(repeats):
            sites = _literal_sites(methods, frozen["originals"], candidate)
            diagnostics = _site_trace(methods, sites, indexed, score)
            guarded = _guarded_sites(methods, frozen["originals"], candidate)
            diagnostics.update(_site_trace(methods, guarded, indexed, score, guarded=True))
    verified = checked == len(repeats)
    return dict(status="verified" if verified else "insufficient", checked_pairs=checked,
                verified_stable_net=score["stable_net"] if verified else None, **diagnostics)


def _pilot(data, version=None, state=None, *, reply_field=None):
    try:
        training = data["training"]
        if version is None:
            version = next(iter(training["candidate"]), "").split("-")[0]
        if not re.fullmatch(r"r\d\d", version):
            return None
        a, b = _index(training["parent"], "b"), _index(training["candidate"], version)
        repeated = _index(data["repeat"], version, repeat=True)
        protocol = _read(state / "protocol.json", {}) if state else {}
        draft = _read(state / f"{version}-draft.json", {}) if state else {}
        # Validate all attempts, including unchanged results and legacy pilots
        # without an exposure archive. The repeat must run the candidate.
        for arms, expected in (((a,), protocol.get("baseline")), ((b, repeated), draft.get("sha256"))):
            hashes = {row["policySha256"] for arm in arms for row in arm.values() if "policySha256" in row}
            if expected is not None:
                hashes.add(expected)
            if len(hashes) > 1 or any(not re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes):
                return None
        for rows in (b, repeated):
            for key, row in rows.items():
                if any(row[k] != a[key][k] for k in ("caseSha256", "params", "actual_seed", "limit")):
                    return None
                if a[key].get("instructionSha256") != row.get("instructionSha256"):
                    return None
        scores = [{k: v["success"] for k, v in rows.items()} for rows in (a, b, repeated)]
        counts = _checked_counts(*scores, data["recheck"], data["comparison"])
        counts["exposure_check"] = _exposure_check(
            state, version, "pilot", data, (a, b, repeated), data["recheck"], data.get("candidate_policy"))
    except (KeyError, ValueError, TypeError, AttributeError, OSError, SyntaxError):
        return None
    hits = [{k for k, count in r["source_hits"].items() if k and type(count) is int and count > 0}
            for r in b.values() if isinstance(r.get("source_hits"), dict)]
    executed = [{k for k in keys if not k.endswith("]")} for keys in hits]
    access = _access(b.values())
    if reply_field is not None:
        counts["reply_field"] = _reply_field(reply_field, a, b, repeated, data["recheck"])
    return dict(
        **counts, partial_pairs=sum(
            bool(a[k].get("partial_log") or b[k].get("partial_log")) for k in a),
        with_source_hits=sum(bool(keys) for keys in executed),
        source_annotations_only=sum(bool(keys) and not direct for keys, direct in zip(hits, executed)),
        complete_access_logs=access.get("observed_runs", 0) - access.get("partial_runs", 0),
        native_outputs=_native_comparison(a, b, repeated),
        candidate_access=access, repeat_delivery=_paired_delivery(b, repeated),
        repeat_waypoint_budget=_paired_delivery(b, repeated, budget_only=True),
        repeat_error_hints=_paired_error_hints(b, repeated),
        **_repeat_hint_trace(b, repeated),
        **_hint_outcomes(b, repeated, data["recheck"]),
    )


def _panel(data, state, n, *, reply_field=None):
    """Check the frozen 48 paired identities and recompute the public balance.

    Totals alone cannot identify a task or establish a separate repetition.
    Independently audit recorded exposure when the source projection is available.
    """
    try:
        design = _read(ROOT / "train_v2.json", {})
        if digest(design) != PANEL_SHA:
            return None
        panel = {_key(c["benchmark"], c["index"]): c for c in design["cases"]}
        version = f"r{n:02d}"
        protocol = _read(state / "protocol.json", {})
        candidate = _read(state / f"{version}-candidate.json", {})
        if (candidate["version"] != version or candidate["stage"] != "candidate"
                or candidate["baseline"] != protocol["baseline"]
                or candidate["sha256"] == protocol["baseline"]
                or not all(re.fullmatch("[a-f0-9]{64}", value)
                           for value in (candidate["sha256"], protocol["baseline"]))):
            return None
        score, pairs = data["score"], data["pairs"]
        indexed = {_key(r["benchmark"], r["index"]): r for r in pairs}
        if len(indexed) != len(pairs) or indexed.keys() != panel.keys() or len(panel) != 48:
            return None
        runs = data["runs"]
        controls = _index(runs["baseline"], "b")
        arms = {"baseline": controls, "candidate": _index(runs["candidate"], version),
                "repeated": _index(runs["repeated"], version, repeat=True)}
        if controls.keys() != panel.keys() or arms["candidate"].keys() != panel.keys():
            return None
        for arm, rows in arms.items():
            revision, policy = (("base", protocol["baseline"]) if arm == "baseline"
                                else (version, candidate["sha256"]))
            for k, row in rows.items():
                control = controls[k]
                if (row["policy_revision"] != revision or row["policySha256"] != policy
                        or row["caseSha256"] != digest(panel[k]) or row["params"] != panel[k]["params"]
                        or not re.fullmatch("[a-f0-9]{64}", row["sources"])
                        or type(row["npu_frames"]) is not int or row["npu_frames"] <= 0
                        or not row["instructionSha256"]
                        or row["instructionSha256"] != instruction_hash(indexed[k]["instruction"])
                        or any(row[key] != control[key] for key in
                               ("actual_seed", "limit", "sources", "cameraCalibration"))
                        or indexed[k][arm] is not row["success"]):
                    return None
        if {k for k, r in indexed.items() if r["repeated"] is not None} != arms["repeated"].keys():
            return None
        a, b, repeats = ({k: row["success"] for k, row in arms[arm].items()}
                         for arm in ("baseline", "candidate", "repeated"))
        _checked_counts(a, b, repeats, score)
        examples = set()
        for i in range(1, n + 1):
            targets = _keys(_read(state / f"r{i:02d}-input.json", {})["targets"])
            if not targets or not targets <= panel.keys():
                return None
            examples.update(targets)
        delta = dict(parent=sum(a.values()), candidate=sum(b.values()),
                     gains=[k for k in panel if b[k] and not a[k]], losses=[k for k in panel if a[k] and not b[k]])
        from promotion96 import prompt_change, promotion_rules
        frozen = _read(state / "public-frozen-policy.json", {}).get("policy", {})
        joint = bool(frozen and prompt_change(frozen, candidate["policy"]) == "joint")
        verified = evaluate_transfer(delta, repeats, examples, panel,
                                     unexposed=_keys(score["unexposed"]), joint=joint,
                                     rules=promotion_rules(protocol, candidate))
        if digest(verified) != digest(score):
            return None
        result = {k: score[k] for k in ("count", "parent", "candidate", "stable_net")}
        result["native_outputs"] = _native_comparison(controls, arms["candidate"], arms["repeated"])

        def behavior(key, arm):
            trace = indexed[key].get("behavior")
            return trace.get(arm) if isinstance(trace, dict) else None

        first = {k: behavior(k, "candidate") for k in panel}
        repeated = {k: behavior(k, "repeated") for k in repeats}
        if reply_field is not None:
            baseline = {k: behavior(k, "baseline") for k in panel}
            result["reply_field"] = _reply_field(reply_field, baseline, first, repeated, score)
        result["repeat_error_hints"] = _paired_error_hints(first, repeated)
        result.update(_repeat_hint_trace(first, repeated))
        result.update(_hint_outcomes(first, repeated, score))
        hints = {**_hint_totals(first.values()), **_hint_trace(first.values())}
        if hints:
            result["candidate_access"] = hints
        if protocol.get("research") or "robot" in candidate.get("policy", {}):
            result["exposure_check"] = _exposure_check(
                state, version, "panel", data, tuple(arms.values()), score, candidate.get("policy"))
        return result
    except (KeyError, ValueError, TypeError, AttributeError, OSError, SyntaxError):
        return None


def diagnose(state, n, *, reply_field=None):
    """Use public policy digests, counts and fixed guidance. Never read terminal audits."""
    if reply_field is not None:
        from research_evidence import SENSITIVE, _PYTHON_ENVELOPE
        if (not isinstance(reply_field, str) or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]{0,63}", reply_field)
                or SENSITIVE.search(reply_field) or reply_field in _PYTHON_ENVELOPE):
            raise ValueError("Choose a public extension key of the Python tool reply")
    state = Path(state)
    version = f"r{n:02d}"
    def artifact(name):
        return _read(state / f"{version}-{name}.json", {})

    dev = _development(state, version)
    data = artifact("pilot-results")
    pilot = _pilot(data, version, state, reply_field=reply_field) if data else None
    tests = artifact("verdict").get("verdicts", [])
    transfer = artifact("transfer")
    panel = _panel(transfer, state, n, reply_field=reply_field) if transfer else None
    result = dict(round=n, development=dev, pilot=pilot, checks=len(tests),
                  unknown=sum(v["outcome"] == "unknown" for v in tests),
                  next_checks=next_checks(dev, pilot, panel, bool(data), transfer))
    if panel:
        result["public_panel"] = panel
    if artifact("repair-certificate"):
        import correctness96
        result["correctness"] = {"status": "insufficient"}
        try:
            certificate = correctness96.audit(state, n)
            if pilot and correctness96.endorsed(certificate, certificate["candidate"], artifact("verdict")):
                confirmed = bool(panel and correctness96.approved(
                    certificate, certificate["candidate"], artifact("confirmation"), transfer["score"]))
                tied = correctness96.approved(certificate, certificate["candidate"], artifact("verdict"),
                                               data["recheck"])
                status = "public_confirmed" if confirmed else "pilot_confirmed" if tied else "reproduced"
                result["correctness"] = dict(status=status)
            else:
                result["correctness"] = {"status": "reproduced"}
        except (KeyError, TypeError, ValueError, OSError, AttributeError, OverflowError, RecursionError):
            pass
    return result


def next_checks(dev, pilot, panel, has_pilot, transfer):
    """Use the same evidence thresholds for new and independently reconstructed public arms."""
    actions = []
    for section in (pilot, panel):
        visits = (section or {}).get("exposure_check", {}).get("guarded_visits_by_outcome", {})
        if any(v and "condition_only" in (a, b) for group in ("repeated", "repeated_losses")
               for a, row in visits.get(group, {}).items() for b, v in row.items()):
            actions.append("At least one attempt visited a changed condition without reaching its first "
                           "changed statement. Check the returned content and the next independent decision "
                           "before attributing a gain or loss to that statement.")
            break
    for section in (pilot, panel):
        visits = (section or {}).get("exposure_check", {}).get("field_visits_by_outcome", {})
        if any(v and "missed" in (a, b) for group in ("repeated", "repeated_losses")
               for a, row in visits.get(group, {}).items() for b, v in row.items()):
            actions.append("A scored pair missed a changed literal field assignment in at least one run. "
                           "Check the actual reply and the next decision. Visiting a line does not prove "
                           "a completed write, delivery or use.")
            break
    if dev.get("probe_infra_exhausted"):
        actions.append("Infrastructure retries exhausted before a valid probe. Check preflight timing "
                       "and service load. Do not treat missing results as model failures.")
    if dev.get("probe_denied"):
        actions.append("Review the refusal against both the round parent and frozen source. "
                       "Check paired diagnostics before claiming a change was absent.")
    if dev.get("probe_review_timeouts"):
        actions.append("A development review timed out. Check the request, approval and worker receipt "
                       "before counting a run. Do not infer refusal or task failure.")
    probes = [entry["native_outputs"] for entry in dev.get("probe_access_by_policy", {}).values()
              if "native_outputs" in entry]
    if any(item["functions"]["plan"]["unchanged_runs"] for item in probes):
        actions.append("Some probes called the default duration rule without changing its output. "
                       "Compare explicit durations, command types and waypoint counts with the frozen run. "
                       "Check which predictions produced actual commands.")
    if dev["protected_edits"]:
        actions.append("Check supported interfaces before editing. Test stop, failure and stale receipts.")
    if any((item or {}).get("exposure_check", {}).get("status") in {"insufficient", "inconsistent"}
           for item in (pilot, panel)):
        actions.append("The exposure audit is incomplete or inconsistent. Keep original scores separate "
                       "from independently supported gains and losses.")
    if (pilot or {}).get("repeat_delivery", {}).get("one_only"):
        actions.append("A Python response field was delivered in just one attempt of a changed pair. "
                       "Check both routes before crediting a field for a repeated success or loss. "
                       "A shared function hit may only be a condition check.")
    if (pilot or {}).get("repeat_waypoint_budget", {}).get("neither"):
        actions.append("Both attempts registered waypoints without a budget in either reply stream. "
                       "Check delivery conditions before attributing the result to budget feedback.")
    if any((item or {}).get("repeat_error_hints", {}).get("one_only") for item in (pilot, panel)):
        actions.append("A Python error hint reached only one of two attempts. Compare the triggering "
                       "errors and next decisions before attributing a repeated outcome to this hint.")
    hint_pairs = [(item or {}).get("repeat_hint_pairs", {}) for item in (pilot, panel)]
    if any((item or {}).get("replicated_python_hits_missing_hint") for item in (pilot, panel)):
        actions.append("A replicated gain or loss has a verified absence of Python error hints in at least "
                       "one attempt. Keep the score. Check delivery in each attempt and the candidate "
                       "version before attributing that outcome to an error hint.")
    if any(group.get("neither_with_hit") for group in hint_pairs):
        actions.append("Neither attempt received a Python error hint despite a PythonPerception._run hit "
                       "on this pair. Separate error-free controls from failed cells before crediting a hint.")
    groups = [dev.get("probe_access"), (pilot or {}).get("candidate_access"), (panel or {}).get("candidate_access")]
    if any((group or {}).get("python_hint_trace") for group in groups + hint_pairs):
        actions.append("A PythonPerception._run hit may cover only a shared condition. Replay identical inputs "
                       "on frozen, parent and candidate policies to check for inherited or removed hints. "
                       "Keep missing delivery evidence unknown.")
    if any((group or {}).get("python_error_hints", {}).get("delivered") for group in groups):
        actions.append("Compare retries after a delivered Python error hint with the control. A successful "
                       "next cell does not prove adoption or task success.")
    if any((group or {}).get("waypoint_budget", {}).get("budget_returned") for group in
           ((pilot or {}).get("candidate_access"), dev.get("probe_access"))):
        actions.append("The waypoint reply came after the program was written. Check the next decision "
                       "and remaining budget. A prediction request for that ID alone does not show an adjustment.")
    for label, group in (("pilot", (pilot or {}).get("candidate_access")), ("probe", dev.get("probe_access"))):
        if (group or {}).get("xyz_verified_without_read_runs"):
            actions.append(f"Verified XYZ in a {label} packet without a successful literal read pattern. "
                           "Replay the same Python cell with and without XYZ before crediting its output.")
            break
    if any((group or {}).get("false_completion_runs") for group in
           ((pilot or {}).get("candidate_access"), dev.get("probe_access"))):
        actions.append("Check the actual operator instruction against the last measurement before TASK_COMPLETE. "
                       "Inspect feedback on all returned channels before blaming a missing or clipped field. "
                       "A completed job or holding sensor alone does not prove task success.")
    if pilot is None:
        if has_pilot:
            actions.append("Reconcile missing or inconsistent paired evidence before interpreting outcomes.")
        else:
            actions.append("No formal pair yet. Keep development results separate from scored outcomes.")
    else:
        if pilot["complete_access_logs"] < pilot["pairs"] or pilot["partial_pairs"]:
            actions.append("Check the returned tool field, first use and next action. Mark absent evidence unknown.")
        if pilot["unexposed"]:
            actions.append("Select cases that reach the proposed change. Unexposed differences do not establish harm.")
        if pilot["confirmed_losses"]:
            actions.append("Compare the earliest differing action on a repeated loss and narrow or remove the trigger.")
        if pilot["stable_net"] <= 0:
            actions.append("Before adding more guidance, test whether removing or moving the change affects a decision.")
        elif panel and transfer["score"].get("eligible") is False:
            actions.append("Test a different skill or platform outside the original examples before generalizing.")
    if transfer and not panel:
        actions.append("Reconcile missing or inconsistent panel repeats before interpreting transfer.")
    return actions


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("--reply-field", help="Audit one additional top-level Python tool field by name")
    args = parser.parse_args()
    print(json.dumps([diagnose(args.state, int(f.name[1:3]), reply_field=args.reply_field)
                      for f in sorted(args.state.glob("r[0-9][0-9]-input.json"))], indent=2))
