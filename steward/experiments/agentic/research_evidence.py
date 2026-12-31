"""Bounded exports of public training cells. Absolute host paths and raw run trees never cross RPC."""

from __future__ import annotations

import ast
import base64
from bisect import bisect_right
from collections import deque
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
import zipfile

from evidence96 import FIELDS, FRAME, public_case
from research_robot import _JOINTS, sanitize_robot
from rsi_worker import JOB
from telemetry import END, flag, integer, number, obj

DENIED = "not_public_or_incomplete"
MAX_WIRE = 12 * 1024 * 1024
MAX_CELLS = 2048
MAX_CLOCK_BYTES = 1536 * 1024
# Keep a margin for base64 expansion and the index. Files are never partially copied.
BUDGET = 8 * 1024 * 1024
ASSET = re.compile(r"frames/([1-9][0-9]{0,3})/(f[0-4]\.npz|program\.py|result\.json|view\.png)")
TABLES = ("actions.json", "tool_clocks.json")
MAX_PAYLOAD = len(TABLES) + 6 * (5 + 3)  # up to six selected cells, each with f0..4 and three outputs
SENSITIVE = re.compile(
    r"(?i)(?:api[-_ ]?key|password|authorization|access[-_ ]?token|secret[-_ ]?key|"
    r"private[-_ ]?key|bearer\s+\S+|\bsk-[a-z0-9_-]{12,}|"
    r"simulator[_-]?(?:state|mask)|instance[_-]?mask|ground[_-]?truth|"
    r"\b(?:holdout|verifier_only|validation_cases)\b|[a-z]:[/\\]|/(?:home|root|mnt|etc)/)"
)
PROOF = (
    *FIELDS,
    "group",
    "split",
    "splitVersion",
    "selection",
    "trainSha256",
    "caseSha256",
    "manifestSha256",
    "reason",
    "success",
    "official_success",
    "infra_error",
)


def _tag(tag):
    m = JOB.fullmatch(tag) if isinstance(tag, str) and len(tag) <= 120 else None
    if not m or m[1] or str(int(m[4])) != m[4]:
        raise ValueError(DENIED)
    return m[3], int(m[4])


def _eligible(tag, report):
    if not (
        isinstance(report, dict)
        and _tag(tag) == (report.get("group"), report.get("index"))
        and public_case(report, set())
        and flag(report.get("success")) is not None
        and report["success"] is report.get("official_success")
        and report.get("infra_error") is False
        and isinstance(report.get("reason"), str)
        and report["reason"] in END
        and not report.get("error")
    ):
        raise ValueError(DENIED)


def _safe(path):
    """Reject links, junctions and non-regular filesystem objects at every component."""
    if ".." in path.parts:
        raise ValueError(DENIED)
    for f in (path, *path.parents):
        try:
            st = f.lstat()
        except FileNotFoundError:
            continue
        if (
            stat.S_ISLNK(st.st_mode)
            or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(DENIED)
        if not stat.S_ISDIR(st.st_mode) and not (f == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1):
            raise ValueError(DENIED)


def _read(path, cap):
    _safe(path)
    try:
        with path.open("rb") as stream:
            data = stream.read(cap + 1)
            return data if len(data) <= cap else None
    except FileNotFoundError:
        return None


def _json(raw):
    if raw is not None:
        try:
            return json.loads(raw)
        except (ValueError, RecursionError):
            pass
    return None


def _dump(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _records(d, name, notes):
    raw = _read(d / name, 12 * 1024 * 1024)
    if raw is None:
        notes.append(f"{name} missing or over size limit")
        return
    for line in io.BytesIO(raw):
        row = _json(line)
        if not isinstance(row, dict):
            notes.append(f"{name} truncated or malformed")
            break
        yield row


def _kinematics(row):
    """Expose only numeric robot measurements, known gripper states and actuator fields."""

    def clean(v, depth=0):
        if type(v) in (int, float) and -1e12 < v < 1e12 or type(v) is bool:
            return v
        if isinstance(v, str) and v in ("open", "close", "closed", "moving", "unknown"):
            return v
        if depth < 4 and isinstance(v, list) and len(v) <= 64:
            return [clean(x, depth + 1) for x in v]
        if depth < 4 and isinstance(v, dict) and len(v) <= 64:
            return {
                k: clean(x, depth + 1)
                for k, x in v.items()
                if re.fullmatch(r"[a-zA-Z0-9_.-]{1,48}", k) and not SENSITIVE.search(k)
            }
        return None

    allowed = ("base", "tcp", "joints", "gripper", "grippers", "tcp_left", "tcp_right", "odometry", "stamp")
    return {key: clean(row[key]) for key in allowed if key in row}


def _twin_plans(d, notes):
    """Join legacy Lite jobs by their own receipt. Never associate plans by log order."""
    plans, jobs, owners = {}, {}, {}
    for row in _records(d, "native_hooks.jsonl", notes):
        if row.get("event") == "predict":
            receipt = obj(row.get("receipt"))
            key = receipt.get("id")
            if isinstance(key, str) and re.fullmatch(r"lite-rcpt-\d+", key):
                plans[key] = (obj(receipt.get("plan")) if key not in plans and
                              receipt.get("feasible") is True else {})
        if row.get("event") == "job":
            job = obj(row.get("job"))
            key, receipt = job.get("id"), job.get("receipt")
            if isinstance(key, str) and re.fullmatch(r"lite-job-\d+", key) and isinstance(receipt, str):
                owners[receipt] = key if receipt not in owners else None
                jobs[key] = (receipt, integer(row.get("commands")) or 0) if key not in jobs else ("", 0)
    return {key: (plans[receipt], sent) for key, (receipt, sent) in jobs.items()
            if owners.get(receipt) == key and plans.get(receipt)}


def _twin_targets(event, plans):
    """Keep only normalized public positions and requested orientations, never raw receipts."""
    from steward.ego.lite_port_motion import rigid, twin_request, xyzq

    if "joints" not in obj(event.get("command")):
        return {}
    targets = obj(event.get("tcp_targets"))
    if not targets:
        job = event.get("job")
        index = integer(event.get("waypoint"))
        if not isinstance(job, str) or job not in plans or index is None:
            return {}
        plan, sent = plans[job]
        cmds, wps = plan.get("commands"), plan.get("waypoints")
        if (not isinstance(cmds, list) or not isinstance(wps, list) or len(cmds) != len(wps)
                or not index < sent <= len(cmds)
                or obj(cmds[index]).get("command") != event["command"]):
            return {}
        targets = obj(wps[index])
    out = {}
    for key in ("tcp_left", "tcp_right"):
        if key in targets:
            try:
                # An unresolvable track reference must remain unknown.
                p, r = twin_request(targets[key], [])
                out[key] = xyzq(rigid(p, r)) if r is not None else dict(p=p.tolist())
            except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError):
                pass
    return out


def _mobile_targets(event):
    """The original request and its planar projection must come from the action itself."""
    from steward.ego.lite_port_motion import vector

    targets = obj(event.get("tcp_targets"))
    raw = obj(targets.get("tcp"))
    try:
        target = dict(p=vector(raw.get("p")))
        if "q" in raw:
            q = vector(raw["q"], 4)
            if math.isclose(math.hypot(*q), 1., abs_tol=1e-5):
                target["q"] = q
        out = dict(tcp=target)
    except (ValueError, TypeError, OverflowError):
        return {}
    try:
        out["tcp_projected"] = dict(p=vector(obj(targets.get("tcp_projected")).get("p")))
    except (ValueError, TypeError, OverflowError):
        pass
    return out


def _actions(d, notes, *, twin=False, mobile=False):
    out, size = deque(), 2
    plans = None
    for seq, record in enumerate(_records(d, "actions.jsonl", notes), 1):
        event = obj(record.get("execution"))
        stage = event.get("stage")
        if stage not in ("before_command", "tracking"):
            continue
        item = dict(
            seq=seq,
            wall=number(record.get("wall")),
            waypoint=integer(event.get("waypoint")),
            stage=stage,
            ticks=integer(record.get("clock_ticks")),
            command=_kinematics(obj(event.get("command"))),
            measured=_kinematics(obj(record.get("measured"))),
        )
        if twin and "joints" in item["command"]:
            if not event.get("tcp_targets") and plans is None:
                plans = _twin_plans(d, notes)
            if targets := _twin_targets(event, plans or {}):
                item["tcp_targets"] = targets
                item["target_source"] = "action" if event.get("tcp_targets") else "matched_receipt"
        elif mobile and "joints" in item["command"] and (targets := _mobile_targets(event)):
            item["tcp_targets"] = targets
            item["target_source"] = "action"
        part = _dump(item)
        size += len(part) + 1
        out.append(part)
        while size > 512 * 1024 or len(out) > 1024:
            size -= len(out.popleft()) + 1
    if out and json.loads(out[0])["seq"] > 1:
        notes.append("actions.json contains only the newest bounded samples")
    return b"[" + b",".join(out) + b"]"


def _actor_events(path, notes):
    """DSH's JSON stream includes tool arguments. Never copy the stream to the lab."""
    _safe(path)
    try:
        with path.open("rb") as stream:
            while line := stream.readline(8 * 1024 * 1024):
                if stream.tell() > 128 * 1024 * 1024 or not line.endswith(b"\n") and stream.peek(1):
                    notes.append("actor.jsonl exceeds scan limit; tool history incomplete")
                    break
                row = _json(line)
                if not isinstance(row, dict):
                    notes.append("actor.jsonl malformed; tool history incomplete")
                    break
                if row.get("type") in ("session", "tool_call", "tool_result"):
                    yield row
    except FileNotFoundError:
        notes.append("actor.jsonl missing; tool clocks unavailable")


def _clock(reply):
    """Only accept a clock in the rendered tool envelope, never in a Python result."""
    if "trialClock" not in reply:
        return "absent", None
    raw = obj(reply["trialClock"])
    clock = {}
    for key in ("remainingSeconds", "physicsSteps", "horizonSteps", "clockTicks"):
        if key in raw:
            value = raw[key]
            if integer(value) is None and not (key == "horizonSteps" and value is None):
                return "invalid", None
            clock[key] = value
    return ("recorded", clock) if clock else ("invalid", None)


_JOB_TOOLS = {"skill_run", "skill_status", "ego_move_tcp_delta", "ego_base_delta", "ego_gripper"}
_TERMINAL = ("succeeded", "failed", "stopped")
_AXIS = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(_JOINTS))) + r")\b", re.I)
_UNIT = re.compile(r"(?<![a-z_])(?:mm|cm|m|millimet(?:er|re)s?|met(?:er|re)s?|rad(?:ian)?s?|deg(?:ree)?s?)\b"
                   r"|°|毫米|厘米|弧度", re.I)
_FOLLOW_UP = _JOB_TOOLS | {"ego_state", "ego_run_python", "ego_predict", "ego_locate"}
_GAP = re.compile(
    r"(TCP|tcp_left|tcp_right|base pivot) target minus measured xyz in odometry "
    r"\[-?\d+\.\d+, -?\d+\.\d+, -?\d+\.\d+\] mm, orientation gap \d+\.\d+ deg\."
)


def _grip_feedback(body, signals):
    """Only simultaneous measured flags. A grasp sensor never identifies the object."""
    grips = obj(obj(body).get("grippers"))
    if set(grips) == {"gripper"}:
        value = obj(grips["gripper"]).get("holding")
        if type(value) is bool:
            signals.add("single_grip_true" if value else "single_grip_false")
        return
    left, right = (obj(grips.get(side + "_link6")).get("holding") for side in "LR")
    if type(left) is bool and type(right) is bool:
        label = ("neither", "R_only", "L_only", "both")[2 * left + right]
        signals.add("holding_" + label)


def _signals(reply):
    """Project specific response fields only. Do not search Python results or arbitrary text."""
    state, job = set(), set()
    _grip_feedback(reply.get("measuredBody"), state)
    _grip_feedback(obj(reply.get("postcondition")).get("actual"), job)
    current = obj(reply.get("currentSkill"))
    if current:
        state.add("currentSkill")
    api = reply.get("motionAPI")
    if isinstance(api, str):
        state.add("motionAPI")
        if re.search(r"\bnative_objects_json\b[^\n.]{0,120}\blist\b", api):
            state.add("native_list_hint")
    for dest, text in ((state, api), (state, current.get("message")), (job, reply.get("message"))):
        if isinstance(text, str) and (match := _GAP.search(text)):
            dest.add("base_gap" if match[1] == "base pivot" else "tcp_gap")
    return state, job


_PYTHON_ENVELOPE = frozenset("""
ok program_id frame_id inputs recent_programs camera stamp trialClock sam console result writes
reused_program_id canPlanWaypoints waypointVersion
error message images image views outputs diagnostics elapsed_ms
""".split())


def _program_key(data):
    pid = data.get("program_id")
    if isinstance(pid, str) and re.fullmatch(r"prog_[0-9a-f]{32}", pid):
        return _sha(pid.encode())


def _python_reply(reply):
    """Ephemeral matching keys only. Never publish an error, its digest or a hint value."""
    if reply.get("ok") is True and "error" not in reply:
        return True, _program_key(reply), False
    error = reply.get("error")
    if (reply.get("ok") is not False or "program_id" in reply or not isinstance(error, str)
            or not 0 < len(error) <= 2400 or not error.strip()):
        return None
    hint = reply.get("hint")
    if "hint" in reply and (not isinstance(hint, str) or not 0 < len(hint) <= 2048
                            or not hint.strip() or SENSITIVE.search(hint)):
        return None
    return False, _sha(error.encode()), "hint" in reply


def _projection(reply):
    """Correlate an added response field by name digest, never its value or arbitrary text."""
    extra, program = [], None
    if reply.get("ok") is True:
        wp = obj(reply.get("result")).get("waypoints")
        if reply.get("canPlanWaypoints") is True and isinstance(wp, list) and wp:
            program = _program_key(reply)
        for k in reply:
            if (isinstance(k, str) and k not in _PYTHON_ENVELOPE and re.fullmatch("[A-Za-z][A-Za-z_0-9]{0,63}", k)
                    and not SENSITIVE.search(k)):
                extra.append(_sha(k.encode("ascii"))[:16])
            if len(extra) > 12:
                return (*_signals(reply), None, program, None)
    return (*_signals(reply), extra, program, _python_reply(reply))


def _encoder(value):
    # Unlike telemetry.number, joint positions may be negative. Never accept bool as 0 or 1.
    return type(value) in (int, float) and -1e12 < value < 1e12


def _joint_reply(reply):
    """Only the terminal envelope can attest to a command and its reported observation."""
    if reply.get("state") not in _TERMINAL:
        return
    post = obj(reply.get("postcondition"))
    actual = obj(post.get("actual"))
    stamp = number(actual.get("stamp"))
    cmd, seen = obj(obj(post.get("intended")).get("joints")), obj(actual.get("joints"))
    pairs = {key: [cmd[key], seen[key]] for key in sorted(_JOINTS & cmd.keys() & seen.keys())
             if _encoder(cmd[key]) and _encoder(seen[key])}
    if pairs and stamp is not None:
        text = reply.get("message") if isinstance(reply.get("message"), str) else ""
        return dict(state=reply["state"], stamp=stamp, pairs=pairs, mentions_axis=bool(_AXIS.search(text)),
                    mentions_unit=bool(_UNIT.search(text)))


# Single-TCP ports use odometry metres. Only the seven arm encoders are angles.
_ARM_RAD = _JOINTS & {f"robot0_joint{i}" for i in range(1, 8)}
_MOTION_FIELDS = {"joint_reply", "tcp_reply"}


def _xyz_m(values):
    return isinstance(values, list) and len(values) == 3 and all(_encoder(v) and abs(v) < 10 for v in values)


def _tcp_reply(reply):
    """Keep the last acknowledged TCP translation and the observation in this same terminal reply."""
    if reply.get("state") not in _TERMINAL:
        return
    post = obj(reply.get("postcondition"))
    intended, actual = obj(post.get("intended")), obj(post.get("actual"))
    matrix, position = intended.get("tcp"), obj(actual.get("tcp")).get("p")
    stamp = number(actual.get("stamp"))
    if (stamp is None or not _xyz_m(position) or "joints" in intended
            or not isinstance(matrix, list) or len(matrix) != 4
            or not all(isinstance(r, list) and len(r) == 4 and all(map(_encoder, r)) for r in matrix)
            or matrix[3] != [0, 0, 0, 1]):
        return
    target = [r[3] for r in matrix[:3]]
    if not _xyz_m(target):
        return
    result = dict(state=reply["state"], stamp=stamp, target_m=target, actual_m=position)
    angles = obj(actual.get("joints"))
    measured = {k: angles[k] for k in sorted(_ARM_RAD) if _encoder(angles.get(k))}
    if measured:
        result["joints_rad"] = measured
    return result


def _full_replies(d, sid, notes, *, project=None, batches=None, joints=None, tcp=None):
    """Recover clipped replies and optional tool grouping. Never export text or call IDs."""
    if not isinstance(sid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", sid):
        return {}
    try:
        import zstandard

        root = d / "dsh-home" / "sessions"
        _safe(root)
        paths = []
        for folder in root.iterdir():
            if not folder.is_dir():
                continue
            path = folder / sid / "session.v4.jsonl.zstd"
            _safe(path)
            if path.is_file():
                paths.append(path)
        if len(paths) != 1 or paths[0].stat().st_size > 32 * 1024 * 1024:
            return {}
    except (ImportError, OSError, ValueError):
        notes.append("DSH session unavailable for truncated replies")
        return {}

    results, groups, names = {}, [], {}
    channels = [(records, extract) for records, extract in ((joints, _joint_reply), (tcp, _tcp_reply))
                if records is not None]
    count = 0
    try:
        with paths[0].open("rb") as stream:
            decoder = zstandard.ZstdDecompressor(max_window_size=32 * 1024 * 1024)
            with decoder.stream_reader(stream, read_across_frames=True) as raw, io.BufferedReader(raw) as src:
                header = obj(_json(src.readline(65536)))
                if header.get("type") != "session" or header.get("id") != sid or header.get("version") != 4:
                    return {}
                used = 0
                while line := src.readline(8 * 1024 * 1024):
                    used += len(line)
                    if used > 128 * 1024 * 1024 or not line.endswith(b"\n"):
                        notes.append("partial DSH session; some clocks may be unavailable")
                        break
                    event = obj(_json(line))
                    if not event:
                        batches = None
                    if batches is not None and event.get("type") == "assistant/message":
                        msg = obj(obj(event.get("data")).get("message"))
                        content = msg.get("content")
                        if (event.get("surfaceOp") != "append" or msg.get("role") != "assistant"
                                or not isinstance(content, list)):
                            batches = None
                            continue
                        calls = [(part.get("id"), part.get("name")) for part in content
                                 if obj(part).get("type") == "tool-call"]
                        count += len(calls)
                        if count > 4096 or any(not isinstance(k, str) or not 0 < len(k) <= 512 or
                                               not _tool_name(name) for k, name in calls):
                            batches = None
                        elif calls:
                            groups.append(calls)
                            names.update(calls)
                        continue
                    if event.get("type") != "tool/result":
                        continue
                    msg = obj(obj(event.get("data")).get("message"))
                    key, content = msg.get("toolCallId"), msg.get("content")
                    if (event.get("surfaceOp") != "append" or msg.get("role") != "tool" or not isinstance(key, str)
                            or len(key) > 512 or not isinstance(content, list)):
                        if isinstance(key, str) and key in names:
                            for records, _ in channels:
                                records[key] = None
                        continue
                    if key in results:
                        results[key] = None  # ambiguous IDs cannot repair a truncated reply
                        for records, _ in channels:
                            records[key] = None
                        continue
                    results[key] = None
                    text = "".join(b["text"] for b in content if obj(b).get("type") == "text"
                                   and isinstance(b.get("text"), str))
                    reply = _json(text)
                    if isinstance(reply, dict):
                        frame = reply.get("frame_id")
                        # DSH removes an incomplete trailing UTF-8 character.
                        prefix = text.encode()[:8192].decode("utf8", "replace").removesuffix("\ufffd")
                        results[key] = (
                            _sha(prefix.encode()), _clock(reply),
                            frame if isinstance(frame, str) and FRAME.fullmatch(frame) else None,
                            (project or _signals)(reply),
                        )
                        if names.get(key) in _JOB_TOOLS and msg.get("toolName", names[key]) == names[key]:
                            for records, extract in channels:
                                if key not in records and (sample := extract(reply)):
                                    records[key] = (results[key][0], len(text.encode()) > 8192, count, sample)
                    if len(results) >= 4096:
                        break
                else:
                    if batches is not None:
                        batches.extend(groups)
    except (OSError, ValueError, zstandard.ZstdError):
        notes.append("unreadable DSH session; some clocks may be unavailable")
    return results


def _tool_name(tool):
    if isinstance(tool, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tool) and not SENSITIVE.search(tool):
        return tool
    return None


def _mark_batches(rows, issued, batches):
    """Require one complete, ordered join per session. An actor may dispatch a batch serially."""
    declared = [call for group in batches for call in group]
    if not declared or declared != issued or len({k for k, _ in declared}) != len(declared):
        return False
    start = len(rows) - len(issued)
    for group in batches:
        for row in rows[start:start + len(group)]:
            row["message_first_tool"] = start + 1
        start += len(group)
    return True


def _tool_clocks(d, cells, notes, *, rendered=None):
    # callId is private correlation metadata. Sequence numbers expose call order
    # even for repeated tools, out-of-order completions and calls without a reply.
    pending, rows = {}, []
    session, issued = 0, {}
    following, registrations = [], []
    sid, full = None, None
    batches, dispatch, observed = [], [], {}
    motion = {name: {} for name in _MOTION_FIELDS}
    sessions, actor_notes = {}, []
    order_ok = True

    def finish_session():
        if not sid or not dispatch:
            return
        if full is None:
            # Recover grouping even for a session containing no clipped replies.
            # An absent optional ledger cannot invalidate earlier verified clocks.
            _full_replies(d, sid, [], batches=batches, joints=motion["joint_reply"], tcp=motion["tcp_reply"])
        if not _mark_batches(rows, dispatch, batches) or not order_ok or actor_notes:
            return
        # The two streams must independently attest the same call, name and returned bytes.
        # Later calls from a single assistant message may have been dispatched serially.
        start = len(rows) - len(dispatch)
        starts = [r["seq"] for r in rows[start:] if r["seq"] == r["message_first_tool"]]
        for row, (key, name) in zip(rows[start:], dispatch):
            match = observed.get(key)
            if name not in _JOB_TOOLS or not match:
                continue
            for field, records in motion.items():
                saved = records.get(key)
                if saved and saved[:2] == match[:2]:
                    first_later = bisect_right(starts, max(start + saved[2], match[2]))
                    following_seq = starts[first_later] if first_later < len(starts) else None
                    row[field] = dict(saved[3], next_message=following_seq)

    by_frame = {c["frame"]: c for c in cells if "frame" in c}
    for event in _actor_events(d / "actor.jsonl", actor_notes):
        if event["type"] == "session":
            finish_session()
            batches.clear()
            dispatch.clear()
            observed.clear()
            for records in motion.values():
                records.clear()
            order_ok = True
            sid, full = event.get("sessionId"), None
            if isinstance(sid, str) and 0 < len(sid) <= 128:
                if sid in sessions:
                    # The boundaries of a repeated session are ambiguous.
                    for previous in sessions[sid]:
                        for field in motion:
                            previous.pop(field, None)
                    sid = None
                else:
                    sessions[sid] = []
            session += 1
            issued.clear()
            pending.clear()
            following.clear()
            registrations.clear()
            continue
        key = event.get("callId")
        if not isinstance(key, str) or not 1 <= len(key) <= 512:
            key = None
        if event["type"] == "tool_call":
            if len(rows) >= 4096:
                notes.append("tool history capped at 4096 calls")
                order_ok = False
                break
            row = dict(seq=len(rows) + 1, tool=_tool_name(event.get("tool")), wall=number(event.get("wall")),
                       status="pending", clock_status="no_reply", trialClock=None)
            dispatch.append((key, row["tool"]))
            if isinstance(sid, str) and sid in sessions:
                sessions[sid].append(row)
            if rendered is not None and key is not None:
                if key in issued:
                    issued[key]["ambiguous"] = row["ambiguous"] = True
                issued[key] = row
            if rendered is not None and row["tool"] == "ego_run_python":
                args = event.get("input")
                args = obj(_json(args) if isinstance(args, str) else args)
                row["xyz_requested"] = args.get("xyz_odom") is True
                row["session"] = session
                row["overlap"] = bool(pending)
                if "source" in args:
                    source = args["source"]
                    row["source_sha"] = _sha(source.encode()) if isinstance(source, str) else None
                if "reuse" in args:
                    row["reuse_key"] = _program_key(dict(program_id=args["reuse"]))
            if rendered is not None and row["tool"] == "ego_predict":
                args = event.get("input")
                args = obj(_json(args) if isinstance(args, str) else args)
                row["request"] = "other"
                if args.get("skill") == "move_arms":
                    if _program_key(args) and "waypoints" not in args:
                        row["request"] = "program"
                        if len(registrations) == 1:
                            prev = registrations[0]
                            prev["next_predict"] = (prev["seq"] == len(rows)
                                                    and prev["registration"] == _program_key(args))
                    elif ("program_id" not in args and isinstance(args.get("waypoints"), list)
                          and args["waypoints"]):
                        row["request"] = "explicit"
            registrations.clear()
            rows.append(row)
            for entry in following:
                entry["next_call"] = row["tool"] if row["tool"] in _FOLLOW_UP else "other"
            following.clear()
            if key is None or key in pending:
                row["clock_status"] = "unpaired"
                previous = pending.get(key)
                if previous:
                    previous["clock_status"] = "unpaired"
                pending[key] = None
            else:
                pending[key] = row
            continue
        row = pending.pop(key, None)
        if row is None:
            order_ok = False
            if key in issued:
                issued[key]["ambiguous"] = True
            if "unpaired tool result" not in notes:
                notes.append("unpaired tool result")
            continue
        status = event.get("status")
        row["status"] = status if status in ("completed", "error", "failed") else "unknown"
        row["reply_wall"] = number(event.get("wall"))
        text = event.get("result")
        row["source"] = "actor"
        if (row["tool"] in _JOB_TOOLS and event.get("tool", row["tool"]) == row["tool"]
                and row["status"] == "completed" and isinstance(text, str)
                and type(event.get("truncated", False)) is bool):
            observed[key] = (_sha(text.encode(errors="replace")), event.get("truncated", False), len(rows))
        if event.get("truncated"):
            if full is None:
                full = _full_replies(d, sid, notes, project=_projection if rendered is not None else None,
                                     batches=batches, joints=motion["joint_reply"], tcp=motion["tcp_reply"])
            saved = full.get(key)
            if not saved or not isinstance(text, str) or _sha(text.encode(errors="replace")) != saved[0]:
                row["clock_status"] = "truncated"
                continue
            _, (row["clock_status"], row["trialClock"]), frame, signals = saved
            row["source"] = "session"
        else:
            reply = _json(text) if isinstance(text, str) else text
            if not isinstance(reply, dict):
                row["clock_status"] = "non_json"
                continue
            row["clock_status"], row["trialClock"] = _clock(reply)
            frame = reply.get("frame_id")
            if rendered is not None:
                signals = _projection(reply)
        if rendered is not None and row["status"] == "completed":
            state, job, extra, program, outcome = signals
            labels = state if row["tool"] == "ego_state" else job if row["tool"] in _JOB_TOOLS else ()
            if row["tool"] == "ego_run_python" and isinstance(frame, str) and frame in by_frame:
                if event.get("tool", row["tool"]) == row["tool"]:
                    row["outcome"] = outcome
                row["issued_by_reply"] = len(rows)
                if program:
                    # Only the verifier path uses this ephemeral correlation key.
                    row["registration"] = program
                    registrations.append(row)
                if extra is None:
                    notes.append("too many response fields")
                elif extra:
                    row["extensions"] = extra
            for label in sorted(labels):
                # A tool with seq <= calls_at_reply may have been issued in parallel.
                entry = rendered.setdefault(label, dict(count=0, first_tool=row["seq"], calls_at_reply=len(rows)))
                entry["count"] += 1
                if label.startswith(("holding_", "single_grip_")):
                    entry.update(last_tool=row["seq"], last_channel=row["tool"], last_source=row["source"],
                                 last_calls_at_reply=len(rows))
                if entry["count"] == 1 and label in ("tcp_gap", "base_gap"):
                    following.append(entry)
        if row["tool"] == "ego_run_python":
            if isinstance(frame, str) and frame in by_frame:
                row["cell"] = by_frame[frame]["n"]
                by_frame[frame]["tool_seq"] = row["seq"]
            elif rendered is not None:
                # A cell reply missing from the ledger prevents a verified zero.
                # Plain tool validation errors may precede any Python execution.
                *_, outcome = signals
                if frame is not None or outcome is not None:
                    notes.append("unlinked Python reply")
    finish_session()
    notes.extend(actor_notes)
    return rows


def _table(rows):
    # One row per line so that read(start,limit) works for long episodes.
    return b"[\n" + b",\n".join(map(_dump, rows)) + b"\n]"


def _clock_bytes(rows, notes):
    data = _table(rows)
    if len(data) > MAX_CLOCK_BYTES and any("tcp_reply" in r for r in rows):
        notes.append("omitted TCP replies to preserve the tool clock budget")
        for row in rows:
            row.pop("tcp_reply", None)
        data = _table(rows)
    if len(data) > MAX_CLOCK_BYTES:
        # Keep the complete clock history in preference to optional diagnostics.
        notes.append("omitted joint replies to preserve the tool clock budget")
        for row in rows:
            row.pop("joint_reply", None)
        data = _table(rows)
        if len(data) > MAX_CLOCK_BYTES:
            notes.append("tool clocks exceed the portable byte limit")
            rows.clear()
            return _table(rows)
    return data


def _valid_motion(row, rows, field):
    receipt = obj(row.get(field))
    common = {"state", "stamp", "next_message"}
    if (not common <= receipt.keys()
            or row.get("tool") not in _JOB_TOOLS or row.get("status") != "completed"
            or row.get("source") not in ("actor", "session") or "message_first_tool" not in row
            or row["clock_status"] not in ("recorded", "absent", "invalid")
            or receipt["state"] not in _TERMINAL or number(receipt["stamp"]) is None):
        return False
    nxt = receipt["next_message"]
    if nxt is not None and not (type(nxt) is int and row["seq"] < nxt <= len(rows)
                                and obj(rows[nxt - 1]).get("message_first_tool") == nxt):
        return False
    if field == "tcp_reply":
        if (receipt.keys() - common - {"target_m", "actual_m", "joints_rad"}
                or not _xyz_m(receipt.get("target_m")) or not _xyz_m(receipt.get("actual_m"))):
            return False
        if "joints_rad" not in receipt:
            return True
        angles = obj(receipt["joints_rad"])
        return bool(angles) and angles.keys() <= _ARM_RAD and all(map(_encoder, angles.values()))
    if (receipt.keys() - common != {"pairs", "mentions_axis", "mentions_unit"}
            or any(type(receipt[k]) is not bool for k in ("mentions_axis", "mentions_unit"))):
        return False
    pairs = obj(receipt["pairs"])
    return bool(pairs) and pairs.keys() <= _JOINTS and all(
        isinstance(pair, list) and len(pair) == 2 and all(map(_encoder, pair)) for pair in pairs.values())


def _valid_clocks(rows, cell_count):
    if not isinstance(rows, list) or len(rows) > 4096:
        return False
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or set(row) - {
            "seq", "tool", "wall", "status", "clock_status", "trialClock", "reply_wall", "source", "cell",
            "message_first_tool", *_MOTION_FIELDS
        }:
            return False
        state = row.get("clock_status")
        if "message_first_tool" in row:
            first = row["message_first_tool"]
            if type(first) is not int or not 1 <= first <= i or (
                    first < i and rows[i-2].get("message_first_tool") != first):
                return False
        if (integer(row.get("seq")) != i or _tool_name(row.get("tool")) != row.get("tool")
                or row.get("status") not in ("completed", "error", "failed", "unknown", "pending")
                or row.get("source") not in (None, "actor", "session")
                or state not in ("recorded", "absent", "invalid", "non_json", "truncated", "no_reply", "unpaired")
                or any(number(row.get(k)) != row.get(k) for k in ("wall", "reply_wall"))
                or (state == "recorded" and _clock(row) != (state, row.get("trialClock")))
                or (state != "recorded" and row.get("trialClock") is not None)
                or ("cell" in row and not (0 < (integer(row["cell"]) or 0) <= cell_count))
                or _MOTION_FIELDS <= row.keys()
                or any(not _valid_motion(row, rows, field) for field in _MOTION_FIELDS & row.keys())):
            return False
    return True


def archive_clocks(d, cells):
    """Persist a compact projection before a run is moved off the DSH host."""
    notes = []
    index = [dict(n=i, frame=c.get("frame")) for i, c in enumerate(cells, 1)
             if isinstance(c.get("frame"), str) and FRAME.fullmatch(c["frame"])]
    rows = _tool_clocks(d, index, notes)
    raw = _clock_bytes(rows, notes)
    path = d / "tool_clocks.json"
    _safe(path)
    with tempfile.NamedTemporaryFile(dir=d, delete=False) as tmp:
        tmp.write(raw)
    os.replace(tmp.name, path)
    return dict(sha256=_sha(raw), calls=len(rows), recorded=sum(r["trialClock"] is not None for r in rows),
                incomplete=bool(notes))


def _clock_export(d, report, cells, notes):
    """Revalidate the portable table, or derive it from the original logs for older runs."""
    info = obj(report.get("tool_clocks"))
    raw = _read(d / "tool_clocks.json", MAX_CLOCK_BYTES) if info else None
    if raw and _sha(raw) == info.get("sha256"):
        rows = _json(raw)
        if _valid_clocks(rows, len(cells)) and len(rows) == integer(info.get("calls")):
            if (not info.get("incomplete")
                    and any(r.get("tool") in _JOB_TOOLS and not _MOTION_FIELDS & r.keys() for r in rows)
                    and (d / "actor.jsonl").is_file() and (d / "dsh-home/sessions").is_dir()):
                # Upgrade old public exports in memory only. All existing metadata must still agree.
                warnings = []
                fresh = _tool_clocks(d, [dict(c) for c in cells], warnings)
                if (not warnings and len(fresh) == len(rows)
                        and any(_MOTION_FIELDS & (new.keys() - old.keys()) for old, new in zip(rows, fresh))
                        and all(set(old) <= set(new) <= old.keys() | {"message_first_tool"} | _MOTION_FIELDS
                                and _dump(old) == _dump({k: new[k] for k in old})
                                for old, new in zip(rows, fresh))):
                    rows = fresh
            for row in rows:
                if "cell" in row:
                    cells[row["cell"] - 1]["tool_seq"] = row["seq"]
            if info.get("incomplete"):
                notes.append("portable tool history incomplete")
            return _clock_bytes(rows, notes)
    if info:
        notes.append("portable tool history missing or unverified; consulting original logs")
    return _clock_bytes(_tool_clocks(d, cells, notes), notes)


def _array(archive, name):
    # Decode only the requested array. Never allocate using unchecked .npy shape metadata.
    import numpy as np

    entry = archive.getinfo(name + ".npy")
    if entry.file_size > 12 * 1024 * 1024:
        raise ValueError("oversized input")
    with archive.open(entry) as src:
        fmt = np.lib.format
        version = fmt.read_magic(src)
        if version not in ((1, 0), (2, 0)):
            raise ValueError("unsupported array format")
        header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
        shape, order, dtype = header(src)
        size = math.prod(shape) * dtype.itemsize
        if (
            len(shape) > 3
            or any(n <= 0 or n > 8192 for n in shape)
            or dtype.kind not in "uifU"
            or dtype.itemsize <= 0
            or size > 12 * 1024 * 1024
            or size + src.tell() != entry.file_size
        ):
            raise ValueError("invalid public array")
        return np.frombuffer(src.read(), dtype=dtype).reshape(shape, order="F" if order else "C")


def _packed(clean, original):
    """Re-encode only allowlisted data, respecting the worker's common JSON spellings."""
    # Explorer sometimes returns str(packet[key])[:N] directly, including spaces.
    for ascii_only in (False, True):
        text = json.dumps(clean, ensure_ascii=ascii_only, allow_nan=False)
        if text == original:
            return text
    return _dump(clean).decode()


def _verified_xyz(archive, data):
    """Re-encode an existing aligned point image only if the public geometry fully explains it."""
    import numpy as np

    depth = data["depth_mm"]
    xyz = _array(archive, "xyz_odom")
    k, t = (data[name].astype(float) for name in ("K", "T_odom_camera"))
    r = t[:3, :3]
    if (xyz.dtype != np.float32 or xyz.shape != depth.shape + (3,)
            or k[0, 0] <= 0 or k[1, 1] <= 0 or k[1, 0] != 0 or not np.allclose(k[2], [0, 0, 1])
            or not np.allclose(t[3], [0, 0, 0, 1]) or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or np.linalg.det(r) <= 0):
        raise ValueError("invalid point image or calibration")
    h, w = depth.shape
    z = depth.astype(float) * .001
    y = (np.arange(h)[:, None] - k[1, 2]) / k[1, 1]
    x = (np.arange(w) - k[0, 2] - k[0, 1] * y) / k[0, 0]
    canonical = (np.stack((x * z, y * z, z), axis=-1) @ r.T + t[:3, 3]).astype(np.float32)
    if not np.isfinite(canonical).all():
        raise ValueError("nonfinite point projection")
    canonical[depth == 0] = np.nan
    if not np.array_equal(canonical, xyz, equal_nan=True):
        raise ValueError("inconsistent point projection")
    return canonical  # Never forward private NaN payloads or bits in signed zeros.


def _frame(raw, meta=None, *, estimates=False, geometry_only=False, program=b""):
    """Allowlist actual image/calibration arrays. Never load headers or simulator masks."""
    import numpy as np

    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        keys = archive.namelist()
        if len(keys) > 48 or len(set(keys)) != len(keys):
            raise ValueError("invalid packet")
        x = {k: _array(archive, k) for k in ("rgb", "depth_mm", "K", "T_odom_camera")}
        rgb, depth = x["rgb"], x["depth_mm"]
        if (
            depth.ndim != 2
            or depth.dtype != np.uint16
            or rgb.shape != depth.shape + (3,)
            or rgb.dtype != np.uint8
            or x["K"].shape != (3, 3)
            or x["T_odom_camera"].shape != (4, 4)
            or not all(x[k].dtype.kind in "fiu" and np.isfinite(x[k]).all() for k in ("K", "T_odom_camera"))
        ):
            raise ValueError("invalid RGB-D geometry")
        xyz_status = "missing"
        if "xyz_odom.npy" in keys:
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    x["xyz_odom"] = _verified_xyz(archive, x)
                xyz_status = "verified"
            except (ValueError, EOFError, OSError, TypeError, ArithmeticError, zipfile.BadZipFile):
                xyz_status = "invalid"
        if meta is not None:
            meta["xyz_odom"] = xyz_status
        if geometry_only:
            return xyz_status
        if "stamp.npy" in keys:
            stamp = _array(archive, "stamp")
            if stamp.ndim or stamp.dtype.kind not in "fiu" or not np.isfinite(stamp):
                raise ValueError("invalid stamp")
            x["stamp"] = stamp
        if "camera.npy" in keys:
            camera = _array(archive, "camera")
            if (
                camera.ndim
                or not re.fullmatch(r"[\w./:-]{1,120}", str(camera))
                or SENSITIVE.search(str(camera))
            ):
                raise ValueError("invalid camera")
            x["camera"] = camera
        if meta is not None:
            # Different programs, masks, timestamps and optional fields can all
            # accompany exactly the same pixels and projection.
            if "camera" in x and "stamp" in x and number(float(x["stamp"])) is not None:
                meta["sensor_stamp"] = float(x["stamp"])
                meta["camera_sha256"] = _sha(str(x["camera"]).encode())
            digest = hashlib.sha256()
            for key in ("rgb", "depth_mm", "K", "T_odom_camera"):
                value = x[key]
                digest.update(_dump([key, value.dtype.str, value.shape]))
                digest.update(value.tobytes())
            meta["rgbd_sha256"] = digest.hexdigest()
        # Keep the interface used by Explorer (a scalar JSON string), never an
        # object array, simulator metadata or a pose inferred from another frame.
        status = "missing"
        if "robot_json.npy" in keys:
            try:
                robot = _array(archive, "robot_json")
                if robot.ndim or robot.dtype.kind != "U" or robot.nbytes > 4 * 65536:
                    raise ValueError("invalid robot input")
                clean = sanitize_robot(str(robot))
                x["robot_json"] = np.array(_packed(clean, str(robot)))
                status = "filtered" if clean != json.loads(str(robot)) else "present"
            except (ValueError, EOFError, OSError, TypeError, OverflowError, zipfile.BadZipFile):
                status = "invalid"
        if meta is not None:
            meta["robot_json"] = status
        if meta is not None:
            meta["native_objects_json"] = "missing"
        if (estimates or meta is not None) and "native_objects_json.npy" in keys:
            from research_robot import sanitize_objects

            try:
                objects = _array(archive, "native_objects_json")
                if objects.ndim or objects.dtype.kind != "U" or objects.nbytes > 1024 * 1024:
                    raise ValueError("invalid object input")
                clean = sanitize_objects(str(objects))
                if estimates:
                    x["native_objects_json"] = np.array(_packed(clean, str(objects)))
                if meta is not None:
                    # An unreferenced field stays out of the replay. Report only the
                    # verified schema so its omission cannot be mistaken for sensor loss.
                    meta["native_objects_json"] = "filtered" if estimates else "source_list_omitted"
            except (ValueError, EOFError, OSError, TypeError, OverflowError, zipfile.BadZipFile):
                if meta is not None:
                    meta["native_objects_json"] = "invalid"
        # The worker exposes packet key order. Only retain known optional fields
        # reached by the original code or a key inventory. Never turn missing or
        # nonempty program tracks into an empty list for replay.
        enumerates = b".keys(" in program or b".files" in program
        for name in ("program_tracks_json", "last_motion_json"):
            if name + ".npy" not in keys or not (enumerates or name.encode() in program):
                continue
            try:
                data = _array(archive, name)
                if data.ndim or data.dtype.kind != "U" or data.nbytes > 4 * 65536:
                    raise ValueError("invalid optional input")
                raw_text = str(data)
                if name == "program_tracks_json":
                    if raw_text != "[]":
                        raise ValueError("only verified empty tracks are supported")
                    x[name] = np.array("[]")
                else:
                    from research_robot import public_motion
                    x[name] = np.array(_packed(public_motion(raw_text), raw_text))
                if meta is not None:
                    meta[name] = "empty" if str(x[name]) in ("[]", "{}") else "filtered"
            except (ValueError, EOFError, OSError, TypeError, OverflowError, zipfile.BadZipFile):
                if meta is not None:
                    meta[name] = "unsupported"
        if "sam_mask.npy" in keys:
            mask = _array(archive, "sam_mask")
            if mask.shape != depth.shape or mask.dtype.kind not in "ui":
                raise ValueError("invalid mask")
            x["sam_mask"] = mask
            if "labels_json.npy" in keys:
                packed = _array(archive, "labels_json")
                if packed.ndim or packed.nbytes > 1024 * 1024:
                    raise ValueError("oversized labels")
                labels = json.loads(str(packed))
                if not isinstance(labels, dict) or len(labels) > 1024:
                    raise ValueError("invalid labels")
                clean = {}
                for key, scores in labels.items():
                    if not re.fullmatch(r"\d{1,8}", key):
                        continue
                    clean[key] = {
                        k: v
                        for k, v in obj(scores).items()
                        if re.fullmatch(r"[\w .-]{1,96}", k)
                        and not SENSITIVE.search(k)
                        and number(v) is not None
                        and v <= 1
                    }
                x["labels_json"] = np.array(_packed(clean, str(packed)))
    buf = io.BytesIO()
    ordered = {k[:-4]: x[k[:-4]] for k in keys if k.endswith(".npy") and k[:-4] in x}
    np.savez_compressed(buf, **ordered)
    return buf.getvalue()


def _view(raw):
    from PIL import Image

    buf = io.BytesIO()
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
        if max(image.size) > 960:
            raise ValueError("oversized diagnostic")
        image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _artifacts(cell, row):
    manifest = obj(_json(_read(cell / "manifest.json", 32768)))
    artifacts = {}
    notes = row["notes"] = []
    image = manifest.get("image")
    if isinstance(image, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        row["worker_image"] = image
    digests = obj(manifest.get("files"))
    # An observation may reference packets that were lost before the archive
    # was copied. Preserve their slots, including gaps, even if no data survived.
    count = max(1, len(row.get("inputs", [])), *(i + 1 for i in range(5) if f"f{i}.npz" in digests))
    packets = row["packet_files"] = [f"f{i}.npz" for i in range(count)]
    row["packets"] = {}
    for name, rel, expected in (
        ("program.py", "inputs/program.py", manifest.get("program_sha256")),
        *((name, "inputs/data/" + name, digests.get(name)) for name in packets),
        ("result.json", "result.json", None),
        ("view.png", "view.png", None),
    ):
        raw = _read(
            cell / rel,
            16 * 1024 * 1024 if name in packets else 4 * 1024 * 1024 if name == "view.png" else 256 * 1024,
        )
        if raw is None:
            if name != "view.png":
                notes.append(name + " missing or oversized")
            continue
        if (name in packets or name == "program.py") and _sha(raw) != expected:
            notes.append(name + " unverified; missing manifest or mismatched digest")
            continue
        try:
            if name in packets:
                meta = {"input_sha256": expected}
                program = artifacts.get("program.py", b"")
                raw = _frame(raw, meta, estimates=b"native_objects_json" in program, program=program)
                row["packets"][name] = meta
                if name == "f0.npz":
                    row["input_sha256"] = expected
            elif name == "view.png":
                raw = _view(raw)
            else:
                if name == "result.json":
                    raw = _dump(json.loads(raw))
                if SENSITIVE.search(raw.decode("utf8")):
                    notes.append(name + " unavailable due to sensitive fields")
                    continue
                if name == "program.py":
                    row["program_sha256"] = expected
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            OverflowError,
            RecursionError,
            EOFError,
            zipfile.BadZipFile,
        ):
            notes.append(name + " unusable")
            continue
        artifacts[name] = raw
    return artifacts


def _failure(cell):
    """Extract the exception, never a traceback or host path."""
    for name in ("commit-error.txt", "error.txt"):
        raw = _read(cell / name, 8192)
        if raw:
            lines = raw.decode("utf8", "replace").strip().splitlines()
            if lines:
                tail = lines[-1].strip()[:360]
                if (
                    re.match(r"^(?:[A-Za-z]{1,32}Error|perception transaction rejected):", tail)
                    and not SENSITIVE.search(tail)
                    and not re.search(r"/[\w.-]+/", tail)
                ):
                    return tail
    return None


def _checked_outcome(linked, cell, folder, source_sha):
    """Join the delivered envelope to one checked source, observation and local outcome."""
    outcome = linked.get("outcome")
    if (not outcome or linked.get("ambiguous") or outcome[0] is not cell["ok"]
            or ("source_sha" in linked) == ("reuse_key" in linked)):
        return None
    saved = obj(_json(_read(folder / "observation.json", 32768)))
    if saved.get("frame_id") != cell["frame"]:
        return None
    if "reuse_key" in linked:
        reuse = _program_key(dict(program_id=saved.get("reused_program_id")))
        if not reuse or reuse != linked["reuse_key"]:
            return None
    elif linked["source_sha"] != source_sha or "reused_program_id" in saved:
        return None
    ok, key, hinted = outcome
    errors = [folder / name for name in ("error.txt", "commit-error.txt") if (folder / name).exists()]
    if ok:
        if not errors and key and key == _program_key(saved):
            return True, False, None
        return None
    if "program_id" in saved or len(errors) != 1:
        return None
    raw = _read(errors[0], 8192)
    if not raw or _sha(raw.replace(b"\r\n", b"\n")) != key:
        return None
    # Traceback locations may change between edits. Never compare truncated tails.
    tail = raw.decode("utf8").strip().splitlines()[-1].strip()
    return False, hinted, tail if len(tail) <= 360 and tail == _failure(folder) else None


def _error_hints(calls, failed):
    """Immediate serial follow-ups are observable, intent and task-level recovery are not."""
    counts = dict(verified_errors=0, delivered=0, followups=0, same_error=0, next_ok=0, unknown=failed)
    for call in calls:
        current = call.get("checked_outcome")
        if not current or current[0]:
            continue
        counts["verified_errors"] += 1
        counts["unknown"] -= 1
        if not current[1]:
            continue
        if not counts["delivered"]:
            counts.update(first_cell=call["cell"], first_tool=call["seq"], calls_at_reply=call["issued_by_reply"])
        counts["delivered"] += 1
        seq = call["seq"]
        if call["overlap"] or seq != call["issued_by_reply"] or seq == len(calls):
            continue
        later = calls[seq]
        if later.get("message_first_tool", seq + 1) <= seq:
            # The model had already authored this call before receiving the error.
            continue
        following = later.get("checked_outcome")
        if (not following or later["overlap"] or later["issued_by_reply"] != later["seq"]
                or later["session"] != call["session"] or later["cell"] != call["cell"] + 1):
            continue
        counts["followups"] += 1
        counts["next_ok"] += int(following[0])
        counts["same_error"] += int(current[2] is not None and current[2] == following[2])
    return counts


ERROR_HINT_COUNTS = ("verified_errors", "delivered", "followups", "same_error", "next_ok", "unknown")


def error_hint_access(row):
    """Keep only bounded counts and positions. Missing historical fields remain unknown."""
    access = obj(obj(row).get("explorer_access"))
    hints = obj(access.get("python_error_hints"))
    if not all(type(hints.get(k)) is int and 0 <= hints[k] <= MAX_CELLS for k in ERROR_HINT_COUNTS):
        return None
    failed = hints["verified_errors"] + hints["unknown"]
    retries = hints["followups"]
    # A failed follow-up is another verified failure. Serial chains cannot loop.
    if (failed > MAX_CELLS or not retries <= hints["delivered"] <= hints["verified_errors"]
            or hints["same_error"] + hints["next_ok"] > retries
            or retries - hints["next_ok"] > max(0, hints["verified_errors"] - 1)):
        return None
    partial = access.get("partial") is not False
    cells, successes = row.get("cells"), row.get("cells_ok")
    if not partial and cells is not None and successes is not None and (
            integer(cells) is None or integer(successes) is None or cells - successes != failed
            or cells > MAX_CELLS or hints["next_ok"] > successes):
        return None
    summary = {k: hints[k] for k in ERROR_HINT_COUNTS}
    positions = ("first_cell", "first_tool", "calls_at_reply")
    if any(k in hints for k in positions):
        if (not hints["delivered"] or not all(type(hints.get(k)) is int for k in positions)
                or not 1 <= hints["first_cell"] <= MAX_CELLS
                or not 1 <= hints["first_tool"] <= hints["calls_at_reply"] <= 4096):
            return None
        summary.update({k: hints[k] for k in positions})
    return dict(partial=partial, python_error_hints=summary)


def _decode_patterns(raw):
    """Recognize literal JSON packet reads in source. Even a successful cell can contain dead code."""
    fields = ("native_objects_json", "last_motion_json", "xyz_odom")
    if not any(k.encode() in raw for k in fields):
        return {}
    tree = ast.parse(raw.decode("utf8"))
    reads = {}
    for node in ast.walk(tree):
        match node:
            case ast.Subscript(slice=ast.Constant(value="xyz_odom"), ctx=ast.Load()):
                reads[node] = "xyz_odom"
            case ast.Call(func=ast.Attribute(attr="get"), args=[ast.Constant(value="xyz_odom"), *_]):
                reads[node] = "xyz_odom"
            case ast.Call(func=ast.Attribute(value=ast.Name(id="json"), attr="loads"), args=[arg, *_]):
                if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "str" and arg.args:
                    arg = arg.args[0]
                if (isinstance(arg, ast.Subscript) and isinstance(arg.slice, ast.Constant)
                        and arg.slice.value in fields):
                    reads[node] = arg.slice.value
    forms = {field: set() for field in reads.values()}
    # Record only simple module-level bindings. Do not classify .get on individual list items.
    bindings = {}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign):
            continue
        for name in stmt.targets:
            if isinstance(name, ast.Name):
                bindings[name.id] = reads.get(stmt.value)
                if bindings[name.id]:
                    forms[bindings[name.id]].add("module_assign")
    for node in ast.walk(tree):
        match node:
            case ast.Call(func=ast.Attribute(value=var, attr="get")):
                kind = "get"
            case ast.Call(func=ast.Name(id="isinstance"), args=[var, ast.Name(id="list")]):
                kind = "list_check"
            case ast.For(iter=var) | ast.comprehension(iter=var):
                kind = "iterate"
            case _:
                continue
        field = bindings.get(var.id) if isinstance(var, ast.Name) else reads.get(var)
        if field:
            forms[field].add(kind)
    return forms


def _waypoint_budget(out, linked, folder, report, notes):
    """A subsequent request is observable. Causal use of the clock is not."""
    saved = obj(_json(_read(folder / "observation.json", 32768)))
    if _program_key(saved) != linked["registration"] or saved.get("frame_id") != folder.name:
        notes.append("unverified waypoint registration")
        return
    counts = out.setdefault("waypoint_budget", dict(registered=0, next_predict=0,
                                                   budget_returned=0, budget_next_predict=0))
    counts["registered"] += 1
    direct = int(linked.get("next_predict") is True)
    counts["next_predict"] += direct
    if linked["clock_status"] == "absent":
        return
    clock = obj(linked.get("trialClock"))
    used, horizon = integer(clock.get("physicsSteps")), integer(clock.get("horizonSteps"))
    if (linked["clock_status"] != "recorded" or used is None or not horizon or used > horizon
            or horizon != integer(report.get("limit"))):
        notes.append("unverified waypoint budget")
        return
    counts["budget_returned"] += 1
    counts["budget_next_predict"] += direct


_ATOMIC = frozenset({"gripper", "move_tcp_delta", "base_delta"})


def _motion_routes(d, report, calls):
    """Count independent stages. An atomic request can fail before the internal plan.

    Join jobs by single-use receipt only. Never treat a sampled action as a job or
    classify an internal atomic waypoint as an explicit move_arms request.
    """
    if (report.get("engine") not in ("universal", "universal_lite") or integer(report.get("tools")) != len(calls)
            or integer(report.get("jobs")) is None):
        return None
    notes, ledger, used, jobs = [], {}, set(), set()
    groups = {k: dict(requests=0, receipts=0, feasible=0, jobs=0, sent=0)
              for k in sorted(_ATOMIC | {"program", "explicit", "other"})}
    for call in calls:
        tool = call["tool"] or ""
        name = tool.removeprefix("ego_")
        if tool.startswith("ego_") and name in _ATOMIC:
            groups[name]["requests"] += 1
        elif call["tool"] == "ego_predict":
            groups[call["request"]]["requests"] += 1
    for event in _records(d, "native_hooks.jsonl", notes):
        if event.get("event") == "predict":
            rec = obj(event.get("receipt"))
            key, skill = rec.get("id"), rec.get("skill")
            if (not isinstance(key, str) or not key or key in ledger or not isinstance(skill, str)
                    or type(rec.get("feasible")) is not bool or len(ledger) >= 4096):
                return None
            args = obj(rec.get("params"))
            name = skill if skill in _ATOMIC else "other"
            if skill == "move_arms":
                if set(args) == {"program_id"} and _program_key(args):
                    name = "program"
                elif set(args) == {"waypoints"} and isinstance(args["waypoints"], list) and args["waypoints"]:
                    name = "explicit"
            plan = obj(rec.get("plan"))
            if name == "program" and rec["feasible"] and not (
                    isinstance(plan.get("programFrame"), str) and plan["programFrame"]
                    and integer(plan.get("waypointVersion"))):
                return None
            commands = plan.get("commands")
            ledger[key] = (skill, name, rec["feasible"], len(commands) if isinstance(commands, list) else -1)
            groups[name]["receipts"] += 1
            groups[name]["feasible"] += int(rec["feasible"])
        elif event.get("event") == "job":
            job = obj(event.get("job"))
            jid, key = job.get("id"), job.get("receipt")
            if (not isinstance(jid, str) or not jid or jid in jobs or not isinstance(key, str)
                    or key not in ledger or key in used or job.get("state") not in ("failed", "succeeded", "stopped")):
                return None
            skill, name, feasible, planned = ledger[key]
            sent = integer(event.get("commands"))
            if (not feasible or skill != job.get("skill") or sent is None or sent > planned
                    or sent != integer(obj(job.get("postcondition")).get("commands"))):
                return None
            jobs.add(jid)
            used.add(key)
            groups[name]["jobs"] += 1
            groups[name]["sent"] += sent
        else:
            return None
    if (notes or len(jobs) != report["jobs"]
            or integer(report.get("predictions", len(ledger))) != len(ledger)
            or any(v["receipts"] > v["requests"] for v in groups.values())
            or ("sent_commands" in report and integer(report["sent_commands"]) != sum(
                v["sent"] for v in groups.values()))):
        return None
    return {k: v for k, v in groups.items() if v["requests"]}


def verifier_access(d, report):
    """Only for completed public trials. Source, messages, IDs and exception text stay local."""
    out = dict(verified_cells=0, submitted={}, rendered={})
    try:
        _eligible(d.name, report)
        notes, cells, seen = [], [], set()
        failed, duplicates = 0, set()
        for i, row in enumerate(_records(d, "cells.jsonl", notes), 1):
            if i > MAX_CELLS:
                notes.append("cell limit")
                break
            failed += int(row.get("ok") is False)
            name = row.get("frame")
            if not isinstance(name, str) or not FRAME.fullmatch(name) or name in seen:
                if isinstance(name, str) and name in seen:
                    duplicates.add(name)
                notes.append("unlinked cell")
                continue
            seen.add(name)
            cells.append(dict(n=i, frame=name, ok=flag(row.get("ok"))))
        calls = _tool_clocks(d, cells, notes, rendered=out["rendered"])
        joints = [c["joint_reply"] for c in calls if "joint_reply" in c]
        if joints:
            out["joint_replies"] = dict(
                count=len(joints), pairs=sum(len(j["pairs"]) for j in joints),
                succeeded=sum(j["state"] == "succeeded" for j in joints),
                mentions_axis=sum(j["mentions_axis"] for j in joints),
                mentions_unit=sum(j["mentions_unit"] for j in joints),
                next_message=sum(j["next_message"] is not None for j in joints))
        tcp = [c["tcp_reply"] for c in calls if "tcp_reply" in c]
        if tcp:
            out["tcp_replies"] = dict(
                count=len(tcp), succeeded=sum(t["state"] == "succeeded" for t in tcp),
                with_joints=sum("joints_rad" in t for t in tcp),
                next_message=sum(t["next_message"] is not None for t in tcp))
        out["grip_channels_checked"] = (
            not notes and integer(report.get("tools")) == len(calls)
            and all(row["clock_status"] in ("absent", "recorded")
                    for row in calls if row["tool"] in _JOB_TOOLS | {"ego_state"}))
        routes = _motion_routes(d, report, calls)
        if routes is not None:
            out["motion_routes"] = routes
        if any("request" in row for row in calls):
            out["prediction_requests"] = {k: sum(r.get("request") == k for r in calls)
                                          for k in ("program", "explicit", "other")}
        paired = {}
        for call in calls:
            if "cell" in call:
                n = call["cell"]
                if n in paired:
                    notes.append("ambiguous frame in replies")
                    paired[n] = None
                else:
                    paired[n] = call
        xyz = dict(requests=sum(1 for c in calls if c.get("xyz_requested")), checked_f0=0,
                   verified_f0=0, read_patterns=0, ok_with_read_pattern=0)
        # Plugin installation and image tools may legitimately return plain text.
        # Only the state, job and Python channels below can carry these observations.
        partial_replies = any(row["tool"] in _JOB_TOOLS | {"ego_state", "ego_run_python"} and
                              row["clock_status"] in ("unpaired", "no_reply", "non_json", "truncated")
                              for row in calls)
        for cell in cells:
            if "tool_seq" not in cell or cell["ok"] is None:
                notes.append("missing cell status or tool pairing")
            folder = d / "perception-python" / cell["frame"]
            manifest = obj(_json(_read(folder / "manifest.json", 32768)))
            # Count delivered geometry independently from arguments and source references.
            packet = _read(folder / "inputs/data/f0.npz", 16 * 1024 * 1024)
            verified = False
            if packet and _sha(packet) == obj(manifest.get("files")).get("f0.npz"):
                xyz["checked_f0"] += 1
                if b"xyz_odom.npy" in packet:
                    verified = _frame(packet, geometry_only=True) == "verified"
                    xyz["verified_f0"] += int(verified)
                    if not verified:
                        notes.append("invalid geometry")
            raw = _read(folder / "inputs/program.py", 65536)
            if not raw or _sha(raw) != manifest.get("program_sha256"):
                notes.append("unverified source")
                continue
            try:
                patterns = _decode_patterns(raw)
            except (ValueError, RecursionError, SyntaxError, OverflowError):
                notes.append("unreadable source")
                continue
            out["verified_cells"] += 1
            # A field in a returned envelope is distinct from a program referencing its input.
            linked = paired.get(cell["n"])
            if linked and cell["frame"] not in duplicates:
                linked["checked_outcome"] = _checked_outcome(linked, cell, folder, manifest["program_sha256"])
            if linked and (linked.get("registration") or linked.get("extensions")):
                # A unique legacy frame may attest presence even without saved input arguments.
                # Never credit a contradictory call, frame, program or tool identity.
                outcome = linked.get("outcome")
                if (cell["frame"] in duplicates or linked.get("ambiguous") or not outcome
                        or cell["ok"] is not True or outcome[0] is not True
                        or (("source_sha" in linked or "reuse_key" in linked) and not linked.get("checked_outcome"))):
                    notes.append("ambiguous Python response")
                    linked = None
            if linked and cell["ok"] is True and linked.get("registration"):
                _waypoint_budget(out, linked, folder, report, notes)
            if linked and cell["ok"] is True and linked.get("extensions"):
                fields = out.setdefault("python_reply_fields", {})
                for key in linked["extensions"]:
                    if key not in fields and len(fields) >= 12:
                        notes.append("response field summary capped")
                        break
                    entry = fields.setdefault(key, dict(count=0, first_cell=cell["n"], first_tool=linked["seq"],
                                                        calls_at_reply=linked["issued_by_reply"]))
                    entry["count"] += 1
            if "xyz_odom" in patterns:
                xyz["read_patterns"] += 1
                xyz["ok_with_read_pattern"] += int(verified and cell["ok"] is True)
            for field, forms in patterns.items():
                sample = dict(cell=cell["n"], tool=cell.get("tool_seq"), ok=cell["ok"], forms=sorted(forms))
                entry = out["submitted"].setdefault(field, dict(count=0, first=sample))
                entry["count"] += 1
                if cell["ok"] is False and "get" in forms:
                    error = _failure(folder)
                    if error is None:
                        notes.append("missing exception")
                    elif error == "AttributeError: 'list' object has no attribute 'get'":
                        entry.setdefault("first_list_get_error", cell["n"])
                        entry["list_get_errors"] = entry.get("list_get_errors", 0) + 1
                if cell["ok"] and "first_list_get_error" in entry:
                    entry.setdefault("next_ok", sample)
                if cell["ok"] and forms & {"iterate", "list_check"}:
                    entry.setdefault("first_ok_list_pattern", cell["n"])
        if failed:
            out["python_error_hints"] = _error_hints(calls, failed)
        if xyz["requests"] or xyz["verified_f0"] or xyz["read_patterns"]:
            out["xyz_odom"] = xyz
            if xyz["checked_f0"] != len(cells):
                notes.append("partial geometry")
        # A terminal motion may have no reply. A verified zero for a Python extension
        # requires its own complete one-to-one ledger, including all failed cells.
        if out["verified_cells"]:
            python_calls = [r for r in calls if r["tool"] == "ego_run_python"]
            out["python_reply_fields_complete"] = (
                not notes and integer(report.get("tools")) == len(calls)
                and integer(report.get("cells_ok")) == len(cells) - failed
                and integer(report.get("cells")) == len(cells) == out["verified_cells"] == len(python_calls)
                and all(r.get("checked_outcome") for r in python_calls))
        out["partial"] = (partial_replies or bool(notes) or report.get("cells") != len(cells)
                          or report.get("tools") != len(calls))
        if (not failed and not out["partial"] and integer(report.get("cells_ok")) == len(cells)
                and integer(report.get("cells")) == len(cells) and all(c["ok"] is True for c in cells)):
            out["python_error_hints"] = dict.fromkeys(ERROR_HINT_COUNTS, 0)
    except (OSError, ValueError, TypeError, RecursionError, SyntaxError, OverflowError, KeyError, zipfile.BadZipFile):
        return {"partial": True}
    return out


def _peer_views(d, cells, frames, files):
    """Suggest nearby cell numbers for cross-checks, never send unselected packets.

    A peer is only an observation-index hint. A fetched input must still be
    checked for its real camera transform, image and sensor time.
    """
    if not frames:
        return
    selected = {}
    for n in frames:
        row = cells[n-1]
        info = row.get("packets", {}).get("f0.npz", {})
        if "sensor_stamp" in info and f"frames/{n}/f0.npz" in files:
            selected[n] = (info["sensor_stamp"], info["camera_sha256"])
    if not selected:
        return
    observations = {}
    for row in cells:
        handle = row.get("frame")
        if not handle:
            continue
        try:
            raw = obj(_json(_read(d / "perception-python" / handle / "observation.json", 32768)))
        except (OSError, ValueError):
            # Optional index entries must never bypass the path checks. A bad
            # neighbor does not invalidate a separately verified selection.
            if row["n"] in frames:
                raise
            continue
        camera, stamp = raw.get("camera"), number(raw.get("stamp"))
        if (raw.get("frame_id") == handle and stamp is not None and isinstance(camera, str)
                and re.fullmatch(r"[\w./:-]{1,120}", camera) and not SENSITIVE.search(camera)):
            observations[row["n"]] = (stamp, _sha(camera.encode()))
    for n, (stamp, camera) in selected.items():
        if observations.get(n) != (stamp, camera):
            continue
        choices, seen = [], {camera}
        for i in sorted(observations, key=lambda i: (abs(i-n), i)):
            t, other = observations[i]
            if t == stamp and other not in seen:
                choices.append(i)
                seen.add(other)
                if len(choices) == 5:
                    break
        if choices:
            cells[n-1]["same_stamp_other_cameras"] = sorted(choices)


def collect_public(root: Path, tag: str, frames: list[int] | None = None) -> dict[str, str]:
    """Encode one public RPC response. Frame numbers are 1-based Python cell ordinals."""
    _tag(tag)
    d = Path(root) / "runs" / tag
    report = _json(_read(d / "result.json", 256 * 1024))
    _eligible(tag, report)
    notes, cells = [], []
    for i, row in enumerate(_records(d, "cells.jsonl", notes), 1):
        if i > MAX_CELLS:
            notes.append("index capped at 2048 cells")
            break
        cell = dict(n=i, ok=flag(row.get("ok")), sam=flag(row.get("sam")), wall=number(row.get("wall")))
        handle = row.get("frame")
        if isinstance(handle, str) and FRAME.fullmatch(handle):
            cell["frame"] = handle
        cells.append(cell)
    if frames is None:
        frames = list(dict.fromkeys((1, (len(cells) + 1) // 2, len(cells)))) if cells else []
    if (
        not isinstance(frames, list)
        or len(frames) > 6
        or any(type(n) is not int or not 1 <= n <= len(cells) for n in frames)
        or len(set(frames)) != len(frames)
    ):
        raise ValueError("Choose up to six distinct 1-based cell numbers from index.json")
    files = {"actions.json": _actions(d, notes, twin=report.get("group") == "robotwin",
                                     mobile=report.get("group") == "robocasa"),
             "tool_clocks.json": _clock_export(d, report, cells, notes)}
    used = sum(map(len, files.values()))
    numbers = {x["frame"]: x["n"] for x in cells if "frame" in x}
    for n in frames:
        row = cells[n - 1]
        if "frame" not in row:
            row["notes"] = ["no recorded public frame handle"]
            continue
        cell = d / "perception-python" / row["frame"]
        observation = obj(_json(_read(cell / "observation.json", 32768)))
        if "reused_program_id" in observation:
            row["reuse"] = True
        if not row.get("ok") and (message := _failure(cell)):
            row["exception"] = message
        inputs = observation.get("inputs")
        if isinstance(inputs, list) and len(inputs) <= 5:
            row["inputs"] = [numbers.get(k) if isinstance(k, str) else None for k in inputs]
        for name, data in _artifacts(cell, row).items():
            if used + len(data) > BUDGET:
                row["notes"].append(name + " excluded by byte budget; request this cell alone")
                continue
            files[f"frames/{n}/{name}"] = data
            used += len(data)
    _peer_views(d, cells, frames, files)
    if not cells:
        notes.append("no archived Python cells available")
    index = dict(
        tag=tag,
        report={k: report.get(k) for k in PROOF},
        steps=integer(report.get("steps")),
        limit=integer(report.get("limit")),
        selected=frames,
        cells=cells,
        notes=notes,
        sha256={k: _sha(v) for k, v in files.items()},
    )
    files["index.json"] = _dump(index)
    encoded = {k: base64.b64encode(v).decode("ascii") for k, v in files.items()}
    if len(_dump(encoded)) > MAX_WIRE:
        raise ValueError("Public evidence exceeds RPC budget")
    return encoded


def materialize(root: Path, tag: str, files: dict[str, str]) -> Path:
    """Verify all paths, lengths and digests before writing evidence/<tag> in a workspace."""
    _tag(tag)
    if (
        not isinstance(files, dict)
        or not {"index.json", "actions.json"} <= files.keys()
        or len(files) > MAX_PAYLOAD + 1
        or any(type(v) is not str for v in files.values())
        or sum(map(len, files.values())) > MAX_WIRE
    ):
        raise ValueError("Invalid public evidence bundle")
    payload = {}
    for k, v in files.items():
        if not isinstance(k, str) or (k != "index.json" and k not in TABLES and not ASSET.fullmatch(k)):
            raise ValueError("Unexpected public artifact path")
        payload[k] = base64.b64decode(v, validate=True)
    index = obj(_json(payload.pop("index.json")))
    _eligible(tag, index.get("report"))
    if index.get("tag") != tag or index.get("sha256") != {k: _sha(v) for k, v in payload.items()}:
        raise ValueError("Mismatched public evidence digest")
    clocks = payload.get("tool_clocks.json")
    if clocks is not None and (len(clocks) > MAX_CLOCK_BYTES or not isinstance(index.get("cells"), list)
                               or not _valid_clocks(_json(clocks), len(index["cells"]))):
        raise ValueError("Invalid tool clocks")
    payload["index.json"] = base64.b64decode(files["index.json"], validate=True)
    dest = Path(root) / "evidence" / tag
    for k in payload:
        _safe(dest / k)
    for k, data in payload.items():
        path = dest / k
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _safe(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
    return dest
