"""Offline synthetic failure/retry logs for the public verifier only."""

import json
from pathlib import Path
import tempfile
import unittest

import evidence96 as gate
import research_evidence as ev


ERROR = "code exited 1: traceback line 4\nTypeError: Object of type Image is not JSON serializable\n"
HINT = "never-export-this: use view separately"


class FailedPythonReply(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        train = json.loads((gate.ROOT / "train_v2.json").read_bytes())
        case = train["cases"][0]
        self.report = dict(case, group=case["benchmark"], success=False, official_success=False,
                           infra_error=False, reason="agent_done", split="train", splitVersion="v2",
                           trainSha256=gate.PANEL_SHA, manifestSha256=train["manifestSha256"],
                           selection="panel", caseSha256=gate.digest(case))
        self.run = Path(tmp.name) / f"b-{case['benchmark']}-{case['index']}"
        self.rows, self.events = [], []

    def add(self, error=ERROR, hint=HINT):
        i = len(self.rows) + 1
        frame = f"obs_{i:032x}"
        folder = self.run / "perception-python" / frame
        (folder / "inputs").mkdir(parents=True)
        source = f"# never-export-this {i}\nresult = {{}}"
        (folder / "inputs/program.py").write_bytes(source.encode())
        (folder / "manifest.json").write_bytes(ev._dump(dict(program_sha256=ev._sha(source.encode()))))
        saved = dict(frame_id=frame)
        if error is None:
            saved["program_id"] = f"prog_{i:032x}"
            reply = dict(saved, ok=True, result={})
        else:
            (folder / "error.txt").write_bytes(error.encode())
            reply = dict(saved, ok=False, error=error)
            if hint is not None:
                reply["hint"] = hint
        (folder / "observation.json").write_bytes(ev._dump(saved))
        self.rows.append(dict(frame=frame, ok=error is None))
        key = f"never-export-this-{i}"
        self.events.extend([dict(type="tool_call", callId=key, tool="ego_run_python", input=dict(source=source)),
                            dict(type="tool_result", callId=key, status="completed", result=reply)])
        return folder

    def access(self, **changes):
        for name, rows in (("cells", self.rows), ("actor", self.events)):
            (self.run / f"{name}.jsonl").write_bytes(b"".join(ev._dump(r) + b"\n" for r in rows))
        report = dict(self.report, tools=sum(r["type"] == "tool_call" for r in self.events), cells=len(self.rows))
        return ev.verifier_access(self.run, dict(report, **changes))

    def test_extension_coverage_is_specific_to_verified_python_receipts(self):
        self.add()
        self.add(None)
        call = dict(type="tool_call", callId="motion", tool="skill_run")
        self.events.append(call)
        for tail in ([], [dict(type="tool_result", callId="motion", status="completed", result="stopped")]):
            self.events = self.events[:5] + tail
            access = self.access(cells_ok=1)
            self.assertTrue(access["partial"])
            self.assertIs(access.get("python_reply_fields_complete"), True)
            self.assertNotIn("python_reply_fields", access)
        for bad in (dict(cells=1), dict(tools=4), dict(cells_ok=2)):
            self.assertIsNot(self.access(**bad).get("python_reply_fields_complete"), True)
        self.events[4] = dict(call, tool="ego_run_python")
        self.assertIsNot(self.access(cells_ok=1).get("python_reply_fields_complete"), True)

    def test_extension_rejects_conflicting_identity_even_with_a_valid_frame(self):
        self.add(None)
        call, event = self.events
        reply = event["result"]
        reply.update(extraAnswer=HINT, canPlanWaypoints=True, result=dict(waypoints=[dict(gripper="open")]))
        good = self.access(cells_ok=1)
        key = ev._sha(b"extraAnswer")[:16]
        self.assertEqual(good["python_reply_fields"][key]["count"], 1)
        self.assertNotIn("never-export-this", json.dumps(good))
        for kind, events in (
            ("wrong tool", [call, dict(event, tool="ego_state")]),
            ("reused call id", [call, event, dict(call, tool="ego_state")]),
            ("duplicate reply", [call, event, event]),
            ("conflicting success", [call, dict(event, result=dict(reply, error="error"))]),
            ("wrong source", [dict(call, input={"source": "result = 0"}), event]),
            ("duplicate frame", [call, event]),
        ):
            with self.subTest(kind=kind):
                self.events = events
                if kind == "duplicate frame":
                    self.rows.append(self.rows[0])
                out = self.access(cells_ok=1)
                self.assertNotIn("python_reply_fields", out)
                self.assertNotIn("waypoint_budget", out)
                self.assertTrue(out["partial"])
                self.assertIsNot(out.get("python_reply_fields_complete"), True)

    def test_delivered_is_not_success_and_followup_is_not_task_recovery(self):
        self.add("code exited 1: KeyError: 'v'", None)
        self.add()
        self.add(ERROR.replace("line 4", "line 9"))
        self.add(None)
        self.events[3]["result"] = json.dumps(self.events[3]["result"])
        result = self.access()
        self.assertFalse(result["partial"])
        self.assertNotIn("python_reply_fields", result)
        self.assertEqual(result["python_error_hints"],
                         dict(verified_errors=3, delivered=2, followups=2, same_error=1, next_ok=1, unknown=0,
                              first_cell=2, first_tool=2, calls_at_reply=2))
        self.assertNotIn("waypoint_budget", result)
        cells = [dict(row, n=i) for i, row in enumerate(self.rows, 1)]
        for data in (json.dumps(result), json.dumps(ev._tool_clocks(self.run, cells, []))):
            for private in ("never-export-this", "TypeError", "obs_", "prog_", ev._sha(ERROR.encode()),
                            "checked_outcome", "source_sha", "issued_by_reply"):
                self.assertNotIn(private, data)

    def test_reject_incomplete_or_contradictory_proof(self):
        folder = self.add()
        call, event = self.events
        reply = event["result"]
        for edit in (dict(ok=True), dict(ok=0), dict(frame_id="obs_" + "f" * 32), dict(error="different"),
                     dict(hint=123), dict(hint="  "), dict(hint="private_key"), dict(hint="x" * 2049)):
            self.events = [call, dict(event, result=dict(reply, **edit))]
            self.assertEqual(self.access()["python_error_hints"]["unknown"], 1)
        for events in ([call, dict(event, status="failed")], [call, dict(event, truncated=True)],
                       [call, dict(event, callId="another")], [dict(call, tool="ego_state"), event],
                       [call, dict(event, tool="ego_state")],
                       [dict(call, input=dict(source="result = 1")), event], [call, event, event],
                       [call, event, call], [call, event, dict(call, callId="b"), dict(event, callId="b")]):
            self.events = events
            self.assertEqual(self.access()["python_error_hints"]["unknown"], 1)
        self.events = [call, event]
        self.rows.append(self.rows[0])
        self.assertEqual(self.access()["python_error_hints"]["unknown"], 2)
        self.rows.pop()
        for name in ("observation.json", "error.txt", "inputs/program.py"):
            path = folder / name
            raw = path.read_bytes()
            path.write_bytes(b"{}")
            self.assertEqual(self.access()["python_error_hints"]["unknown"], 1)
            path.write_bytes(raw)
        self.assertEqual(self.access(split="test"), {"partial": True})
        self.assertEqual(self.access(infra_error=True), {"partial": True})

    def test_only_top_level_hint_and_immediate_verified_retry(self):
        self.add(hint=None)
        self.events[1]["result"]["result"] = dict(hint=HINT)
        self.add()
        self.add(None)
        base = list(self.events)
        self.assertEqual(self.access()["python_error_hints"]["delivered"], 1)
        for events in (base[:3] + [base[4], base[3], base[5]],
                       [base[0], base[2], base[3], base[1], base[4], base[5]],
                       base[:4] + [dict(type="session", sessionId="other")] + base[4:],
                       base[:4] + [dict(type="tool_call", callId="middle", tool="ego_state")] + base[4:],
                       base[:5] + [dict(base[5], status="failed")],
                       base[:5] + [dict(base[5], result=dict(base[5]["result"], ok=False))],
                       base[:5] + [dict(base[5], result=dict(base[5]["result"], program_id="prog_" + "f" * 32))]):
            self.events = events
            counts = self.access()["python_error_hints"]
            self.assertEqual((counts["verified_errors"], counts["delivered"], counts["followups"]), (2, 1, 0))

    def test_reuse_and_transaction_failure_require_unambiguous_records(self):
        folder = self.add("perception transaction rejected: conflicting writes")
        error = folder / "error.txt"
        (folder / "commit-error.txt").write_bytes(error.read_bytes())
        self.assertEqual(self.access()["python_error_hints"]["unknown"], 1)
        error.unlink()
        observation = folder / "observation.json"
        pid = "prog_" + "a" * 32
        self.events[0]["input"] = dict(reuse=pid)
        self.assertEqual(self.access()["python_error_hints"]["unknown"], 1)
        saved = json.loads(observation.read_bytes())
        observation.write_bytes(ev._dump(dict(saved, reused_program_id=pid)))
        self.assertEqual(self.access()["python_error_hints"]["delivered"], 1)

    def test_serial_dispatch_of_one_message_cannot_count_as_feedback(self):
        import zstandard
        self.add()
        self.add(None)
        sid = "batch"
        calls = [dict(type="tool-call", id=item["callId"], name=item["tool"])
                 for item in self.events if item["type"] == "tool_call"]
        self.events.insert(0, dict(type="session", sessionId=sid))
        folder = self.run / "dsh-home" / "sessions" / "workspace" / sid
        folder.mkdir(parents=True)
        def simulate(groups, *, header=sid, extra=b""):
            data = [dict(type="session", version=4, id=header)]
            for group in groups:
                message = dict(role="assistant", content=group)
                data.append(dict(type="assistant/message", surfaceOp="append",
                                 data=dict(turn=1, message=message)))
            raw = b"".join(ev._dump(r) + b"\n" for r in data)
            (folder / "session.v4.jsonl.zstd").write_bytes(zstandard.ZstdCompressor().compress(raw+extra))
            counts = self.access()["python_error_hints"]
            self.assertEqual(counts["delivered"], 1)
            clocks = ev._tool_clocks(self.run, [], [])
            self.assertNotIn("never-export-this", str(clocks))
            return counts["followups"], counts["next_ok"], [c.get("message_first_tool") for c in clocks]

        self.assertEqual(simulate([calls]), (0, 0, [1, 1]))
        portable = ev.archive_clocks(self.run, self.rows)
        index = [dict(row, n=i) for i, row in enumerate(self.rows, 1)]
        cached = json.loads(ev._clock_export(self.run, dict(tool_clocks=portable), index, []))
        self.assertEqual([r["message_first_tool"] for r in cached], [1, 1])
        self.assertNotIn("never-export-this", str(cached))
        # A malformed cached grouping cannot be trusted even with a matching file hash.
        cached[1]["message_first_tool"] = True
        payload = ev._table(cached)
        (self.run/"tool_clocks.json").write_bytes(payload)
        notes = []
        repaired = json.loads(ev._clock_export(self.run, dict(tool_clocks=dict(portable, sha256=ev._sha(payload))),
                                              index, notes))
        self.assertTrue(notes)
        self.assertIs(type(repaired[1]["message_first_tool"]), int)
        # Both DSH messages can belong to the same conversational turn.
        self.assertEqual(simulate([[x] for x in calls]), (1, 1, [1, 2]))
        for groups in ([calls[::-1]], [calls[:1]], [calls, calls],
                       [[calls[0], dict(calls[1], name="wrong")]]):
            self.assertEqual(simulate(groups)[2], [None, None])
        self.assertEqual(simulate([calls], header="other")[2], [None, None])
        self.assertEqual(simulate([calls], extra=b"{")[2], [None, None])

    def test_batch_order_restarts_with_fresh_session_and_rejects_ambiguous_ids(self):
        rows = [dict(seq=i) for i in (1,2,3)]
        calls = [("same","a"), ("same","a")]
        ev._mark_batches(rows, calls, [calls])
        self.assertEqual([r.get("message_first_tool") for r in rows], [None, None, None])
        calls[1] = ("second","a")
        ev._mark_batches(rows, calls, [calls])
        self.assertEqual([r.get("message_first_tool") for r in rows], [None, 2, 2])

    def test_truncated_reply_requires_matching_session_and_prefix(self):
        import zstandard

        self.add()
        call, event = self.events
        sid = "sample"
        full = json.dumps(dict(padding="x" * 8500, **event["result"]))
        self.events = [dict(type="session", sessionId=sid), call, dict(event, truncated=True, result=full[:8192])]
        folder = self.run / "dsh-home" / "sessions" / "workspace" / sid
        folder.mkdir(parents=True)
        for text, expected in ((" " + full, 0), (full, 1)):
            msg = dict(role="tool", toolCallId=call["callId"], content=[dict(type="text", text=text)])
            data = [dict(type="session", version=4, id=sid),
                    dict(type="tool/result", surfaceOp="append", data=dict(message=msg))]
            raw = b"".join(ev._dump(r) + b"\n" for r in data)
            (folder / "session.v4.jsonl.zstd").write_bytes(zstandard.ZstdCompressor().compress(raw))
            self.assertEqual(self.access()["python_error_hints"]["delivered"], expected)
