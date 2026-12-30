"""Offline contract tests for campaign-local research memory. No network or actual CLI."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import uuid

import actors96 as actor
import evolver_session as session
import roles96
from link96 import load, save


class CampaignMemory(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.state = self.root / "evolver-session.json"
        self.audit = self.root / "audit.jsonl"
        self.identity = str(uuid.uuid4())
        self.enterContext(patch.object(session.link96,"STATE",self.root.resolve()))
        self.events = []
        self.requests = []
        self.enterContext(patch.dict(os.environ, RSI_EVOLVER_SESSION="campaign", RSI_EVOLVER_MODEL="campaign-model",
            RSI_RESEARCH="1", RSI_STATE_DIR=str(self.root), RSI_EVOLVER_FAST_MODEL="unused",
            RSI_MODEL_AUDIT=str(self.audit), RSI_CODEX_MODEL="review", RSI_EVOLVER_SUBAGENTS="0"))
        save(self.root / "protocol.json", dict(research=True, baseline="pinned"))
        self.enterContext(patch("baseline96.policysha", return_value="parent"))
        self.enterContext(patch("shutil.which", return_value="codex"))
        self.run_cli = self.enterContext(patch("subprocess.run",side_effect=self.respond))
        self.reply = dict(text="approved data")

    def respond(self, argv, **kw):
        self.requests.append((argv,kw))
        save(Path(argv[argv.index("-o")+1]),self.reply)
        rows = [dict(type="thread.started",thread_id=self.identity),dict(type="turn.started"),
                *self.events,dict(type="item.completed",item=dict(type="agent_message")),
                dict(type="turn.completed",usage=dict(input_tokens=109,output_tokens=10))]
        return SimpleNamespace(stdout=b"\n".join(json.dumps(x).encode() for x in rows),returncode=0)

    def ask(self, n=1, role="evolver-research", images=(), **updates):
        @session.tracked
        def call(n,parent,history,targets,baseline):
            data = dict(phase="investigate", revision=0, turns_left=5, notebook=[], evidence={"ok":1})
            data.update(updates)
            return actor._ask(role,"Scope",data,actor._obj(text=actor._TEXT),None,images=images)
        return call(n,{},[dict(stage="rollback")] if n>1 else [],[("public",2)],{})

    def test_new_round_and_revision_resume_explicit_parent(self):
        for role in ["evolver-research","evolver-subtraction","evolver","evolver-direction"]:
            self.ask(role=role)
        self.ask(revision=1)
        self.ask(2)
        self.assertEqual(len(self.requests),6)
        for i,(args,kw) in enumerate(self.requests):
            self.assertEqual(args[args.index("--model")+1],"campaign-model")
            self.assertNotIn("--last",args)
            self.assertNotIn("--ephemeral",args)
            self.assertIn("read-only",args)
            self.assertEqual("resume" in args,i>0)
            self.assertEqual("--no-subagents" in args,i==0)
            self.assertEqual(self.identity in args,i>0)
            self.assertFalse(kw["shell"])
        self.assertIn(b'"previous_stage":"rollback"', self.requests[-1][1]["input"])
        self.assertEqual(load(self.state)["sequence"],6)
        self.assertNotIn(self.identity,self.audit.read_text())

    def test_reviewers_do_not_share_memory_or_model(self):
        self.ask()
        before = self.state.read_bytes()
        for role in ("verifier","verifier-final"):
            self.ask(role=role)
            args = self.requests[-1][0]
            self.assertIn("--no-subagents",args)
            self.assertIn("--ephemeral",args)
            self.assertNotIn(self.identity,args)
            self.assertIn("review",args)
        self.assertEqual(before,self.state.read_bytes())

    def test_delta_and_full_refresh_at_phase_boundary(self):
        self.ask()
        self.ask(turns_left=4, notebook=[{"key":"a","result":"newly measured"}])
        second=self.requests[-1][1]["input"]
        self.assertIn(b'"unchanged":["evidence"]',second)
        self.assertIn(b"newly measured",second)
        self.ask(phase="develop")
        self.assertIn(b'"evidence":{"ok":1}',self.requests[-1][1]["input"])
        self.ask(2)
        self.assertIn(b'"evidence":{"ok":1}',self.requests[-1][1]["input"])

    def test_private_and_sealed_records_are_blocked(self):
        with self.assertRaises(ValueError):
            self.ask(evidence={"h-r01-hidden-341":{}})
        (self.root/"r01-private.json").touch()
        with self.assertRaises(session.SessionError):
            self.ask()
        self.assertEqual(self.run_cli.call_count,0)

    def test_cached_valid_response_and_input_changes(self):
        self.ask()
        self.assertEqual(self.ask(),self.reply)
        self.assertEqual(self.run_cli.call_count,1)
        self.ask(evidence=dict(ok=2))
        self.assertEqual(self.run_cli.call_count,2)
        p = self.root/"image.png"
        p.write_bytes(b"one")
        self.ask(images=[p])
        p.write_bytes(b"two")
        self.ask(images=[p])
        self.assertEqual(self.run_cli.call_count,4)
        state = load(self.state)
        state["last"]["reply"]["text"]="altered"
        save(self.state,state)
        with self.assertRaises(session.SessionError):
            self.ask(images=[p])

    def test_identity_collision_fails_closed(self):
        self.ask()
        self.identity = str(uuid.uuid4())
        with self.assertRaises(session.SessionError):
            self.ask(2)
        self.assertTrue(load(self.state)["quarantined"])
        with self.assertRaises(session.SessionError):
            self.ask(2)
        self.assertEqual(self.run_cli.call_count,2)

    def test_no_tool_use_or_implicit_latest(self):
        self.events=[dict(type="item.completed",item=dict(type="command_execution"))]
        with self.assertRaises(session.SessionError):
            self.ask()
        self.assertTrue(load(self.state)["quarantined"])
        self.assertFalse(self.audit.exists())

    def test_unconfirmed_timeout_does_not_immediately_retry(self):
        started=json.dumps(dict(type="thread.started",thread_id=self.identity)).encode()
        self.run_cli.side_effect=subprocess.TimeoutExpired(["codex"],1,output=started)
        with self.assertRaises(session.SessionError):
            self.ask()
        self.assertEqual(self.run_cli.call_count,1)
        self.assertIn("pending",load(self.state))
        self.run_cli.side_effect=self.respond
        with self.assertRaises(session.SessionError):
            self.ask(2)
        self.ask()
        self.assertIn(self.identity,self.requests[-1][0])
        self.assertIn(b'"recovering":true',self.requests[-1][1]["input"])
        self.assertNotIn("pending",load(self.state))

    def test_binding_does_not_follow_protocol_or_model_changes(self):
        self.ask(2)
        with self.assertRaises(session.SessionError):
            self.ask(1)
        with patch.dict(os.environ,RSI_EVOLVER_MODEL="another"):
            with self.assertRaises(session.SessionError):
                self.ask(3)
        save(self.root / "protocol.json",dict(research=True,baseline="other"))
        with self.assertRaises(session.SessionError):
            self.ask(3)
        self.assertEqual(self.run_cli.call_count,1)

    def child_event(self, tool, *receivers):
        return dict(type="item.completed",item=dict(type="collab_tool_call",sender_thread_id=self.identity,
                    receiver_thread_ids=list(receivers),status="completed",tool=tool,agents_states={}))

    @patch.dict(os.environ, RSI_EVOLVER_SUBAGENTS="1")
    def test_optional_advice_across_rounds(self):
        child=str(uuid.uuid4())
        self.events=[self.child_event("spawn_agent",child),
                     dict(type="item.completed",item=dict(type="sub_agent_activity",kind="message")),
                     self.child_event("wait")]
        self.ask()
        self.events=[]
        self.ask(2)
        self.ask(2,role="verifier")
        first,second,review=[argv for argv,_ in self.requests]
        self.assertIn("--subagents",first)
        self.assertNotIn("--subagents",second)
        self.assertIn("resume",second)
        self.assertIn("--no-subagents",review)
        self.assertNotIn("--subagents",review)
        for argv in (first,second):
            self.assertNotIn("--no-subagents",argv)
            self.assertIn("agents.max_depth=1",argv)
            self.assertIn("agents.max_threads=3",argv)
            self.assertIn("read-only",argv)
            for f in ("shell_tool","unified_exec","hooks","plugins","apps"):
                self.assertEqual(argv[argv.index(f)-1],"--disable")
        audit=json.loads(self.audit.read_bytes().splitlines()[0])
        self.assertEqual(audit["usage"]["helpers"],1)
        self.assertTrue(audit["usage"]["aggregate_wait_only"])
        self.assertNotIn(child,self.audit.read_text())

    @patch.dict(os.environ, RSI_EVOLVER_SUBAGENTS="1")
    def test_advice_cannot_cross_ownership_or_skip_wait(self):
        a,b=str(uuid.uuid4()),str(uuid.uuid4())
        start = self.child_event("spawn_agent",a)
        other = self.child_event("spawn_agent",b)
        done = self.child_event("wait",a)
        done["item"]["agents_states"][a]={"status":"completed"}
        for bad in ([start,other,done],[start,done,self.child_event("send_input",a)],
                    [start,self.child_event("send_input",b)], [start,self.child_event("wait")],
                    [start,dict(type="item.completed",item=dict(type="sub_agent_activity",tool="command_execution")),done],
                    [start,self.child_event("wait",b)], [self.child_event("spawn_agent",self.identity)]):
            rows=[dict(type="thread.started",thread_id=self.identity),dict(type="turn.started"),
                  *bad,dict(type="item.completed",item=dict(type="agent_message")),dict(type="turn.completed")]
            with self.assertRaises(session.SessionError):
                session._verify_events(b"\n".join(json.dumps(x).encode() for x in rows),self.identity)

    def test_helpers_off_blocks_delegation(self):
        self.events=[self.child_event("spawn_agent",str(uuid.uuid4()))]
        with self.assertRaises(session.SessionError):
            self.ask()

    def test_lost_initial_id_does_not_silently_create_another_thread(self):
        self.run_cli.side_effect=subprocess.TimeoutExpired(["codex"],1)
        for _ in range(2):
            with self.assertRaises(session.SessionError):
                self.ask()
        self.assertEqual(self.run_cli.call_count,1)

    def corrected_direction(self, after_answer):
        @session.tracked
        def go(n, parent, history, targets, baseline):
            return roles96.model(n, "rewrite-02-direction", roles96._direction, (
                {"seen":"x"}, dict(operation="keep",rationale="retest"), {}), history)

        args=(1,{},[],[("public",3)],{})
        self.reply=dict(decision="next_round", evidence=" ", reason="n", next_question="measure")

        def outcome(argv,**kw):
            if self.run_cli.call_count==2:
                self.assertIn(b"Explicit Evolver decision",kw["input"])
                if not after_answer:
                    raise subprocess.TimeoutExpired(argv,1)
                self.reply["evidence"]="corrected"
            return self.respond(argv,**kw)

        def interrupt(path, answer):
            if Path(path).name.endswith("-direction.json"):
                raise OSError("simulated power loss before committing decision")
            return save(path,answer)

        self.run_cli.side_effect=outcome
        with patch.object(roles96,"STATE",self.root),patch("time.sleep"):
            with patch.object(roles96,"save",side_effect=interrupt):
                with self.assertRaises(OSError if after_answer else session.SessionError):
                    go(*args)
            self.assertEqual(self.run_cli.call_count,2)
            self.run_cli.side_effect=self.respond
            self.reply["evidence"]="corrected"
            self.assertEqual(go(*args)["evidence"],"corrected")
            self.assertEqual(self.run_cli.call_count,2 if after_answer else 3)
            self.assertEqual(go(*args)["evidence"],"corrected")
            self.assertEqual(self.run_cli.call_count,2 if after_answer else 3)

    def test_recover_pending_semantic_correction(self):
        self.corrected_direction(False)

    def test_recover_accepted_semantic_correction_without_another_turn(self):
        self.corrected_direction(True)
