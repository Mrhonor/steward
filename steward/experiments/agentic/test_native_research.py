"""No SSH, credentials, frozen records or model calls in this suite."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import actors96
import evolver_codex as client
import link96
import native_repo
import native_research as native
import native_replay
import native_tree as box
import research_session
import roles96
import test_research_session as f


def done(operation):
    return dict(operation=operation, source_path=f.MODULE, source_line=1, finding="Compare prompt coverage")


def tool_args(op, **kwargs):
    return dict(dict(op=op, path="", text="", old="", tag="", frames=[]), **kwargs)


class Boundary(unittest.TestCase):
    ask = f.TestResearchSession.ask
    rpc = f.TestResearchSession.rpc
    propose = f.TestResearchSession.propose

    def setUp(self):
        f.TestResearchSession.setUp(self)
        self.calls = []
        self.enterContext(patch.dict(os.environ, RSI_EVOLVER_BACKEND="native", RSI_EVOLVER_AUTH="login", RSI_EVOLVER_MODEL="design",
                                     RSI_EVOLVER_SESSION="campaign", RSI_STATE_DIR=str(self.state),
                                     RSI_EVOLVER_SUBAGENTS="1", RSI_NATIVE_HOST="dev",
                                     RSI_NATIVE_IMAGE="sha256:" + "a" * 64))
        self.enterContext(patch.object(native_repo, "source", return_value=self.source))
        self.enterContext(patch.object(client, "version", return_value="isolated"))
        self.enterContext(patch.object(link96, "STATE", self.state))
        self.enterContext(patch.object(box, "run", side_effect=self.worker))
        self.enterContext(patch.object(native, "actor", return_value=SimpleNamespace(thread="test")))
        link96.save(self.state / "protocol.json", dict(research=True, native_evolver=native.protocol()))

    def worker(self, tree, cmd):
        self.calls.append(cmd)
        new = dict(tree)
        if cmd == box.INIT:
            new[".git/HEAD"] = (0, b"local branch")
        elif cmd == "patch":
            new[f.MODULE] = (0, f.DRAFT.encode())
            new[f.SCRIPT] = (0, f.PROGRAM.encode())
            new["tests/local.py"] = (0, b"import unittest")
            new[".git/hooks/pre-commit"] = (1, b"not run")
        elif cmd == "revert":
            new[f.MODULE] = (0, f.PARENT.encode())
        elif cmd == "new":
            new["src/steward/ego/rsi_geometry.py"] = (0, b"def estimate(): return 1")
        elif cmd == "tamper":
            new["src/steward/ego/lite_motion.py"] = (0, b"pass")
        elif cmd == "hidden":
            new["evidence/h-libero-85/index.json"] = (0, b"{}")
        elif cmd == "test":
            new[f.SCRIPT] = (0, f.PROGRAM.encode())
        elif cmd == "rename":
            del new[f.MODULE]
        elif cmd == "outside":
            new["../../secret"] = (0, b"x")
        return new, dict(code=0, stdout="x" * 18000 if cmd == "long" else "seen", truncated=False)

    def lab(self, phase="investigate"):
        lab = native.NativeLab(1, 0, self.parent, self.parent, self.base, {}, [], [])
        lab.phase, lab.end = phase, "ready" if phase == "investigate" else "submit"
        lab.sequence, lab.helpers, lab.limit = phase + "-0", 0, 4
        if phase == "develop":
            lab.assessment = f.assessment()[1]
        return lab

    def shell(self, lab, cmd):
        return lab.dispatch("lab_shell", dict(cmd=cmd), "c" + str(len(lab.log)))

    def test_candidate_goes_through_independent_diagnostic_review_and_resume(self):
        self.replies = [f.assessment(), f.review()]

        def agent(prompt, schema, dispatch):
            if '"phase":"develop"' not in prompt:
                self.assertTrue(dispatch("lab_shell", dict(cmd="long"), "inspect")["success"])
                return done("ready")
            self.assertTrue(dispatch("lab_shell", dict(cmd="patch"), "edit")["success"])
            run = tool_args("run", path=f.SCRIPT, tag=f.TAG, frames=[1])
            self.assertTrue(dispatch("public_lab", run, "diag")["success"])
            return done("simplify")

        with patch.object(native, "_ask", side_effect=agent) as llm:
            candidate, result = self.propose()
            self.assertEqual(result["decision"], "trial")
            self.assertEqual(self.diagnostics, [{f.MODULE: f.DRAFT}])
            self.assertEqual(set(json.loads(candidate["robot"])["changes"]), {f.MODULE})
            self.assertEqual(self.propose()[0], candidate)
            self.assertEqual(llm.call_count, 2)
            self.assertEqual(self.calls.count("patch"), 1)
            self.assertEqual((self.source / f.MODULE).read_bytes(), f.FROZEN.encode())

    def test_research_excludes_host_and_rejects_early_edits(self):
        (self.source / "judge.py").write_text("private")
        lab = self.lab()
        self.assertNotIn("judge.py", lab.repo.base)
        for cmd in ["patch", "outside", "hidden"]:
            self.assertFalse(self.shell(lab, cmd)["success"])
        self.assertEqual(lab.files(), self.parent)
        self.assertFalse(lab.dispatch("other", {}, "x")["success"])
        self.assertFalse(lab.dispatch("lab_shell", dict(cmd="test", target="host"), "x")["success"])

    def test_hidden_references_and_arbitrary_script_paths_denied(self):
        lab = self.lab()
        with patch.object(research_session, "call") as rpc:
            for arg in (tool_args("fetch", tag="h-libero-85"), tool_args("run", path="../judge.py"),
                        tool_args("explore", tag="libero-85"), tool_args("replay", tag="h-robotwin-2")):
                self.assertFalse(lab.dispatch("public_lab", arg, "x")["success"])
            rpc.assert_not_called()

    def test_protected_edit_in_guest_and_missing_source_rejected_on_export(self):
        lab = self.lab("develop")
        for cmd in ["tamper", "rename"]:
            self.assertTrue(self.shell(lab, cmd)["success"])
            with self.assertRaises(ValueError):
                lab.files()

    def test_testing_previous_code_does_not_qualify_new_edit(self):
        lab = self.lab("develop")
        self.shell(lab, "patch")
        self.assertTrue(lab.finish(done("simplify")).get("error"))
        run = tool_args("run", path=f.SCRIPT, tag=f.TAG, frames=[1])
        self.assertTrue(lab.dispatch("public_lab", run, "x")["success"])
        self.shell(lab, "new")
        self.assertTrue(lab.finish(done("simplify")).get("error"))
        self.assertFalse((lab.root / "submission.json").exists())

    def test_diagnostic_replay_checks_revision_and_never_schedules(self):
        lab = self.lab("develop")
        self.shell(lab, "patch")
        lab.dispatch("public_lab", tool_args("run", path=f.SCRIPT, tag=f.TAG, frames=[1]), "diag")
        key = lab.log[-1]["key"]
        self.shell(lab, "new")
        with patch.object(link96, "call", side_effect=self.rpc) as worker:
            result = native_replay.replay(lab.root, key)
            self.assertTrue(result["inputs"]["robot_sha256"])
            self.assertTrue(result["outputs"]["stdout_sha256"])
            self.assertFalse(result["scored"])
            self.assertEqual(self.diagnostics[0], self.diagnostics[1])
            with self.assertRaises(ValueError):
                native_replay.replay(lab.root, lab.log[-1]["key"])
            self.assertEqual(worker.call_count, 1)

    def test_full_command_result_and_recovery_after_receipt(self):
        lab = self.lab()
        reply = self.shell(lab, "long")
        self.assertEqual(reply["contentItems"][0]["text"].count("x"), 18001)
        self.assertEqual(lab.repo.entry(0)["output"]["stdout"], "x" * 18000)
        self.assertTrue(box.replay(lab.repo.root, 0)["stdout_match"])
        self.shell(lab, "test")
        # Simulate loss between the durable shell response and insertion into log.json.
        link96.save(lab.journal, lab.log[:-1])
        recovered = self.lab()
        recovered._step()
        self.assertEqual(recovered.repo.head, lab.repo.head)
        self.assertEqual(self.calls.count("test"), 1)
        self.assertEqual(len(recovered.log), 2)
        receipt = lab.repo.root / "00000.json"
        link96.save(receipt, dict(link96.load(receipt), after="1" * 64))
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.lab()

    def test_child_boundaries(self):
        lab = self.lab()
        self.assertFalse(lab.dispatch("delegate_research", dict(task="nested"), "x", "child")["success"])
        self.assertFalse(lab.dispatch("public_lab", tool_args("fetch", tag=f.TAG), "x", "child")["success"])
        with patch.object(client, "Codex") as child:
            child.return_value.thread = "child"
            child.return_value.turn.return_value = "tests written"
            for i in range(3):
                self.assertEqual(lab.dispatch("delegate_research", dict(task="test"), str(i))["success"], i < 2)
            self.assertEqual(child.call_count, 2)
            self.assertEqual(child.call_args.args[1], [native.SHELL])

    def test_protocol_identity_seal(self):
        native.checked()
        for name, value in [("RSI_EVOLVER_AUTH", "api_key"), ("RSI_EVOLVER_MODEL", "different"),
                            ("RSI_NATIVE_IMAGE", "sha256:" + "b" * 64), ("RSI_EVOLVER_BACKEND", "broker")]:
            with patch.dict(os.environ, {name: value}), self.assertRaises(client.AgentError):
                native.checked()
        link96.save(self.state / "approved.json", {})
        with self.assertRaises(client.AgentError):
            native.checked()


class Isolation(unittest.TestCase):
    def test_default_backends_and_failed_isolation_preflight(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(client.auth_mode(), "login")
            os.environ["RSI_EVOLVER_BACKEND"] = "native"
            self.assertEqual(client.auth_mode(), "login")
        with patch.object(client, "version", side_effect=client.AgentError("not supported")), \
             patch.object(client, "api_key") as key, patch.object(subprocess, "Popen") as start:
            with self.assertRaises(client.AgentError):
                client.Codex("test", [])
            key.assert_not_called()
            start.assert_not_called()

    def test_box_is_cpu_only_and_has_no_host_mounts(self):
        with patch.dict(os.environ, RSI_NATIVE_HOST="", RSI_NATIVE_IMAGE="sha256:" + "d" * 64):
            argv = box.command()
            for flag in ("--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
                         "--security-opt=no-new-privileges"):
                self.assertIn(flag, argv)
            for forbidden in ("-v", "--mount", "--device", "--privileged", "--env", "--env-file"):
                self.assertNotIn(forbidden, argv)
        for host in ("-oProxyCommand", "alias ; date"):
            with patch.dict(os.environ, RSI_NATIVE_HOST=host), self.assertRaises(ValueError):
                box.command()

    def test_key_choice_path_and_no_leak_into_argv(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "codex_api"
            value = "sk-" + "f" * 40
            path.write_text(value + "\n", encoding="utf-8-sig")
            with patch.dict(os.environ, RSI_EVOLVER_AUTH="api_key", RSI_EVOLVER_KEY_FILE=str(path)):
                cmd, env = [], {}
                client.provider(cmd, env, tmp)
                self.assertEqual(env["RSI_OPENAI_KEY"], value)
                self.assertNotIn(value, str(cmd))
                self.assertNotIn(str(path), str(cmd))
                self.assertIn("https://api.openai.com/v1", str(cmd))
                path.write_text("invalid")
                with self.assertRaises(ValueError):
                    client.api_key()
            with patch.dict(os.environ, RSI_EVOLVER_AUTH="login"):
                cmd, env = [], {}
                client.provider(cmd, env, tmp)
                self.assertEqual((cmd, env), ([], {}))
            with patch.dict(os.environ, RSI_EVOLVER_AUTH="fallback"), self.assertRaises(ValueError):
                client.auth_mode()

    def test_no_local_environment_or_implicit_builtins(self):
        with patch.object(client, "version"), patch.dict(os.environ, RSI_EVOLVER_AUTH="login"), \
             patch.object(subprocess, "Popen"), \
             patch.object(client, "_lines"), patch.object(client.Codex, "_request") as send:
            send.side_effect = [{}, {"thread": {"id": "x"}, "model": "expected"}]
            c = client.Codex("expected", [native.SHELL])
            c.close()
            start = send.call_args.args[1]
            self.assertTrue(start["isolatedDynamicTools"] and start["ephemeral"])
            self.assertEqual(start["environments"], [])
            self.assertEqual(start["approvalPolicy"], "never")
            self.assertEqual(start["dynamicTools"], [native.SHELL])

    def test_unbound_tool_not_dispatched(self):
        c = object.__new__(client.Codex)
        c.thread = "owner"
        c._request = lambda *_: dict(turn=dict(id="turn"))
        c._receive = lambda: dict(method="item/tool/call", id=1, params=dict(threadId="other"))
        with self.assertRaises(client.AgentError):
            c.turn("input", lambda *_: self.fail("tool executed"))
