"""Cross-check controller, queued worker, trial and the no-robot replay boundary."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import hashlib
import os
import unittest
from unittest.mock import patch

import baseline96
import research_policy as policy
from research_replay import replay
from rsi_worker import validate
import trial


class TestResearchPolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                STEWARD_EGO_ENGINE="universal",
                RSI_RESEARCH="1",
                RSI_NATIVE_CORE="1",
                RSI_LITE_BIDIRECTIONAL="1",
                RSI_WORKER_ROLE="kitchen",
                RSI_REV=str(self.tmp),
            )
        )
        os.environ.pop("RSI_BASELINE", None)
        self.base = baseline96.load_baseline()

    def test_policy_and_source_are_separate_hypotheses(self):
        path = "src/steward/ego/lite_execution_policy.py"
        code = policy.original(path).rsplit("return ", 1)[0] + "return distance_mm > 30\n"
        good = dict(self.base, robot=policy.encode({path: code}))
        policy.validate_delta(self.base, self.base, good)
        other = "src/steward/ego/segmenter.py"
        mixed = dict(self.base, robot=policy.encode({path: code, other: policy.original(other)+"\nX = 1\n"}))
        with self.assertRaisesRegex(ValueError, "Isolate"):
            policy.validate_delta(self.base, self.base, mixed)

    def test_joint_instructions_are_pinned_and_sent_to_the_actor(self):
        from types import SimpleNamespace
        name = "src/steward/ego/lite_execution_policy.py"
        code = policy.original(name).rsplit("return ", 1)[0] + "return distance_mm > 30\n"
        body = "核对测量偏差后再决定下一条指令。"
        changes = {name: code, policy.EXPLORER_PROMPT: body}
        cand = dict(self.base, guidance="反馈不足时先取得新观测。", robot=policy.encode(changes))
        policy.validate_delta(self.base, self.base, cand)
        for key, raw in baseline96._contents(cand).items():
            (self.tmp / key).write_bytes(raw)
        files = {key: hashlib.sha256(v).hexdigest() for key, v in baseline96._contents(cand).items()}
        version = dict(researchMode=True, engine="universal", files=files,
                       bidirectional=True, policySha256=baseline96.policysha(cand))
        instruction = "Test operator input"
        with (patch.object(trial, "profile"), patch.object(trial, "credential", return_value="mock"),
              patch.object(trial.subprocess, "Popen", return_value=SimpleNamespace(pid=17, stdout=[])) as launch):
            _, reader, _ = trial.launch_agent(self.tmp, 1, instruction, cand["guidance"], version)
            reader.join(timeout=2)
        text = launch.call_args.args[0][-1]
        self.assertEqual(text, (self.tmp / "task.txt").read_bytes().decode())
        self.assertEqual(text, policy.explorer_text(cand).replace("<operator task>", instruction))
        for s in (instruction, "1800", "TASK_UNCONFIRMED", body, cand["guidance"]):
            self.assertIn(s, text)
        self.assertNotIn(policy.original(policy.EXPLORER_PROMPT), text)
        start = trial.read(self.tmp / "start.json")
        self.assertEqual(start["templateSha256"], hashlib.sha256(policy.explorer_text(cand).encode()).hexdigest())
        self.assertEqual(start["prompt"], hashlib.sha256(text.encode()).hexdigest())
        with self.assertRaises(ValueError):
            trial.explorer_launch(instruction, "changed", version)
        (self.tmp / "robot.json").write_bytes(self.base["robot"].encode())
        with self.assertRaises(ValueError):
            trial.explorer_launch(instruction, cand["guidance"], version)

    def test_body_only_and_rejected_combinations(self):
        body = policy.EXPLORER_PROMPT
        p = dict(self.base, robot=policy.encode({body: "Observe first."}))
        policy.validate_delta(self.base, self.base, p)
        for bad in ("", "   ", "x"*16385, "n\x00x", "robotwin-9", "skip_safety", "x\u202ey"):
            with self.subTest(bad=bad[:20]), self.assertRaises(ValueError):
                policy.encode({body: bad})
        for bad in (dict(guidance="@omit=recent\n"), dict(guidance="@omit=inspect\n"),
                    dict(core=p["core"]+"\n")):
            with self.assertRaises(ValueError):
                policy.validate_delta(self.base, self.base, dict(p, **bad))
        for path in ("experiments/agentic/lite/legacy.txt", "experiments/agentic/trial.py"):
            with self.assertRaises(ValueError):
                policy.encode({path: "do something else"})

    def test_delivered_joint_instructions_expose_the_policy_even_when_the_route_changes(self):
        from promotion96 import no_exposure
        body = {policy.EXPLORER_PROMPT: "Use both views."}
        prompt = dict(self.base, robot=policy.encode(body))
        name = "src/steward/ego/segmenter.py"
        joint = dict(prompt, robot=policy.encode({**body, name: policy.original(name)+"\nX = 2\n"}))
        a = {0: dict(templateSha256="a"*64, promptSha256="1"*64)}
        b = {0: dict(templateSha256="b"*64, promptSha256="2"*64)}
        self.assertEqual(no_exposure(self.base, prompt, a, b, b), set())
        self.assertEqual(no_exposure(self.base, prompt, a, b, {0: {}}), {0})
        self.assertEqual(no_exposure(self.base, joint, a, b, b), set())
        self.assertEqual(no_exposure(self.base, joint, a, b, b, rules="transfer-v3"), {0})
        self.assertEqual(no_exposure(self.base, joint, a, b, {0: {}}), {0})
        self.assertEqual(no_exposure(self.base, joint, a, a, a), {0})
        hit = {0: dict(b[0], source_hits={name+"@Segmenter.segment": 1})}
        self.assertEqual(no_exposure(self.base, joint, a, hit, hit), set())
        with self.assertRaises(ValueError):
            no_exposure(self.base, prompt, a, b, a)
        with self.assertRaises(ValueError):
            no_exposure(self.base, dict(self.base, guidance="Check pose."), a, b,
                        {0: dict(b[0], promptSha256="3"*64)})
        inherited = dict(self.base, core=self.base["core"].replace("return 8", "return 9"))
        self.assertNotEqual(self.base["core"], inherited["core"])
        policy.validate_delta(self.base, self.base, inherited)
        later = dict(inherited, robot=prompt["robot"])
        policy.validate_delta(inherited, self.base, later)
        self.assertEqual(no_exposure(self.base, later, a, b, b), set())
        self.assertEqual(no_exposure(self.base, later, a, b, b, rules="transfer-v3"), {0})

    def test_joint_transfer_must_survive_rerouted_losses(self):
        from promotion96 import transfer, shareable
        # Importing experiment96 under setUp's temporary environment would pin
        # its controller baseline to research mode for unrelated tests.
        from catalog96 import panel as read_panel
        cases = read_panel(Path(__file__).resolve().parent, "train", 48,
                           "34bf436a7a4630c73cc7f010c76b5e48d5ae5483e5e1f53aa9c355586d73c422")
        panel = {(c["benchmark"], c["index"]): c for c in cases}
        gains = [next(k for k in panel if k[0] == name) for name in ("libero", "robotwin")]
        losses = [k for k in panel if k[0] == "robocasa"][:2]
        delta = dict(parent=18, candidate=18, gains=gains, losses=losses)
        repeats = {k: k in gains for k in gains + losses}
        targeted = transfer(delta, repeats, [], panel, unexposed=losses)
        self.assertTrue(targeted["eligible"])
        complete = transfer(delta, repeats, [], panel, joint=True)
        self.assertEqual(complete["stable_net"], 0)
        self.assertFalse(complete["eligible"])
        self.assertNotIn("joint_policy", complete)
        repeats[losses[0]] = True
        recovered = transfer(delta, repeats, [], panel, joint=True)
        self.assertEqual(recovered["stable_net"], 1)
        self.assertTrue(recovered["eligible"])
        self.assertTrue(shareable(recovered, {"stable_net": 0}))
        self.assertFalse(shareable(recovered, {"stable_net": -1}))
        repeats[losses[0]] = False
        complete = transfer(delta, repeats, [], panel, unexposed=losses, joint=True, rules="transfer-v3")
        self.assertEqual(complete["stable_net"], 2)
        self.assertEqual(complete["joint_policy"]["stable_net"], 0)
        self.assertFalse(complete["eligible"])
        for k in losses:
            repeats[k] = True
        complete = transfer(delta, repeats, [], panel, unexposed=losses, joint=True, rules="transfer-v3")
        self.assertTrue(complete["eligible"])
        self.assertFalse(shareable(complete, {"stable_net": 2, "joint_stable_net": -1}))
        self.assertTrue(shareable(complete, {"stable_net": 2, "joint_stable_net": 0}))

    def test_pinned_trial_policy(self):
        bundle = trial.SRC / "dsh/packages/dsh-tool-ego/lib"
        generated = {bundle / "index.js", bundle / "universal.js"}
        read = Path.read_bytes
        self.enterContext(
            patch.object(Path, "read_bytes", lambda p: b"offline-DSH" if p in generated else read(p))
        )
        self.enterContext(
            patch("research_runtime.pinned_sources", return_value={"research_image": "offline"})
        )
        name = "src/steward/ego/segmenter.py"
        current = policy.original(name)
        candidate = dict(self.base, robot=policy.encode({name: current + "\nVALUE_FOR_TEST = 11\n"}))

        def snapshot(p):
            for file, raw in baseline96._contents(p).items():
                (self.tmp / file).write_bytes(raw)
            _, meta = trial.policy()
            self.assertTrue(meta["researchMode"])
            self.assertEqual(meta["policySha256"], baseline96.policysha(p))
            return meta

        a, b = snapshot(self.base), snapshot(candidate)
        self.assertEqual(a["sources"], b["sources"])
        projected = policy.readable_files(policy.source())
        for name in ("rsi_carry", "rsi_jaw", "rsi_plane", "rsi_selection", "rsi_slide", "rsi_workspace"):
            path = "src/steward/ego/" + name + ".py"
            self.assertIn(path, projected)
            self.assertEqual(a["sources"][path], hashlib.sha256((trial.SRC / path).read_bytes()).hexdigest())
        self.assertIn("hooks/geometry_helpers.py", a["sources"])
        self.assertIn("dsh/packages/dsh-tool-ego/lib/universal.js", a["sources"])
        self.assertIn("universal/prompt.txt", a["sources"])
        self.assertNotEqual(a["policySha256"], b["policySha256"])
        payload = json.loads(candidate["robot"])
        payload["source"] = "stale"
        (self.tmp / "robot.json").write_text(json.dumps(payload))
        with self.assertRaises(ValueError):
            trial.policy()
        with patch.dict(os.environ, RSI_RESEARCH="0"), self.assertRaises(ValueError):
            trial.policy()

    def test_job_id_and_heldout(self):
        def job(tag):
            validate(dict(revision="x0120", tag=tag, g="libero", i=85), "x0120")

        job("x0120-libero-85")
        job("x0120-libero-85-try2")
        for tag in ["h-x0120-libero-85", "x0120-libero-85-repeat", "r01-libero-85", "x0120-libero-85/"]:
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                job(tag)
        with patch.dict(os.environ, RSI_RESEARCH="0"), self.assertRaises(ValueError):
            job("x0120-libero-85")

    def test_replay_is_separate_from_scores(self):
        tag = "b-libero-85"
        with patch("research_replay.diagnose") as cpu:
            for frames in ([], [1, 2, 3], [False], [0], ["1"]):
                with self.assertRaises(ValueError):
                    replay(self.tmp, self.tmp, dict(tag=tag, frames=frames))
            with self.assertRaises(ValueError):
                replay(self.tmp, self.tmp, dict(tag=tag, frames=[1, 2], probe="result={}"))
            cpu.assert_not_called()
            replay(self.tmp, self.tmp, dict(tag=tag, frames=[4, 5]))
            self.assertTrue(cpu.call_args.kwargs["replay"])
            self.assertEqual(cpu.call_args.args[2]["frames"], [4, 5])
            replay(self.tmp, self.tmp, dict(tag=tag, frames=[5], probe="result={'ok':False}"))
            self.assertIn("CUSTOM=", cpu.call_args.args[2]["program"])
