"""Local regression tests. No live services or model calls."""

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch
import zlib

import evolver_codex as client
import native_research as n
import native_resident as resident
import native_tree as box
import test_native_research as fixtures
import test_research_session as f


def delta(writes=None):
    return dict(deleted=[], writes={k: [0, base64.b64encode(v).decode()] for k, v in (writes or {}).items()})


def answer(seq, pre=None, post=None):
    return dict(seq=seq, jobs=[], pre=delta(pre), post=delta(post),
                result=dict(code=0, stdout="observation", truncated=False))


class Resident(TestCase):
    ask = fixtures.Boundary.ask
    rpc = fixtures.Boundary.rpc
    worker = fixtures.Boundary.worker
    lab = fixtures.Boundary.lab
    shell = fixtures.Boundary.shell

    def setUp(self):
        self.enterContext(patch.dict(os.environ, RSI_NATIVE_RUNTIME="resident"))
        fixtures.Boundary.setUp(self)
        self.frames = []
        self.changed = False

        def transport(session, payload):
            self.frames.append(payload)
            i = payload["seq"]
            cmd = payload["cmd"]
            if cmd == "crash":
                raise BrokenPipeError()
            if cmd == "invalid":
                return answer(i + 1)
            if cmd == "unsafe":
                return answer(i, post={f.MODULE: f.DRAFT.encode()})
            if cmd == "child":
                return answer(i, post={"scratch/out.py": b"print(7)"})
            if self.changed:
                return answer(i, pre={f.MODULE: f.DRAFT.encode()})
            return answer(i)

        self.enterContext(patch.object(resident.Session, "_exchange", transport))

    def test_one_session_across_phases_and_replay(self):
        lab = self.lab()
        self.shell(lab, "one")
        self.assertTrue(lab.dispatch("lab_process", dict(op="start", name="local", cmd="serve"), "m")["success"])
        self.assertEqual(lab.finish(fixtures.done("ready"))["op"], "ready")
        lab.phase, lab.end, lab.assessment = "develop", "submit", f.assessment()[1]
        self.shell(lab, "two")
        row = lab.finish(fixtures.done("keep"))
        self.assertFalse(row.get("error"))
        self.assertIsNone(lab.repo.session)
        self.assertTrue(self.frames[0]["files"])
        self.assertTrue(all(not frame["files"] for frame in self.frames[1:]))
        self.assertEqual(len({lab.repo.entry(i)["resident"] for i in range(lab.repo.count)}), 1)
        original = len(self.frames)
        self.assertTrue(box.replay(lab.repo.root, 3)["tree_match"])
        self.assertEqual([r["op"] for r in self.frames[original:]], ["shell", "start", "checkpoint", "shell"])

    def test_lost_container_resumes_from_snapshot_without_duplicate_launch(self):
        lab = self.lab()
        self.shell(lab, "child")
        first = lab.repo.head
        self.assertFalse(self.shell(lab, "crash")["success"])
        self.assertEqual(lab.repo.head, first)
        self.assertIsNone(lab.repo.session)
        again = self.lab()
        again._step()
        self.assertEqual(len(self.frames), 2)
        self.assertTrue(self.shell(again, "again")["success"])
        self.assertIn("scratch/out.py", self.frames[-1]["files"])
        self.assertNotEqual(again.repo.entry(2)["resident"], lab.repo.entry(0)["resident"])

    def test_background_drift_cannot_be_submitted_or_credited(self):
        lab = self.lab("develop")
        self.shell(lab, "one")
        self.changed = True
        with self.assertRaisesRegex(ValueError, "snapshot"):
            lab.finish(fixtures.done("add"))
        self.assertFalse((lab.root / "submission.json").exists())
        self.assertIsNone(lab.repo.session)
        self.assertEqual(lab.files(), self.parent)

    def test_bad_response_and_early_edit_restore_previous_state(self):
        lab = self.lab()
        head = lab.repo.head
        for cmd in ("invalid", "unsafe"):
            self.assertFalse(self.shell(lab, cmd)["success"])
            self.assertEqual(lab.repo.head, head)
            self.assertIsNone(lab.repo.session)

    def test_phase_tools_are_distinct(self):
        lab = self.lab()
        self.assertFalse(lab.dispatch("lab_process", dict(op="stop", name="../other", cmd=""), "x")["success"])
        self.assertFalse(lab.dispatch("lab_process", dict(op="logs", name="ok", cmd="invalid"), "x")["success"])
        self.assertFalse(lab.dispatch("parallel_research", dict(tasks=["a","b"]), "x", "child")["success"])
        self.assertFalse(lab.dispatch("public_lab", fixtures.tool_args("run"), "y", "child")["success"])
        self.assertEqual(self.frames, [])

    def test_parallel_writers_never_overwrite_main_or_each_other(self):
        lab = self.lab()
        self.shell(lab, "one")
        barrier = Barrier(2)
        children = []

        class Child:
            def __init__(self, _, tools):
                assert [t["name"] for t in tools] == ["lab_shell", "lab_process"]
                self.thread = str(id(self))
                children.append(self.thread)

            def turn(self, prompt, dispatch, **kw):
                barrier.wait(timeout=10)
                assert not dispatch("parallel_research", {}, "nested")["success"]
                assert dispatch("lab_shell", dict(cmd="child"), "work")["success"]
                return "saved"

            def close(self):
                pass

        with patch.object(client, "Codex", Child):
            res = lab.dispatch("parallel_research", dict(tasks=["a", "b"]), "pair")
        self.assertTrue(res["success"], res)
        reports = json.loads(res["contentItems"][0]["text"])
        self.assertEqual(len(set(children)), 2)
        self.assertEqual(len(reports), 2)
        self.assertEqual(lab.files(), self.parent)
        tree = lab.repo.store.restore(lab.repo.head)
        self.assertNotIn("scratch/out.py", tree)
        for item in reports:
            self.assertTrue(item["ok"], item)
            self.assertEqual(tree[item["directory"] + "files/scratch/out.py"], (0, b"print(7)"))
            self.assertEqual(item["files"], ["scratch/out.py"])
            self.assertTrue(box.replay(lab.repo.root / item["label"], 0)["tree_match"])
        self.assertFalse(lab.dispatch("parallel_research", dict(tasks=["a","b"]), "extra")["success"])
        self.assertLess(lab.remaining(), lab.limit * n.MAX_ACTIONS - len(lab.log))
        self.assertEqual(self.lab().repo.head, lab.repo.head)

    def test_disposable_and_resident_cannot_share_a_campaign(self):
        with patch.dict(os.environ, RSI_NATIVE_RUNTIME="disposable"), self.assertRaises(client.AgentError):
            self.lab()


class Snapshots(TestCase):
    def test_equal_blobs_published_once_and_readable_by_both_helpers(self):
        gate = Barrier(2)
        publish = []
        write = Path.write_bytes
        rename = Path.rename

        def together(path, data):
            count = write(path, data)
            gate.wait(timeout=10)
            return count

        def track(path, target):
            publish.append(target.name)
            return rename(path, target)

        with TemporaryDirectory() as root:
            a, b = box.Store(root), box.Store(root)
            with (patch.object(Path, "write_bytes", together), patch.object(Path, "rename", track),
                  ThreadPoolExecutor(max_workers=2) as pool):
                futures = [pool.submit(store.put, b"same") for store in (a, b)]
                self.assertEqual([f.result() for f in futures], [box.sha(b"same")] * 2)
            self.assertEqual(publish, [box.sha(b"same")])
            self.assertEqual([p.name for p in Path(root).iterdir()], publish)
            for store in (a, b):
                self.assertEqual(store.get(publish[0]), b"same")

    def test_failed_publication_requires_a_valid_winner_and_cleans_temp(self):
        def conflict(temp, path):
            path.write_bytes(zlib.compress(b"different"))
            raise PermissionError("concurrent writer")

        with TemporaryDirectory() as root:
            store = box.Store(root)
            with patch.object(Path, "rename", side_effect=PermissionError("unavailable")):
                with self.assertRaisesRegex(PermissionError, "unavailable"):
                    store.put(b"test")
            self.assertEqual(list(Path(root).iterdir()), [])
            with patch.object(Path, "rename", conflict), self.assertRaisesRegex(ValueError, "checksum"):
                store.put(b"test")
            self.assertEqual(list(Path(root).glob("*.tmp")), [])


class Transport(TestCase):
    def test_framing_and_malformed_tree(self):
        self.assertEqual(resident.unpack(zlib.compress(b"{}")), {})
        with self.assertRaises(ValueError):
            resident.unpack(zlib.compress(b"{}") + b"more")
        for key in ("../secret", "/etc/passwd", "d/../../x", "evidence\\x"):
            with self.assertRaises(ValueError):
                resident.apply_delta({}, delta({key:b"bad"}))

    def test_private_container_and_no_shell_interpolation(self):
        with patch.dict(os.environ, RSI_NATIVE_IMAGE="sha256:" + "d" * 64, RSI_NATIVE_HOST=""):
            args = box.command(resident=True)
            for flag in ("--init", "--network=none", "--read-only", "--cap-drop=ALL", "--user=65534:65534",
                         "--security-opt=no-new-privileges", "--rm", "/opt/resident_guest.py"):
                self.assertIn(flag, args)
            for flag in ("-v", "--privileged", "--publish", "--mount", "--device", "--env"):
                self.assertNotIn(flag, args)

    def test_tampered_evidence_and_job_receipts(self):
        session = resident.Session()
        for frame in (answer(1, post={"evidence/b-libero-1/index.json":b"bad"}),
                      dict(answer(1), jobs=[{"name":"job", "state":"running", "untrusted":"data"}])):
            session = resident.Session()
            with patch.object(session, "_exchange", return_value=frame), self.assertRaises(ValueError):
                session.run({}, dict(op="list", name="", cmd=""))
            self.assertFalse(session.tree)
