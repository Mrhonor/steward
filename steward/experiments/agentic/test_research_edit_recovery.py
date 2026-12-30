"""Crash windows in synthetic draft workspaces. No model, worker or data access."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import research_session as session
import research_workspace as workspace


MODULE = "src/steward/ego/segmenter.py"
SCRATCH = "scratch/check.py"
EDIT = dict(op="edit", path=MODULE, old="n=1", text="n=1+1", tag="")


class TestEditRecovery(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.source, self.draft = root / "source", root / "draft"
        (self.source / MODULE).parent.mkdir(parents=True)
        (self.source / MODULE).write_bytes(b"n=1\n")
        self.intent = self.draft / "edit-intents" / "develop-0-0.json"

    def lab(self):
        lab = object.__new__(session.Lab)
        lab.root = self.draft
        lab.ws = workspace.Workspace(self.source, self.draft / "work")
        lab.journal = self.draft / "log.json"
        lab.log = session.load(lab.journal) if lab.journal.exists() else []
        lab.assessment = True
        return lab

    def execute(self, lab, *actions, turn=0):
        lab.execute_batch("develop", turn, dict(finding="", actions=list(actions)), "submit")

    def interrupt_journal(self, lab, *actions):
        with patch.object(session, "save", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.execute(lab, *actions)
        self.assertEqual(lab.log, [])
        self.assertFalse(lab.journal.exists())

    def test_after_replacement_before_journal_does_not_apply_twice(self):
        lab = self.lab()
        self.interrupt_journal(lab, EDIT)
        self.assertEqual(lab.ws.read(MODULE), "n=1+1\n")
        self.assertNotIn("n=1", self.intent.read_text())
        self.assertEqual(lab.ws.list(), [MODULE])
        resumed = self.lab()
        with patch.object(workspace, "_store", side_effect=AssertionError("Repeated write")):
            self.execute(resumed, EDIT)
        self.assertEqual(session.load(resumed.journal)[0]["result"], "saved")
        self.assertEqual(resumed.ws.read(MODULE), "n=1+1\n")
        # A new notebook action can intentionally make the same substitution.
        self.execute(resumed, EDIT, turn=1)
        self.assertEqual(resumed.ws.read(MODULE), "n=1+1+1\n")

    def test_old_text_disappeared_and_dependent_scratch_edit_can_continue(self):
        lab = self.lab()
        lab.ws.write(SCRATCH, "n=1\n")
        actions = (dict(EDIT, path=SCRATCH, text="n=2"), dict(EDIT, path=SCRATCH, old="n=2", text="n=3"))
        self.interrupt_journal(lab, *actions)
        resumed = self.lab()
        self.execute(resumed, *actions)
        self.assertEqual(resumed.ws.read(SCRATCH), "n=3\n")
        self.assertEqual([r["result"] for r in resumed.log], ["saved", "saved"])

    def test_interruption_before_target_replace_retries_once(self):
        lab = self.lab()
        replace = workspace.os.replace

        def stop_before_replace(src, dst):
            if dst == lab.ws.root / MODULE:
                self.assertTrue(self.intent.exists())
                self.assertEqual(Path(src).parent, self.intent.parent)
                raise KeyboardInterrupt
            return replace(src, dst)

        with patch.object(workspace.os, "replace", side_effect=stop_before_replace), self.assertRaises(KeyboardInterrupt):
            self.execute(lab, EDIT)
        self.assertEqual(lab.ws.read(MODULE), "n=1\n")
        resumed = self.lab()
        self.execute(resumed, EDIT)
        self.assertEqual(resumed.ws.read(MODULE), "n=1+1\n")
        self.assertEqual(len(resumed.log), 1)

    def test_external_change_is_preserved_and_dependents_never_run(self):
        lab = self.lab()
        self.interrupt_journal(lab, EDIT)
        for raw in (b"n=1+1\n# external\n", b"n=1+1\r\n"):
            with self.subTest(raw=raw):
                (lab.ws.root / MODULE).write_bytes(raw)
                resumed = self.lab()
                with self.assertRaises(workspace.EditConflict):
                    self.execute(resumed, EDIT, dict(EDIT, op="write", path=SCRATCH))
                self.assertEqual((resumed.ws.root / MODULE).read_bytes(), raw)
                self.assertFalse(resumed.journal.exists())
                self.assertEqual(resumed.ws.list("scratch"), [])

    def test_changed_request_and_damaged_record_stop_recovery(self):
        lab = self.lab()
        self.interrupt_journal(lab, EDIT)
        with self.assertRaises(workspace.EditConflict):
            self.execute(self.lab(), dict(EDIT, text="n=1+2"))
        data = json.loads(self.intent.read_text())
        for contents in ("{", json.dumps(dict(data, before="invalid"))):
            self.intent.write_text(contents)
            with self.assertRaises(workspace.EditConflict):
                self.execute(self.lab(), EDIT)
        self.assertEqual(lab.ws.read(MODULE), "n=1+1\n")
        self.assertFalse(lab.journal.exists())

    def test_old_checkpoint_without_intent_and_invalid_new_request(self):
        lab = self.lab()
        lab.ws.edit(MODULE, "n=1", "n=1+1")
        session.save(lab.journal, [dict(key="develop-0-0", op="edit", result="saved")])
        resumed = self.lab()
        self.execute(resumed, EDIT, dict(EDIT, old="1"))
        self.assertTrue(resumed.log[1]["error"])
        self.assertIn("exactly once", resumed.log[1]["result"])
        self.assertFalse(self.intent.parent.exists())
        self.assertEqual(resumed.ws.read(MODULE), "n=1+1\n")

    def test_change_while_record_is_persisted_cannot_be_overwritten(self):
        lab = self.lab()
        store = workspace._store

        def store_then_change(path, text, **options):
            store(path, text, **options)
            if path == self.intent:
                (lab.ws.root / MODULE).write_bytes(b"n=1+4\n")

        with patch.object(workspace, "_store", side_effect=store_then_change), self.assertRaises(workspace.EditConflict):
            self.execute(lab, EDIT)
        self.assertEqual(lab.ws.read(MODULE), "n=1+4\n")
        self.assertFalse(lab.journal.exists())
