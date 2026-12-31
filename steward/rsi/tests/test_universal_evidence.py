"""Public counts from private, episode-local Universal logs."""

import json
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from steward_rsi.universal_evidence import summarize_universal


SAM = dict(ok=True, sam=True, frame="PRIVATE", writes=[{"id": "PRIVATE"}])
INSTALL = dict(event="install", revision=1, name="PRIVATE", hooks=["on_estimate", "on_plan", "on_motion"],
               preview={"plan": {"on_plan": {}}, "motion": {"on_motion": {}}})


def runtime(phase, revision=1, **execution):
    decision = dict(phase=phase, revision=revision, execution=execution, note="PRIVATE")
    return dict(event="runtime", revision=revision, decision=decision, callbacks=["on_estimate", phase])


class UniversalEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.ego = Path(self.enterContext(tempfile.TemporaryDirectory())) / "ego_obs"
        self.ego.mkdir()

    def log(self, name, *rows):
        path = self.ego / (name + ".jsonl")
        path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
        return path

    def summary(self, status):
        result = summarize_universal(self.ego)
        self.assertEqual(result["status"], status)
        self.assertIs(result["protocol_ok"], status == "complete")
        self.assertNotIn("PRIVATE", json.dumps(result))
        self.assertNotIn("success", result)
        return result

    def test_live_calls_count_each_callback_and_exclude_previews(self):
        self.log("cells", SAM, dict(ok=True, sam=False))
        self.log("hooks", dict(event="test", tested=INSTALL), INSTALL,
                 runtime("on_plan"), runtime("on_motion", preview=True), runtime("on_motion", stage="preview"),
                 runtime("on_motion", stage="before_command"), runtime("on_motion", stage="tracking"))
        row = self.summary("complete")
        self.assertEqual((row["cells"], row["cells_ok"], row["sam_cells"]), (2, 2, 1))
        self.assertEqual((row["plugin_installs"], row["on_estimate"], row["on_plan"], row["on_motion"]),
                         (1, 3, 1, 2))
        self.assertFalse(row["on_estimate_inferred"])

    @unittest.skipUnless(find_spec("numpy"), "The Steward hook runtime needs NumPy")
    def test_hook_runtime_emits_the_same_counts_as_its_live_stats(self):
        source = Path(__file__).resolve().parents[2] / "src"
        with patch.object(sys, "path", [str(source), *sys.path]):
            from steward.ego import plus_bench_hooks

        self.log("cells", SAM)
        hooks = plus_bench_hooks.Hooks(self.ego, None)
        self.addCleanup(hooks.close)
        bundle = dict(name="guard", source="PRIVATE")
        worker = Mock(hooks=list(plus_bench_hooks.NAMES))
        worker.call.return_value = {}
        sample = (dict(stamp=1.0, robot={}), b"")
        with (patch.object(plus_bench_hooks, "resolve_image", return_value=("image", "python")),
              patch.object(plus_bench_hooks, "PluginProcess", return_value=worker),
              patch.object(hooks, "_sample", return_value=sample)):
            hooks.manage(dict(bundle, action="test"))
            hooks.manage(dict(bundle, action="install"))
            self.assertEqual(self.summary("missing")["on_estimate"], 0)
            hooks.event("on_plan", {})
            hooks.event("on_motion", {}, dict(stage="before_command"))
            hooks.event("on_motion", {}, dict(stage="tracking"))
        row = self.summary("complete")
        self.assertFalse(row["on_estimate_inferred"])
        self.assertEqual({key: row[key] for key in plus_bench_hooks.NAMES}, hooks.status()["stats"])

    def test_missing_logs_never_borrow_evidence_from_a_sibling(self):
        self.log("cells", SAM)
        self.log("hooks", INSTALL, runtime("on_plan"), runtime("on_motion"))
        missing = self.ego.parent / "other"
        row = summarize_universal(missing)
        self.assertFalse(missing.exists())
        self.assertEqual((row["status"], row["sam_cells"], row["on_estimate"]), ("missing", 0, 0))
        self.assertFalse(row["on_estimate_inferred"])

    def test_install_or_test_preview_does_not_establish_execution(self):
        self.log("cells", SAM)
        self.log("hooks", dict(event="test", tested=INSTALL))
        self.assertEqual(self.summary("missing")["plugin_installs"], 0)
        self.log("hooks", INSTALL, runtime("on_plan"))
        self.assertEqual(self.summary("missing")["on_motion"], 0)

    def test_failed_sam_and_plugin_do_not_count_as_live_success(self):
        self.log("cells", dict(ok=False, sam=True), dict(ok=True, sam=False))
        self.log("hooks", dict(event="validation_failed", action="install", reason="PRIVATE"))
        row = self.summary("error")
        self.assertEqual((row["cells_ok"], row["sam_cells"], row["plugin_installs"]), (1, 0, 0))
        self.assertEqual(row["hook_validation_errors"], 1)

    def test_live_callbacks_still_need_one_successful_sam_cell(self):
        self.log("hooks", INSTALL, runtime("on_plan"), runtime("on_motion"))
        self.log("cells", dict(ok=True, sam=False))
        self.assertEqual(self.summary("missing")["sam_cells"], 0)
        self.log("cells", dict(ok=True, sam=False), dict(ok=False, sam=True))
        self.assertEqual(self.summary("error")["sam_cells"], 0)

    def test_recovered_episode_keeps_error_counts(self):
        self.log("cells", dict(ok=False, sam=True), SAM)
        self.log("hooks", INSTALL, runtime("on_plan"), dict(event="runtime_fault", revision=1, reason="PRIVATE"),
                 dict(INSTALL, event="update", revision=2), dict(INSTALL, event="rollback", revision=3),
                 runtime("on_motion", revision=3), dict(event="remove", revision=4))
        row = self.summary("complete")
        self.assertEqual((row["hook_faults"], row["plugin_installs"], row["on_estimate"]), (1, 1, 2))

    def test_old_dispatch_without_callback_field_is_marked_inferred(self):
        self.log("cells", SAM)
        plan = runtime("on_plan")
        del plan["callbacks"]
        self.log("hooks", INSTALL, plan, runtime("on_motion"))
        row = self.summary("complete")
        self.assertTrue(row["on_estimate_inferred"])
        self.assertEqual(row["on_estimate"], 2)

    def test_inconsistent_callbacks_and_revisions_cannot_use_legacy_inference(self):
        self.log("cells", SAM)
        motion = runtime("on_motion")
        for invalid in (dict(motion, callbacks=["on_motion"]), dict(motion, callbacks=None),
                        dict(motion, revision=True), runtime("on_motion", revision=2),
                        dict(motion, decision=dict(motion["decision"], revision=0))):
            with self.subTest(invalid=invalid):
                self.log("hooks", INSTALL, runtime("on_plan"), invalid)
                row = self.summary("error")
                self.assertFalse(row["on_estimate_inferred"])
                self.assertEqual((row["log_errors"], row["on_motion"]), (1, 0))

    def test_removed_or_incomplete_installation_cannot_attest_callbacks(self):
        self.log("cells", SAM)
        for prefix in ([], [dict(INSTALL, hooks=["on_motion"])], [INSTALL, dict(event="remove", revision=2)]):
            self.log("hooks", *prefix, runtime("on_plan"), runtime("on_motion"))
            self.assertEqual(self.summary("error")["on_estimate"], 0)

    def test_unreadable_or_truncated_evidence_is_not_a_clean_pass(self):
        cells = self.log("cells", SAM, [], dict(ok=1, sam="true"))
        with cells.open("ab") as stream:
            stream.write(b"PRIVATE\n" + json.dumps(SAM).encode())
        (self.ego / "hooks.jsonl").mkdir()
        row = self.summary("error")
        self.assertEqual((row["sam_cells"], row["log_errors"]), (1, 5))
