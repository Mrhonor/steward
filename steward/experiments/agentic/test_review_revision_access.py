"""Only synthetic, public probe journals and preflight files. No model or worker calls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research_session import _probe_measurement, _clip
from round_review import _probe, _probe_policy, diagnose


class RevisionAccess(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.first, self.second = "a" * 64, "a" * 63 + "b"

    def probe(self, label, revision, policy, delivered, *, suffix="", long=False):
        folder = self.root / "research" / ("r09-" + label)
        folder.mkdir(parents=True, exist_ok=True)
        tag = revision + "-libero-3" + suffix
        hints = dict(verified_errors=1, delivered=delivered, followups=0, same_error=0, next_ok=0, unknown=0)
        result = {tag: dict(g="libero", index=3, state="finished", success=False, official_success=False,
                            infra_error=False, protocol_ok=True, instruction="omitted" * (2000 if long else 1),
                            explorer_access=dict(partial=False, python_error_hints=hints))}
        row = dict(op="explore", policy=policy, tag="libero-3", measurement=_probe_measurement(tag, result),
                   result=_clip(result, 12000))
        self.put(folder / (revision + ".json"), dict(revision=revision, policy=policy, case=["libero", 3]))
        self.put(folder / (revision + "-audit.json"), dict(allow=True, reason="must not be exported"))
        return folder, row

    @staticmethod
    def put(path, value):
        path.write_text(json.dumps(value), encoding="utf8")

    def summary(self):
        return diagnose(self.root, 9)["development"]

    def native_probe(self, size, *, hints=False):
        folder, row = self.probe("draft", "x0900", self.first, 1)
        tag = row["measurement"]["tag"]
        raw = json.loads(row["result"])
        run = raw[tag]
        run["instruction"] = "x" * size
        if not hints:
            del run["explorer_access"]
        counts = dict(estimate=dict(calls=0, changed=0), plan=dict(calls=4, changed=0),
                      execute=dict(calls=7, changed=2))
        run["native_core"] = dict(counts, plan=dict(counts["plan"], detail="never export this"))
        row.update(measurement=_probe_measurement(tag, raw), result=_clip(raw, 12000))
        return folder, row, counts

    def test_native_only_and_mixed_probes_survive_both_clipping_limits(self):
        for size in (0, 4000, 13000):
            for hints in (False, True):
                with self.subTest(size=size, hints=hints):
                    folder, row, expected = self.native_probe(size, hints=hints)
                    measured = row["measurement"]
                    self.assertEqual(measured["native_core"], expected)
                    probe = _probe(measured, row)
                    self.assertEqual(probe["native_core"], expected)
                    self.assertEqual("explorer_access" in probe, hints)
                    self.assertEqual(_probe_policy(folder, "r09", row, probe), ("x0900", self.first))
                    if size > 12000:
                        self.assertNotIn("native_core", row["result"])
                        self.assertNotIn("never export this", json.dumps(measured))
                        self.assertEqual(set(probe), {"native_core", "explorer_access"} if hints else {"native_core"})

    def test_native_legacy_full_records_work_but_clipping_does_not_imply_zero(self):
        for size in (0, 4000, 13000):
            folder, row, expected = self.native_probe(size)
            del row["measurement"]["native_core"]
            probe = _probe(row["measurement"], row)
            if size < 12000:
                self.assertEqual(probe["native_core"], expected)
                self.assertEqual(_probe_policy(folder, "r09", row, probe), ("x0900", self.first))
            else:
                self.assertIsNone(probe)
                self.assertIsNone(_probe_policy(folder, "r09", row, dict(native_core=expected)))

    def test_native_conflicts_and_invalid_counts_do_not_disturb_independent_hints(self):
        for size in (0, 4000):
            folder, row, expected = self.native_probe(size, hints=True)
            row["measurement"]["native_core"]["plan"]["changed"] = 1
            probe = _probe(row["measurement"], row)
            self.assertNotIn("native_core", probe)
            self.assertEqual(probe["explorer_access"]["python_error_hints"]["delivered"], 1)
            self.assertIsNone(_probe_policy(folder, "r09", row, dict(probe, native_core=expected)))
        for bad in (dict(calls=4, changed=True), dict(calls=4, changed=5), dict(calls=4, changed=-1),
                    dict(calls=1000001, changed=0), dict(calls=4), dict(calls=4, changed=0, extra="bad")):
            with self.subTest(bad=bad):
                folder, row, _ = self.native_probe(13000, hints=True)
                measured = row["measurement"]
                measured["native_core"]["plan"] = bad
                probe = _probe(measured, row)
                self.assertEqual(set(probe), {"explorer_access"})
                self.assertIsNone(_probe_policy(folder, "r09", row, dict(native_core=measured["native_core"])))

    def test_native_projection_needs_matching_tag_prefix_and_approval(self):
        folder, row, expected = self.native_probe(13000)
        measured = row["measurement"]
        probe = _probe(measured, row)
        self.assertIsNone(_probe(dict(measured, tag="x0901-libero-3"), row))
        self.assertIsNone(_probe(measured, dict(row, result=row["result"].replace("libero", "robotwin"))))
        self.assertIsNone(_probe_policy(folder, "r09", dict(row, policy=self.second), probe))
        self.put(folder / "x0900-audit.json", {"allow": False})
        self.assertIsNone(_probe_policy(folder, "r09", row, probe))
        self.assertNotIn("native_core", _probe_measurement(measured["tag"], {
            measured["tag"]: dict(native_core=dict(expected, plan=dict(calls=4, changed=False)))}))

    def test_distinct_hashes_and_repeated_policy_with_clipped_evidence(self):
        folder, first = self.probe("draft", "x0900", self.first, 1)
        self.put(folder / "log.json", [first])
        revised, second = self.probe("rewrite", "x0910", self.second, 0, long=True)
        self.put(revised / "log.json", [second])
        again, third = self.probe("rewrite-02", "x0920", self.first, 1, suffix="-try2")
        self.put(again / "log.json", [third])
        dev = self.summary()
        self.assertEqual(dev["exploratory_runs"], 3)
        self.assertEqual(dev["probe_access"]["python_error_hints"]["delivered"], 2)
        by_policy = dev["probe_access_by_policy"]
        self.assertEqual(set(by_policy), {self.first, self.second})
        self.assertEqual(by_policy[self.first]["observed_runs"], 2)
        self.assertEqual(by_policy[self.first]["python_error_hints"]["delivered"], 2)
        self.assertEqual(by_policy[self.second]["python_error_hints"]["delivered"], 0)
        self.assertNotIn("omitted", str(dev))
        self.assertNotIn("must not be exported", str(dev))

    def test_unverified_exploration_is_not_assigned_to_a_candidate(self):
        for reason in ("missing", "denied", "invalid", "policy", "short", "case", "attempt",
                       "different_round", "error", "wrong_op", "private", "conflict", "duplicate",
                       "foreign_journal", "no_outcome", "wrong_trial", "audit_missing"):
            with self.subTest(reason=reason):
                revision = {"attempt": "x0910", "different_round": "x0800"}.get(reason, "x0900")
                policy = self.first[:12] if reason == "short" else self.first
                folder, row = self.probe("draft", revision, policy, 1)
                spec = folder / (revision + ".json")
                if reason == "missing":
                    spec.unlink()
                elif reason == "denied":
                    self.put(folder / (revision + "-audit.json"), dict(allow=False))
                elif reason == "audit_missing":
                    (folder / (revision + "-audit.json")).unlink()
                elif reason == "invalid":
                    spec.write_text("{", encoding="utf8")
                elif reason == "policy":
                    row["policy"] = self.second
                elif reason == "case":
                    self.put(spec, dict(revision=revision, policy=policy, case=["libero", 4]))
                elif reason == "error":
                    row["error"] = True
                elif reason == "wrong_op":
                    row["op"] = "run"
                elif reason == "private":
                    row["measurement"]["tag"] = "h-" + row["measurement"]["tag"]
                elif reason == "foreign_journal":
                    row["result"] = row["result"].replace(revision, "x0810")
                elif reason == "no_outcome":
                    tag = row["measurement"]["tag"]
                    result = {tag: {"explorer_access": row["measurement"]["explorer_access"]}}
                    row["result"] = row["measurement"]["result"] = json.dumps(result)
                elif reason == "wrong_trial":
                    row["tag"] = "robotwin-3"
                elif reason == "conflict":
                    result = json.loads(row["result"])
                    result[row["measurement"]["tag"]]["policySha256"] = self.second
                    row["result"] = row["measurement"]["result"] = json.dumps(result)
                self.put(folder / "log.json", [row, row] if reason == "duplicate" else [row])
                self.assertNotIn("probe_access_by_policy", self.summary())

    def test_no_borrowing_when_an_earlier_probe_has_no_policy_receipt(self):
        first, unknown = self.probe("draft", "x0900", self.first, 1)
        (first / "x0900.json").unlink()
        self.put(first / "log.json", [unknown])
        later, current = self.probe("rewrite", "x0910", self.second, 0)
        self.put(later / "log.json", [current])
        dev = self.summary()
        self.assertEqual(dev["probe_access"]["python_error_hints"]["delivered"], 1)
        self.assertEqual(set(dev["probe_access_by_policy"]), {self.second})
        self.assertEqual(dev["probe_access_by_policy"][self.second]["python_error_hints"]["delivered"], 0)

    def test_legacy_counts_survive_without_hash_or_approval(self):
        folder, row = self.probe("draft", "x0900", self.first, 1)
        del row["policy"]
        self.put(folder / "log.json", [row])
        dev = self.summary()
        self.assertEqual(dev["probe_access"]["python_error_hints"]["delivered"], 1)
        self.assertNotIn("probe_access_by_policy", dev)
