"""The PR can choose the agent settings but cannot redirect the evaluation."""

import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

import experiment

BASE = b"""version: 1
engine: {name: universal }
model: {name: deepseek-flash, reasoning_effort: low}
tools: {mode: native}
assembly: {profile: "off"}
perception: {handoff_pixels_fix: "on"}
world_icl: auto
guidance: ""
"""


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def archive(self, files):
        path = self.root / "source.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            for name, data in files:
                item = tarfile.TarInfo("checkout/steward/ci/" + name)
                item.size = len(data)
                tar.addfile(item, io.BytesIO(data))
        return path

    def test_auto_preserves_the_engine_defaults(self):
        raw = BASE.replace(b'fix: "on"', b'fix: auto')
        with patch.dict(os.environ, STEWARD_HANDOFF_PIXELS_FIX="1", STEWARD_WORLD_ICL="0"):
            experiment.configure(experiment.parse(raw), self.root)
            self.assertNotIn("STEWARD_HANDOFF_PIXELS_FIX", os.environ)
            self.assertNotIn("STEWARD_WORLD_ICL", os.environ)

    def test_pr_settings_reach_ego_and_dsh(self):
        raw = BASE.replace(b"name: universal ", b"name: universal_plus ").replace(
            b"effort: low", b"effort: high").replace(b"world_icl: auto", b"world_icl: off").replace(
            b'fix: "on"', b'fix: "off"').replace(b'guidance: ""', b'guidance: "private guidance"')
        path = self.archive([("experiment.yaml", raw)])
        settings, source = experiment.from_archive(path)
        self.assertEqual(source, "PR")
        docker = Mock(return_value=json.dumps(dict(values=settings, source=source)).encode())
        public = experiment.prepare(docker, "image", path)
        self.assertEqual(public["engine.name"], "universal_plus")
        self.assertTrue(public["guidance"])
        self.assertNotIn("private guidance", json.dumps(public))
        saved = self.root / "experiment.json"
        self.addCleanup(saved.chmod, 0o600)
        self.assertEqual(json.loads(saved.read_bytes()), settings)
        with patch.dict(os.environ, {}, clear=True):
            experiment.configure(settings, self.root)
            self.assertEqual(os.environ["STEWARD_EGO_ENGINE"], "universal_plus")
            self.assertEqual(os.environ["STEWARD_WORLD_ICL"], "0")
            self.assertEqual(os.environ["STEWARD_HANDOFF_PIXELS_FIX"], "0")
            overlay = json.loads((self.root / "cordis.patch.yml").read_bytes())
            self.assertEqual(overlay[0]["config"]["reasoningEffort"], "high")
            self.assertEqual(overlay[2]["config"]["mode"], "native")

    def test_archives_before_rollout_are_labelled_and_deletions_fail(self):
        self.assertEqual(experiment.from_archive(self.archive([]))[1], "legacy")
        for files in [[("experiment.py", b"")], [("experiment.yaml", BASE)] * 2]:
            with self.subTest(files=len(files)), self.assertRaises(experiment.Invalid):
                experiment.from_archive(self.archive(files))

    def test_invalid_configuration_never_selects_a_different_engine(self):
        for bad in (b"", b"version: 1", BASE + b"version: 1", BASE + b"seeds: 7",
                    BASE + b"env: {API_KEY: secret}", BASE.replace(b"native", b"ptc"),
                    BASE.replace(b"universal", b"typo"), BASE.replace(b"low", b"unknown"),
                    BASE + b"foo: &x 3", BASE + b"agent: !!str wrong", BASE + b"a" * 16384):
            with self.subTest(length=len(bad)), self.assertRaises(experiment.Invalid):
                experiment.parse(bad)

    def test_preflight_error_stops_before_writing_episode_settings(self):
        docker = Mock(return_value=b'{"error":"set engine.name"}')
        with self.assertRaisesRegex(experiment.Invalid, "experiment.yaml: set engine.name"):
            experiment.prepare(docker, "image", self.root / "archive")
        self.assertFalse((self.root / "experiment.json").exists())
