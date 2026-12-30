"""Test policy wiring without access to a live robot or a task selector."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import os
import unittest

import trial
import lite_policy
from lite import test_lite_integration as sim
from steward.ego.point_location import LOCATE


class TestLiteRevision(unittest.TestCase):
    def test_selective_injection(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, RSI_REV=folder, STEWARD_POINT_SAM_PORT=""):
            d = Path(folder)
            (d/'helpers.py').write_text('def rsi_measure(x): return x+1')
            (d/'guards.py').write_text('def rsi_gate(a): return a>0')
            rt = SimpleNamespace(out_dir=d, control=lambda: {'pointSegmentation':False},
                cells=SimpleNamespace(run=lambda req:req), hooks=SimpleNamespace(manage=lambda req:req))
            trial.bind_lite_revision(rt)
            self.assertEqual(rt.cells.run({'reuse':'h'}), {'reuse':'h'})
            src='result=rsi_measure(1)'
            self.assertEqual(rt.hooks.manage({'source':src})['source'],src)
            self.assertTrue(rt.cells.run({'source':src})['source'].startswith('def rsi_measure'))
            self.assertTrue(rt.hooks.manage({'source':'ok=rsi_gate(3)'})['source'].startswith('def rsi_gate'))
            self.assertEqual(len(trial.rows(d/'shared.jsonl')),2)

    def test_unpinned_point_service_is_rejected(self):
        for endpoint, advertised in (("", True), ("36998", False)):
            with patch.dict(os.environ, STEWARD_POINT_SAM_PORT=endpoint):
                rt = SimpleNamespace(control=lambda: dict(pointSegmentation=advertised))
                with self.assertRaisesRegex(RuntimeError, "Point service"):
                    trial.bind_lite_revision(rt)

    def test_universal_runtime_point_route(self):
        fixture=sim.TestLiteIntegration()
        self.addCleanup(fixture.doCleanups)
        with patch.dict(os.environ, STEWARD_POINT_SAM_PORT='36998'):
            rt=fixture.runtime()
            self.assertTrue(rt.control()['pointSegmentation'])
            self.assertIn(LOCATE,rt.program_routes())
            self.assertTrue({'move_arms', 'pick'} <= set(rt.advertised_skills))

    def test_core_prompt_preserved(self):
        text=''.join(lite_policy.OPTIONAL.values())+' fixed'
        g=lite_policy.compose(text, '@omit=inspect,recent,review\ncheck')
        self.assertIn('ego_locate',g)
        self.assertIn('fixed',g)
        self.assertNotIn('ego_estimator_inspect',g)
        self.assertNotIn('@omit',g)
        self.assertTrue(g.endswith('check'))

    def test_wrong_engine_blocked(self):
        with patch.dict(os.environ, STEWARD_EGO_ENGINE='universal_lite', RSI_REV='base',
                        RSI_LITE_BIDIRECTIONAL='1'):
            with self.assertRaises(ValueError):
                trial.engine_name()
