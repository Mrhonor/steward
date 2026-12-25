"""Exercise device isolation and the trusted v2 selectors without a Docker daemon."""
import json
from pathlib import Path, PurePosixPath
import subprocess
import unittest
from unittest.mock import patch

import cases
import optional
import t2_ci


class RenderTests(unittest.TestCase):
    def test_only_the_renderer_can_open_card_zero(self):
        with patch.object(subprocess, "run") as launch:
            t2_ci.service("case-t2", "robotwin")
        argv = launch.call_args.args[0]
        self.assertIn("DevicePolicy=closed", argv)
        self.assertEqual([a for a in argv if a.startswith("DeviceAllow=/dev/davinci") and
                          not a.startswith("DeviceAllow=/dev/davinci_manager")], ["DeviceAllow=/dev/davinci0 rw"])
        self.assertIn("PrivateNetwork=yes", argv)

    def test_the_submitted_agent_shares_only_the_score_and_simulator_network(self):
        with patch.object(t2_ci.worker, "docker", return_value=b"agent") as docker:
            t2_ci.start_agent("test", "label", "image", {}, "sim", PurePosixPath("/run/test/episode"), "libero", 1)
        argv = docker.call_args.args
        self.assertEqual(argv[argv.index("--network") + 1], "container:sim")
        self.assertEqual([v for v in argv if v.startswith("type=bind")],
                         ["type=bind,src=/run/test/episode,dst=/evaluation,readonly"])
        self.assertFalse(any("--device" in arg or "/dev/davinci" in arg for arg in argv))

    def test_rejects_a_software_frame_or_inactive_renderer(self):
        with patch.object(t2_ci, "service", return_value=Path("/run/test")), \
                patch.object(t2_ci, "container", return_value="sim"), \
                patch.object(t2_ci.worker, "docker", return_value=b"T2_OK renderer=cpu_tex rgb_png_bytes=52") as call, \
                patch.object(subprocess, "run") as active, self.assertLogs(level="ERROR"):
            with self.assertRaisesRegex(ValueError, "No T2 frame"):
                t2_ci.start_simulator("test", "label", "image", "libero", 1)
            active.assert_not_called()
            call.return_value = b"T2_OK renderer=npu_tex rgb_png_bytes=52"
            active.side_effect = subprocess.CalledProcessError(3, "systemctl")
            with self.assertRaises(subprocess.CalledProcessError):
                t2_ci.start_simulator("test", "label", "image", "libero", 1)
            active.side_effect = None
            self.assertEqual(t2_ci.start_simulator("test", "label", "image", "libero", 1),
                             ("sim", Path("/run/test/episode"), call.return_value))

    def test_cleanup_attempts_both_containers_and_the_transient_unit(self):
        with patch.object(t2_ci.worker, "cleanup", side_effect=[OSError("docker"), None]) as clean, \
                patch.object(subprocess, "run") as system:
            system.return_value.returncode = 0
            with self.assertRaises(OSError):
                t2_ci.cleanup("test", "label")
            self.assertEqual([entry.args[0] for entry in clean.call_args_list], ["test", "test-sim"])
            self.assertEqual(system.call_args.args[0][-2:], ["stop", "test-t2.service"])

    def test_catalog_labels_still_cover_the_original_eighteen_v2_selectors(self):
        src = Path(__file__).resolve().parents[1] / "src/steward"
        pins = json.loads((src / "benchmark_downloads.json").read_bytes())
        labels = json.loads((src / "world/scene_taxonomy.json").read_bytes())
        published = json.loads((src / "benchmark-splits.v2.1.json").read_bytes())
        self.assertEqual(pins["splitV2"], cases.REVISION)
        self.assertEqual(pins["split"], cases.LABEL_REVISION)
        cases.validate_coverage(labels)
        self.assertEqual(optional.TOTAL, 18)
        for group, tasks in cases.CASES.items():
            for index in tasks:
                self.assertEqual(published["benchmarks"][group]["validation"][index], cases.selector(group, index))
        with self.assertRaises(ValueError):
            cases.validate_coverage({**labels, "revision": "unreviewed"})
