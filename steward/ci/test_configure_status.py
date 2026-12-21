"""Exercise both CI installations without host credentials, GitHub access or systemd."""

from contextlib import ExitStack
import importlib
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, Mock, patch

import configure_status


def instance(name):
    """Read the startup configuration without replacing other tests' jobs module."""
    with patch.dict(os.environ), patch.dict(sys.modules):
        if name is None:
            os.environ.pop("STEWARD_CI_INSTANCE", None)
        else:
            os.environ["STEWARD_CI_INSTANCE"] = name
        sys.modules.pop("jobs", None)
        return importlib.import_module("jobs")


class InstanceTests(unittest.TestCase):
    def test_default_and_explicit_instances_have_separate_destinations(self):
        for name, repo, repo_id, suffix in (
            (None, "hengliao1972/steward", 1433784089, "ci"),
            ("upstream", "hengliao1972/steward", 1433784089, "ci"),
            ("mrhonor", "Mrhonor/steward", 1452317890, "ci-mrhonor"),
        ):
            with self.subTest(instance=name):
                config = instance(name)
                self.assertEqual((config.REPO, config.REPOSITORY_ID), (repo, repo_id))
                self.assertEqual(config.SERVICE, "steward-" + suffix)
                self.assertEqual(config.ROOT, Path("/var/lib") / config.SERVICE)
                self.assertEqual(config.PUBLIC_BASE, f"https://linxlab-research.com/steward_data/{suffix}/")

    def test_unknown_instance_never_falls_back_to_upstream(self):
        for name in ("", "other", "../upstream"):
            with self.subTest(instance=name), self.assertRaisesRegex(ValueError, "STEWARD_CI_INSTANCE"):
                instance(name)


class ConfigureAppTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        mount = stack.enter_context
        base = Path(mount(TemporaryDirectory()))
        self.config = instance("mrhonor")
        self.root = base / self.config.SERVICE
        self.root.mkdir()
        self.installed = self.root / "github-installation-id"
        self.installed.write_text("41")
        for name in ("github-client-id", "github-app-key.pem", "webhook-secret"):
            (self.root / name).write_text("x" * 32)
        self.app = Mock()
        self.app.lookup_installation.return_value = 42
        mount(patch.dict(sys.modules, github_app=self.app))
        mount(patch.object(configure_status, "jobs", self.config))
        mount(patch.object(configure_status, "Path", lambda p: base if p == "/etc" else Path(p)))
        mount(patch.object(sys, "argv", ["configure_status.py", "--github-app"]))
        mount(patch("builtins.print"))
        self.restart = mount(patch.object(configure_status.subprocess, "run"))
        self.mode = mount(patch.object(os, "fchmod", create=True))
        self.info = SimpleNamespace(st_uid=0, st_mode=stat.S_IFREG | 0o600)
        mount(patch.object(Path, "lstat", return_value=self.info))
        # Copy only the test fixtures on platforms that restrict creating symlinks.
        mount(patch.object(Path, "symlink_to", lambda dst, src: dst.write_bytes(src.read_bytes())))

    def test_activate_only_after_verifying_the_staged_installation(self):
        def verify():
            staged, repo, repo_id = self.app.GitHubApp.call_args.args
            self.assertEqual((repo, repo_id), (self.config.REPO, self.config.REPOSITORY_ID))
            self.assertEqual((staged / "github-installation-id").read_text(), "42")
            self.assertEqual(self.installed.read_text(), "41")
            self.restart.assert_not_called()
            return "mock-token"

        self.app.GitHubApp.return_value.token.side_effect = verify
        configure_status.main()
        self.app.lookup_installation.assert_called_once_with(self.root, self.config.REPO)
        self.app.GitHubApp.return_value.token.assert_called_once_with()
        self.mode.assert_called_once_with(ANY, 0o600)
        self.assertEqual(self.installed.read_text(), "42")
        self.restart.assert_called_once_with(["systemctl", "restart", "steward-ci-mrhonor-api.service",
                                              "steward-ci-mrhonor-report.service"], check=True)

    def test_failed_grant_keeps_existing_installation_and_services(self):
        self.app.GitHubApp.return_value.token.side_effect = RuntimeError("denied")
        with self.assertRaisesRegex(RuntimeError, "denied"):
            configure_status.main()
        self.assertEqual(self.installed.read_text(), "41")
        self.restart.assert_not_called()

    def test_unsafe_inputs_are_rejected_before_lookup(self):
        for uid, mode in ((1, stat.S_IFREG | 0o600), (0, stat.S_IFREG | 0o640), (0, stat.S_IFLNK | 0o600)):
            self.info.st_uid, self.info.st_mode = uid, mode
            with self.subTest(uid=uid, mode=mode), self.assertRaisesRegex(SystemExit, "root-only"):
                configure_status.main()
        self.info.st_mode = stat.S_IFREG | 0o600
        (self.root / "webhook-secret").write_text("x" * 31 + "\n")
        with self.assertRaisesRegex(SystemExit, "32 bytes"):
            configure_status.main()
        self.app.lookup_installation.assert_not_called()
        self.restart.assert_not_called()
        self.assertEqual(self.installed.read_text(), "41")


if __name__ == "__main__":
    unittest.main()
