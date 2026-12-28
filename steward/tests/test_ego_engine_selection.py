"""Assisted benchmark engines must reach the matching implementation through the real CLI."""

from unittest.mock import patch

import pytest

from steward.cli import _start_ego


@pytest.mark.parametrize(("name", "runtime"), [
    ("universal_plus", "steward.ego.universal_plus.UniversalPlusRuntime"),
    ("universal_lite", "steward.ego.universal_lite.UniversalLiteRuntime"),
    ("universal", "steward.ego.universal_runtime.UniversalEgoRuntime"),
])
def test_ego_uses_the_requested_runtime(name, runtime, monkeypatch, tmp_path):
    monkeypatch.setenv("STEWARD_EGO_ENGINE", name)
    with (patch("steward.ego.universal_runtime.DirectRobotLink") as link,
          patch("steward.ego.server.ego_api") as api, patch(runtime) as implementation):
        actual, _ = _start_ego("http://example.invalid", 0, tmp_path, body="libero-mounted-panda")
        assert actual is implementation.return_value
        link.return_value.require_body.assert_called_once_with("libero-mounted-panda")
        actual.start.assert_called_once_with()
        assert api.call_args.args[0] is actual
