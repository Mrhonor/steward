from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from steward.assembly_profile import enabled
from steward.authoring.service import AuthoringService, build_default_kitchen


TESTS_DIR = Path(__file__).resolve().parent
ASSEMBLY_TESTS = frozenset(json.loads((TESTS_DIR / "assembly_profile_tests.json").read_text(encoding="utf-8")))
CORE_TESTS = json.loads((TESTS_DIR / "core_tests.json").read_text(encoding="utf-8"))


def pytest_addoption(parser):
    parser.addoption("--steward-suite", choices=("core", "toy", "extensions"),
                     help="select a Steward CI test suite")
    group = parser.getgroup("Steward localization")
    group.addoption("--localization-experiment", action="store_true", help="enable odometry drift and localization feedback")
    group.addoption("--odom-drift", action="store_true", help="inject cumulative odometry drift into test worlds")
    group.addoption("--apply-localization", action="store_true", help="apply localization feedback in test Ego runtimes")
    group.addoption("--localization-config", help="TOML used by opted-in localization feedback")
    group.addoption("--localization-mask-source", choices=("simulation", "sam"), default="simulation",
                    help="semantic input for opted-in localization feedback (default: simulation)")


def pytest_configure(config):
    suite = config.getoption("--steward-suite")
    if suite and enabled() != (suite == "toy"):
        profile = "toy" if suite == "toy" else "off"
        raise pytest.UsageError(f"--steward-suite={suite} requires STEWARD_ASSEMBLY_PROFILE={profile}")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    suite = config.getoption("--steward-suite")
    if suite is None:
        return
    selected, deselected = [], []
    remaining_core = {
        (file, case)
        for file, cases in CORE_TESTS.items() if file.startswith("test_")
        for case in ([None] if cases is None else cases)
    }
    for item in items:
        file = item.path.name
        case = item.nodeid.split("::", 1)[1].split("[", 1)[0]
        cases = CORE_TESTS.get(file, ())
        target = "extensions"
        if item.get_closest_marker("steward_extension") is None:
            if file in ASSEMBLY_TESTS:
                target = "toy"
            elif cases is None or case in cases:
                target = "core"
                remaining_core.discard((file, None if cases is None else case))
        (selected if target == suite else deselected).append(item)
    if suite == "core" and len(config.args) == 1:
        collected_root = (config.invocation_params.dir / config.args[0]).resolve()
        if collected_root == TESTS_DIR and remaining_core:
            missing = sorted(f"{file}::{case}" if case else file for file, case in remaining_core)
            raise pytest.UsageError("Missing Steward core tests: " + ", ".join(missing))
    items[:] = selected
    config.hook.pytest_deselected(items=deselected)


def pytest_sessionfinish(session, exitstatus):
    if exitstatus != pytest.ExitCode.OK or session.config.getoption("--steward-suite") not in ("core", "toy"):
        return
    terminal = session.config.pluginmanager.get_plugin("terminalreporter")
    if any(terminal.stats.get(outcome) for outcome in ("skipped", "xfailed", "xpassed")):
        terminal.write_line("Every selected Steward core test must pass without skipping or xfail.", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(autouse=True)
def localization_options(request, monkeypatch):
    options = request.config.option
    drift = options.localization_experiment or options.odom_drift
    fused = options.localization_experiment or options.apply_localization
    if not drift and not fused:
        return

    from steward.cli import LOCALIZATION_CONFIG

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from motion_matrix_plugin import install_localization_options

    install_localization_options(
        monkeypatch, drift=True if drift else None,
        localization_config=(options.localization_config or str(LOCALIZATION_CONFIG)) if fused else None,
    )
    if fused and options.localization_mask_source == "simulation":
        from motion_matrix_simulation_masks import install

        install(monkeypatch, lambda fn: fn(), matrix=False)


@pytest.fixture(scope='module', params=[
    'cobot-magic',
    pytest.param('agilex-usd', marks=pytest.mark.skipif(
        os.environ.get('STEWARD_TEST_AGILEX_USD') != '1',
        reason='long-running real-mesh task; set STEWARD_TEST_AGILEX_USD=1')),
])
def piper_body(request):
    """Formal body entry for shared task tests; actual USD assets are explicitly enabled."""
    return request.param


@pytest.fixture(scope="session")
def kitchen_root(tmp_path_factory) -> str:
    root = tmp_path_factory.mktemp("steward")
    build_default_kitchen(AuthoringService(root))
    return str(root)


CAMERA_UP = np.array([-0.5, 0.0, math.sqrt(3.0) / 2.0])
"""The world's up direction in the frame of a camera pitched 30 degrees down (x forward, z up)."""


def _box_depth(shape: tuple[int, int], fovy_deg: float, boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
               ) -> tuple[np.ndarray, np.ndarray]:
    """Depth image of axis-aligned boxes seen by a camera 1.5 m above the origin, looking along
    world +x and pitched 30 degrees down.

    :param boxes: ``(low corner, high corner)`` per box, world metres.
    :returns: ``(depth, owner)``: metres along the camera's forward axis (0 where a ray hits
        nothing) and the index of the box each pixel shows (-1 for none)."""
    h, w = shape
    f = (h / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    vs, us = np.mgrid[0:h, 0:w].astype(np.float64)
    rays = np.stack([np.ones((h, w)), -(us - (w - 1) / 2.0) / f, -(vs - (h - 1) / 2.0) / f], axis=-1)
    forward, left = np.array([math.sqrt(3.0) / 2.0, 0.0, -0.5]), np.array([0.0, 1.0, 0.0])
    world = rays[..., :1] * forward + rays[..., 1:2] * left + rays[..., 2:] * np.cross(forward, left)
    origin = np.array([0.0, 0.0, 1.5])
    depth, owner = np.full((h, w), np.inf), np.full((h, w), -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for n, (low, high) in enumerate(boxes):
            a = (np.asarray(low) - origin) / world
            b = (np.asarray(high) - origin) / world
            enter, leave = np.minimum(a, b).max(axis=-1), np.maximum(a, b).min(axis=-1)
            hit = (leave >= enter) & (enter > 0) & (enter < depth)
            depth[hit], owner[hit] = enter[hit], n
    return np.where(owner >= 0, depth, 0.0).astype(np.float32), owner


@pytest.fixture
def box_depth():
    """:func:`_box_depth`, with :data:`CAMERA_UP` as the camera's up direction for it."""
    return _box_depth


@pytest.fixture
def kitchen_scene(kitchen_root) -> dict:
    return AuthoringService(kitchen_root).load_scenario("phase0-kitchen")["sceneState"]


def pytest_ignore_collect(collection_path, config):
    """Collect assembly extension tests only with their process profile enabled.

    Suite-specific module selection prevents unrelated test imports during collection.
    """
    name = collection_path.name
    if collection_path.match("test_*.py"):
        suite = config.getoption("--steward-suite")
        if suite == "core" and name not in CORE_TESTS:
            return True
        if suite == "toy" and name not in ASSEMBLY_TESTS:
            return True
    return True if name in ASSEMBLY_TESTS and not enabled() else None
