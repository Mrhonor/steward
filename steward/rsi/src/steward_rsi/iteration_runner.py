"""Run paired jobs using a frozen World and commit-specific Ego runtimes."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

from .candidate import _git
from .collaboration import CollaborationError, read_object


def atomic_json(path: Path, value: dict) -> None:
    """Replace a round checkpoint after its complete JSON has been written."""
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        scratch = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            stream.close()
            scratch.unlink(missing_ok=True)
            raise
    try:
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def run_command(command: list[str], env: dict[str, str], directory: Path, deadline: float,
                *, allow_failure: bool = False) -> int:
    """Bound the caller's command and give Steward time to reap its scene workers."""
    remaining = deadline - time.time()
    if remaining <= 0:
        raise CollaborationError("iteration wall-time budget is exhausted")
    with (directory / "runner.log").open("ab") as log:
        with subprocess.Popen(command, cwd=directory, env=env, stdin=subprocess.DEVNULL,
                              stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name != "nt",
                              creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0) as proc:
            try:
                code = proc.wait(timeout=remaining)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                if proc.poll() is None:
                    try:
                        if os.name == "nt":
                            proc.send_signal(signal.CTRL_BREAK_EVENT)
                        else:
                            os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=30)
                    except (OSError, subprocess.TimeoutExpired):
                        if os.name == "nt":
                            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], timeout=10,
                                           stdout=log, stderr=subprocess.STDOUT, check=False)
                        else:
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        if proc.poll() is None:
                            proc.kill()
                        proc.wait()
                raise
    if code and not allow_failure:
        raise CollaborationError(f"evaluation command exited {code}; see {directory / 'runner.log'}")
    return code


def _extract(revision: str, target: Path, *paths: str) -> None:
    archive = target / "revision.tar"
    _git("archive", "--format=tar", f"--output={archive}", revision, *paths)
    with tarfile.open(archive) as handle:
        handle.extractall(target, filter="data")
    archive.unlink()


class NativeEvaluator:
    """Use a fixed Steward World with fresh local Ego runtimes and versioned Harness builds."""

    def __init__(self, repo: Path, output: Path, profile: Path):
        self.repo = repo
        self.output = output
        self.profile = profile
        self.world = output / "world" / "steward"
        self.env = os.environ.copy()

    def _world_source(self) -> None:
        if self.world.is_dir():
            return
        with tempfile.TemporaryDirectory(dir=self.output, prefix="world-stage-") as directory:
            stage = Path(directory) / "world"
            source = self.repo / "steward"
            shutil.copytree(source / "src", stage / "steward/src", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(source / "config", stage / "steward/config")
            frozen_profile = stage / "profile"
            shutil.copytree(self.profile / "profiles/ego", frozen_profile / "profiles/ego",
                            ignore=shutil.ignore_patterns("node_modules", ".plugin-manager", "*lock.yaml"))
            capabilities = self.profile / "steward-capabilities"
            if capabilities.is_dir():
                shutil.copytree(capabilities, frozen_profile / capabilities.name)
            stage.replace(self.world.parent)

    def _harness(self, commit: str, deadline: float) -> tuple[Path, Path]:
        tree = _git("rev-parse", f"{commit}:steward/dsh").decode().strip()
        target = self.output / "harness" / tree
        if not (target / "ready").is_file():
            # pnpm embeds absolute paths in some launchers. Build into the final directory.
            build = Path(tempfile.mkdtemp(dir=target.parent, prefix=tree[:12] + "-"))
            _extract(commit, build, "steward/dsh")
            workspace = build / "steward/dsh"
            pnpm = shutil.which("pnpm")
            if not pnpm:
                raise CollaborationError("pnpm is required to build the isolated Ego Harness")
            run_command([pnpm, "--dir", str(workspace), "install", "--frozen-lockfile", "--ignore-scripts"],
                        self.env, build, deadline)
            run_command([pnpm, "--dir", str(workspace), "run", "build"], self.env, build, deadline)
            home = build / "profile"
            profile = home / "profiles/ego"
            frozen_profile = self.world.parent / "profile"
            shutil.copytree(frozen_profile / "profiles/ego", profile)
            capabilities = frozen_profile / "steward-capabilities"
            if capabilities.is_dir():
                shutil.copytree(capabilities, home / capabilities.name)
            dependencies = read_object(profile / "package.json")
            for name, address in dependencies.get("dependencies", {}).items():
                bundle = name.removeprefix("@steward/")
                if name.startswith("@steward/") and (workspace / "packages" / bundle).is_dir():
                    dependencies["dependencies"][name] = f"link:{(workspace / 'packages' / bundle).as_posix()}"
                elif isinstance(address, str) and address.startswith(("file:", "link:")):
                    raise CollaborationError(f"cannot reproduce local Ego profile dependency: {name}")
            atomic_json(profile / "package.json", dependencies)
            run_command([pnpm, "--dir", str(profile), "install", "--ignore-scripts"], self.env, build, deadline)
            target.mkdir(exist_ok=True)
            atomic_json(target / "ready", {"build": str(build)})
        build = Path(read_object(target / "ready")["build"])
        launcher = build / "steward/dsh/node_modules/.bin" / ("dsh.CMD" if os.name == "nt" else "dsh")
        if not launcher.is_file():
            raise CollaborationError(f"missing built Ego Harness launcher: {launcher}")
        return build / "profile", launcher

    def __call__(self, request: dict, directory: Path, deadline: float) -> dict:
        from steward.world.chat import load_env_file

        self._world_source()
        (self.output / "harness").mkdir(exist_ok=True)
        (self.output / "runtimes").mkdir(exist_ok=True)
        revision = request["commit"]
        runtime = self.output / "runtimes" / revision
        if not runtime.is_dir():
            with tempfile.TemporaryDirectory(dir=runtime.parent, prefix="extract-") as stage:
                _extract(revision, Path(stage), "steward/src", "steward/config")
                (Path(stage) / "steward").replace(runtime)
        profile, launcher = self._harness(revision, deadline)
        manifest = directory / "manifest.json"
        atomic_json(manifest, {"version": 1, **request["splits"]})
        variants = directory / "variants.json"
        atomic_json(variants, request["variants"])
        env = self.env | load_env_file(self.repo / "steward/.env") | {
            "PYTHONPATH": str(self.world / "src"), "PYTHONSAFEPATH": "1",
            "STEWARD_RSI_EGO_SOURCE": str(runtime / "src"), "STEWARD_RSI_DSH": str(launcher),
            "STEWARD_RSI_VARIANTS": str(variants), "STEWARD_RSI_MEASURE": "1",
        }
        data = directory / "batch"
        args = [sys.executable, "-m", "steward.cli", "--root", str(data), "batch",
                "--manifest", str(manifest), "--splits", *request["splits"],
                "--workers", str(request["workers"]), "--seed", str(request["seed"]),
                "--timeout-s", str(request["timeoutS"]), "--robot-harness", str(profile)]
        code = run_command(args, env, directory, deadline, allow_failure=True)
        summaries = list((data / "batches").glob("*/summary.json"))
        if code not in (0, 1) or len(summaries) != 1:
            raise CollaborationError(f"no complete Steward batch summary; see {directory / 'runner.log'}")
        return read_object(summaries[0]) | {"commit": revision}


class CommandEvaluator:
    """Delegate evaluation and hard isolation to an operator-owned executable."""

    def __init__(self, command: list[str]):
        self.command = command

    def __call__(self, request: dict, directory: Path, deadline: float) -> dict:
        input_path, output_path = directory / "request.json", directory / "summary.json"
        atomic_json(input_path, request)
        run_command([*self.command, str(input_path), str(output_path)], os.environ.copy(), directory, deadline)
        return read_object(output_path)
