"""Immutable pairs of playbooks and workflow cards, scoped to one RSI output directory."""

from __future__ import annotations

import dataclasses
import json
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import Config, ConfigError

if TYPE_CHECKING:
    from .inference import InferenceMemory


def require_learning(cfg: Config) -> None:
    if not cfg.world_icl.enabled or not cfg.world_icl.learn:
        raise ConfigError("Set both enabled = true and learn = true in [world_icl] to update memory")


def _root(cfg: Config) -> Path:
    return cfg.output_dir / "wicl" / "versions"


def latest(cfg: Config) -> int:
    require_learning(cfg)
    root = _root(cfg)
    if not root.exists():
        return 0
    return max((int(p.name) for p in root.iterdir() if p.name.isdecimal()), default=0)


def read_config(cfg: Config, revision: int) -> Config:
    """Pin inference to a complete published pair, or the configured inputs at revision zero."""
    require_learning(cfg)
    if revision < 0:
        raise ConfigError("World-ICL revision must be nonnegative")
    settings = dataclasses.replace(cfg.world_icl, learn=False)
    if revision:
        directory = _root(cfg) / str(revision)
        settings = dataclasses.replace(settings, playbook_path=directory / "playbook.json",
                                       library_path=directory / "library.json")
    return dataclasses.replace(cfg, world_icl=settings)


def write_pair(memory: InferenceMemory, directory: Path) -> None:
    for name, value in (("playbook", memory.playbook), ("library", memory.library)):
        (directory / f"{name}.json").write_text(
            json.dumps(value.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )


def publish(cfg: Config, memory: InferenceMemory, previous: int, evidence: dict) -> int:
    """Readers see a complete pair. Concurrent publishers contend for the same nonempty directory."""
    require_learning(cfg)
    root = _root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    revision = previous + 1
    with tempfile.TemporaryDirectory(dir=root, prefix=".candidate-") as temp:
        staged = Path(temp) / "pair"
        staged.mkdir()
        write_pair(memory, staged)
        (staged / "evidence.json").write_text(
            json.dumps({"previous": previous, **evidence}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if latest(cfg) != previous:
            raise ConfigError("World-ICL changed during rehearsal. Score a new baseline before retrying.")
        try:
            staged.rename(root / str(revision))
        except OSError as exc:
            raise ConfigError(f"Cannot publish World-ICL revision {revision}: {exc}") from exc
    return revision
