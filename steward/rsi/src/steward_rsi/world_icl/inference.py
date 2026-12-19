"""Select immutable prompt guidance and isolate it to the configured RSI episode."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..config import Config, ConfigError
from . import store
from .bootstrap import build_foundation_playbook
from .library import LIBRARY_FORMAT, WorkflowLibrary, build_foundation_library
from .linter import lint_library, lint_playbook, task_denylist
from .schema import PLAYBOOK_FORMAT, Playbook, episode_scopes

# Private runner-to-Ego transport. Only the runner decides whether an episode participates.
_CONTEXT = "STEWARD_RSI_WORLD_ICL_CONTEXT"


@dataclass(frozen=True)
class Guidance:
    text: str
    ids: tuple[str, ...]
    playbook_version: int
    library_version: int

    def bridge_options(self) -> dict:
        return {"system_overlay": self.text, "world_icl_ids": self.ids,
                "world_icl_version": self.playbook_version, "world_icl_library_version": self.library_version}

    def save(self, directory: Path, *, via_bridge: bool) -> Path:
        """Persist exactly the selected text and ids, never the unfiltered library."""
        path = directory / "wicl_guidance.json"
        payload = {"rulesAndCards": self.text, "ids": self.ids, "viaBridge": via_bridge,
                   "playbookVersion": self.playbook_version, "libraryVersion": self.library_version}
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path.resolve()


def set_episode_context(env: dict[str, str], path: Path | None) -> None:
    """Discard a stale inherited context even if it arrived through a job override."""
    if path is None:
        env.pop(_CONTEXT, None)
    else:
        env[_CONTEXT] = str(path)


def _read(path: Path, expected_format: str, field: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != expected_format or not isinstance(data.get(field), list):
        raise ConfigError(f"{path} must be a {expected_format} file with a {field} list")
    return data


@dataclass(frozen=True)
class InferenceMemory:
    playbook: Playbook
    library: WorkflowLibrary

    @classmethod
    def load(cls, cfg: Config) -> InferenceMemory | None:
        settings = cfg.world_icl
        if not settings.enabled:
            return None
        if settings.learn:
            settings = store.read_config(cfg, store.latest(cfg)).world_icl
        try:
            rules = (Playbook.from_dict(_read(settings.playbook_path, PLAYBOOK_FORMAT, "entries"))
                     if settings.playbook_path else build_foundation_playbook())
            cards = (WorkflowLibrary.from_dict(_read(settings.library_path, LIBRARY_FORMAT, "cards"))
                     if settings.library_path else build_foundation_library())
            denied = task_denylist(cfg.task.jobs)
            errors = lint_playbook(rules, task_re=denied) + lint_library(cards, task_re=denied)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            raise ConfigError(f"Cannot load [world_icl] memory: {error}") from error
        if errors:
            raise ConfigError(f"Invalid [world_icl] memory: {errors[0]}")
        return cls(rules, cards)

    @classmethod
    def revision(cls, cfg: Config, revision: int) -> InferenceMemory:
        memory = cls.load(store.read_config(cfg, revision))
        if memory is None:
            raise ConfigError("World-ICL is disabled")
        return memory

    def select(self, benchmark: str, instruction: str) -> Guidance:
        """Match general skills and relations without reading scores, commands or simulator state."""
        scopes = episode_scopes(benchmark, instruction)
        rules, rule_ids = self.playbook.render_context(scopes)
        cards, card_ids = self.library.render_context(instruction, scopes, exclude_sources=("s1_replay",))
        return Guidance("\n\n".join(block for block in (rules, cards) if block),
                        tuple(rule_ids + card_ids), self.playbook.version, self.library.version)
