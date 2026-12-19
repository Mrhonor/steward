"""Rehearse proposed changes on failed Dev episodes and previously passing controls."""

from __future__ import annotations

import dataclasses
import json
import tempfile
from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path

from ..config import Config, ConfigError
from ..providers import Provider
from . import store
from .diagnosis import EpisodeDiagnosis, RoundDiagnosis, analyze_round
from .inference import InferenceMemory
from .library import classify_operator_family
from .linter import task_denylist
from .reflect import propose_revisions, synthesize_zero_demo_card_updates
from .schema import SCOPE_GLOBAL


def _sample(episodes: list[EpisodeDiagnosis], limit: int, *, anchors: bool) -> list[EpisodeDiagnosis]:
    """Rotate among benchmark/task pairs for controls and failure families for attempts."""
    groups = defaultdict(deque)
    for ep in sorted(episodes, key=lambda e: e.key):
        group = ((ep.benchmark, ep.task) if anchors else
                 (classify_operator_family(ep.instruction_text, ep.scopes), ep.failure_mode))
        groups[group].append(ep)
    queues = deque(sorted(groups.values(), key=len, reverse=True))
    selected = []
    while queues and len(selected) < limit:
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    return selected


def _subset(cfg: Config, selected: list[EpisodeDiagnosis]) -> Config:
    """Restrict the existing runner to the exact scored job, renderer and seed combinations."""
    if any(e.seed in cfg.gate.holdout_seeds for e in selected):
        raise ConfigError("Holdout seed in World-ICL rehearsal")
    if cfg.task.backend == "toy_assembly":
        if any(e.benchmark != "toy_assembly" or e.task != cfg.task.name or e.renderer != "native"
               or e.seed not in cfg.task.seeds for e in selected):
            raise ConfigError("Scored assembly episodes do not match the configured task and seeds")
        task = dataclasses.replace(cfg.task, seeds=[e.seed for e in selected])
    else:
        wanted = defaultdict(list)
        for e in selected:
            matches = [index for index, job in enumerate(cfg.task.jobs)
                       if (job.benchmark, job.task, job.renderer) == (e.benchmark, e.task, e.renderer)
                       and e.seed in job.seeds]
            if len(matches) != 1:
                raise ConfigError(f"Expected exactly one configured job matching {e.key}")
            wanted[matches[0]].append(e.seed)
        jobs = [dataclasses.replace(cfg.task.jobs[i], seeds=seeds) for i, seeds in wanted.items()]
        task = dataclasses.replace(cfg.task, jobs=jobs)
    return dataclasses.replace(cfg, task=task)


def _diagnose(cfg: Config, directory: Path, memory: InferenceMemory) -> RoundDiagnosis:
    ids = set(memory.playbook.by_id()) | set(memory.library.by_id())
    diagnosis = analyze_round(directory, exclude_seeds=cfg.gate.holdout_seeds, valid_playbook_ids=ids)
    if len({ep.key for ep in diagnosis.episodes}) != len(diagnosis.episodes):
        raise ConfigError(f"Duplicate scored episode in {directory}")
    return diagnosis


def _proposal(cfg: Config, base: InferenceMemory, diagnosis: RoundDiagnosis, provider: Provider | None,
              index: int, prior: list[str]) -> tuple[InferenceMemory, dict]:
    rules, cards = base.playbook.clone(), base.library.clone()
    denied = task_denylist(cfg.task.jobs)
    batch = propose_revisions(diagnosis, rules, provider=provider, round_index=index,
                              task_re=denied, rejected_prior=prior)
    for entry in batch.accepted:
        rules.upsert(entry)
    signatures = []
    updates = synthesize_zero_demo_card_updates(
        diagnosis, [c for c in cards.cards if c.source != "s1_replay"], max_updates=batch.edit_budget,
        task_re=denied, rejected_prior=prior, out_signatures=signatures, allow_stage_edits=True,
    )
    for card, _ in updates:
        cards.upsert(card)
    prior.extend(signatures)
    for row in batch.accepted:
        for evidence in row.evidence:
            if evidence.startswith("diag:"):
                mode = evidence.split(":", 1)[1].split("(", 1)[0]
                prior.append(f"{mode}:{row.scope}:{row.kind}")
    changed = [row.id for row in batch.accepted] + [card.card_id for card, _ in updates]
    if batch.accepted:
        rules.version += 1
    if updates:
        cards.version += 1
    return InferenceMemory(rules, cards), {
        "proposals": batch.to_dict(), "changedIds": changed,
        "globalEdit": any(row.scope == SCOPE_GLOBAL for row in batch.accepted),
    }


def _verify(selected: list[EpisodeDiagnosis], replay: RoundDiagnosis, directory: Path, attempt: dict) -> bool:
    """Count improvements only on matching trials that received a revised rule or card."""
    by_key = {ep.key: ep for ep in replay.episodes}
    if set(by_key) != {ep.key for ep in selected} or replay.total_episodes != len(selected):
        attempt["reason"] = "missing, invalid or unexpected replay results"
        return False
    improved, regressed = [], []
    for ep in selected:
        rerun = by_key[ep.key]
        if ep.official_comparable != rerun.official_comparable:
            attempt["reason"] = "inconsistent official comparability"
            return False
        if ep.success and not rerun.success:
            regressed.append(ep.key)
        if not ep.success and rerun.success:
            guidance = directory / rerun.run / "wicl_guidance.json"
            if guidance.is_file():
                supplied = json.loads(guidance.read_text(encoding="utf-8"))
                ids = supplied.get("ids") if isinstance(supplied, dict) else None
                if isinstance(ids, list) and any(item in attempt["changedIds"] for item in ids):
                    improved.append(ep.key)
    required = min(2, sum(not e.success for e in selected)) if attempt["globalEdit"] else 1
    attempt.update(improved=improved, regressions=regressed, requiredImprovements=required)
    if regressed:
        attempt["reason"] = "previously passing control failed"
    elif len(improved) < required:
        attempt["reason"] = "insufficient improvements with revised guidance"
    else:
        attempt["reason"] = "verified improvements with no control regressions"
        return True
    return False


def run_world_rehearsal(cfg: Config, baseline: Path, execute: Callable[[Config, Path], None],
                        *, provider: Provider | None = None) -> Path:
    """Publish only the exact pair replayed by the normal RSI runner and scorer."""
    previous = store.latest(cfg)
    base = InferenceMemory.revision(cfg, previous)
    diagnosis = _diagnose(cfg, baseline, base)
    settings = cfg.world_icl
    failing = _sample(diagnosis.failing_episodes, settings.max_rehearsal_episodes, anchors=False)
    anchors = _sample(diagnosis.passing_episodes, settings.max_rehearsal_anchors, anchors=True)
    root = baseline / "wicl_rehearsal"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=root, prefix="run-"))
    report_path = directory / "wicl_rehearsal_report.json"
    attempts = []
    report = {"method": "wicl", "previous": previous, "revision": previous, "committed": False,
              "diagnosis": diagnosis.to_dict(), "tries": attempts}

    def save() -> Path:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return report_path

    if not failing or not anchors:
        report["reason"] = "need both failing and passing Dev episodes"
        return save()
    selected = failing + anchors
    subset = _subset(cfg, selected)
    prior = []
    for index in range(settings.max_rehearsal_tries):
        trial = directory / f"try_{index + 1:02d}"
        trial.mkdir()
        candidate, attempt = _proposal(cfg, base, diagnosis, provider, index, prior)
        attempts.append(attempt)
        attempt["selected"] = [e.key for e in selected]
        if not attempt["changedIds"]:
            attempt["reason"] = "no valid candidate edits"
            break
        store.write_pair(candidate, trial)
        inputs = dataclasses.replace(settings, learn=False, playbook_path=trial / "playbook.json",
                                     library_path=trial / "library.json")
        # Validate against all configured tasks, including those outside the replay sample.
        pinned = dataclasses.replace(cfg, world_icl=inputs)
        verified = InferenceMemory.load(pinned)
        if verified is None:
            raise ConfigError("World-ICL disabled during rehearsal")
        save()
        execute(dataclasses.replace(subset, world_icl=inputs), trial)
        replay = _diagnose(cfg, trial, verified)
        attempt["diagnosis"] = replay.to_dict()
        if _verify(selected, replay, trial, attempt):
            revision = store.publish(cfg, verified, previous, {"report": str(report_path), "try": index + 1,
                                                              "improved": attempt["improved"]})
            report.update(committed=True, revision=revision)
            break
        if "regressions" not in attempt or not replay.failing_episodes:
            break
        diagnosis = replay
    return save()
