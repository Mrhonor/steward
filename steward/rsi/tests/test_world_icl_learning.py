"""Exercise World-ICL rehearsal with scored directories and local controller doubles."""

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from helpers import config
from steward_rsi import __main__ as cli, bench_runner
from steward_rsi.config import ConfigError
from steward_rsi.world_icl import store
from steward_rsi.world_icl.diagnosis import analyze_round
from steward_rsi.world_icl.inference import InferenceMemory
from steward_rsi.world_icl.rehearse import run_world_rehearsal
from steward_rsi.world_icl.reflect import propose_revisions

TASK = "pick the cup and place it inside the basket"
LEARN = {"enabled": True, "learn": True, "max_rehearsal_tries": 1}


def _cfg(root, settings=LEARN):
    return config({
        "paths": {"output_dir": str(root / "out")},
        "world_icl": settings, "task": {"backend": "benchmark"}, "gate": {"holdout_seeds": [99]},
        "benchmark": {"jobs": [{"benchmark": "metaworld", "task": TASK, "seeds": [1, 2, 3, 99],
                                 "command": "unused"}]},
    }, root / "rsi.toml")


def _episode(seed, success):
    return {"run": f"ep{seed}", "benchmark": "metaworld", "task": TASK, "seed": seed, "renderer": "native",
            "valid": True, "officialComparable": True, "success": success, "steps": 15,
            "stage": "done" if success else "empty grasp"}


def _score(root, episodes):
    (root / "score").mkdir(parents=True, exist_ok=True)
    (root / "score" / "score.json").write_text(json.dumps({"episodes": episodes}), encoding="utf-8")


@pytest.fixture
def baseline(tmp_path):
    path = tmp_path / "baseline"
    _score(path, [_episode(n, n == 3) for n in (1, 2, 3, 99)])
    # Reading holdout metadata before filtering would fail.
    (path / "ep99").mkdir()
    (path / "ep99" / "episode.json").write_text("broken", encoding="utf-8")
    return path


def _replay(cfg, path, fault=None):
    assert not cfg.world_icl.learn
    assert cfg.world_icl.enabled
    assert [j.seeds for j in cfg.task.jobs] == [[1, 2, 3]]
    memory = InferenceMemory.load(cfg)
    episodes = [_episode(n, True) for n in (1, 2, 3)]
    for ep in episodes:
        folder = path / ep["run"]
        folder.mkdir()
        if fault != "no_guidance":
            memory.select("metaworld", TASK).save(folder, via_bridge=True)
    if fault == "regression":
        episodes[-1]["success"] = False
    if fault == "missing":
        episodes.pop()
    if fault == "invalid":
        episodes[0]["valid"] = False
    if fault == "comparable":
        episodes[0]["officialComparable"] = False
    if fault == "no_gain":
        episodes[0]["success"] = episodes[1]["success"] = False
    _score(path, episodes)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("settings", [{}, {"enabled": False, "learn": True}, {"enabled": True}])
def test_learning_requires_both_switches(tmp_path, baseline, settings):
    cfg = _cfg(tmp_path, settings)
    with pytest.raises(ConfigError, match="learn"):
        run_world_rehearsal(cfg, baseline, _replay)
    assert not (baseline / "wicl_rehearsal").exists()
    assert not cfg.output_dir.exists()


@pytest.mark.parametrize("fault", ["regression", "missing", "invalid", "comparable", "no_gain", "no_guidance"])
def test_rejected_candidate_leaves_baseline_untouched(tmp_path, baseline, fault):
    cfg = _cfg(tmp_path)
    report = _read(run_world_rehearsal(cfg, baseline, lambda c, p: _replay(c, p, fault)))
    assert report["diagnosis"]["excludedHoldout"] == 1
    assert report["tries"][0]["changedIds"]
    assert "diagnosis" in report["tries"][0]
    assert not report["committed"]
    assert store.latest(cfg) == 0
    assert not cfg.output_dir.exists()


def test_verified_pair_is_reused_and_can_be_restored(tmp_path, baseline, monkeypatch):
    cfg = _cfg(tmp_path)
    original = InferenceMemory.load(cfg)
    report = _read(run_world_rehearsal(cfg, baseline, _replay))
    assert report["committed"], report["tries"][0]["reason"]
    assert report["revision"] == 1
    current = InferenceMemory.load(cfg)
    assert current != original
    assert InferenceMemory.load(_cfg(tmp_path, {"enabled": True})) == original
    monkeypatch.setattr(cli, "_cfg", lambda _: cfg)
    assert cli.main(["restore-world-icl", "0"]) == 0
    assert store.latest(cfg) == 2
    assert InferenceMemory.load(cfg) == original
    assert InferenceMemory.revision(cfg, 1) == current
    with pytest.raises(ConfigError, match="changed"):
        store.publish(cfg, current, 1, {})
    assert store.latest(cfg) == 2


def test_offline_cli_replays_only_dev_jobs_through_benchmark_scorer(tmp_path, baseline, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(cli, "_cfg", lambda _: cfg)
    monkeypatch.setattr(cli, "_advisor", lambda _: pytest.fail("advisor called"))
    launched = []

    def launch(cmd, *, env, **kwargs):
        seed = int(env["STEWARD_RSI_SEED"])
        launched.append(seed)
        out = Path(env["STEWARD_RSI_OUT"])
        assert Path(env["STEWARD_RSI_WORLD_ICL_CONTEXT"]) == out / "wicl_guidance.json"
        (out / "eval.json").write_text(json.dumps({"success": True, "steps": 6}), encoding="utf-8")
        return SimpleNamespace(pid=123, poll=lambda: 0)

    monkeypatch.setattr(bench_runner.subprocess, "Popen", launch)
    assert cli.main(["rehearse", str(baseline), "--offline"]) == 0
    assert sorted(launched) == [1, 2, 3]
    assert store.latest(cfg) == 1
    assert _read(cfg.output_dir / "wicl/versions/1/evidence.json")["previous"] == 0


@pytest.mark.parametrize("learn,flags,expected", [
    (False, [], []), (True, ["--no-rehearse"], []), (True, ["--no-review"], []),
    (True, ["--dry-run"], []), (True, [], ["round1"]),
])
def test_only_enabled_complete_rounds_trigger_learning(tmp_path, monkeypatch, learn, flags, expected):
    cfg = _cfg(tmp_path, {**LEARN, "learn": learn})
    called = []
    monkeypatch.setattr(cli, "_cfg", lambda _: cfg)
    monkeypatch.setattr(cli, "_run_round_episodes", lambda c, d, dry_run: dry_run)
    monkeypatch.setattr(cli, "_score", lambda *args: None)
    monkeypatch.setattr(cli, "_review", lambda *args: None)
    monkeypatch.setattr(cli, "_rehearse", lambda c, d, offline: called.append(d.name))
    assert cli.main(["round", "--name", "round1", *flags]) == 0
    assert called == expected


def test_skips_learning_without_passing_controls(tmp_path, baseline):
    cfg = _cfg(tmp_path)
    _score(baseline, [_episode(1, False), _episode(99, True)])
    report = _read(run_world_rehearsal(cfg, baseline, _replay))
    assert report["tries"] == []
    assert not report["committed"]


@pytest.mark.parametrize("bad", [{"seed": None}, {"seed": True}, {"success": "false"}, {"run": "../other"}])
def test_untrusted_scores_stop_before_rehearsal(tmp_path, baseline, bad):
    _score(baseline, [{**_episode(1, False), **bad}, _episode(3, True)])
    with pytest.raises(ConfigError):
        run_world_rehearsal(_cfg(tmp_path), baseline, _replay)


def test_ambiguous_jobs_and_duplicate_scores_do_not_start_replays(tmp_path, baseline):
    cfg = _cfg(tmp_path)
    cfg.task.jobs *= 2
    with pytest.raises(ConfigError, match="exactly one"):
        run_world_rehearsal(cfg, baseline, _replay)
    _score(baseline, [_episode(1, False), _episode(1, True)])
    with pytest.raises(ConfigError, match="Duplicate"):
        run_world_rehearsal(cfg, baseline, _replay)


def test_staging_failure_keeps_published_memory(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    current = InferenceMemory.load(cfg)
    store.publish(cfg, current, 0, {})

    def interrupt(pair, folder):
        (folder / "playbook.json").write_text("{}", encoding="utf-8")
        raise OSError("interrupted")

    monkeypatch.setattr(store, "write_pair", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        store.publish(cfg, current, 1, {})
    assert store.latest(cfg) == 1
    assert InferenceMemory.load(cfg) == current


def test_advisor_reviews_anonymized_clusters_and_rejects_boolean_indices(tmp_path, baseline):
    cfg = _cfg(tmp_path)
    diag = analyze_round(baseline, exclude_seeds={99})
    calls = []

    def complete(system, prompt):
        assert TASK not in prompt and "ep99" not in prompt and "metaworld" not in prompt
        calls.append(system)
        row = {"scope": "GLOBAL", "kind": "rule", "when": "External suggestion",
               "do": "Observe nearby objects before alignment.", "check": "Confirm the target."}
        answer = {"proposals": [row]} if len(calls) == 1 else {"approved": [False]}
        return SimpleNamespace(text=json.dumps(answer))

    proposals = propose_revisions(diag, InferenceMemory.load(cfg).playbook, provider=SimpleNamespace(complete=complete))
    assert len(calls) == 2
    assert proposals.source == "deterministic_fallback"
    assert all(p.when != "External suggestion" for p in proposals.accepted)


@pytest.mark.parametrize("key,value", [("max_rehearsal_tries", 0), ("max_rehearsal_episodes", False),
                                       ("max_rehearsal_anchors", -1), ("learn", "yes")])
def test_validate_limits_before_running_jobs(tmp_path, key, value):
    with pytest.raises(ConfigError, match=key):
        _cfg(tmp_path, {**LEARN, key: value})


def test_assembly_replay_uses_configured_seeds_and_separate_candidate(tmp_path, baseline):
    cfg = _cfg(tmp_path)
    cfg.task = dataclasses.replace(cfg.task, backend="toy_assembly", jobs=[], seeds=[1, 2, 3, 99])
    rows = [{"run": f"ep{n}", "seed": n, "task": cfg.task.name, "valid": True, "complete": n == 3,
             "counts": {"placed": 0, "total": 4}, "steps": 6} for n in cfg.task.seeds]
    _score(baseline, rows)
    called = []

    def replay(subset, trial):
        called.append(subset.task.seeds)
        assert subset.world_icl.playbook_path.parent == trial
        _score(trial, rows[:3])

    report = _read(run_world_rehearsal(cfg, baseline, replay))
    assert called == [[1, 2, 3]]
    assert not report["committed"]
    assert cfg.task.seeds == [1, 2, 3, 99]


def test_trace_only_attributes_ids_supplied_to_the_episode(tmp_path, baseline):
    folder = baseline / "ep1"
    folder.mkdir()
    row = {"world_icl_ids": ["G-01"], "assistant_message": {"role": "assistant", "content": "[G-01] [G-02]"}}
    (folder / "trace.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    diag = analyze_round(baseline, exclude_seeds={99}, valid_playbook_ids={"G-01", "G-02"})
    assert diag.episodes[0].cited_ids == ["G-01"]
    assert diag.groups[0].passed == 1 and diag.groups[0].failed == 2


def test_holdout_metadata_mismatch_cannot_be_used_as_dev(tmp_path, baseline):
    folder = baseline / "ep1"
    folder.mkdir()
    (folder / "episode.json").write_text('{"seed":99}', encoding="utf-8")
    with pytest.raises(ConfigError, match="mismatch"):
        run_world_rehearsal(_cfg(tmp_path), baseline, _replay)


def test_disabled_cli_does_not_resolve_advisor_or_create_memory(tmp_path, baseline, monkeypatch):
    cfg = _cfg(tmp_path, {"enabled": True})
    monkeypatch.setattr(cli, "_cfg", lambda _: cfg)
    monkeypatch.setattr(cli, "_advisor", lambda _: pytest.fail("advisor called"))
    assert cli.main(["rehearse", str(baseline)]) == 1
    assert cli.main(["restore-world-icl", "0"]) == 1
    assert not cfg.output_dir.exists()


def test_unreadable_revision_does_not_replace_working_pair(tmp_path, baseline, monkeypatch):
    cfg = _cfg(tmp_path)
    run_world_rehearsal(cfg, baseline, _replay)
    current = InferenceMemory.load(cfg)
    monkeypatch.setattr(cli, "_cfg", lambda _: cfg)
    assert cli.main(["restore-world-icl", "100"]) == 1
    assert store.latest(cfg) == 1 and InferenceMemory.load(cfg) == current


def test_approved_advisor_rule_cannot_overwrite_an_existing_id(tmp_path, baseline):
    cfg = _cfg(tmp_path)
    memory = InferenceMemory.load(cfg)
    diag = analyze_round(baseline, exclude_seeds={99})
    old = memory.playbook.entries[0].id
    answers = iter([{"proposals": [
        {"id": old, "scope": "GLOBAL", "kind": "rule", "when": "The grasp slips during lift",
         "do": "Lower the wrist before opening the fingers.", "check": "Check jaw contact after lowering."},
    ]}, {"approved": [0]}])
    provider = SimpleNamespace(complete=lambda *_: SimpleNamespace(text=json.dumps(next(answers))))
    batch = propose_revisions(diag, memory.playbook, provider=provider)
    assert batch.source == "llm_reflector_reviewer"
    assert len(batch.accepted) == 1 and batch.accepted[0].id != old
