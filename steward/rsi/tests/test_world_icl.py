"""Exercise both RSI launch paths, live proxy requests and SFT replay without a provider key."""

import dataclasses
import json
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from helpers import config
from steward_rsi import bench_runner, runner
from steward_rsi.config import ConfigError
from steward_rsi.distill import export_sft, strip_world_icl_messages
from steward_rsi.openai_bridge import OpenAIBridgeServer, apply_system_overlay
from steward_rsi.world_icl.inference import InferenceMemory
from steward_rsi.world_icl.library import extract_relation_operators

CONTEXT = "STEWARD_RSI_WORLD_ICL_CONTEXT"
TASK = "pick the cup and put it inside the basket"


def _config(root, settings):
    return config({
        **({"world_icl": settings} if settings is not None else {}),
        "controller": {"provider": "openai_compat", "base_url": "http://localhost/v1", "model": "test"},
        "machine": {"devices": [0]},
        "task": {"backend": "benchmark"},
        "benchmark": {"jobs": [{"benchmark": "metaworld", "task": TASK, "seeds": [4],
                                 "command": "unused", "env": {CONTEXT: "stale"}}]},
    }, root / "config.toml")


@pytest.mark.parametrize("settings", [None, {"enabled": False, "library_path": "missing.json"}, {"enabled": True}])
def test_one_switch_controls_benchmark_proxy_trace_and_export(tmp_path, monkeypatch, settings):
    cfg = _config(tmp_path, settings)
    enabled = cfg.world_icl.enabled
    assert enabled == bool(settings and settings["enabled"])
    root = tmp_path / "round"
    plans = bench_runner.plan_benchmark(cfg, root)
    monkeypatch.setenv(CONTEXT, "stale")
    messages = [{"role": "system", "content": "base prompt"}, {"role": "user", "content": TASK}]
    received = []

    def transport(method, url, headers, body, timeout):
        received.append(json.loads(body)["messages"])
        choice = {"message": {"role": "assistant", "content": "Retry [G-15] [G-99]"}}
        return 200, "application/json", [json.dumps({"choices": [choice]}).encode()]

    def launch(cmd, *, env, **kwargs):
        assert (CONTEXT in env) == enabled
        if enabled:
            assert Path(env[CONTEXT]).parent == plans[0].dir
            assert json.loads(Path(env[CONTEXT]).read_text(encoding="utf-8"))["viaBridge"]
        url = env["STEWARD_RSI_BRIDGE_URL"] + "/chat/completions"
        request = urllib.request.Request(url, data=json.dumps({"messages": messages}).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=5) as response:
            assert response.status == 200
        return SimpleNamespace(pid=123, poll=lambda: 0)

    monkeypatch.setattr(bench_runner, "OpenAIBridgeServer", lambda cfg: OpenAIBridgeServer(cfg, transport=transport))
    monkeypatch.setattr(bench_runner, "subprocess", SimpleNamespace(Popen=launch, DEVNULL=-1, STDOUT=-2))
    records = bench_runner.execute_benchmark(cfg, plans, root)
    assert len(received) == 1
    ep = plans[0].dir
    assert (ep / "wicl_guidance.json").exists() == enabled
    row = json.loads((ep / "trace.jsonl").read_text(encoding="utf-8"))
    assert row["new_messages"] == received[0]
    if not enabled:
        assert received[0] == messages
        assert "world_icl_ids" not in row and "cited_ids" not in row
        return
    assert row["cited_ids"] == ["G-15"]
    assert any(key.startswith("wicl-") for key in row["world_icl_ids"])
    assert "OPERATING PLAYBOOK" in received[0][0]["content"]
    assert "WORKFLOW LIBRARY" in received[0][0]["content"]
    records[0].update(valid=True, success=True)
    (root / "score.json").write_text(json.dumps({"episodes": records}))
    out = tmp_path / "sft.jsonl"
    export_sft([root], out, strip_world_icl=True)
    sample = json.loads(out.read_text(encoding="utf-8"))
    assert sample["messages"][:-1] == messages
    assert sample["messages"][-1]["content"] == "Retry [G-99]"
    assert sample["meta"]["worldIclStripped"]


@pytest.mark.parametrize("enabled", [False, True])
def test_toy_plan_does_not_inherit_another_episodes_memory(tmp_path, monkeypatch, enabled):
    monkeypatch.setenv(CONTEXT, "stale")
    cfg = config({"world_icl": {"enabled": enabled}, "task": {"seeds": [0]}})
    plan = runner.plan(cfg, tmp_path)[0]
    episode = runner.Episode(cfg, plan, runner.Recorder(tmp_path / "pids.jsonl"), threading.Event())
    assert "guidance" not in plan.to_dict()
    assert (plan.guidance is not None) == enabled
    monkeypatch.setattr(episode, "_build", lambda: False)
    cfg.run.isolate_harness = False
    episode.run()
    assert (CONTEXT in episode.env()) == enabled
    if enabled:
        saved = json.loads(Path(episode.env()[CONTEXT]).read_text(encoding="utf-8"))
        assert not saved["viaBridge"] and "G-15" in saved["ids"]


def test_read_only_memories_and_invalid_inputs(tmp_path):
    with pytest.raises(ConfigError, match="enabled"):
        _config(tmp_path, {"enabled": "false"})
    cfg = _config(tmp_path, {"enabled": True})
    memory = InferenceMemory.load(cfg)
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(memory.playbook.to_dict()))
    original = path.read_bytes()
    cfg.world_icl = dataclasses.replace(cfg.world_icl, playbook_path=path)
    assert InferenceMemory.load(cfg).select("metaworld", TASK) == memory.select("metaworld", TASK)
    assert path.read_bytes() == original
    data = json.loads(original)
    data["entries"][0]["do"] = "Use seed 452."
    path.write_text(json.dumps(data))
    with pytest.raises(ConfigError):
        InferenceMemory.load(cfg)
    path.write_text("{}")
    with pytest.raises(ConfigError):
        InferenceMemory.load(cfg)
    with pytest.raises(ConfigError):
        InferenceMemory.load(_config(tmp_path, {"enabled": True, "library_path": "missing.json"}))


def test_semantic_selection_and_multimodal_prompt_roundtrip(tmp_path):
    memory = InferenceMemory.load(_config(tmp_path, {"enabled": True}))
    assert "inside" in extract_relation_operators(TASK)
    assert "on_top_of" in extract_relation_operators("place cup on top of shelf")
    assert "WORKFLOW LIBRARY" not in memory.select("metaworld", "look").text
    guidance = memory.select("metaworld", TASK)
    base = [{"role": "system", "content": [{"type": "text", "text": "system"}]},
            {"role": "user", "content": TASK}]
    injected = apply_system_overlay(base, guidance.text)
    assert apply_system_overlay(injected, guidance.text) == injected
    assert strip_world_icl_messages(injected) == (base, True)
    assert strip_world_icl_messages(base) == (base, False)


def test_custom_cards_are_read_only_and_replay_cards_stay_out_of_inference(tmp_path):
    cfg = _config(tmp_path, {"enabled": True})
    memory = InferenceMemory.load(cfg)
    data = memory.library.to_dict()
    path = tmp_path / "cards.json"
    cfg.world_icl = dataclasses.replace(cfg.world_icl, library_path=path)
    data["version"] = 7
    for card in data["cards"]:
        card["source"] = "s1_replay"
    path.write_text(json.dumps(data))
    original = path.read_bytes()
    guidance = InferenceMemory.load(cfg).select("metaworld", TASK)
    assert guidance.library_version == 7
    assert "WORKFLOW LIBRARY" not in guidance.text
    assert path.read_bytes() == original
    data["cards"][0]["params"] = {"approach_clearance_m": 999}
    path.write_text(json.dumps(data))
    with pytest.raises(ConfigError):
        InferenceMemory.load(cfg)


def test_stripping_keeps_unrelated_system_text_and_citations():
    messages = [{"role": "system", "content": "plain"}, {"role": "assistant", "content": "[G-15]"}]
    assert strip_world_icl_messages(messages, allowed_ids={"G-15"}) == (messages, False)
