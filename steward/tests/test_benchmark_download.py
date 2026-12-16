"""Exercise cold, offline and damaged caches through the normal Steward CLI."""

import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import pytest

from steward import benchmark_download as cdn
from steward.cli import main


@pytest.fixture
def published(tmp_path, monkeypatch):
    monkeypatch.delenv("STEWARD_BENCH_ROOT", raising=False)
    monkeypatch.setattr(cdn, "MOUNT", tmp_path / "unmounted")
    monkeypatch.setattr(cdn, "PINS", tmp_path / "pins.json")
    urls, requests = {}, []

    def snapshot(data):
        digest = sha256(data).hexdigest()
        urls[f"downloads/{digest}.gz"] = gzip.compress(data)
        return digest

    def bundle(name):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(f"sources/steward/data/scenarios/{name}.json", json.dumps({"scene": name}))
            archive.writestr(f"sources/steward/data/scenes/{name}.json",
                             '{"mesh":"/home/steward-benchmarks/sources/steward/assets/box.obj"}')
            archive.writestr("sources/steward/assets/box.obj", "mesh")
            archive.writestr("adapters/steward/episode.py", """
import os, json, pathlib, sys
scene = pathlib.Path("sources/steward/data/scenes", sys.argv[1] + ".json")
assert pathlib.Path(json.loads(scene.read_text())["mesh"]).read_text() == "mesh"
pathlib.Path(os.environ["OUT"], "smoke.json").write_text('{"pass":true}')
""")
        digest = sha256(buffer.getvalue()).hexdigest()
        urls[f"downloads/{digest}.zip"] = buffer.getvalue()
        return digest

    names = ("cat", "dog", "wall", "cat-open")
    catalog = "version = 1\n" + "".join(f"""
[scene.{name}]
body = "test"
python = "envs/steward/bin/python"
requires = ["adapters/steward/episode.py"]
port = ["dummy"]
smoke = ["{{python}}", "adapters/steward/episode.py", "{name}"]
env = {{ PYTHONPATH = "unused" }}
""" for name in (*names[:3], "unseen"))
    splits = {"version": 1, "holdout": "unseen", "benchmarks": {
        "unseen": {"train": [], "validation": [], "test": [{}]},
        "steward": {s: [{"scenario": n}] for s, n in zip(("train", "validation", "test"), names)},
    }}
    pins = {"catalog": {"scenarios/bench.toml": snapshot(catalog.encode())},
            "split": snapshot(json.dumps(splits).encode()), "groups": {"unseen": []},
            "worlds": {name: bundle(name) for name in names}}
    cdn.PINS.write_text(json.dumps(pins))

    def fetch(url, timeout):
        assert url.startswith(cdn.BASE)
        key = url.removeprefix(cdn.BASE)
        requests.append(key)
        return io.BytesIO(urls[key])

    monkeypatch.setattr(cdn, "_open", fetch)
    with TemporaryDirectory() as cache:
        monkeypatch.setenv("XDG_CACHE_HOME", cache)
        yield urls, requests, pins


def test_split_fetches_only_selected_world_and_repairs_offline(published, tmp_path):
    urls, requests, pins = published
    assert main(["benchmark", "list", "--split", "validation"]) == 0
    assert len(requests) == 2 and all(path.endswith(".gz") for path in requests)
    args = ["--root", str(tmp_path), "up", "--scenario", "bench:steward", "--split", "validation", "--index", "0"]
    assert main(args) == 0
    assert requests[2:] == ["downloads/" + pins["worlds"]["dog"] + ".zip"]
    mesh = cdn.DownloadCache().root / "sources/steward/assets/box.obj"
    mesh.write_bytes(b"stale")
    urls.clear()
    assert main(args) == 0
    assert mesh.read_text() == "mesh" and len(requests) == 3


def test_corrupt_bundle_never_runs_and_can_be_retried(published, tmp_path, capsys):
    urls, requests, pins = published
    key = "downloads/" + pins["worlds"]["cat"] + ".zip"
    valid = urls[key]
    urls[key] = b"truncated"
    args = ["--root", str(tmp_path), "up", "--scenario", "bench:cat"]
    assert main(args) == 2
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not (cdn.DownloadCache().root / key).exists()
    assert not list(tmp_path.rglob("result.json"))
    urls[key] = valid
    assert main(args) == 0
    assert requests.count(key) == 2


def test_native_open_world_resolves_assets_and_local_copy_wins(published, tmp_path):
    from steward.authoring.service import AuthoringService

    service = AuthoringService(tmp_path / "data")
    assert Path(service.load_scenario("cat-open")["sceneState"]["mesh"]).is_file()
    (service.root / "scenes/local.json").write_text('{"local":true}')
    (service.root / "scenarios/cat-open.json").write_text('{"scene":"local"}')
    assert service.load_scenario("cat-open")["sceneState"] == {"local": True}


@pytest.mark.parametrize("name", ["../escape", "/absolute", "x/../../escape", "D:/escape", r"..\escape"])
def test_paths_cannot_leave_cache(tmp_path, name):
    with pytest.raises(cdn.DownloadError):
        cdn._path(tmp_path, name)


def test_local_catalog_never_contacts_cdn(published, tmp_path, monkeypatch):
    monkeypatch.setenv("STEWARD_BENCH_ROOT", str(tmp_path))
    assert main(["benchmark", "list"]) == 2
    assert not published[1]


def test_mount_wins_without_configuration(published):
    urls, requests, pins = published
    directory = cdn.MOUNT / "scenarios"
    directory.mkdir(parents=True)
    digest = pins["catalog"]["scenarios/bench.toml"]
    (directory / "bench.toml").write_bytes(gzip.decompress(urls[f"downloads/{digest}.gz"]))
    assert main(["benchmark", "list"]) == 0
    assert not requests


def test_interrupted_package_retries_without_partial_install(published, monkeypatch):
    urls, requests, pins = published
    fetch = cdn._open
    key = "downloads/" + pins["worlds"]["dog"] + ".zip"
    cache = cdn.DownloadCache()

    class Interrupted(io.BytesIO):
        def read(self, size):
            if self.tell():
                raise ConnectionResetError()
            return super().read(10)

    def first_interrupted(url, timeout):
        assert not (cache.root / key).exists()
        if not requests:
            requests.append(key)
            return Interrupted(urls[key])
        return fetch(url, timeout)

    monkeypatch.setattr(cdn, "_open", first_interrupted)
    monkeypatch.setattr(cdn.time, "sleep", lambda _: None)
    cache.prepare("dog")
    assert requests == [key, key]
    assert list((cache.root / "downloads").iterdir()) == [cache.root / key]


def test_sapien_uses_local_runtime_before_downloading_assets(published, monkeypatch):
    cache = cdn.DownloadCache()
    cache.pins["groups"]["robotwin"] = ["missing"]
    spec = {"requires": ["envs/robotwin/lib/python3.10/site-packages/sapien", "sources/RoboTwin"],
            "env": {"LD_PRELOAD": "/server/lib.so", "PYTHONPATH": "{root}/sources/RoboTwin:/server"}}
    cache.portable("robotwin", spec)
    assert spec["requires"] == ["sources/RoboTwin"]
    assert spec["env"] == {"PYTHONPATH": "{root}/sources/RoboTwin"}
    monkeypatch.setattr(cdn, "find_spec", lambda _: None)
    with pytest.raises(cdn.DownloadError, match="SAPIEN"):
        cache.prepare("robotwin")
    assert not published[1]
