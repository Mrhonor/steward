"""Resolve pinned benchmark files on hosts without the shared installation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
import gzip
import hashlib
from http.client import HTTPException
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener, getproxies_environment
import zipfile


BASE = "https://linxlab-research.com/steward_data/steward-benchmarks/"
PINS = Path(__file__).with_name("benchmark_downloads.json")
SPLIT_PATHS = {v: f"config/benchmark-splits.{v}.json" for v in ("v1", "v2")}
LIBERO = "53b6776952c61959f75ac9a9e413f0cd383ab7a9b98f24a899e50b61ec315fb6"
WORLD = "sources/steward/"
MOUNT = Path("/mnt/sfs_steward/steward-benchmarks")
# Follow the same explicit proxy environment as the command-line download client.
_open = build_opener(ProxyHandler(getproxies_environment())).open


class DownloadError(Exception):
    """A required file could not be installed. No episode should start."""


def installation():
    """Prefer the operator's installation, then a mounted catalog."""
    configured = os.getenv("STEWARD_BENCH_ROOT")
    if configured:
        return Path(configured)
    return MOUNT if (MOUNT / "scenarios").is_dir() else None


def bundle_scenes(bundle):
    """Read lightweight catalog data without touching SFS or downloading archives."""
    return json.loads(PINS.read_bytes())["bundles"][bundle]["scenes"]


@lru_cache(maxsize=16)
def _install_bundle(root, digest):
    # A single episode resolves the same bundle from World, authoring and Ego.
    _unpack(root, digest)


def bundle_directory(bundle, scene):
    """Resolve a pinned native scene and its sibling resources as one unit."""
    spec = json.loads(PINS.read_bytes())["bundles"][bundle]
    expected = spec["scenes"][scene]["manifest"]
    relative = f"{WORLD}assets/{bundle}/{scene}"
    root = installation()
    if root:
        directory = _path(root.resolve(), relative)
        if _valid(directory / "manifest.json", expected):
            return directory
        if os.getenv("STEWARD_BENCH_ROOT"):
            raise DownloadError(f"missing or outdated {directory}/manifest.json")
    cache = DownloadCache()
    _install_bundle(cache.root, spec["archive"])
    directory = _path(cache.root, relative)
    if not _valid(directory / "manifest.json", expected):
        raise DownloadError(f"invalid bundle manifest for {scene}")
    return directory


def published_world(name):
    """Resolve an optional named World without replacing a user's locally authored scenario."""
    if name not in json.loads(PINS.read_bytes())["worlds"]:
        return None
    root = installation()
    if root:
        data = root / WORLD / "data"
        record = data / "scenarios" / (name + ".json")
        if record.is_file():
            scene = json.loads(record.read_bytes())["scene"]
            return record, _path(data.resolve(), f"scenes/{scene}.json")
    return DownloadCache().world(name)


def _path(root, name):
    if (any(part in ("", ".", "..") for part in name.split("/")) or "\\" in name or ":" in name
            or "\x00" in name):
        raise DownloadError(f"unsafe benchmark path {name!r}")
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise DownloadError(f"benchmark path escapes cache: {name!r}")
    return path


@contextmanager
def _write(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("wb") as stream:
            yield stream
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def _fetch(root, local, source, digest, compressed=False):
    path = _path(root, local)
    _path(root, source)
    if _valid(path, digest):
        return path
    for attempt in range(3):
        try:
            with _open(BASE + quote(source), timeout=25) as response, _write(path) as stream:
                reader = gzip.GzipFile(fileobj=response) if compressed else response
                checksum = hashlib.sha256()
                while block := reader.read(1024 * 1024):
                    checksum.update(block)
                    stream.write(block)
                if checksum.hexdigest() != digest:
                    raise DownloadError(f"SHA-256 mismatch for {source}, check the published benchmark version")
            return path
        except (HTTPException, OSError, EOFError) as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code not in (408, 429) and exc.code < 500):
                raise DownloadError(f"cannot download {source}: {exc}") from exc
            time.sleep(0.5 * (attempt + 1))


def _materialize(path, data):
    if not path.exists() or path.read_bytes() != data:
        with _write(path) as stream:
            stream.write(data)


def _snapshot(local, digest):
    return local, f"downloads/{digest}.gz", digest, True


def _unpack(root, digest):
    rel = f"downloads/{digest}.zip"
    archive = _fetch(root, rel, rel, digest)
    with zipfile.ZipFile(archive) as files:
        for item in files.infolist():
            dest = _path(root, item.filename)
            data = files.read(item)
            if item.filename.startswith(WORLD + "data/scenes/"):
                prefix = json.dumps(root.as_posix() + "/", ensure_ascii=False)[1:-1]
                for old in ("/home/steward-benchmarks/", "/mnt/sfs_steward/steward-benchmarks/"):
                    data = data.replace(old.encode(), prefix.encode())
            _materialize(dest, data)


def _libero(root, name):
    if name != "libero-plus":
        archive = _fetch(root, "downloads/libero.zip", "downloads/libero-8f1084e3.zip", LIBERO)
        with zipfile.ZipFile(archive) as files:
            for item in files.infolist():
                rel = item.filename.partition("/")[2]
                if rel.startswith("libero/libero/") and not item.is_dir():
                    _materialize(_path(root, "sources/LIBERO-master/" + rel), files.read(item))
    package = {"libero": "LIBERO-master/libero/libero", "libero-plus": "LIBERO-plus/libero/libero",
               "libero-pro": "LIBERO-PRO/liberopro/liberopro"}[name]
    base = root / "sources" / package
    config = {"benchmark_root": str(base), "bddl_files": str(base / "bddl_files"),
              "init_states": str(base / "init_files"), "assets": str(base / "assets"),
              "datasets": str(root / "datasets")}
    _materialize(root / "config" / name / "config.yaml", json.dumps(config).encode())


class DownloadCache:
    """Use only indexes pinned by this Steward release, including for executable adapters."""

    def __init__(self):
        data = PINS.read_bytes()
        self.pins = json.loads(data)
        # Changing only the partition must not invalidate gigabytes of v1 simulator archives.
        if "splitV1" in self.pins:
            assets = self.pins.copy()
            assets["split"] = assets.pop("splitV1")
            data = (json.dumps(assets, indent=2) + "\n").encode()
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        self.root = (base / "steward" / "benchmarks" / hashlib.sha256(data).hexdigest()[:16]).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._installed = set()
        self.split_version = None

    def catalog(self, split, version=None):
        """Fetch small catalogs only, including the split manifest when requested."""
        if split:
            if "splitV1" in self.pins:
                version = version or "v2"
                digest = self.pins["splitV1" if version == "v1" else "split"]
            else:
                if version == "v2":
                    raise DownloadError("this release does not include a v2 split manifest")
                version, digest = "v1", self.pins["split"]
            _fetch(self.root, *_snapshot(SPLIT_PATHS[version], digest))
            self.split_version = version
        return [_fetch(self.root, *_snapshot(key, digest)) for key, digest in self.pins["catalog"].items()
                if not split or key != "scenarios/steward-open.toml"]

    def world(self, name):
        """Materialize only the named World, with server paths rewritten for this cache."""
        if name not in self.pins["worlds"]:
            raise DownloadError(f"no published World for {name}")
        _unpack(self.root, self.pins["worlds"][name])
        record = self.root / WORLD / f"data/scenarios/{name}.json"
        return record, _path(self.root, WORLD + "data/scenes/" + json.loads(record.read_bytes())["scene"] + ".json")

    def portable(self, name, spec):
        """Use the local simulator Python and never copy the host's ARM interpreters or drivers."""
        env = spec.setdefault("env", {})
        required = spec.get("requires", [])
        spec["python"] = sys.executable
        for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "VK_ICD_FILENAMES", "__EGL_VENDOR_LIBRARY_FILENAMES",
                    "LIBGL_DRIVERS_PATH", "MAGICK_HOME"):
            env.pop(key, None)
        if name not in self.pins["groups"]:
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            spec["requires"] = [path for path in required
                                if not path.startswith((WORLD + "src/", WORLD + "assets", WORLD + "data/imports"))]
            if sys.platform != "linux":
                env.pop("PYOPENGL_PLATFORM", None)
                env.pop("MUJOCO_GL", None)
            return
        spec["requires"] = [p for p in required
                            if not p.startswith("envs/magick/") and not p.endswith("/site-packages/sapien")]
        for key, value in env.items():
            env[key] = value.replace("/home/steward-benchmarks/", "{root}/")
        paths = [p for p in env.get("PYTHONPATH", "").split(":") if p.startswith("{root}/sources/")]
        extra = {"maniskill2": "ms2", "maniskill3": "ms3", "libero-pro": "pro", "aloha": "aloha/site"}
        if name in extra:
            paths.append("{root}/envs/" + extra[name])
        env["PYTHONPATH"] = os.pathsep.join(paths)

    def prepare(self, name):
        """Install shared simulator resources once per invocation, or just one World."""
        if name in self._installed:
            return
        if name not in self.pins["groups"]:
            self.world(name)
        else:
            if name in ("robotwin", "simplerenv", "maniskill2", "maniskill3") and find_spec("sapien") is None:
                raise DownloadError(f"{name} requires a compatible SAPIEN installation in {sys.executable}")
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda digest: _unpack(self.root, digest), self.pins["groups"][name]))
            if name in ("libero", "libero-plus", "libero-pro"):
                _libero(self.root, name)
            if name == "vlabench":
                link = self.root / "sources/VLABench/VLABench/assets/scene"
                if not link.exists():
                    link.symlink_to("scenes", target_is_directory=True)
            if name == "molmospaces":
                for version in (self.root / "assets/molmospaces/cache").glob("*/*/*"):
                    if version.is_dir():
                        link = self.root / "assets/ml-live" / version.parent.parent.name / version.parent.name
                        link.parent.mkdir(parents=True, exist_ok=True)
                        if not link.exists():
                            link.symlink_to(version, target_is_directory=True)
        self._installed.add(name)
