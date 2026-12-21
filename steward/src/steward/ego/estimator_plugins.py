"""Episode-scoped, versioned estimator callbacks. The runtime lock serializes frame commits."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import logging
import re
import subprocess
import threading
import time

from steward.ego import plugin_frame as frames, perception_policies, runtime_hooks
from steward.ego.plugin_worker import PluginProcess, resolve_image


@dataclass(frozen=True)
class Revision:
    name: str
    source: str
    image: tuple

    def info(self):
        return dict(name=self.name, sha256=hashlib.sha256(self.source.encode()).hexdigest(), image=self.image[0])


def _dispose(worker):
    try:
        worker.close()
    except Exception:
        logging.exception("Unable to finish plugin worker cleanup")


class EstimatorPlugins:
    """One bundle of cooperating hooks. Never share a worker with a forecast or another episode."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.edit_lock = threading.Lock()
        self.cleanup = ThreadPoolExecutor(1, thread_name_prefix="estimator-plugin-stop")
        self.revision = 0
        self.worker = self.current = self.previous = None
        self.closed = False
        self.history = deque(maxlen=8)
        self.events = deque(maxlen=8)
        self.last_stamp = {}
        self.last_error = self.last_frame = None
        self.counts = Counter()
        self.apart = set()
        self.advice = None
        self.traces = deque(maxlen=12)
        self.pipeline = runtime_hooks.Pipeline(self)

    def __deepcopy__(self, memo):
        return None

    def _audit(self, **data):
        try:
            self.runtime._audit("estimator-plugins.jsonl", dict(episode=self.runtime._episode,
                                revision=self.revision, stamp=float(self.runtime.estimator.stamp), **data))
        except (OSError, ValueError):
            logging.exception("Plugin audit write failed")

    def _detach(self):
        with self.pipeline.lock:
            self.pipeline.reset()
            old, self.worker = self.worker, None
            self.apart.clear()
            self.advice = None
            self.revision += 1
            if old:
                self.cleanup.submit(_dispose, old)

    def reset(self):
        self._detach()
        self.runtime.estimator.native_plugins = ()
        self.current = self.previous = self.last_error = self.last_frame = None
        self.history.clear()
        self.events.clear()
        self.last_stamp.clear()
        self.traces.clear()
        self.counts.clear()

    def close(self):
        with self.runtime._lock, self.pipeline.lock:
            self.closed = True
            self.reset()
        with self.edit_lock:
            self.cleanup.shutdown(wait=True)

    def status(self):
        est = self.runtime.estimator
        native = {} if self.runtime.belief_mode == "python-only" else dict(
            native=list(est.native_plugins), catalog=dict(perception_policies.CATALOG),
            lifecycle=est.lifecycle.report(est))
        return dict(**native, active=self.worker is not None, revision=self.revision, history_frames=len(self.history),
                    current=self.current.info() if self.current else None,
                    rollback=self.previous.info() if self.previous else None,
                    hooks=self.worker.hooks if self.worker else [], stats=dict(self.counts),
                    last_error=self.last_error, last_frame=self.last_frame,
                    runtime=dict(last=self.pipeline.last, fault=self.pipeline.fault,
                                 world=self.pipeline.world))

    def inspect(self):
        est = self.runtime.estimator
        meta = self.history[-1][0] if self.history else {}
        if self.runtime.belief_mode == "python-only":
            return dict(plugin=self.status(), api=runtime_hooks.API)
        ds = [{k:v for k,v in d.items() if k != "points"} for d in meta.get("detections", [])[:32]]
        return dict(plugin=self.status(), lifecycle=est.lifecycle.report(est, detail=True), tracks=[frames.public_track(t, est.measured_objects) for t in list(est.tracks.values())[:64]],
                    dropped=list(est.dropped)[-24:], detections=ds, pairs=meta.get("pairs", [])[:64],
                    recent=list(self.traces), camera=meta.get("camera"), stamp=meta.get("stamp"),
                    api=runtime_hooks.API + " Use ego_plugin_select(names, revision) for optional native passes; [] restores the core. "
                        "Only Confirmed e: tracks are actionable. Candidate tokens are local; Lost poses are stale. "
                        "Define on_frame(ctx), on_detection(ctx,d) or on_track_create(ctx,d) returning False to skip "
                        "or defer respectively, on_association(ctx,d,t,cost) returning a cost delta in [-1,1], "
                        "on_measurement(ctx,d,t_or_None) returning center_m/size_m/yaw_deg (20mm,15deg limits), "
                        "on_merge(ctx) returning [[track_id_or_index,track_id_or_index],... ] to keep apart. "
                        "on_frame, on_grasp(ctx,event), on_review(ctx,event) may return short notes. ctx is a dict "
                        "with state (persistent dict), stamp, fresh, camera, detections, tracks by id, pairs, events, "
                        "rgb, depth_mm, K, T_odom_camera. d also has points (Nx3 in odometry meters). NumPy as np. "
                        "Use ego_run_python for full-resolution imagery, explicit corrections and mandatory reviews.")

    def command(self, body):
        if not isinstance(body, dict) or set(body)-{"action","name","source","frames","revision","names"}:
            raise ValueError("invalid estimator plugin request")
        op = body.get("action")
        if op == "select" and self.runtime.belief_mode == "python-only":
            raise ValueError("native passes are unavailable in python-only mode")
        if "names" in body and op != "select":
            raise ValueError("names only applies to select")
        with self.runtime._lock, self.pipeline.lock:
            if op == "status":
                return self.status()
            if op == "inspect":
                return self.inspect()
        if op not in ("test","install","update","rollback","remove","select"):
            raise ValueError("unknown estimator plugin action")
        if not self.edit_lock.acquire(blocking=False):
            raise RuntimeError("another plugin edit is in progress")
        try:
            return self._edit(op, body)
        except (OSError, subprocess.SubprocessError, KeyError, TypeError, RecursionError, OverflowError) as exc:
            raise ValueError(f"plugin rejected: {exc}") from exc
        finally:
            self.edit_lock.release()

    def _check(self, revision, op):
        if self.closed or type(revision) is not int or revision != self.revision:
            raise ValueError("plugin or episode changed, inspect the current revision")
        if op != "test" and getattr(self.runtime.executor.current,"state",None) == "running":
            raise ValueError("wait for the active skill before editing estimator plugins")

    def _edit(self, op, body):
        name, source, count = body.get("name"), body.get("source"), body.get("frames", 4)
        if type(count) is not int or not 1 <= count <= 8:
            raise ValueError("frames must be 1..8")
        with self.runtime._lock, self.pipeline.lock:
            revision = body.get("revision", self.revision)
            self._check(revision, op)
            if op == "select":
                if set(body) != {"action", "names", "revision"}:
                    raise ValueError("select expects names and current revision")
                selected = perception_policies.load(body["names"])
                if selected != self.runtime.estimator.native_plugins:
                    self.runtime.estimator.native_plugins = selected
                    self.revision += 1
                    self._audit(event="select", names=list(selected))
                return self.status()
            if op == "install" and self.current:
                raise ValueError("plugin already installed, use update")
            if op in ("update","remove","rollback") and (not self.current or name != self.current.name):
                raise ValueError("name must match installed plugin")
            if op == "remove":
                self._detach()
                self.current = self.previous = self.last_frame = self.last_error = None
                self.counts.clear()
                self._audit(event=op, name=name)
                return self.status()
            candidate = self.previous if op == "rollback" else None
            if op == "rollback" and candidate is None:
                raise ValueError("no previous revision")
            samples = list(self.history)[-count:]
        if candidate is None:
            if not isinstance(source,str) or not 1 <= len(source.encode()) <= 65536:
                raise ValueError("plugin source must be 1..65536 UTF-8 bytes")
            if not isinstance(name,str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,47}", name):
                raise ValueError("expected a short plugin name")
            candidate = Revision(name, source, resolve_image())
        standalone = self.runtime.belief_mode == "python-only"
        if standalone and not samples:
            samples = [runtime_hooks.exposure(self.runtime)]
        if op == "test" and not samples:
            raise ValueError("no native RGB-D frames yet, observe a new view first")
        preview = []
        if samples:
            sandbox = PluginProcess(candidate.source, candidate.image)
            try:
                for meta, pixels in samples:
                    if standalone and set(sandbox.hooks) - runtime_hooks.HOOKS:
                        raise ValueError("python-only supports on_estimate, on_plan and on_motion")
                    if runtime_hooks.HOOKS.intersection(sandbox.hooks):
                        result = runtime_hooks.preview(sandbox, (meta, pixels))
                        preview.append(dict(stamp=meta["stamp"], camera=meta["camera"], runtime=result))
                        if standalone:
                            continue
                    result = frames.validate(meta, sandbox.call(meta, pixels))
                    suggestions = result.summary()
                    preview.append(dict(stamp=meta["stamp"],camera=meta["camera"],
                                        counts={k:len(v) for k,v in suggestions.items()},
                                        proposals={k:v[:6] for k,v in suggestions.items()}))
            finally:
                _dispose(sandbox)
        if op == "test":
            with self.runtime._lock, self.pipeline.lock:
                self._check(revision, op)
                self._audit(event=op, **candidate.info(), preview=preview)
                return dict(revision=revision, tested=candidate.info(), preview=preview)
        # Start clean so a preview cannot count as live evidence. Loading never holds the robot lock.
        worker = PluginProcess(candidate.source, candidate.image)
        try:
            with self.runtime._lock, self.pipeline.lock:
                self._check(revision, op)
                self._detach()
                self.previous, self.current, self.worker = self.current, candidate, worker
                worker = None
                self.last_error = self.last_frame = None
                self.counts.clear()
                self._audit(event=op, **candidate.info(), hooks=self.worker.hooks, source=candidate.source)
                return dict(**self.status(), preview=preview)
        finally:
            if worker:
                _dispose(worker)

    def begin(self, frame, cam, measurements, pairs):
        with self.pipeline.lock:
            return self._begin(frame, cam, measurements, pairs)

    def _begin(self, frame, cam, measurements, pairs):
        self.advice = None
        self.apart.clear()
        if self.closed:
            return None
        started = time.monotonic()
        try:
            est = self.runtime.estimator
            key = frame.get("camera") or est.primary_camera
            fresh = est.stamp > self.last_stamp.get(key, float("-inf"))
            meta, pixels = frames.capture(est, frame, cam, measurements, pairs, list(self.events), fresh)
            if fresh:
                self.last_stamp[key] = est.stamp
            self.history.append((meta, pixels))
            self.events.clear()
            if not self.worker or not set(self.worker.hooks) - runtime_hooks.HOOKS:
                return None
            self.counts["calls"] += 1
            out = frames.validate(meta, self.worker.call(meta,pixels))
            self.advice = out
            self.elapsed_ms = round((time.monotonic()-started)*1000, 2)
            self.counts["skipped"] += len(out.skip)
            self.counts["reranked_pairs"] += len(out.costs)
            return out
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:1600]
            self.counts["errors"] += 1
            if self.worker:
                guarded = self.pipeline.active
                self._detach()
                if guarded:
                    self.pipeline.fault = self.last_error
            self._audit(event="fallback", error=self.last_error)
            return None

    def before_merge(self):
        if self.advice is not None:
            self.apart = self.advice.protected()

    def separates(self, a, b):
        if not self.apart:
            return False
        key = tuple(sorted((a,b)))
        if key in self.apart:
            self.advice.blocked_merges.add(key)
            return True
        return False

    def finish(self):
        advice = self.advice
        self.advice = None
        self.apart.clear()
        if advice is None:
            return
        ms = self.elapsed_ms
        self.counts["geometry_updates"] += len(advice.applied)
        self.counts["separated_pairs"] += len(advice.blocked_merges)
        self.counts["total_ms"] += ms
        meta = self.history[-1][0]
        self.last_frame = dict(stamp=meta["stamp"], camera=meta["camera"], elapsed_ms=ms,
                               applied=list(advice.applied)[:24], linked=list(advice.linked.values())[:24],
                               deferred=sorted(advice.defer)[:24], notes=advice.notes)
        self.traces.append(self.last_frame)
        self._audit(event="frame", elapsed_ms=ms, camera=meta["camera"], proposals=advice.summary(),
                    linked=advice.linked, applied=advice.applied, separated=sorted(advice.blocked_merges))
