"""Production-grade multi-process worker supervisor for concurrent NPU/GPU benchmarks.

Uses per-worker non-blocking framed pipes and a parent-owned pipe barrier rather than
``multiprocessing.Barrier`` (POSIX ``SemLock``) or a shared ``multiprocessing.Queue``:

- Eliminates parent deadlocks in ``barrier.abort()`` when a worker crashes or is
  terminated while holding a POSIX condition semaphore.
- Eliminates partial-frame blocking reads and dead-writer queue lock stranding.
- Runs worker payload serialization synchronously inside the worker call stack so
  pickling errors are caught and reported deterministically.
- Isolates each worker and its child sidecars (e.g. SAPIEN / NPU renderer subprocess)
  in a dedicated process group (``os.setsid``) so forced teardown reaps descendants.
- Verifies that every worker exits with status ``0`` before returning results.
"""
from __future__ import annotations

import math
import multiprocessing
import os
import pickle
import select
import selectors
import signal
import struct
import sys
import threading
import time
from typing import Any, Callable

DEFAULT_BARRIER_TIMEOUT_S = 120.0
DEFAULT_WORKER_TIMEOUT_S = 600.0
DEFAULT_ERROR_GRACE_S = 0.5

_HEADER_STRUCT = struct.Struct("!Q")
_MAX_FRAME_BYTES = 128 * 1024 * 1024  # 128 MiB safety cap per worker payload


def _validate_timeouts(
    barrier_timeout_s: Any,
    worker_timeout_s: Any,
    error_grace_s: Any,
) -> tuple[float, float, float]:
    """Validate timeout arguments before allocating pipes or spawning processes."""
    def _to_float(name: str, value: Any) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a finite number, got bool {value!r}")
        try:
            fval = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
        if not math.isfinite(fval):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return fval

    bt = _to_float("barrier_timeout_s", barrier_timeout_s)
    wt = _to_float("worker_timeout_s", worker_timeout_s)
    eg = _to_float("error_grace_s", error_grace_s)
    if bt <= 0.0:
        raise ValueError(f"barrier_timeout_s must be > 0, got {bt}")
    if wt <= 0.0:
        raise ValueError(f"worker_timeout_s must be > 0, got {wt}")
    if eg < 0.0:
        raise ValueError(f"error_grace_s must be >= 0, got {eg}")
    return bt, wt, eg


def _safe_error_payload(exc: BaseException) -> dict[str, Any]:
    """Build a serializable error dict even if ``repr(exc)`` raises."""
    exc_type = type(exc).__name__
    try:
        err_repr = repr(exc)
    except Exception:
        err_repr = f"{exc_type}(<unrepresentable>)"
    return {
        "error": err_repr,
        "error_type": exc_type,
        "is_broken_barrier": isinstance(exc, threading.BrokenBarrierError),
    }


def _is_broken_barrier_error(res: Any) -> bool:
    """Return True iff ``res`` represents a secondary ``BrokenBarrierError`` payload."""
    if not isinstance(res, dict) or "error" not in res:
        return False
    flag = res.get("is_broken_barrier")
    if isinstance(flag, bool):
        return flag
    err_type = res.get("error_type")
    if isinstance(err_type, str) and err_type:
        return err_type == "BrokenBarrierError"
    err_str = str(res.get("error", "")).strip()
    return err_str.startswith("BrokenBarrierError(") or err_str.startswith("threading.BrokenBarrierError(")


def _write_all_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    total = len(view)
    sent = 0
    while sent < total:
        try:
            n = os.write(fd, view[sent:])
        except InterruptedError:
            continue
        if n <= 0:
            raise BrokenPipeError("Pipe closed while writing worker frame")
        sent += n


def _try_write_nonblocking_byte(conn: Any, byte: bytes) -> None:
    try:
        os.write(conn.fileno(), byte)
    except Exception:
        pass


class _PipeBarrier:
    """Lock-free worker-side barrier backed by parent-mediated control pipes."""

    def __init__(self, w2p_conn: Any, p2w_conn: Any) -> None:
        self._w2p = w2p_conn
        self._p2w = p2w_conn
        self._closed = False

    def wait(self, timeout: float | None = None) -> int:
        if self._closed:
            raise threading.BrokenBarrierError()
        if timeout is not None:
            timeout_f = float(timeout)
            if not math.isfinite(timeout_f) or timeout_f < 0.0:
                raise threading.BrokenBarrierError()
        else:
            timeout_f = None
        try:
            _write_all_fd(self._w2p.fileno(), b"W")
        except Exception as exc:
            raise threading.BrokenBarrierError() from exc

        recv_fd = self._p2w.fileno()
        deadline = None if timeout_f is None else (time.monotonic() + timeout_f)
        while True:
            rem = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                ready, _, _ = select.select([recv_fd], [], [], rem)
            except InterruptedError:
                continue
            except Exception as exc:
                raise threading.BrokenBarrierError() from exc
            if not ready:
                _try_write_nonblocking_byte(self._w2p, b"T")
                raise threading.BrokenBarrierError()
            try:
                reply = os.read(recv_fd, 1)
            except InterruptedError:
                continue
            except Exception as exc:
                raise threading.BrokenBarrierError() from exc
            if reply == b"G":
                return 0
            raise threading.BrokenBarrierError()

    def abort(self) -> None:
        if self._closed:
            return
        _try_write_nonblocking_byte(self._w2p, b"A")

    def close(self) -> None:
        self._closed = True
        for conn in (self._w2p, self._p2w):
            try:
                conn.close()
            except Exception:
                pass


class _PipeResultQueue:
    """Synchronous framed worker-to-parent result pipe (no background feeder thread)."""

    def __init__(self, write_conn: Any) -> None:
        self._conn = write_conn
        self._closed = False

    def put(self, item: Any) -> None:
        if self._closed:
            raise BrokenPipeError("Worker result pipe already closed")
        payload = pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL)
        if len(payload) > _MAX_FRAME_BYTES:
            raise ValueError(f"Worker payload exceeds {_MAX_FRAME_BYTES} bytes ({len(payload)})")
        frame = _HEADER_STRUCT.pack(len(payload)) + payload
        _write_all_fd(self._conn.fileno(), frame)

    def close(self) -> None:
        self._closed = True
        try:
            self._conn.close()
        except Exception:
            pass


def run_worker_entry(
    idx: int,
    job_kw: dict[str, Any],
    bar: Any,
    q: Any,
    entry_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> None:
    """Execute ``entry_fn`` and synchronously publish its result or error before aborting."""
    report_failed = False
    try:
        res = entry_fn({**job_kw, "barrier": bar})
        q.put((idx, res))
    except BaseException as exc:
        try:
            q.put((idx, _safe_error_payload(exc)))
        except Exception:
            report_failed = True
        finally:
            if bar is not None:
                try:
                    bar.abort()
                except Exception:
                    pass
        if report_failed:
            sys.exit(1)


def _worker_bootstrap(
    idx: int,
    job_kw: dict[str, Any],
    bar: _PipeBarrier,
    q: _PipeResultQueue,
    target_fn: Callable[[int, dict[str, Any], Any, Any], None],
) -> None:
    """Spawn entrypoint: isolate worker process group and guarantee error/pipe cleanup."""
    if hasattr(os, "setsid"):
        try:
            os.setsid()
        except Exception:
            pass
    report_failed = False
    try:
        target_fn(idx, job_kw, bar, q)
    except BaseException as exc:
        try:
            q.put((idx, _safe_error_payload(exc)))
        except Exception:
            report_failed = True
        finally:
            try:
                bar.abort()
            except Exception:
                pass
    finally:
        q.close()
        bar.close()
    if report_failed:
        sys.exit(1)


def _signal_worker_group(proc: Any, sig: int) -> None:
    pid = getattr(proc, "pid", None)
    if pid is None:
        return
    signaled_group = False
    if hasattr(os, "killpg") and hasattr(os, "getpgid"):
        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid, sig)
                signaled_group = True
        except ProcessLookupError:
            return
        except Exception:
            signaled_group = False
    if not signaled_group:
        try:
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()
        except Exception:
            pass


def _join_all_bounded(procs: list[Any], timeout_s: float) -> None:
    join_deadline = time.monotonic() + max(0.0, float(timeout_s))
    for p in procs:
        if getattr(p, "pid", None) is None:
            continue
        rem = max(0.0, join_deadline - time.monotonic())
        try:
            p.join(timeout=rem)
        except Exception:
            pass


def _terminate_and_reap(procs: list[Any], *, term_wait_s: float = 5.0, kill_wait_s: float = 2.0) -> None:
    started = [p for p in procs if getattr(p, "pid", None) is not None]
    if not started:
        return
    for p in started:
        try:
            if p.is_alive():
                _signal_worker_group(p, signal.SIGTERM)
        except Exception:
            pass
    _join_all_bounded(started, term_wait_s)
    still_alive = []
    for p in started:
        try:
            if p.is_alive():
                still_alive.append(p)
        except Exception:
            pass
    if still_alive:
        for p in still_alive:
            _signal_worker_group(p, signal.SIGKILL)
        _join_all_bounded(still_alive, kill_wait_s)


def run_concurrent_workers(
    jobs: list[dict[str, Any]],
    *,
    barrier_timeout_s: float = DEFAULT_BARRIER_TIMEOUT_S,
    worker_timeout_s: float = DEFAULT_WORKER_TIMEOUT_S,
    error_grace_s: float = DEFAULT_ERROR_GRACE_S,
    target_fn: Callable[[int, dict[str, Any], Any, Any], None],
) -> list[dict[str, Any]]:
    """Run ``jobs`` across spawned processes with lock-free barriers, crash detection, and cleanup."""
    bt, wt, eg = _validate_timeouts(barrier_timeout_s, worker_timeout_s, error_grace_s)
    if not jobs:
        return []

    n_workers = len(jobs)
    deadline = time.monotonic() + wt
    ctx = multiprocessing.get_context("spawn")

    procs: list[Any] = []
    all_conns: list[Any] = []
    res_conns: dict[int, Any] = {}
    ctrl_in_conns: dict[int, Any] = {}
    ctrl_out_conns: dict[int, Any] = {}
    selector: selectors.BaseSelector | None = None
    finished_cleanly = False

    def _broadcast_abort() -> None:
        for conn in list(ctrl_out_conns.values()):
            _try_write_nonblocking_byte(conn, b"A")

    try:
        selector = selectors.DefaultSelector()
        for i, job in enumerate(jobs):
            res_r, res_w = ctx.Pipe(duplex=False)
            w2p_r, w2p_w = ctx.Pipe(duplex=False)
            p2w_r, p2w_w = ctx.Pipe(duplex=False)
            all_conns.extend((res_r, res_w, w2p_r, w2p_w, p2w_r, p2w_w))

            os.set_blocking(res_r.fileno(), False)
            os.set_blocking(w2p_r.fileno(), False)
            os.set_blocking(p2w_w.fileno(), False)

            res_conns[i] = res_r
            ctrl_in_conns[i] = w2p_r
            ctrl_out_conns[i] = p2w_w

            bar = _PipeBarrier(w2p_w, p2w_r)
            q = _PipeResultQueue(res_w)
            p = ctx.Process(
                target=_worker_bootstrap,
                args=(i, {**job, "barrier_timeout_s": bt}, bar, q, target_fn),
            )
            procs.append(p)
            try:
                p.start()
            finally:
                # Close parent's copies of child-owned ends immediately so EOF is observed on child death.
                for child_conn in (res_w, w2p_w, p2w_r):
                    try:
                        child_conn.close()
                    except Exception:
                        pass

            selector.register(res_r.fileno(), selectors.EVENT_READ, ("res", i))
            selector.register(w2p_r.fileno(), selectors.EVENT_READ, ("ctrl", i))

        collected: dict[int, dict[str, Any]] = {}
        reported: set[int] = set()
        res_bufs: dict[int, bytearray] = {i: bytearray() for i in range(n_workers)}
        truncated: dict[int, str] = {}
        primary_err: tuple[int, str] | None = None
        secondary_err: tuple[int, str] | None = None
        waiting_barrier: set[int] = set()
        barrier_broken = False
        grace_deadline: float | None = None

        def _break_barrier() -> None:
            nonlocal barrier_broken
            if not barrier_broken:
                barrier_broken = True
                waiting_barrier.clear()
                _broadcast_abort()

        def _arm_grace(now: float) -> None:
            nonlocal grace_deadline
            if grace_deadline is None:
                grace_deadline = min(deadline, now + eg)

        def _unregister_and_close(kind: str, worker_idx: int) -> None:
            conn_map = res_conns if kind == "res" else ctrl_in_conns
            conn = conn_map.pop(worker_idx, None)
            if conn is None:
                return
            try:
                if selector is not None:
                    selector.unregister(conn.fileno())
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass

        def _handle_payload(worker_idx: int, raw_item: Any) -> None:
            nonlocal primary_err, secondary_err
            if isinstance(raw_item, tuple) and len(raw_item) == 2:
                _, res = raw_item
            else:
                res = raw_item
            reported.add(worker_idx)
            if isinstance(res, dict) and "error" in res:
                err_msg = str(res["error"])
                if not _is_broken_barrier_error(res):
                    if primary_err is None:
                        primary_err = (worker_idx, err_msg)
                    _break_barrier()
                else:
                    if secondary_err is None:
                        secondary_err = (worker_idx, err_msg)
                    _break_barrier()
                    _arm_grace(time.monotonic())
            else:
                collected[worker_idx] = res

        def _read_res(worker_idx: int) -> None:
            nonlocal primary_err
            conn = res_conns.get(worker_idx)
            if conn is None:
                return
            fd = conn.fileno()
            buf = res_bufs[worker_idx]
            eof = False
            while True:
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    break
                except InterruptedError:
                    continue
                except OSError as exc:
                    if primary_err is None:
                        primary_err = (worker_idx, f"OSError reading result pipe: {exc}")
                    _break_barrier()
                    eof = True
                    break
                if not chunk:
                    eof = True
                    break
                buf.extend(chunk)
                while len(buf) >= _HEADER_STRUCT.size:
                    (frame_len,) = _HEADER_STRUCT.unpack_from(buf, 0)
                    if frame_len > _MAX_FRAME_BYTES:
                        truncated[worker_idx] = f"frame length {frame_len} exceeds limit"
                        _break_barrier()
                        eof = True
                        break
                    total_len = _HEADER_STRUCT.size + frame_len
                    if len(buf) < total_len:
                        break
                    raw_payload = bytes(buf[_HEADER_STRUCT.size : total_len])
                    del buf[:total_len]
                    try:
                        item = pickle.loads(raw_payload)
                    except Exception as exc:
                        truncated[worker_idx] = f"corrupt payload: {exc!r}"
                        _break_barrier()
                        eof = True
                        break
                    _handle_payload(worker_idx, item)
                if eof:
                    break
            if eof:
                if len(buf) > 0 and worker_idx not in truncated:
                    truncated[worker_idx] = f"truncated frame ({len(buf)} trailing bytes)"
                    _break_barrier()
                    _arm_grace(time.monotonic())
                _unregister_and_close("res", worker_idx)

        def _read_ctrl(worker_idx: int) -> None:
            conn = ctrl_in_conns.get(worker_idx)
            if conn is None:
                return
            fd = conn.fileno()
            eof = False
            while True:
                try:
                    data = os.read(fd, 64)
                except BlockingIOError:
                    break
                except InterruptedError:
                    continue
                except OSError:
                    eof = True
                    break
                if not data:
                    eof = True
                    break
                for b in data:
                    cmd = bytes((b,))
                    if cmd == b"W":
                        if barrier_broken:
                            out_conn = ctrl_out_conns.get(worker_idx)
                            if out_conn is not None:
                                _try_write_nonblocking_byte(out_conn, b"A")
                        else:
                            waiting_barrier.add(worker_idx)
                            if len(waiting_barrier) == n_workers:
                                waiting_barrier.clear()
                                for c in ctrl_out_conns.values():
                                    _try_write_nonblocking_byte(c, b"G")
                    elif cmd in (b"A", b"T"):
                        _break_barrier()
                        if cmd == b"T":
                            _arm_grace(time.monotonic())
            if eof:
                _unregister_and_close("ctrl", worker_idx)
                if worker_idx not in collected:
                    _break_barrier()

        def _drain_readable_nowait() -> None:
            if selector is None:
                return
            while True:
                events = selector.select(timeout=0.0)
                if not events:
                    break
                for key, _ in events:
                    kind, w_idx = key.data
                    if kind == "res":
                        _read_res(w_idx)
                    else:
                        _read_ctrl(w_idx)

        def _crashed_list() -> list[tuple[int, int]]:
            return [
                (i, int(p.exitcode))
                for i, p in enumerate(procs)
                if p.exitcode not in (None, 0)
            ]

        def _raise_resolved_failure(timed_out: bool = False) -> None:
            _drain_readable_nowait()
            # Reap any already-exited workers so exitcode is fresh.
            for p in procs:
                try:
                    p.is_alive()
                except Exception:
                    pass
            _drain_readable_nowait()
            crashed_now = _crashed_list()
            if primary_err is not None:
                msg = f"Worker {primary_err[0]} failed: {primary_err[1]}"
                if crashed_now:
                    msg += f" (non-zero exit codes: {crashed_now})"
                raise RuntimeError(msg)
            if crashed_now:
                msg = f"Worker process crashed with non-zero exit codes: {crashed_now}"
                if truncated:
                    msg += f" (truncated frames: {truncated})"
                if secondary_err is not None:
                    msg += f" (secondary: Worker {secondary_err[0]} failed: {secondary_err[1]})"
                raise RuntimeError(msg)
            if truncated:
                msg = f"Worker result transport failed: {truncated}"
                if secondary_err is not None:
                    msg += f" (secondary: Worker {secondary_err[0]} failed: {secondary_err[1]})"
                raise RuntimeError(msg)
            if secondary_err is not None:
                pending = [i for i in range(n_workers) if i not in reported]
                msg = f"Worker {secondary_err[0]} failed: {secondary_err[1]}"
                if pending:
                    msg += f" (pending workers: {pending})"
                raise RuntimeError(msg)
            if timed_out:
                raise RuntimeError(f"Concurrent workers timed out after {wt:.1f}s")
            missing = [i for i in range(n_workers) if i not in collected]
            raise RuntimeError(f"Workers {missing} exited without returning results")

        # Main event loop
        while True:
            _drain_readable_nowait()
            if primary_err is not None:
                _raise_resolved_failure()

            now = time.monotonic()
            crashed = _crashed_list()
            if crashed or truncated:
                _break_barrier()
                _arm_grace(now)

            all_dead = all(not p.is_alive() for p in procs)
            if all_dead:
                _drain_readable_nowait()
                if primary_err is not None:
                    _raise_resolved_failure()
                crashed = _crashed_list()
                if crashed or truncated or secondary_err is not None or len(collected) < n_workers:
                    _raise_resolved_failure()
                # Every worker exited with code 0 and delivered its result!
                break

            if grace_deadline is not None:
                if len(reported) >= n_workers or now >= grace_deadline:
                    _raise_resolved_failure()

            if len(collected) == n_workers and not res_conns:
                # All payloads received; wait for clean exitcode == 0 within remaining deadline.
                rem_exit = deadline - now
                if rem_exit <= 0.0:
                    _raise_resolved_failure(timed_out=True)
                _join_all_bounded(procs, min(0.05, rem_exit))
                continue

            rem = deadline - now
            if rem <= 0.0:
                _raise_resolved_failure(timed_out=True)

            wait_s = min(0.02, rem)
            if grace_deadline is not None:
                wait_s = min(wait_s, max(0.0, grace_deadline - now))

            if selector.get_map():
                try:
                    events = selector.select(timeout=wait_s)
                except InterruptedError:
                    continue
                for key, _ in events:
                    kind, w_idx = key.data
                    if kind == "res":
                        _read_res(w_idx)
                    else:
                        _read_ctrl(w_idx)
            else:
                _join_all_bounded(procs, wait_s)

        # Final post-exit invariant check: every worker MUST have exitcode == 0.
        crashed_final = _crashed_list()
        if crashed_final or len(collected) != n_workers:
            _raise_resolved_failure()

        finished_cleanly = True
        return [collected[i] for i in range(n_workers)]
    finally:
        if not finished_cleanly:
            try:
                _broadcast_abort()
            except Exception:
                pass
            try:
                _terminate_and_reap(procs)
            except Exception:
                pass
        else:
            _join_all_bounded(procs, 1.0)

        if selector is not None:
            try:
                selector.close()
            except Exception:
                pass
        for conn in all_conns:
            try:
                conn.close()
            except Exception:
                pass
