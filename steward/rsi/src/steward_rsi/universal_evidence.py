"""Read Universal's per-episode audit logs without exposing their contents or scoring the task."""

from collections.abc import Iterator
import json
import os
from pathlib import Path
import stat


_CALLBACKS = {"on_estimate", "on_plan", "on_motion"}


def _records(path: Path) -> Iterator[dict | None]:
    """Yield complete audit entries. Missing logs are empty, unreadable records yield None."""
    try:
        if path.parent.is_symlink() or not stat.S_ISREG(path.lstat().st_mode):
            yield None
            return
        with path.open("rb") as stream:
            end = os.fstat(stream.fileno()).st_size
            while stream.tell() < end:
                line = stream.readline(end - stream.tell())
                if not line.endswith(b"\n"):
                    yield None
                    return
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    row = None
                yield row if isinstance(row, dict) else None
    except FileNotFoundError:
        return
    except OSError:
        yield None


def summarize_universal(ego_dir: Path) -> dict:
    """Summarize cells.jsonl and hooks.jsonl in the Ego process's --out-dir.

    Use completed callbacks only. Older runtime logs record the phase alone,
    so only those logs infer on_estimate from the paired dispatch. A failed
    attempt does not erase later successful observations.
    """
    cells = cells_ok = sam_cells = log_errors = 0
    for row in _records(ego_dir / "cells.jsonl"):
        if row is None or type(row.get("sam")) is not bool or type(row.get("ok")) is not bool:
            log_errors += 1
            continue
        cells += 1
        cells_ok += row["ok"]
        sam_cells += row["ok"] and row["sam"]

    installs = faults = validation_errors = 0
    live = {"on_estimate": 0, "on_plan": 0, "on_motion": 0}
    inferred = False
    active = None
    for row in _records(ego_dir / "hooks.jsonl"):
        if row is None:
            log_errors += 1
            continue
        event, revision = row.get("event"), row.get("revision")
        if event == "test":
            continue
        if event == "validation_failed":
            validation_errors += 1
        elif event == "runtime_fault":
            faults += 1
            active = None
        elif event == "remove":
            active = None
        elif event in ("install", "update", "rollback"):
            hooks = row.get("hooks")
            if (type(revision) is not int or revision < 1 or not isinstance(hooks, list)
                    or len(hooks) != 3 or not all(name in hooks for name in _CALLBACKS)):
                log_errors += 1
                active = None
                continue
            active = revision
            installs += event == "install"
        elif event == "runtime":
            decision = row.get("decision")
            if not isinstance(decision, dict) or not isinstance(decision.get("execution"), dict):
                log_errors += 1
                continue
            execution = decision["execution"]
            if execution.get("preview") or execution.get("stage") == "preview":
                continue
            phase = decision.get("phase")
            if (type(revision) is not int or active != revision or type(decision.get("revision")) is not int
                    or decision["revision"] != active or phase not in ("on_plan", "on_motion")):
                log_errors += 1
                continue
            if "callbacks" not in row:
                inferred = True
                callbacks = ["on_estimate", phase]
            else:
                callbacks = row["callbacks"]
                if callbacks != ["on_estimate", phase]:
                    log_errors += 1
                    continue
            for hook in callbacks:
                live[hook] += 1
        else:
            log_errors += 1

    complete = bool(sam_cells and installs and all(live.values()) and not log_errors)
    failed = log_errors or faults or validation_errors or cells > cells_ok
    return dict(
        status="complete" if complete else "error" if failed else "missing",
        protocol_ok=complete,
        cells=cells, cells_ok=cells_ok, sam_cells=sam_cells, plugin_installs=installs,
        on_estimate_inferred=inferred, **live,
        hook_faults=faults, hook_validation_errors=validation_errors, log_errors=log_errors,
    )
