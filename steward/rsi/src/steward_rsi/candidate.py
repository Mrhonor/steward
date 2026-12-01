"""Limit RSI edits to reviewed robot behavior files and create a detached Git candidate."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .collaboration import CollaborationError, _commit


EGO = "steward/src/steward/ego/"
DSH = "steward/dsh/packages/"
ES_FILES = frozenset("""
decision_observation distance_localization grasp_binding hand_observation inhand
localization_feedback memory_checkpoint pose_ekf session_faces session_identity
session_inventory session_observation wrist_observation
""".split())
EH_FILES = frozenset("""
look_timeout motion_policy navigation_escape procedure_advice reflection
""".split())
SKILL_FILES = frozenset("""
assemble assembly_destination assembly_final_pose assembly_landing assembly_motion
assembly_outcome assembly_precision assembly_quick assembly_release_height assembly_session
axial_release box_placement cobot_skills directed_orientation driver_contact fasten fasten_align
fasten_delivery fasten_driver fasten_identity fasten_landing fasten_lower fasten_plan
fasten_release fasten_seat fasten_sequence fasten_simple fasten_supply fasten_target
flip_grasp grasp_endpoints insertion_search place_surface placement_ready
placement_support_margin placement_xy_compensation preconditions relative_entrance_servo
release_conditions release_height release_plane skill_catalog skills tip_entry_servo wiping
""".split())
HARNESS_PACKAGES = frozenset({"dsh-ego-reflection"})


class CandidateEditError(CollaborationError):
    """An Evolver replacement cannot be applied to the selected baseline text."""


def edit_scope(name: str) -> str:
    """Return the reviewed capability area for a canonical repository path."""
    path = PurePosixPath(name)
    if (path.as_posix() == name and ".." not in path.parts and not path.is_absolute() and
            re.fullmatch(r"[a-zA-Z0-9_./-]+", name)):
        if name.startswith(EGO) and path.parent.as_posix() == EGO.rstrip("/") and path.suffix == ".py":
            for area, stems in (("es", ES_FILES), ("eh", EH_FILES), ("skill", SKILL_FILES)):
                if path.stem in stems:
                    return area
        if name.startswith(DSH) and path.suffix == ".ts" and not path.name.endswith(".d.ts"):
            package, *rest = path.relative_to(DSH).parts
            if package in HARNESS_PACKAGES and len(rest) >= 2 and rest[0] == "src":
                return "harness"
    raise CollaborationError(f"path outside the RSI edit scope: {name}")


def _git(*args: str, data: bytes | None = None, index: Path | None = None) -> bytes:
    env = os.environ | {"GIT_INDEX_FILE": str(index)} if index is not None else None
    result = subprocess.run(["git", "--no-replace-objects", *args], input=data, capture_output=True,
                            env=env, timeout=30)
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise CollaborationError(f"git {args[0]} failed: {detail}")
    return result.stdout


@dataclass(frozen=True)
class EditTarget:
    """The editable line window in a regular source blob from the baseline commit."""

    path: str
    scope: str
    text: str
    start: int
    end: int

    def context(self) -> dict:
        """Return the only part of the blob sent as editable source to Evolver."""
        return {"scope": self.scope, "text": self.text[self.start:self.end]}


def read_targets(baseline: str, specs: list[str]) -> dict[str, EditTarget]:
    """Read explicitly selected tracked files or inclusive line windows (path@first:last)."""
    baseline = _commit(baseline)
    targets = {}
    for spec in specs:
        name, marker, window = spec.partition("@")
        scope = edit_scope(name)
        if name in targets:
            raise CollaborationError(f"select one edit window per path: {name}")
        entry = _git("ls-tree", "-z", baseline, "--", name).split(b"\t", 1)
        if len(entry) != 2 or entry[1] != name.encode() + b"\0":
            raise CollaborationError(f"edit path must exist at the baseline: {name}")
        mode, kind, blob = entry[0].decode("ascii").split()
        if (mode, kind) != ("100644", "blob"):
            raise CollaborationError(f"edit path must be a regular non-executable file: {name}")
        text = _git("cat-file", "blob", blob).decode("utf-8")
        start, end = 0, len(text)
        if marker:
            match = re.fullmatch(r"([1-9][0-9]*):([1-9][0-9]*)", window)
            lines = text.splitlines(keepends=True)
            if match is None or not 1 <= int(match[1]) <= int(match[2]) <= len(lines):
                raise CollaborationError(f"invalid edit line window: {spec}")
            start = sum(map(len, lines[:int(match[1]) - 1]))
            end = start + sum(map(len, lines[int(match[1]) - 1:int(match[2])]))
        targets[name] = EditTarget(name, scope, text, start, end)
    return targets


def _checked_diff(baseline: str, revision: str) -> dict[str, str]:
    changes = _git("diff-tree", "-r", "--no-renames", "--no-commit-id", "--raw", "-z", baseline, revision)
    fields = iter(changes.decode("utf-8").split("\0")[:-1])
    paths = {}
    for metadata, name in zip(fields, fields, strict=True):
        paths[name] = edit_scope(name)
        old, new, _, _, status = metadata.split()
        if (old, new, status) != (":100644", "100644", "M"):
            raise CollaborationError(f"RSI only permits text edits to an existing regular file: {name}")
    if not paths:
        raise CollaborationError("candidate commit must change at least one permitted capability file")
    return paths


def check_candidate_scope(baseline: str, candidate: str) -> None:
    """Verify the same restricted file scope for both generated and external candidates."""
    _checked_diff(f"{_commit(baseline)}^{{commit}}", f"{_commit(candidate)}^{{commit}}")


def _replacements(targets: dict[str, EditTarget], edits) -> dict[str, str]:
    if not isinstance(edits, list) or not edits:
        raise CandidateEditError("Evolver must supply a nonempty edits list")
    updated = {}
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"path", "before", "after"}:
            raise CandidateEditError("each edit must supply exactly path, before, and after")
        name, before, after = (edit[key] for key in ("path", "before", "after"))
        if not all(isinstance(value, str) and "\0" not in value for value in (name, before, after)):
            raise CandidateEditError("edit fields must be text without NUL characters")
        if name not in targets or name in updated:
            raise CandidateEditError(f"edit must target a selected path once: {name}")
        target = targets[name]
        snippet = target.text[target.start:target.end]
        position = snippet.find(before)
        if not before or before == after or position < 0 or snippet.find(before, position + 1) >= 0:
            raise CandidateEditError(f"edit anchor must match exactly once in the selected baseline text: {name}")
        start = target.start + position
        content = target.text[:start] + after + target.text[start + len(before):]
        if name.endswith(".py"):
            try:
                ast.parse(content, filename=name)
            except SyntaxError as error:
                raise CandidateEditError(f"candidate Python syntax error in {name}:{error.lineno}: {error.msg}") from error
        updated[name] = content
    return updated


def create_candidate(baseline: str, targets: dict[str, EditTarget], edits) -> dict:
    """Apply checked edits to an isolated index and retain a single-parent commit under a private ref."""
    baseline = _commit(baseline)
    updated = _replacements(targets, edits)
    with tempfile.TemporaryDirectory(prefix="steward-rsi-index-") as directory:
        index = Path(directory) / "index"
        _git("read-tree", f"{baseline}^{{commit}}", index=index)
        for name, content in updated.items():
            blob = _git("hash-object", "-w", "--no-filters", "--stdin", data=content.encode()).decode().strip()
            _git("update-index", "--add", "--cacheinfo", f"100644,{blob},{name}", index=index)
        tree = _git("write-tree", index=index).decode().strip()
        paths = _checked_diff(baseline, tree)
        if paths.keys() != updated.keys():
            raise CollaborationError("candidate diff differs from the requested edits")
        commit = _git("commit-tree", tree, "-p", baseline, "-m", "RSI: Evolver candidate").decode().strip()
        ref = f"refs/steward-rsi/candidates/{commit}"
        try:
            _git("update-ref", ref, commit, "")
        except CollaborationError:
            if _git("for-each-ref", "--format=%(objectname)", ref).decode().strip() != commit:
                raise
    return {"commit": commit, "ref": ref, "files": paths}
