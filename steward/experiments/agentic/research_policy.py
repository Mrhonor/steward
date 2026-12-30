"""Full replacement payloads are data on the controller and worker. Never import a proposal."""

import ast
import difflib
import json
import os
from pathlib import Path
import tomllib

from research_workspace import EXPLORER_PROMPT, TOOL_CONFIG, readable_files, validate_patch, patch_sha256


def source():
    return Path(os.getenv("STEWARD_SOURCE") or Path(__file__).resolve().parents[2]).resolve()


def original(name):
    path = source() / name
    return path.read_text(encoding="utf8") if path.exists() else ""


def manifest():
    return patch_sha256({name: original(name) for name in readable_files(source())})


def encode(changes):
    validate_patch(source(), changes)
    if TOOL_CONFIG in changes:
        from research_tool_schema import validate_tools

        validate_tools(changes[TOOL_CONFIG])
    return json.dumps(
        dict(source=manifest(), changes=changes), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


def decode(payload):
    data = json.loads(payload)
    if not isinstance(data, dict) or "changes" not in data or encode(data["changes"]) != payload:
        raise ValueError("Research source tree or payload does not match")
    return data["changes"]


def compact(value):
    """No full robot file blobs in actor prompts or nested history."""
    if isinstance(value, list | tuple):
        return [compact(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for k, v in value.items():
        if k == "robot" and "core" in value and isinstance(v, str):
            c = json.loads(v)["changes"]
            out[k] = dict(paths=sorted(c), sha256=patch_sha256(c))
        else:
            out[k] = compact(v)
    return out


def diff(before, after):
    left, right = (json.loads(p["robot"])["changes"] for p in (before, after))
    lines = []
    for name in sorted(left.keys() | right.keys()):
        old = left[name] if name in left else original(name)
        new = right[name] if name in right else original(name)
        lines.extend(
            difflib.unified_diff(
                old.splitlines(), new.splitlines(), "before/" + name, "after/" + name, n=4, lineterm=""
            )
        )
    if before.get("guidance", "") != after.get("guidance", ""):
        lines.extend(difflib.unified_diff(
            before["guidance"].splitlines(), after["guidance"].splitlines(),
            "before/guidance.txt", "after/guidance.txt", n=4, lineterm=""))
    return "\n".join(lines)


def explorer_text(files):
    """Real startup instructions with a placeholder for the independent operator task."""
    from lite_policy import render
    changes = json.loads(files["robot"])["changes"]
    body = changes[EXPLORER_PROMPT] if EXPLORER_PROMPT in changes else original(EXPLORER_PROMPT)
    return render("<operator task>", body, files["guidance"], bidirectional=True)


def prompt_review(parent, frozen, files):
    """Use exactly the launcher's assembly, including omissions and the VLM notice."""
    current = explorer_text(files)
    return dict(candidate=current, changed_from_parent=current != explorer_text(parent),
                changed_from_frozen=current != explorer_text(frozen))


def semantic(changes):
    def parse(name, text):
        if name == EXPLORER_PROMPT:
            return " ".join(text.split())
        if name.endswith(".py"):
            return ast.dump(ast.parse(text))
        if name.endswith(".toml"):
            return tomllib.loads(text)
        return json.loads(text or "{}")

    return {k: parse(k, v) for k, v in changes.items() if parse(k, v) != parse(k, original(k))}


def validate_delta(parent, frozen, candidate):
    from actors96 import _validate_native_change, validate_lite, _CORE_FILES
    from lite_policy import split_guidance

    validate_lite(candidate)
    changes = decode(candidate["robot"])
    if candidate in (parent, frozen):
        return
    # An inherited @omit must still resolve after the base text changes.
    explorer_text(candidate)
    if candidate["robot"] == parent["robot"]:
        plain = lambda p: {k: p[k] for k in _CORE_FILES}
        _validate_native_change(plain(candidate), plain(parent), plain(frozen))
        if all(candidate[k] != parent[k] for k in ("helpers", "guards")) and any(
            candidate[k] for k in ("helpers", "guards")
        ):
            raise ValueError("Change only one library")
    else:
        if any(candidate[k] != parent[k] for k in _CORE_FILES if k != "guidance"):
            raise ValueError("A robot edit may include Explorer instructions, not a core or library rewrite")
        if ("recent" in split_guidance(parent["guidance"])[0]) != (
                "recent" in split_guidance(candidate["guidance"])[0]):
            raise ValueError("Keep the recent-programs runtime switch separate from robot edits")
        before = semantic(decode(parent["robot"]))
        after = semantic(changes)
        edited = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
        code = edited - {EXPLORER_PROMPT}
        if "src/steward/ego/lite_execution_policy.py" in code and len(code) > 1:
            raise ValueError("Isolate an execution policy change from other source edits")
        if not edited or (not code and explorer_text(parent) == explorer_text(candidate)):
            raise ValueError("Formatting-only change")
    for p in (parent, frozen):
        if len(diff(p, candidate)) > 48000:
            raise ValueError("Narrow the research question. The Verifier must see the complete diff.")
