"""Check one PR's settings locally or probe its source archive in a networkless container."""

import json
import os
from pathlib import Path
import sys
import tarfile

LIMIT = 16 * 1024
FIELDS = {
    "version": ("1",),
    "engine.name": ("stock", "universal", "universal_lite", "universal_plus", "direct_macro"),
    "model.name": ("deepseek-flash",),
    "model.reasoning_effort": ("low", "medium", "high"),
    "tools.mode": ("native",),
    "assembly.profile": ("off",),
    "perception.handoff_pixels_fix": ("auto", "on", "off"),
    "world_icl": ("auto", "off"),
}


class Invalid(ValueError):
    """Safe diagnostic for the public report, without user-provided values."""


def parse(raw):
    """Read a closed set of YAML scalars. Reject duplicate keys, aliases and extra fields."""
    import yaml

    if len(raw) > LIMIT:
        raise Invalid("file exceeds 16 KiB")
    try:
        # BaseLoader keeps on/off as strings. Reject aliases before building any data.
        for event in yaml.parse(raw, Loader=yaml.BaseLoader):
            if getattr(event, "anchor", None) or getattr(event, "tag", None):
                raise Invalid("YAML anchors and tags are unsupported")
        root = yaml.compose(raw, Loader=yaml.BaseLoader)
    except (yaml.YAMLError, RecursionError, UnicodeError) as exc:
        raise Invalid("invalid YAML") from exc

    values = {}

    def visit(node, prefix=""):
        if not isinstance(node, yaml.MappingNode):
            raise Invalid("expected a mapping")
        seen = set()
        for key, value in node.value:
            if not isinstance(key, yaml.ScalarNode) or not key.value.isidentifier():
                raise Invalid("invalid field name")
            if key.value in seen:
                raise Invalid("duplicate field")
            seen.add(key.value)
            name = prefix + key.value
            if any(k.startswith(name + ".") for k in FIELDS):
                visit(value, name + ".")
            elif name in FIELDS or name == "guidance":
                if not isinstance(value, yaml.ScalarNode):
                    raise Invalid(f"expected text for {name}")
                values[name] = value.value
            else:
                raise Invalid("unknown field; check the supported settings")

    visit(root)
    for name, allowed in FIELDS.items():
        if values.get(name) not in allowed:
            raise Invalid(f"set {name} to " + " or ".join(allowed))
    guidance = values.setdefault("guidance", "")
    if len(guidance) > 4096 or any(ord(c) < 32 and c not in "\n\t\r" for c in guidance):
        raise Invalid("guidance must be plain text up to 4096 characters")
    return values


def from_archive(path):
    """Inspect the same steward subtree as the episode, without extracting PR code."""
    raw = None
    has_reader = False
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            tail = member.name.partition("/")[2]
            if tail == "steward/ci/experiment.py":
                has_reader = True
            if tail != "steward/ci/experiment.yaml":
                continue
            if raw is not None or not member.isfile() or not 0 < member.size <= LIMIT:
                raise Invalid("expected one regular file up to 16 KiB")
            with archive.extractfile(member) as stream:
                raw = stream.read(LIMIT + 1)
    if raw is None:
        if has_reader:
            raise Invalid("missing file")
        # Branches predating both files retain the original reviewed settings.
        return parse(Path(__file__).with_name("experiment.yaml").read_bytes()), "legacy"
    return parse(raw), "PR"


def describe(values, source):
    """Only publish validated enum choices, never free-form guidance."""
    return (f"{source} {values['engine.name']} / {values['model.reasoning_effort']} / "
            f"ICL {values['world_icl']} / handoff {values['perception.handoff_pixels_fix']}"
            + (" / guidance" if values["guidance"] else ""))


def prepare(docker, image, archive):
    """Resolve once before allocating a simulator, provider relay or NPU lane."""
    folder = Path(__file__).resolve().parent
    raw = docker("run", "--rm", "--pull", "never", "--runtime", "runc", "--network", "none",
                 "--read-only", "--user", "65534:65534", "--cap-drop", "ALL",
                 "--security-opt", "no-new-privileges", "--memory", "512m", "--cpus", "1",
                 "--pids-limit", "24",
                 "--mount", f"type=bind,src={archive},dst=/source.tar.gz,readonly",
                 "--mount", f"type=bind,src={folder / 'experiment.py'},dst=/probe.py,readonly",
                 "--mount", f"type=bind,src={folder / 'experiment.yaml'},dst=/experiment.yaml,readonly",
                 "--entrypoint", "/usr/local/bin/python3", image, "-I", "/probe.py", "--archive",
                 timeout=120)
    result = json.loads(raw)
    if "error" in result:
        raise Invalid("experiment.yaml: " + result["error"])
    path = archive.with_name("experiment.json")
    path.write_text(json.dumps(result["values"]), encoding="ascii")
    path.chmod(0o444)
    # The private overlay is only mounted in job containers. Reports retain enum fields.
    values = result["values"]
    return {"source": result["source"], **{k: values[k] for k in FIELDS},
            "guidance": bool(values["guidance"]), "profile": "ego", "provider": "deepseek-official",
            "segmentation": "SAM3", "split": "validation", "split_version": "v2"}


def configure(values, home):
    """Set the Ego child environment and the effective DSH overlay before importing PR modules."""
    os.environ["STEWARD_EGO_ENGINE"] = values["engine.name"]
    os.environ["STEWARD_ASSEMBLY_PROFILE"] = values["assembly.profile"]
    handoff = values["perception.handoff_pixels_fix"]
    if handoff == "auto":
        os.environ.pop("STEWARD_HANDOFF_PIXELS_FIX", None)
    else:
        os.environ["STEWARD_HANDOFF_PIXELS_FIX"] = "1" if handoff == "on" else "0"
    if values["world_icl"] == "off":
        os.environ["STEWARD_WORLD_ICL"] = "0"
    else:
        os.environ.pop("STEWARD_WORLD_ICL", None)
    patch = [
        {"id": "agent-default-model", "config": {"provider": "deepseek-official",
         "model": values["model.name"], "reasoningEffort": values["model.reasoning_effort"]}},
        {"id": "session-title-llm", "disabled": True},
        {"id": "tools", "config": {"mode": values["tools.mode"]}},
    ]
    (home / "cordis.patch.yml").write_text(json.dumps(patch) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--archive"]:
        try:
            settings, label = from_archive("/source.tar.gz")
            print(json.dumps(dict(values=settings, source=label)))
        except Invalid as error:
            print(json.dumps(dict(error=str(error))))
    else:
        try:
            settings = parse(Path(__file__).with_name("experiment.yaml").read_bytes())
        except (OSError, Invalid) as error:
            sys.exit(f"experiment.yaml: {error}")
        print(describe(settings, "PR"))
