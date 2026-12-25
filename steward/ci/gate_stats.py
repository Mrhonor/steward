"""Extract bounded display counts from successful ARM logs. The container exit code owns the verdict."""

from io import BytesIO
import re


# run.sh invokes only sam_check.py without pytest's quiet flag.
STAGES = ("usd", "sam", "core", "toy", "texture")
_EGL = b"MuJoCo EGL rendering passed"
_PASSED = re.compile(
    rb"(?:(=+) )?([1-9][0-9]{0,5}) passed"
    rb"(?:, [1-9][0-9]{0,5} deselected)?(?:, [1-9][0-9]{0,5} warnings?)?"
    rb" in [0-9]{1,6}\.[0-9]{2}s(?: \([0-9]{1,2}:[0-5][0-9]:[0-5][0-9]\))?(?(1) =+|)"
)


def valid(counts):
    """Only complete, positive test counts may appear in public summaries."""
    return (isinstance(counts, dict) and len(counts) == len(STAGES)
            and all(type(counts.get(key)) is int and 0 < counts[key] < 1_000_000 for key in STAGES))


def parse(output: bytes) -> dict:
    """Return all five pytest counts in run.sh order, or no counts for incomplete or ambiguous output."""
    egl = False
    counts = {}
    for raw in BytesIO(output):
        line = raw.rstrip(b"\r\n")
        if line == _EGL:
            if egl:
                return {}
            egl = True
            continue
        match = _PASSED.fullmatch(line)
        if match:
            if not egl or len(counts) == len(STAGES):
                return {}
            stage = STAGES[len(counts)]
            if bool(match[1]) != (stage == "sam"):
                return {}
            counts[stage] = int(match[2])
    return counts if valid(counts) else {}


def summary(counts) -> str:
    """Use the original success message when the stage breakdown is unavailable."""
    if not valid(counts):
        return "Steward core, USD, toy, live SAM and texture checks passed"
    return (f"{sum(counts.values())} passed | USD {counts['usd']} | SAM {counts['sam']} | "
            f"Core {counts['core']} | Toy {counts['toy']} | Texture {counts['texture']} | EGL OK")
