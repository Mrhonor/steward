"""A separate public, reproducible defect test. Never alters a robot task score."""
import ast
import hashlib
import json
import math
import re
import subprocess

import link96
from baseline96 import policysha
from research_policy import decode
from research_workspace import patch_sha256

VERSION = "invariant-v1"
GUIDANCE = """
Start by asking what can be removed. If you discover a clear contract violation,
isolate the minimal repair relative to the frozen baseline. Remove unrelated inherited
changes. Supply an independent source of truth, a failing input, an unaffected control
and a falsifier. A verified correction can advance on a tie after independent checks.
Never bundle a strategy, new behavioral prescription or task hint with such a fix.
Behavioral improvements still compete on repeated net gains. You cannot certify yourself.
"""
_FIELDS = ("observed", "reference", "control", "control_reference")
_HEX = re.compile("[a-f0-9]{64}")

REVIEW = """
A pure correctness fix may advance with no measurable success gain. Default repair.mode
to 'none' (empty program and tag, frames [], tolerance 0) for ordinary improvements,
speculation, or mixed changes. For a trial which ONLY restores a well-defined interface,
physical constraint, unit, coordinate or implementation contract, you may choose 'measure'.
Review the entire delta from frozen. No unrelated inherited changes, strategy nudges,
prescriptions to Explorer, scoring changes or weakened safeguards. Ask for a clean revision
when needed. State the independent source of truth, defective behavior and negative control.
For this route the effectiveness prediction may be a corrected measurement or interface
with unchanged task outcomes. State that expectation explicitly. Unknowns are neutral.
As Verifier, author an independent deterministic Python regression test, <=12000 UTF-8 bytes.
Run the affected implementation on a concrete nontrivial input and a different unaffected
control. Use an independent reference. Never inspect source versions, score outcomes, branch
on revision, rely on a candidate's declared success, or print precomputed outcomes. You can
reuse observed public input, not a proposed test's answer. Use tag="" and frames=[] for
synthetic inputs or one public tag from evidence with its frame indices. The same program
will run twice per version in fresh public CPU diagnostic sandboxes, on frozen and candidate.
Print only a JSON object with exactly four nonempty finite numeric arrays: observed,
reference, control, control_reference. Report actual values or measured errors in stated
units. Use a justified absolute tolerance (zero for discrete checks). The two references
must be identical across versions, the control must be correct and unchanged. If you cannot
write a valid test use none. This optional check cannot award robot successes.
"""
FINAL = """
Independently recheck the repair certificate against the full frozen diff, original contract,
test source, paired observations and public outcomes. Set repair_assessment.approved true
only if this entire delta is an isolated, transferable correction, the test measures the
actual defective behavior against an independent reference and a meaningful negative control,
and there is no credible regression caused by the repair. Reject tautologies, fabricated
outputs, unrelated inherited edits, or a strategy bundled with a fix. Explain the evidence.
Unknown behavioral counterexamples alone are neutral. Approval does not imply task gains.
"""


def schema(obj, text):
    return obj(mode={"type": "string", "enum": ["none", "measure"]}, reason=text,
               program={"type": "string", "maxLength": 12000}, tag={"type": "string"},
               frames={"type": "array", "maxItems": 6, "items": {"type": "integer", "minimum": 1}},
               tolerance={"type": "number", "minimum": 0})


def enabled(state):
    f = state / "protocol.json"
    record = link96.load(f) if f.is_file() else {}
    return record.get("correctness") == VERSION and record.get("rules") == "transfer-v4"


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return _hash(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _number(x):
    return type(x) in (float, int) and abs(x) < 1e100 and math.isfinite(x)


def _unique(pairs):
    _require(len(pairs) == len(dict(pairs)), "Duplicate measurement")
    return dict(pairs)


def measurement(receipt, patch, test):
    """Validate trusted worker metadata separately from untrusted program output."""
    text = receipt["stdout"]
    _require(receipt["ok"] is True and receipt["exit_code"] == 0 and receipt["reason"] == "finished"
             and receipt["truncated"] is False and receipt["timed_out"] is False
             and not receipt.get("png") and not receipt["stderr"], "Unclean diagnostic")
    _require(receipt["program_sha256"] == _hash(test["program"].encode())
             and receipt["robot_sha256"] == patch_sha256(patch)
             and receipt["stdout_sha256"] == _hash(text.encode()) and receipt["stderr_sha256"] == _hash(b""),
             "Diagnostic digest mismatch")
    fields = ("exit_code", "reason", "ok", "timed_out", "truncated", "stdout", "stderr",
              "stdout_sha256", "stderr_sha256")
    _require(receipt["sha256"] == digest({k: receipt[k] for k in fields}), "Invalid diagnostic result")
    expected = "evidence/" + test["tag"] if test["tag"] else None
    _require(receipt["evidence"] == expected, "Wrong public episode")
    _require(re.fullmatch("sha256:[a-f0-9]{64}", receipt["image"]) and receipt["selected"] == test["frames"]
             and (bool(_HEX.fullmatch(receipt["index_sha256"])) if test["tag"]
                  else receipt["index_sha256"] is None), "Unexpected worker image or public input")
    packet = json.loads(text, object_pairs_hook=_unique)
    _require(isinstance(packet, dict) and set(packet) == set(_FIELDS), "Invalid measurement fields")
    for v in packet.values():
        _require(isinstance(v, list) and 1 <= len(v) <= 256 and all(_number(x) for x in v),
                 "Invalid numeric sample")
    return packet


def evaluate(test, patches, receipts):
    """Recompute the contrast. A successful process exit or a changed printout is insufficient."""
    tol = test["tolerance"]
    _require(_number(tol) and tol >= 0, "Invalid tolerance")
    _require(len(receipts) == 4 and len(patches) == 2 and patches[0] != patches[1], "Missing arms")
    values = [measurement(r, patches[i % 2], test) for i, r in enumerate(receipts)]
    _require(len({(r["image"], r["index_sha256"]) for r in receipts}) == 1, "Drifting input")
    old, new = values[:2]
    _require(values[:2] == values[2:], "Unstable measurements")
    _require(all(old[k] == new[k] for k in ("reference", "control_reference", "control")),
             "Reference or control drift")

    def err(a, b):
        _require(len(a) == len(b), "Unequal sample lengths")
        return max(abs(x - y) for x, y in zip(a, b))

    control = err(old["control"], old["control_reference"])
    before = err(old["observed"], old["reference"])
    after = err(new["observed"], old["reference"])
    _require(before > tol >= after and control <= tol, "Defect, correction or negative control not established")
    return dict(before=before, after=after, control=control, frozen=old, fixed=new)


def _prepare(base, parent, cand, review, state, n):
    from research_workspace import EXPLORER_PROMPT
    test = review["repair"]
    _require(review["decision"] == "trial" and review["abstraction"]["task_independent"] is True
             and review["transfer"]["plausible"] is True and review["native"]["transferable"] is True,
             "Missing independent scope review")
    _require(all(cand[k] == base[k] for k in ("core", "guidance", "guards", "helpers")),
             "Split unrelated policy changes")
    old, prior, new = (decode(p["robot"]) for p in (base, parent, cand))
    delta = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    # A clean rewrite may touch the same file as the previous draft. Never
    # carry an unchanged parent delta through this route. The Verifier sees
    # the entire frozen diff, including any retained edits within a file.
    _require(delta and EXPLORER_PROMPT not in delta and all(new.get(k) != prior.get(k) for k in delta),
             "Remove unrelated inherited files and isolate the repair")
    _require(test["reason"].strip() and 0 < len(test["program"].encode()) <= 12000, "Missing test")
    ast.parse(test["program"])
    tag, frames = test["tag"], test["frames"]
    _require(isinstance(frames, list) and len(frames) <= 6 and all(type(i) is int and i > 0 for i in frames)
             and frames == sorted(set(frames)), "Invalid public selection")
    host = "kitchen"
    if tag:
        from research_session import _host
        _require(tag in link96.load(state / f"r{n:02d}-evidence.json") and frames, "Not public round evidence")
        host = _host(tag)
    else:
        _require(tag == "" and not frames, "Unexpected evidence input")
    return [old, new], host, sorted(delta)


def certify(n, base, parent, cand, review, *, state):
    """Freeze Verifier's challenge before pilot. Recovery rechecks receipts without rerolling."""
    if not enabled(state) or review.get("repair", {}).get("mode") != "measure":
        return None
    _require(policysha(base) == link96.load(state / "protocol.json")["baseline"], "Wrong frozen baseline")
    prefix = state / f"r{n:02d}-repair"
    binding = dict(version=VERSION, round=n, baseline=policysha(base), candidate=policysha(cand),
                   parent=policysha(parent), review=digest(review))
    test = review["repair"]
    record = dict(binding=binding, challenge=test, frozen=base)
    plan = prefix.with_suffix(".json")
    if plan.is_file():
        _require(link96.load(plan) == record, "Changed repair binding")
    else:
        _require(not (state / f"r{n:02d}-plan.json").exists(), "Late repair nomination")
        link96.save(plan, record)
    final = state / f"r{n:02d}-repair-certificate.json"
    stored = link96.load(final) if final.exists() else None
    if stored and stored.get("passed") is False:
        return stored
    try:
        patches, host, paths = _prepare(base, parent, cand, review, state, n)
        receipts = []
        for i in range(4):
            path = state / f"r{n:02d}-repair-run-{i}.json"
            if not path.exists():
                _require(not final.exists(), "Missing sealed measurement")
                try:
                    receipt = link96.call(host, "diagnose", tag=test["tag"], frames=test["frames"],
                                          robot=patches[i % 2], program=test["program"])
                except (OSError, subprocess.TimeoutExpired) as exc:
                    # A transport error is not evidence. Local persistence errors still stop recovery.
                    result = dict(**binding, passed=False, reason=type(exc).__name__, run=i)
                    return link96.save(final, result)
                link96.save(path, receipt)
            receipts.append(link96.load(path))
            measurement(receipts[-1], patches[i % 2], test)
        measured = evaluate(test, patches, receipts)
        result = dict(**binding, passed=True, proof=digest([record, receipts]), paths=paths,
                      challenge=test, measurements=measured)
    except (KeyError, TypeError, ValueError, SyntaxError, OverflowError, RecursionError, RuntimeError) as exc:
        # Missing evidence makes only this alternative route unavailable.
        result = dict(**binding, passed=False, reason=type(exc).__name__)
    if stored is not None:
        _require(stored == result, "Changed repair evidence")
        return stored
    return link96.save(final, result)


def assessment(state, n, kind, inputs, run):
    """Bind a resumable public review to its exact challenge, observations and evidence."""
    review, data = inputs
    if "verified_repair" not in data:
        return run()
    _require(kind in ("verdict", "confirmation"), "Unexpected review phase")
    prefix = f"r{n:02d}-"
    def filename(label):
        return state / (prefix + label + ".json")

    archive = "pilot-results" if kind == "verdict" else "transfer"
    identity = dict(round=n, phase=kind, proof=data["verified_repair"]["proof"], review=digest(review),
                    inputs=digest(data), archive=digest(link96.load(filename(archive))))
    pin = filename("repair-" + kind + "-input")
    seal = filename("repair-" + kind + "-result")
    if pin.exists():
        _require(link96.load(pin) == identity, "Changed repair review input")
        _require(not seal.exists() or filename(kind).exists(), "Missing sealed repair review")
    else:
        _require(not filename(kind).exists() and not seal.exists(), "Unbound repair review")
        link96.save(pin, identity)
    vote = run()
    result = dict(input=digest(identity), response=digest(vote))
    if seal.exists():
        _require(link96.load(seal) == result, "Changed repair review")
    else:
        link96.save(seal, result)
    return vote


def endorsed(certificate, candidate, assessment):
    vote = assessment.get("repair_assessment", {})
    return bool(certificate and certificate.get("passed") is True
                and certificate.get("candidate") == candidate
                and _HEX.fullmatch(certificate.get("proof", ""))
                and vote.get("approved") is True and isinstance(vote.get("reason"), str) and vote["reason"].strip())


def approved(certificate, candidate, assessment, score):
    """Performance promotion remains separate. No repeated losses on the repair track."""
    return (endorsed(certificate, candidate, assessment) and score.get("stable_net") == 0
            and score.get("repeated_losses") == [] and score.get("repeated") == [])


def audit(state, n):
    """Recompute a public certificate from recorded bytes only. No imports from the archive."""
    from round_review import _policy_digest
    def read(suffix):
        return link96.load(state / f"r{n:02d}-{suffix}.json")

    _require(enabled(state), "Correction protocol not enabled")
    record = read("repair")
    cert = read("repair-certificate")
    draft = read("draft")
    frozen = record["frozen"]
    binding = record["binding"]
    review = read("decision")["review"]
    test = record["challenge"]
    _require(binding["version"] == VERSION and binding["round"] == n and review["repair"] == test
             and digest(review) == binding["review"] and test["mode"] == "measure"
             and review["decision"] == "trial" and binding["parent"] == read("input")["parent"]
             and _policy_digest(frozen) == binding["baseline"] == link96.load(state/"protocol.json")["baseline"]
             and _policy_digest(draft["policy"]) == draft["sha256"] == binding["candidate"],
             "Wrong repair version")
    patches = [json.loads(x["robot"])["changes"] for x in (frozen, draft["policy"])]
    paths = sorted(k for k in patches[0].keys() | patches[1].keys()
                   if patches[0].get(k) != patches[1].get(k))
    receipts = [read(f"repair-run-{i}") for i in range(4)]
    expected = dict(**binding, passed=True, proof=digest([record, receipts]), paths=paths,
                    challenge=test, measurements=evaluate(test, patches, receipts))
    _require(expected == cert, "Invalid correction certificate")
    for kind, archive in (("verdict", "pilot-results"), ("confirmation", "transfer")):
        if not (state / f"r{n:02d}-{archive}.json").exists():
            continue
        pin = read("repair-" + kind + "-input")
        _require(pin["round"] == n and pin["phase"] == kind and pin["proof"] == cert["proof"]
                 and pin["review"] == binding["review"] and pin["archive"] == digest(read(archive))
                 and read("repair-" + kind + "-result") == dict(input=digest(pin), response=digest(read(kind))),
                 "Mismatched public repair review")
    return cert
