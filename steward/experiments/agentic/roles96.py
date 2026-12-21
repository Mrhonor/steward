"""Each inference uses a fresh temporary directory. Only selected public data is supplied."""

from link96 import ROOT, STATE, load, save
import time
from actors96 import evolve, review
import hashlib

if not __debug__:
    raise RuntimeError("RSI integrity checks require Python without -O")
CAT = ROOT / "public_catalog.json"
assert (
    hashlib.sha256(CAT.read_bytes()).hexdigest()
    == "d1d1795cfb0ba03f659670459e5bbb3f833fc599a072dba82040073304cc70f9"
)
public = load(CAT)
base = dict(guidance="", helpers="", guards="")


def note(n, stage, complete=False):
    path = STATE / "progress.json"
    old = load(path) if path.exists() else {}
    if old.get("stage") != stage or bool(old.get("complete")) != complete:
        print(time.strftime("%H:%M:%S"), stage, flush=True)
        save(
            path,
            dict(
                round=n,
                stage=stage,
                complete=complete,
                events=(old.get("events", []) + [time.strftime("%H:%M:%S") + " " + stage])[-32:],
            ),
        )


def path(n, name):
    return STATE / f"r{n:02d}-{name}.json"


def model(n, kind, fn, inputs, history):
    f = path(n, kind)
    if f.exists():
        return load(f)
    feedback = list(history)
    for attempt in range(3):
        try:
            result = fn(*inputs, feedback)
            return save(f, result)
        except (ValueError, RuntimeError, SyntaxError) as exc:
            print(type(exc).__name__, str(exc)[:180], flush=True)
            if attempt == 2:
                raise
            feedback.append(dict(format_error=str(exc)[:160], requirement="请按输出格式和可用的接口重做。"))
            time.sleep(3)


def propose(n, parent, history):
    evidence = load(path(n, "evidence"))
    note(n, f"第 {n} 轮 · Evolver 生成候选")
    candidate = model(n, "proposal", evolve, (evidence, parent), history)
    note(n, f"第 {n} 轮 · Verifier 独立预审并构造反例")
    checked = model(n, "review", review, (evidence, parent, candidate, public), history)
    if checked["approve"]:
        note(n, f"第 {n} 轮 · 已封存 {len(checked['checks'])} 条新反例")
    else:
        note(n, f"第 {n} 轮 · 预审未通过")
    return candidate, checked
