"""JSON stdin only. All paths and action names are controlled by this runner."""

import os, json, sys, time, re
from pathlib import Path
import telemetry, evidence96
from port96 import ROOT, save, read, fingerprint
from rsi_worker import initialize, validate, pending
from actors96 import _component


def snapshot():
    now = time.time()
    data = []
    for d in Path("runs").iterdir():
        if not d.is_dir() or d.is_symlink() or not re.fullmatch("[a-zA-Z0-9_-]+", d.name):
            continue
        cached = d / "snapshot.closed.json"
        if cached.is_file():
            r = read(cached)
        else:
            r = telemetry.episode(d, now)
            if (d / "result.json").exists():
                result = read(d / "result.json")
                r.update(
                    {
                        k: result.get(k)
                        for k in (
                            "actual_seed",
                            "policy_revision",
                            "policySha256",
                            "caseSha256",
                            "category",
                        )
                    }
                )
                r["sources"] = (
                    fingerprint(read(d / "policy.json")["sources"])
                    if (d / "policy.json").exists()
                    else None
                )
                if not r["alive"] and r["state"] in ("finished", "invalid"):
                    save(cached, r)
        if r.get("g") == "libero" and (d / "selector.json").exists():
            r["cameraCalibration"] = read(d / "selector.json").get("cameraCalibration")
        data.append(r)
    lanes = {}
    for p in Path().glob("lane-*.log"):
        if not re.fullmatch(r"lane-[0-9]+", p.stem) or p.is_symlink():
            continue
        with p.open("rb") as f:
            f.seek(max(0, p.stat().st_size - 500))
            tail = f.read().decode(errors="replace").splitlines()
        if tail:
            # Never propagate arbitrary diagnostics or subprocess payloads.
            lanes[p.stem.split("-")[1]] = next(
                (
                    word
                    for word in ("paused", "drained", "waiting", "running", "ready")
                    if word in tail[-1].split()
                ),
                "idle",
            )
    return dict(
        ts=now,
        counts=dict(telemetry.Counter(r["state"] for r in data)),
        runs=data,
        lanes=lanes,
        queued=len(list(Path("queue").glob("*.json"))),
        pending=sorted(pending()),
    )


def dispatch(q):
    action = q["action"]
    if action == "snapshot":
        return snapshot()
    if action == "evidence":
        return {t: evidence96.evidence(t) for t in q["tags"] if not t.startswith("h-")}
    if action == "drain":
        Path("DRAIN").touch()
        return True
    assert action == "submit" and not Path("DRAIN").exists()
    rev = q["revision"]
    assert rev == "base" or re.fullmatch(r"r[0-9]{2}", rev)
    policy = q["policy"]
    if set(policy) != {"guidance", "guards", "helpers"} or any(type(s) is not str for s in policy.values()):
        raise ValueError("Invalid RSI policy")
    if sum(map(len, policy.values())) > 4000 or (rev == "base" and any(policy.values())):
        raise ValueError("Keep baseline empty and policy size bounded")
    for library in ("guards", "helpers"):
        _component(policy[library], policy["guidance"])
    for job in q["jobs"]:
        validate(job, rev)
    d = Path("revisions") / rev
    d.mkdir(exist_ok=True)
    for key, name in [("guidance", "guidance.txt"), ("helpers", "helpers.py"), ("guards", "guards.py")]:
        content = q["policy"][key]
        if key != "guidance" and not content:
            assert not (d / name).exists()
            continue
        assert len(content) <= 4000
        f = d / name
        if f.exists():
            assert f.read_bytes() == content.encode("utf8")
        else:
            f.write_bytes(content.encode("utf8"))
    prior = pending() | {p.stem.split("-", 2)[2] for p in Path("done").glob("*.json")}
    added = []
    for n, job in enumerate(q["jobs"]):
        tag = job["tag"]
        if tag in prior or (Path("runs") / tag).exists():
            continue
        save(Path("queue") / f"10-{n:03d}-{tag}.json", job)
        prior.add(tag)
        added.append(tag)
    return added


if __name__ == "__main__":
    import fcntl

    os.chdir(ROOT)
    os.umask(0o077)
    initialize()
    q = json.load(sys.stdin)
    with open("rpc.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        print(json.dumps(dispatch(q), allow_nan=False))
