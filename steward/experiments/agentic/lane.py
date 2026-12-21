"""One local worker per allocated physical NPU. Run from the episode root."""

import fcntl, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
from port96 import ROOT, read, save

from rsi_worker import groups, cards, initialize, validate


def say(*args):
    print(time.strftime("%F %T"), *args, flush=True)


def stage():
    if Path("DRAIN").exists():
        raise RuntimeError("Use a fresh worker directory after the queue drains")
    for n, c in enumerate(read("train_v2.json")["cases"]):
        g, i = c["benchmark"], c["index"]
        if g not in groups():
            continue
        tag = f"b-{g}-{i}"
        name = f"50-{n:03d}-{tag}.json"
        if (
            not any(
                list(Path(folder).glob("*-*-" + tag + ".json")) for folder in ("queue", "active", "done")
            )
            and not (ROOT / "runs" / tag).exists()
        ):
            save(Path("queue") / name, dict(g=g, i=i, tag=tag, revision="base"))


def claim():
    for f in sorted(Path("queue").glob("*.json")):
        target = Path("active") / f.name
        try:
            f.rename(target)
        except FileNotFoundError:
            continue
        return target


def ready(card):
    port = int(os.getenv("SAM_PORT_BASE", "36800")) + card
    d = Path("sam") / str(card)
    try:
        if read(d / "probe.json")["pid"] != int((d / "pid").read_text()):
            return False
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=6) as resp:
            return json.load(resp)["status"] == "ready"
    except (KeyError, TypeError, ValueError, OSError):
        return False


def run(card):
    if card not in cards():
        raise ValueError("NPU is not listed in SAM_CARDS")
    first_port = int(os.getenv("RSI_PORT_BASE", "37100")) + 100 * card
    if not 1024 <= first_port <= 65436:
        raise ValueError("RSI_PORT_BASE + 100 * card is outside the usable port range")
    lock = open(f"lane-{card}.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    Path(f"lane-{card}.pid").write_text(str(os.getpid()))
    start = time.time()
    spawned = False
    while not ready(card):
        if Path("DRAIN").exists() or time.time() - start > 10800:
            return
        r = subprocess.run(["bash", "sam/serve.sh", "start", str(card)], capture_output=True, text=True)
        if r.returncode:
            say(card, "waiting", "SAM start returned", r.returncode)
            time.sleep(30)
            continue
        spawned = spawned or "started " in r.stdout
        subprocess.run(["bash", "sam/serve.sh", "probe", str(card)], check=True)
    say(card, "ready")
    idle = time.monotonic()
    port = first_port
    failures = 0
    while not Path("DRAIN").exists() and time.monotonic() - idle < 7200:
        f = claim()
        if not f:
            time.sleep(4)
            continue
        job = read(f)
        rev, tag = job["revision"], job["tag"]
        validate(job, rev)
        assert (ROOT / "revisions" / rev / "guidance.txt").exists()
        env = dict(os.environ, RSI_REV=str(ROOT / "revisions" / rev), STEWARD_AGENT_SPLIT="train")
        env.pop("RSI_CASE", None)
        if "case" in job:
            path = ROOT / "active" / (tag + ".case")
            save(path, job["case"])
            env["RSI_CASE"] = str(path)
        job.update(card=card, began=time.time(), port=port)
        save(f, job)
        say("running", tag, card, port)
        with open(tag + ".log", "xb") as log:
            rc = subprocess.call(
                ["bash", "boot.sh", "trial.py", job["g"], str(job["i"]), str(card), str(port), tag],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        port += 2
        if port >= first_port + 100:
            port = first_port
        result = ROOT / "runs" / tag / "result.json"
        job.update(ended=time.time(), rc=rc)
        save(f, job)
        f.rename(Path("done") / f.name)
        say("finished", tag, rc)
        idle = time.monotonic()
        failures = 0 if rc == 0 else failures + 1
        if rc and (not result.is_file() or failures >= 2 or read(result)["reason"] == "startup_error"):
            say("paused after error", tag)
            if spawned:
                subprocess.run(["bash", "sam/serve.sh", "stop", str(card)], check=True)
            return
    if spawned:
        subprocess.run(["bash", "sam/serve.sh", "stop", str(card)], check=True)
    say(card, "drained")


if __name__ == "__main__":
    os.chdir(ROOT)
    os.umask(0o077)
    initialize()
    if sys.argv[1] == "stage":
        stage()
    else:
        run(int(sys.argv[1]))
