"""Launch a private T2 worker and a trusted simulator for a single validation case."""
import logging
from pathlib import Path
import subprocess

import cases
import worker

ROOT = Path("/opt/steward-ci-t2")
DATA = Path(__file__).resolve().parent / "extensions"
CANN = Path("/usr/local/Ascend/cann-8.5.2")


def service(unit, group):
    """Keep host NPU access and the binary renderer protocol outside the submitted checkout."""
    run = Path("/run") / unit
    properties = [
        "User=nobody", "Group=nobody", f"WorkingDirectory={run}", f"RuntimeDirectory={unit}",
        "Type=notify", "TimeoutStartSec=20", "RuntimeDirectoryMode=0700", "UMask=0077", "DevicePolicy=closed",
        "DeviceAllow=/dev/davinci0 rw", "DeviceAllow=/dev/davinci_manager rw",
        "DeviceAllow=/dev/devmm_svm rw", "DeviceAllow=/dev/hisi_hdc rw",
        "NoNewPrivileges=yes", "PrivateNetwork=yes", "CapabilityBoundingSet=",
        "CPUQuota=450%", "MemoryMax=16G", "TasksMax=320", "RuntimeMaxSec=3300",
        "TimeoutStopSec=15", "LimitCORE=0",
    ]
    subprocess.run(["/usr/bin/systemd-run", "-q", "--collect", "--unit", unit,
                    *(arg for value in properties for arg in ("-p", value)),
                    "/bin/bash", str(ROOT / "worker.sh"), group], check=True, timeout=30)
    return run


def container(name, label, image, network, mounts, extra, args):
    """The simulator owns a loopback-only network, shared with exactly one PR container."""
    volumes = [x for src, dst in mounts.items() for x in
               ("--mount", f"type=bind,src={src},dst={dst},readonly")]
    return worker.docker(
        "run", "-d", "--name", name, "--label", label, "--pull", "never",
        "--runtime", "runc", "--network", network, "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--user", "65534:65534",
        "--pids-limit", "512", "--cpus", "8", "--memory", "16g",
        "--memory-swap", "16g", "--read-only", "--tmpfs",
        "/tmp:rw,nosuid,nodev,exec,size=8g,mode=1777", "--log-driver", "local",
        "--log-opt", "max-size=4m", "--log-opt", "max-file=1", "--log-opt", "compress=false",
        *volumes, *extra, image, *args).decode("ascii")


def start_simulator(name, label, image, group, index):
    cases.selector(group, index)
    unit = name + "-t2"
    run = service(unit, group)
    mounts = {ROOT / "sim": "/opt/t2", ROOT / "npu": "/opt/t2/npu",
              ROOT / "vendor": str(ROOT / "vendor"), CANN: str(CANN),
              DATA / "inside": "/opt/ci", DATA / "bench": "/home/steward-benchmarks",
              DATA / "packages": "/packages"}
    cid = container(name + "-sim", label, image, "none", mounts,
                    ["--mount", f"type=bind,src={run},dst={run}",
                     "--mount", f"type=bind,src={run}/shm,dst=/dev/shm",
                     "--env", f"T2_RUN={run}", "--entrypoint", "/usr/local/bin/python3"],
                    ["-I", "-u", "/opt/t2/simulate.py", group, str(index)])
    try:
        frame = worker.docker("exec", cid, "/usr/local/bin/python3", "-I", "/opt/t2/probe.py", timeout=390)
        if not frame.startswith(b"T2_OK renderer=npu_tex "):
            raise ValueError("No T2 frame received")
        subprocess.run(["/usr/bin/systemctl", "is-active", "--quiet", unit], check=True, timeout=10)
    except (OSError, ValueError, subprocess.SubprocessError):
        logging.error("NPU startup failed for %s/%d: %r", group, index, worker.docker("logs", cid)[-1800:])
        raise
    logging.info("%s/%d %s card=0", group, index, frame.decode("ascii"))
    return cid, run / "episode", frame


def start_agent(name, label, image, mounts, cid, score, group, index):
    # Only the score directory is shared. No T2 IPC, NPU devices or untrusted code in the simulator.
    return container(name, label, image, "container:" + cid, {**mounts, score: "/evaluation"},
                     ["--shm-size", "256m"], [group, str(index)])


def cleanup(name, label):
    """Reap both containers before the transient worker's private runtime directory disappears."""
    try:
        worker.cleanup(name, label)
    finally:
        try:
            worker.cleanup(name + "-sim", label)
        finally:
            unit = name + "-t2.service"
            if subprocess.run(["/usr/bin/systemctl", "is-active", "--quiet", unit], timeout=10).returncode == 0:
                subprocess.run(["/usr/bin/systemctl", "stop", unit], check=True, timeout=25)
