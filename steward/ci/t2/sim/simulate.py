"""Trusted simulator process. Only the pinned validation catalog chooses the command."""
from pathlib import Path
import os
import sys
import tomllib

WORK = Path(os.environ["T2_RUN"])
ROOT = Path("/home/steward-benchmarks")
sys.path.insert(0, "/opt/ci")
import cases


def command(group, index, output):
    raw = (ROOT/"config/benchmark-splits.v2.json").read_bytes()
    cases.validate(raw)
    scene = tomllib.loads((ROOT/"scenarios/benchmark-scenes.toml").read_text())["scene"][group]
    params = dict(scene["params"], **cases.selector(group, index))
    if group == "robocasa":
        params["seed"] = str(cases.KITCHENS[index])
    body = scene.get("suite_bodies", {}).get(params.get("suite"), scene["body"])
    values = dict(params, root=str(ROOT), python=str(ROOT / scene["python"]), body=body)
    env = {k: v.format_map(values) for k, v in scene.get("env", {}).items()}
    env.update(STEWARD_BODY=body, STEWARD_BENCH_RENDERER="npu_tex", NPU_DEVICE="0",
               ASCEND_RT_VISIBLE_DEVICES="0", STEWARD_NPU_SRC="/opt/t2/npu/src",
               STEWARD_NPU_TEX_VENDOR="/opt/steward-ci-t2/vendor", STEWARD_NPU_PYTHON="/opt/t2/socket-python",
               STEWARD_NPU_TEX_PYTHON="/opt/t2/socket-python", STEWARD_NPU_TEX_CACHE=str(WORK/"cache"),
               STEWARD_NPU_TEX_MEMORY_FRACTION="0.22", STEWARD_NPU_HBM_BUDGET_MB="13500",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONHASHSEED="0",
               HOME="/tmp", TMPDIR=str(WORK/"temp"), PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = "/opt/t2/npu/src:" + env.get("PYTHONPATH", "")
    if group == "libero":
        # The benchmark uses MuJoCo 2.3. The exporter runs in a separate MuJoCo 3 process.
        env["STEWARD_RENDER_SIDECAR"] = "1"
        env["LB_SIDE_PY"] = "/usr/local/bin/python3"
        env["LB_SIDE_PYTHONPATH"] = ":".join(["/opt/t2/npu/src", str(ROOT/"envs/rc-extra"),
          str(ROOT/"envs/rc-pinned"), str(ROOT/"envs/rc-site"), "/packages/common",
          "/packages/libs", str(ROOT/"envs/aloha/site"), "/packages/extra"])
    argv = [arg.format_map(values) for arg in scene["port"]]
    return argv + ["--port", "18660", "--out", str(output)], env


def main():
    group, index = sys.argv[1], int(sys.argv[2])
    argv, env = command(group, index, WORK/"episode")
    os.chdir(ROOT)
    os.environ.update(env)
    print("Starting trusted simulator", group, index, "npu_tex", flush=True)
    os.execv(argv[0], argv)


if __name__ == "__main__":
    main()
