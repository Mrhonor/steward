# Agentic experiment tools

Run these commands from the `steward/` directory in a checkout with Steward's Python and DSH workspace dependencies installed.

```bash
pnpm --dir dsh build
```

The normal DSH build registers Universal tools from the connected Ego service's `/ego/control` response. Universal requires `assemblyProfile=off`, `perceptionPython=true`, `runtimePlugins=true` and a boolean `explicitWaypoints`. Set `STEWARD_EGO_ENGINE` consistently for Ego and DSH before launching them.

| Value | Available actions |
| --- | --- |
| `stock` | Original native skills and the selected assembly profile. |
| `universal` | Native skills, online Python and the three callbacks. Robots with `explicitWaypoints=true` also offer `move_arms`, TCP and gripper actions, and a base action for RoboCasa. On these robots only explicit navigation and base commands can drive the base. |
| `bridge` | Experimental Bridge server and tools. Submit measured waypoints to `move_arms`, inline or via a current Python `program_id`. |

For a Bridge run or the cross-engine tests, install the Bridge dispatcher in an isolated DSH build. The installer updates only `dsh/packages/dsh-tool-ego/lib/index.js`. Repeating installation produces the same file. Reapply after rebuilding. Both Python commands accept a path to another compiled `dsh/` directory.

```bash
python -B experiments/agentic/install_dsh.py
python -B experiments/agentic/test_dsh.py
```

The tests exercise the built tools and runtime client with a loopback HTTP server. After creating the local profile with `bash prepare_profile.sh` in `experiments/agentic`, run `bash boot.sh check_request.py` there. It checks ordered tool definitions in the first model request for Bridge and Universal using an offline credential.

## Launch Universal

Start Steward Ego against an existing standard Robot Port. This example assumes a LIBERO Panda, local service configuration and a working Steward perception sandbox image. Use the body and port reported by the simulator. Leave `--body-controls` and `--action-cameras` off.

```bash
export STEWARD_SOURCE="$PWD"
export PYTHONPATH="$PWD/src:$PWD/rsi/src:$PWD"
export STEWARD_ASSEMBLY_PROFILE=off STEWARD_RUNTIME_PLUGINS=1
unset STEWARD_PYTHON_BELIEF_MODE STEWARD_RGBD_ESTIMATOR
export STEWARD_EGO_ENGINE=universal
export STEWARD_PERCEPTION_SERVICES=/path/to/services.toml
python -B -m steward.cli ego --robot-url http://127.0.0.1:7410 \
  --body libero-mounted-panda --api-port 7420 --out-dir "$(mktemp -d)" \
  --segmentation-config config/segmentation.toml
```

Point the built DSH Ego profile at that service. Before motion, complete an `ego_run_python(sam=true)` observation and install `on_estimate`, `on_plan` and `on_motion` together. Check sensor feedback after every action. Reusing Python source revokes previous waypoints and related receipts even on failure. Explicit waypoints have no automatic collision avoidance.

For research runs `STEWARD_RESEARCH_TOOLS_JSON` may declare up to four optional bounded scalar arguments for `ego_run_python`. The robot must implement the corresponding parameters. The harness validates them and preserves native argument and image handling.

## Offline Python checks

The tests use fake Robot Ports and the checked-in embodiment profiles. They need no simulator, model account, SAM service or sandbox container.

```bash
export PYTHONPATH="$PWD/src:$PWD/rsi/src:$PWD"
export STEWARD_SOURCE="$PWD" STEWARD_EGO_ENGINE=universal
export STEWARD_ASSEMBLY_PROFILE=off STEWARD_RUNTIME_PLUGINS=1
cd experiments/agentic
python -B -m unittest universal.test_universal_objects lite.test_lite_motion lite.test_lite_integration test_research_tool_schema
```

## Optional visual localization

Set `STEWARD_POINT_SAM_PORT` on the robot worker after starting the
[local point segmentation service](../../npu/POINT_SAM.md). When the robot
advertises `pointSegmentation`, DSH adds `ego_locate(target, camera?)`.
The service checks a target against RGB and a segmented region. The robot
uses the same camera packet for depth. Treat mixed or relative matches as
hypotheses and verify them with RGB-D. An abstention supplies no point.
Localization does not move the robot, edit tracks or replace the SAM and
callback checks required for scoring.
