# Adapter audit: RoboCasa and SimplerEnv ports

Rule: the adapter is a pure translator. It may (1) read the official observation and repackage it, (2) report the
real robot on `/identity`, (3) translate a Steward command into the benchmark's official action space and step the
env, (4) report the official success. Anything else was removed.

Line numbers in sections 1 and 2 refer to the ports before this audit (`robocasa_port.py` 672 lines,
`simplerenv_port.py` 725 lines). Both files were rewritten; sections 3 and 4 describe what is left.

## 1. RoboCasa (`robocasa/robocasa_port.py`, before)

| Lines | What it did | What it changed | Now |
|---|---|---|---|
| 90-94, 342-389 | Cameras taken from the profile: `robot0_agentview_center`, `robot0_frontview` as `head_camera`/`wide_camera`, at 640x480, rendered by the port with `env.sim.render` | non-official cameras and image size | removed: the three cameras `create_env` configures, at its size, read from the official observation |
| 160-179 (native path) | `create_env(...)` without depth; port rendered depth itself | depth outside the official switch | `create_env(..., camera_depths=True)`; depth from the observation via robosuite's `get_real_depth_map` |
| 97-106 | Port's own constants: joint servo gains `KP`/`KD`, `MAX_JOINT_SPEED`, `MAX_LIFT_SPEED`, IK restart/reject thresholds, `HOLD_FORCE`, `SIDE_REST` IK seed | gains, speed limits, thresholds | removed |
| 395-430 `solve` | Port's own damped least-squares IK over torso + 7 joints, posture weighting, joint-range clamp | replaced the official OSC controller; hidden clamp | removed |
| 432-438 `_restarts` | IK retries from 8 random seeds (rng 0) | retries | removed |
| 440-447 `settle_posture`, 662-666 `--no-settle` | Opening move to the profile's stow pose (about 4 s) before serving | extra motion | removed |
| 449-479 `command` | IK on every planar command; `ikRejected` when the solve missed by more than 1 cm (command dropped) | rejection/correction behaviour | removed; the command becomes an OSC target, nothing is rejected silently |
| 481-519 `_control` | Port's own torque servo on the 7 arm joints with gravity compensation; torso servo with friction feed-forward (20000/1500/1000); base position servo with breakaway velocities; finger ctrl written directly | bypassed the official controller; own gains | removed; `env.step` with the official 12-D action |
| 521-540 `wait_until` | `mujoco.mj_step` directly at the physics rate | bypassed `env.step` (controller, observation, counters) | `env.step` at the official 20 Hz |
| 278-281 `base_pose` + `SHIFT` | Odometry at the profile pivot | frame change only | kept (translation, see §3) |
| 282-288 `virtual_joints` `lateral_error` | Extra field | not an official signal | removed |
| 296-304 `gripper` `holding` | Holding inferred from finger gap, actuator force and speed thresholds | inference beyond the observation | removed: `holding` is `null`, finger qpos reported |
| 304-330 `holdingHandle`, `_fingers_on_handle` | Scanned MuJoCo contacts against geoms named "handle" | privileged scene information on the robot port | removed |
| 542-556 `_score` | `_check_grasp` and `grasp_ever` | non-official metric | removed; only `_check_success()` after every `env.step` |
| 542 `_score` cadence | success polled every 0.1 s of sim time | not the official per-step check | per `env.step` |
| (none) | No horizon | stepping past the official episode end | `/clock/wait` returns HTTP 409 after `get_task_horizon(task)` steps or the first success, as `robocasa/utils/eval_utils.py` stops |
| 578-583 `_frame` | Evaluation video from `robot0_agentview_left` + non-official `head_camera` | non-official camera | the three official cameras |

## 2. SimplerEnv (`simplerenv/simplerenv_port.py`, before)

| Lines | What it did | What it changed | Now |
|---|---|---|---|
| 159-167, 302-305, 324-341 | Added a SAPIEN camera `steward_head_camera` from the profile, mounted on `link_camera`, checked against `overhead_camera` | extra camera | removed; `overhead_camera` from the official observation (with the official overlay) |
| 409-422 `_render` | Rendered the added camera (no overlay) | non-official image | removed |
| 171-181 | Constants: finger targets, `FINGER_EMPTY`, tick rate, ramp speeds, `ARM_JOINT_SPEED`, `JOINT_KI`/`JOINT_INT_MAX`, IK accept thresholds, `LATERAL_TOL`, `FOLD_CANDIDATES` | gains, speed limits, thresholds | removed |
| 453-460 `_ik` | Pinocchio IK, result clamped to joint limits | replaced the official controller; hidden clamp | removed |
| 462-480 `_fold_posture`, 482-500 `_solve` | Multi-seed IK with accept thresholds | retries | removed |
| 502-512 `settle_posture`, 710-714 `--no-settle` | Opening move to the profile's stow (7.5 s) | extra motion | removed |
| 343-353 `_base_frame`/`_turn_base`, 520-523 | Base command turned a virtual heading of the fixed-root robot | virtual body | kept for the heading only: a base command that turns the heading turns the vertical plane of the planar-arm targets about the profile pivot (the real root stays fixed, the action sent is still the official one); a base translation returns HTTP 400. Without it every Steward pick was refused, because Steward turns a fixed root in place before it reaches |
| 364-375 `joints` | Sideways tool error folded into the reported `reach` | reshaped proprioception | removed |
| 376-383 `gripper` | Holding inferred from finger angles with a latch | inference | `holding` from the official finger joint positions only: commanded closed, fingers stopped, and stopped short of where they meet on nothing (1.07 rad, measured); no latch. Steward's pick reads this field to tell a grasp from a miss |
| 533-564 `_tick` | Command ramps, IK at 30 Hz, joint rate limit, integral action on drive targets, `set_drive_target`, `set_qf(compute_passive_force)` | bypassed the official controller; added integral gain and gravity compensation | removed; `env.step` with the official 7-D action |
| 566-584 `wait_until` | `scene.step()` at 513 Hz, success every 171 substeps | bypassed `env.step` | `env.step` at 3 Hz; HTTP 409 after `max_episode_steps` (80) |
| 619-634 `_frame` | Evaluation video with the added camera | extra camera | official `overhead_camera` only |

## 3. Translations the ports make now

These are the only computations between Steward and the benchmark.

| Port | Translation | Uses |
|---|---|---|
| both | Steward planar arm target (lift = tool height above the floor, reach = forward distance from the profile pivot minus `tool_offset`, `lateral` fixed, wrist angles about tool-down) -> one tool pose in the world | profile numbers `base.pivot`, `arms[0].tool_offset`, `arms[0].lateral` |
| RoboCasa | Tool pose -> OSC delta: pose error between the commanded grip-site pose and the controller's reference (achieved pose in arm mode, its last goal in base mode), in the controller's `base` input frame (`robot0_right_center`), multiplied by `input_max/output_max` of the controller. The controller clips to its input range (0.05 m, 0.5 rad per step). Recomputed every `env.step` while the target stands | official controller parameters |
| RoboCasa | Base pose target (pivot x, y, yaw in the odometry frame) -> base velocity: pose error in the base frame divided by one control period, scaled the same way; `base_mode` +1 while a base error is sent, else -1; torso 0; gripper +1 closed / -1 open. Built with `composite_controller.create_action_vector` | official action layout |
| SimplerEnv | Tool pose -> `arm_pd_ee_delta_pose_align` action (`normalize_action=False`: metres and axis-angle in the root frame), error between the commanded pose and `obs["extra"]["tcp_pose"]`, recomputed every `env.step`; gripper +1 / -1 once on an open/close change, else 0 (`small_action_repeat_last_target`) | official controller config |
| both | Proprioception -> Steward's planar joints (inverse of the first row), plus the real joint positions | official tool pose / qpos |
| both | Official RGB and depth -> `/sensors/rgbd` (uint16 mm) and `/camera/rgb` (PNG; resized only when the caller asks for another size) | official observation |
| RoboCasa | Odometry reported at the profile pivot | frame change |
| both | `/sensors/kinematics`: joint encoders (as `/sensors`) and each official camera's pose relative to the reference camera (the first official camera = the profile's first camera), MuJoCo/SAPIEN camera axes -> OpenCV axes | official camera poses of the compiled model |

Tracking a standing target with a delta-action controller means sending a fresh delta every step; the port adds no
gain of its own (the error is sent at full size in the controller's units) and no rate limit.

## 4. Steward-side findings (gaps the adapter does not paper over)

| Gap | Effect in the ports |
|---|---|
| Steward commands a virtual planar arm (lift / reach / wrist angles) with a fixed sideways offset; it has no Cartesian or joint-space command | translated to one tool pose (§3); targets outside the arm's workspace are not reached and nothing reports why (the old IK rejection was removed) |
| No torso command (RoboCasa PandaOmron has a torso lift) | torso action is always 0; lift targets that need the torso are not reached |
| Steward's pick and place command `wrist_pitch` | RoboCasa: translated to the tool's pitch in the official OSC pose target (the tool stays level until a pitch is commanded) |
| Base translation on SimplerEnv's fixed-root Google Robot | HTTP 400 (a heading turn is translated, see section 2) |
| Steward reads `holding` one clock tick (0.33 s at 3 Hz) after a gripper command; the official SimplerEnv gripper takes up to 5 control steps to close | a SimplerEnv gripper command returns when the fingers have stopped (at most 6 official steps, counted against the episode) |
| Steward stands still for about 30 s of sim time (median 96 control steps) observing before its first arm command | under the official count this alone exceeds SimplerEnv's 80 steps; `SX_STEP_COUNT=motion` counts only the steps in which the robot is commanded to move and marks the result as not official |
| Steward expects `gripper.holding` | SimplerEnv: derived from the official finger joint positions (section 2). RoboCasa: derived from the official finger joint positions: commanded closed, fingers stopped, gap above 4 mm; a RoboCasa gripper command returns when the fingers have stopped (at most 20 official steps, counted against the episode) |
| Steward's built-in bodies only (`--body`); generated profiles cannot be loaded upstream | ports tested at port level (brain-free smokes) |
| RoboCasa official images are 128x128 (`create_env` default) | served at 640x480 by default, the size of Steward's Cobot cameras; `RC_CAMERA_SIZE=0` keeps 128x128 (the image size is the policy's choice in RoboCasa) and the record states it |
| Episode length: the official horizon applies from reset; Steward's own settle moves count against it | `/clock/wait` returns HTTP 409 after the horizon |

## 5. Rendering and runtime (current)

| Port | Item | Effect on the benchmark |
|---|---|---|
| RoboCasa | `STEWARD_BENCH_RENDERER=npu_tex`: the `robosuite.make` call made by `create_env` gets `has_offscreen_renderer=False, use_camera_obs=False`; the official cameras of the compiled model are drawn by a `mujoco.Renderer`-compatible renderer at `create_env`'s size | pixels only; scene, physics, controller, horizon and success unchanged. Default is native |
| RoboCasa | `--replay DIR`: `ep_meta.json`, `model.xml`, `state0.npy` restored with the steps of `playback_dataset.reset_to` | none; aarch64 record and x86_64 replay start from a bit-identical state |
| SimplerEnv | `STEWARD_BENCH_RENDERER=npu_tex`: each official camera keeps its uid, SAPIEN camera, pose, intrinsics and size, and only its textures come from the NPU renderer; `get_params` stays the official camera's | pixels only; scene, physics, action space, horizon and success unchanged. Default is native |
| SimplerEnv | aarch64: `aarch64_compat/sitecustomize.py` registers a placeholder `sapien.sensor` for the source-built SAPIEN 2 | none; replaces an earlier edit of `mani_skill2_real2sim/sensors/depth_camera.py`, so SimplerEnv's sources are unchanged |
