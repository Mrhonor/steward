# RoboDojo on Ascend

English | [中文](ISAAC-NPU.zh.md)

`--bench-set backend=isaac-npu` runs 54 dual X5 configurations on one Ascend device. The patched Isaac Sim 5.1 SimulationApp manages the OpenUSD stage. The two stacking tasks without clutter and both shirt folding scenes have dedicated AscendC solvers. The other 50 use the hybrid solver below. All results are for development only.

## Build and launch

Run from `steward/` on Linux with an activated Python 3.11 environment containing Steward, NumPy, SciPy, Pillow, OpenCV, `usd-core` 26.11, PyTorch 2.10 and a matching `torch-npu`. Install CANN with its compiler tools and Python build dependencies. Use the [RoboDojo assets](README.md) including the X5 USD, stand, block USDZ files, room, material textures and HDR background. Set `CARD` to a free physical device before importing PyTorch. T2 addresses it as logical `npu:0`.

```bash
port="$PWD/benchmarks/robot_ports/robodojo"
build=$(mktemp -d)
export ROBODOJO_ASSETS=/path/to/Assets
export ASCEND_RT_VISIBLE_DEVICES="${CARD:?set CARD to a free physical NPU index}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
source /usr/local/Ascend/cann/set_env.sh
export STEWARD_ISAAC51_SOURCE="$build/isaac51"
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --branch v5.1.0 https://github.com/isaac-sim/IsaacSim.git "$STEWARD_ISAAC51_SOURCE"
git -C "$STEWARD_ISAAC51_SOURCE" apply "$port/isaac51_cpu.patch"
bash "$port/build_dynamics.sh" "$build"
export STEWARD_NPU_DYNAMICS="$build/dynamics.so"
```

Reuse a compatible [T2 vendor](../../../npu/ascendsim/common/npu_ascriptor_t2/README.md) by setting `STEWARD_NPU_TEX_VENDOR` to its absolute directory. To build one from source, use a Linux checkout that preserves executable bits and a fresh output directory.

The command below enables shared-edge coverage for X5. When reusing a build, look for the two header hashes in `build_record.json` under `shared_edge_sha256`. Older vendors still work but can miss pixels along an edge. Run the shared-edge test only with the new vendor.

```bash
t2="$PWD/npu/ascendsim/common/npu_ascriptor_t2"
python -m pip install decorator psutil attrs protobuf cloudpickle six absl-py ml_dtypes
PYTHONPATH="$t2/src_tree/src:$PYTHONPATH" python -m proxy2real_render.custom_op.build \
  --cann-path "$ASCEND_HOME_PATH" --shared-edges --output "$build/t2"
export STEWARD_NPU_TEX_VENDOR="$build/t2/custom_op/vendors/customize"
```

Keep the build and manifest together. The manifest stores absolute paths. Activate the CANN environment, vendor directory and device selection in each new shell.

```bash
test -f "$STEWARD_NPU_TEX_VENDOR/op_api/lib/libcust_opapi.so"
export ASCEND_CUSTOM_OPP_PATH="$STEWARD_NPU_TEX_VENDOR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
python "$port/install.py" --root "$build/manifest" --assets "$ROBODOJO_ASSETS" \
  --isaac-source "$STEWARD_ISAAC51_SOURCE" --npu-dynamics "$STEWARD_NPU_DYNAMICS"
python -m steward.cli --root "$build/runs" up --scenario bench:robodojo \
  --bench-root "$build/manifest" --bench-mode smoke --bench-set backend=isaac-npu
```

Use `--bench-mode serve` for an interactive port. If the operator library cannot load, check the CANN version, vendor directory and shared library paths. Missing NPU resources fail the run. There is no CPU rendering fallback.

## Scene coverage

Install MuJoCo 4 for the general layouts. The tested version is 4.0.0. Rebuild from this directory so `constraints.so`, `table_dynamics.so` and `cloth.so` sit alongside `dynamics.so`. To try a task, append `--bench-set task=make_toast` to the Steward command. The complete [catalog](dojo_tasks.py) uses case-sensitive names. For the three cameras at seed 0, layout 0, use one process per visible card.

```bash
python "$port/preview_usd.py" all --backend isaac-npu --assets "$ROBODOJO_ASSETS" --wrists --out "$build/gallery"
python "$port/check_task_dynamics.py" --out "$build/constraints.csv"
```

Before the grasp and cloth changes, [all 54 configurations](isaac-npu-scenes.csv) returned three 640 × 480 RGB-D pairs and moved the left shoulder after a 0.01 rad target change. All 162 depth maps had zero missing pixels. Median load time was 11.22 s. Median time for three initial views was 0.521 s, including shared light passes. The test covers one saved layout per configuration, one control and ten physics ticks. It measures compatibility, not task success.

The dedicated renderer reports `ascend-t2-isaac-npu`. For other tasks, `ascend-t2-mujoco-pgs` reports `hybrid=true` in `eval.json`. MuJoCo computes kinematics, collisions, actuator and bias forces and contact Jacobians on the host. NumPy inverts the mass matrix with implicit joint and drive damping once per tick. Both contact resolution and velocity integration use that inverse. AscendC solves the coupled pyramidal friction constraints with projected Gauss-Seidel and updates velocity with implicit joint and servo damping. MuJoCo integrates positions, including free-body quaternions. T2 renders the moving meshes, including hinges, levers, buttons and the two conveyor scenes. The host scores the [development tasks](README.md). The general layouts retain approximate collision geometry, scripted opponents and opaque particles for liquids. Both folding scenes run deformable cloth. In `fold_clothes_random`, a separate rigid solve moves clutter in response to the measured arm motion. Clutter does not push back on the cloth or robot.

Before this update, [the paired dynamics check](isaac-npu-constraints.csv) applied the same 25 gentle bilateral shoulder commands per general layout to the hybrid solver and MuJoCo with the same pyramidal cone. In 12,750 ticks the NPU processed 3,985,057 constraint rows. Of these ticks, 9,030 reached the 256-sweep limit. The median of the per-scene maximum free-body center distances was 0.0635 mm. The largest was 11.63 mm for `deposit_coin`. These motions do not test every manipulation or establish native GPU agreement.

## X5 sorting with material contacts

[Both Ascend 910B3 replays](isaac-npu-sorting-materials.csv) completed the tasks that failed in the [previous run](isaac-npu-sorting-replay.csv). Seed 0, layout 0, the 2,505 actions, step limits and scoring were unchanged. Contact calibration used these two third-party [Hybrid episodes](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb). The controller receives neither reference images nor recorded object poses. The results measure open-loop reproduction on these two episodes only. Unseen layouts, policy success and native Isaac Sim parity remain untested.

| Episode | Task | Previous → current | Steps | Replay time (s) | Two-arm tool position RMS error (mm) |
|---|---|---|---|---|---|
| 15 | Classify by language | 5/6 → 6/6 in the right baskets | 987 | 109.9 | 1.170 → 1.191 |
| 46 | Imitate sorting | 3/5 → 5/5 consecutive placements | 1,518 | 276.2 | 1.683 → 1.752 |

The [contact model](dojo_contact.py) separates grip on the sloped roof of car 12 from grip on the lower shell and lets watch band 4 slide against the car. The car overturned, reached its basket by step 410 and left the watch for the later pickup. Figure 15 has separate sliding coefficients for the table and finger pads. The left finger displaced it before the fourth pickup. The camera still reached the basket too early, skipping a regrasp visible in the reference. Both arms returned home in both episodes. All 66 sampled RGB-D pairs had complete depth.

The [shared USD importer](usd_scene.py) reads vertex or face-varying coordinates from `st` or `uv`. The figure, wooden toys and cars use `uv`. Previously they displayed a single average color. Changing only the texture import preserved the motion file and all six initial and final depth images for each episode. For episode 46 this control used the previous contacts and still stopped at three consecutive placements.

## Earlier X5 sorting replay

[Two Ascend 910B3 replays](isaac-npu-sorting-replay.csv) repeat the two unfinished [pad contact runs](isaac-npu-pad-replay.csv) with the same layouts, 2,505 actions, budgets and scoring. Neither completed the task. These third-party [Hybrid episodes](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb) informed the contact settings. The controller received no images or recorded object poses. The runs do not establish native Isaac Sim parity or measure policy success.

| Episode | Task | Previous → current | Two-arm tool position RMS error (mm) | Replay time (s) |
|---|---|---|---|---|
| 15 | Classify by language | 5/6 → 5/6 in the right baskets | 1.325 → 1.170 | 91.8 |
| 46 | Imitate sorting | 3/5 → 3/5 consecutive placements, four objects in the basket | 1.673 → 1.683 | 268.9 |

The [finger contacts](dojo_contact.py) use less sliding friction on car 12. The [extra friction limit](npu_constraints.py) increases with the weaker finger load and never exceeds it. The car stays on the table at frame 176. Its projected center is about 13 pixels from the green region in the reference head view, down from 134. This single-frame estimate uses the centroid of the largest connected green area in the 640 × 480 image. At frame 288 the reference shows the underside, while the simulated car remains upright and misses the later pickup.

Camera 1 uses separate housing, foot and lens contacts. It uses the ordinary friction cone. Watch 2 uses both loaded finger surfaces. At steps 985–1115 the camera stays within 15° of vertical in 129 of 131 samples, up from zero. It reaches the basket too early, before the reference regrasp that displaces the doll. The gripper misses the doll. Each motion file matched an independent run byte for byte. All 12 initial and final RGB-D pairs had complete depth.

## X5 pad contact replay

[Four replays on an Ascend 910B3](isaac-npu-pad-replay.csv) use the same 3,803 actions, layouts, budgets and task checks as the [previous grasp comparison](isaac-npu-grasp-replay.csv). These are open-loop [Hybrid recordings](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb) at seed 0 and layout 0. They informed the contact settings. The two complete successes measure reproduction of these episodes. Generalization and agreement with native Isaac Sim remain untested.

| Episode | Task | Previous → current | Complete | Two-arm TCP RMS in mm |
|---|---|---|---|---|
| 15 | Classify by language | 5/6 → 5/6, green car left on table | No | 1.325 → 1.325 |
| 29 | Fill pen holder | 3/4 → 4/4, holder upright | Yes | 0.946 → 0.892 |
| 46 | Imitate sorting | 3/5 → 3/5 in order, doll missed | No | 1.673 → 1.673 |
| 87 | Pour balls into vase | 1/7 → 7/7, cup upright on table | Yes | 0.486 → 0.512 |

The two successes reproduced the same motion files on independent runs from reset. A separate regression replay of episode 12, which uses the same round pen in `classify_objects`, still sorted all seven objects in 837 controls. The two sorting trajectories matched the previous version byte for byte. Pooled TCP position RMS changed from 1.349 to 1.340 mm. The larger error on episode 87 illustrates why arm tracking alone cannot score object placement. Of 39 RGB-D pairs, one left wrist image at step 177 of episode 29 lacked depth at 2,552 pixels. Images and recorded poses never entered the controller.

The [pad contacts](dojo_contact.py) allow pen 4 to roll during release and regrasp. Its torsional and rolling coefficients are 1 mm and 0.2 mm. These settings affect only finger contacts. The [Ascend solver](npu_constraints.py) uses the weaker pad load once for that barrel and twice for narrow pen shafts. For cup 6, contact points less than 20 mm apart indicate a pinch across the lip. The effective radius for friction torque is 1.5 mm there and 3 mm across opposing walls. The torque remains bounded by finger pressure.

## Earlier X5 grasp replay

[Eight rigid-body replays](isaac-npu-grasp-replay.csv) compare the grasp solver with the [previous contact results](isaac-npu-contact-replay.csv) on an Ascend 910B3. The four previous successes still passed. None of the four failures passed the complete task. The runs use the original [Hybrid](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb) actions at seed 0 and layout 0. The controller receives no recorded body poses or image feedback. The four difficult episodes informed the contact settings. They do not measure performance on unseen tasks or establish agreement with native Isaac Sim.

| Episode | Previous result | Grasp result | Two-arm TCP position RMS in mm, previous → current |
|---|---|---|---|
| 15 | 5/6 sorted, watch in the car basket | 5/6 sorted, both watches correct, green car on the table | 1.443 → 1.325 |
| 29 | 2/4 pens inserted | 3/4 pens inserted, black pen missed on regrasp, holder upright | 1.330 → 0.946 |
| 46 | 1/5 stages in order | 3/5 stages in order, doll missed, four objects in the basket | 1.841 → 1.673 |
| 87 | 0/7 balls retained, cup on its side | 1/7 retained, cup upright | 2.039 → 0.486 |

Over the 3,803 controls in these four episodes, pooled TCP position RMS fell from 1.646 to 1.349 mm. Each final motion archive matched a separate replay with the same contact settings byte for byte. The CSV compares the shared prefix of each pair. Across all eight episodes the runs shared 5,550 controls. The 81 RGB-D pairs had 2,552 missing depth pixels, all on the left wrist at control 177 of episode 29. The separate cloth solver did not change.

The [grasp layouts](dojo_contact.py) use the X5 interpolation and finger travel limit described below. Baskets and the vase stay fixed. The collider for the cup uses tapered sectors. Overlapping wall segments close the gap at the vase floor. The pen holder has 1.5 mm walls. A 0.45 mm contact margin applies only between markers and pads. The cup and markers accumulate at most 1 mm of shear and 0.06 rad of rotation per axis under opposing pressure. Losing either contact clears that history.

## Earlier replay of the nine failures

[Per-episode results](isaac-npu-contact-replay.csv) cover the nine failures in the 13-sequence comparison below. Five now reach the development goal on a 910B3. All nine use seed 0, layout 0 and the unmodified action streams from [Hybrid](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb). The bottle and bowl checks terminate one control before the recording ends. The pooled two-arm TCP position RMS over 5,859 matched controls fell from 2.337 to 1.556 mm. The prior per-task column retains the full recording lengths. The 93 RGB-D pairs include 2,563 missing depth pixels on the left wrist at control 177 in `fill_pen_holder`. No images feed back into the replay.

| Episode | Result on the recorded controls |
|---|---|
| 12 | All seven items sorted into the correct category groups |
| 15 | Five of six correct. One watch landed with the cars. |
| 29 | Two of four pens satisfy all insertion checks |
| 32 | Both sleeves folded before the hem, both hands released and returned home |
| 38 | Only the scissors lifted above the 100 mm threshold |
| 46 | First of five ordered stages completed. The watch missed the basket. |
| 87 | Cup transferred to the left hand, no balls retained in the vase |
| 103 | All four bottles fully inside the liner at control 481 |
| 124 | Three bowls nested at control 369 |

The [grasp scenes](dojo_contact.py) read X5 masses and inertia tensors, approximate irregular objects with convex hulls and derive mass distribution from collision volumes. The NPU solver adds bounded shear and torque only during loaded two-finger contact. A single round primitive uses the ordinary rolling and torsion cone. The sorting demonstration uses the label lists in `Traj/RoboDojo/imitate_sorting_sequence/<seed>/<layout>.pkl`, with scripted support motion. Checks use projected box footprints, root heights and task-specific placement rules. The bowl check additionally excludes vertically separated bowls in flight.

These recordings were used during development. The four previous successes were not repeated. The selected recordings are third-party trajectories, without a matched native RTX run or ground-truth object poses. TCP error alone cannot establish matching object motion. In particular it increased on random folding and pouring.

## Contact, conveyor and lighting checks

We compared the previous solver, which used the undamped mass matrix for contacts, with the implicit contact update using one [Hybrid recording](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb) per configuration at seed 0, layout 0. Of 18 recorded successes, five exceeded the local control budget. We replayed the other [13 action sequences](isaac-npu-replay.csv) in order with no policy feedback, 7,442 controls per version. Local checks passed for 2 of 13 before and 4 of 13 after. `arrange_largest_number` and `cover_blocks` joined `fold_clothes` and `stack_blocks_by_language`. Nine failed at that revision. TCP position RMS from forward kinematics rose from 1.36 to 4.80 mm on `fill_pen_holder`. These figures measure reproduction of selected third-party successes. No matched RTX run or closed-loop policy evaluation was available.

Two independent runs of episode 18 reproduced all 540 sampled joint, flange and body poses exactly, including reset. Covers and removals completed at controls 64, 142, 238, 310, 391 and 539. The third cup peaked at 9.812° against a 10° limit. An invalid rigid-body measurement on the single shirt was excluded and repeated with the garment recorder.

[Conveyor traces](isaac-npu-conveyor.csv) use 320 settling ticks before the first control. They omit the additional 200 physics ticks with rendering enabled. The two default drives move at +0.10 m/s in world X, consistent with estimates from the [official match recording](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/match_and_pick_from_conveyor/arx_x5/data/episode_0000000.hdf5) and [image task video](https://robodojo-benchmark.com/doc/sim-tasks/pick-from-conveyor-by-image/) on different layouts. For Hybrid episodes 64 and 75, append `--conveyor-mode graph` to the `port.py --backend isaac-npu` command for the corresponding conveyor task. The graph gives −0.10 and −0.01 m/s respectively. All four runs reached 700 controls without a successful pick. The graph start time in native playback remains unverified.

[At reset](isaac-npu-reset.csv), all 54 configurations returned three 640 × 480 RGB-D views. Mean absolute RGB error on a 0–255 scale fell from 27.37 to 21.64 and luminance SSIM rose from 0.762 to 0.791 against the recorded frames. All 40 standard scenes retained identical RGB. The two conveyors changed motion and lighting. To isolate [room lighting](isaac-npu-room.csv) we held the solver fixed for 12 randomized scenes at controls 0, 25 and 100. Reading the USD rectangular lights reduced RGB error on all 108 pairs, from 55.97 to 34.46 on average. SSIM rose from 0.586 to 0.670. Flange poses and depth maps matched between the two local runs. The reference videos have no depth.

## Stacking by color

Use `--bench-set task=stack_blocks_by_language` for three X5 cubes without clutter. The order follows `block_0`, `block_1`, `block_2` from bottom to top. Each USDZ contains coincident colliders. Both backends verify the two centered 35 mm meshes, create one box at the layout mass and read the visual material. The development check requires adjacent centers within 17.5 mm horizontally and at least 5 mm apart vertically in that order, with both arms home within 400 actions. It awards no partial points.

Run the [known-pose regression](language_rollout.py) in a fresh process per backend. Use the [PhysX build](README.md) and CPU raster extension for the CPU command. Each run saves `eval.json`, `motion.npz` and three RGB-D views at reset, six intermediate poses and termination.

```bash
python "$port/language_rollout.py" --backend isaac-npu --out "$build/ordered-npu"
PYTHONPATH="$build:$PYTHONPATH" python "$port/language_rollout.py" --backend isaac-cpu --out "$build/ordered-cpu"
```

For seed 0, layout 0 both backends finished blue, yellow, orange at action 379. The 379 command vectors matched exactly. Across [380 states](isaac-language-0.csv) including reset, the 1,140 cube center distances between CPU and NPU averaged 0.750 mm (P95 4.810, maximum 6.465). The last yellow cube difference was 4.795 mm. Over 24 image pairs, mean absolute differences were 6.201/255 for RGB and 0.588 mm for depth. The NPU reported 3,790 physics steps and 24 frames. The route uses layout poses and a chosen left-arm inverse kinematics branch to avoid self-contact. This measures backend behavior on one route. There is no policy or GPU reference for this comparison.

The original pad-only solver missed the right finger shaft hitting the yellow cube at steps 259–261. With identical controls the peak dropped from 1.778 mm to zero for that finger and cube. Across [4,560 finger and cube combinations](isaac-language-contacts.csv), the greatest remaining depth was 0.00416 mm on the left and 0.00075 mm on the right. CPU peaked at 0.12332 mm. At each 25 Hz sample [the check](audit_stacking.py) uses measured joint angles to transform all four finger STL meshes and tests triangle interiors against each sharp cube. The NPU regression fails above 0.15 mm. This does not cover substeps or continuous motion. The 267-action replay of the earlier block demonstration still matched its archived transforms at 1e-6 absolute tolerance.

## Folding a shirt on Ascend

Use one `Garment/Top_Long` item without rigid clutter. Include its `object.usdz`, `metadata.json` and the layout's `Material/Garment` USD and textures. Rebuild with `build_dynamics.sh` in a new directory. Keep `cloth.so` beside `dynamics.so`. If OpenUSD lives outside the Python environment, pass `--extensions /path/to/directory-containing-pxr` to `install.py`. The port has an isolated Python path.

```bash
python -m steward.cli --root "$build/runs" up --scenario bench:robodojo \
  --bench-root "$build/manifest" --bench-mode smoke \
  --bench-set backend=isaac-npu --bench-set task=fold_clothes
```

This checks the default evaluation layout (seed 0, layout 0, shirt 00009). Use `serve` to control both arms. Each 40 ms action runs ten X5 steps. Every 4 ms the hands and garment exchange measured pad poses and contact data on one NPU stream. Each of the two 2 ms cloth steps runs sixteen position iterations. AscendC integrates gravity, stretch, bending, table friction, particle and point-edge self-contact. The host prepares topology, updates the USD stage and evaluates the fold. T2 refreshes mesh normals and culling bounds. The shader estimates occlusion on the shirt from the palms and fingertips.

Particles attach relative to both inner pad faces during closure. AscendC estimates the layer count from attached rest area. Normal stiffness scales with bending stiffness and the squared ratio of particle diameter to pad span, with both pads and the layers in series. Table support leaves a minimum gap of one wall rest offset minus one solid radius (1.5 mm here). Suspended folds compress down to the mechanical stops (0.807 mm). A smooth taper spreads the displacement beyond the pads. Velocity uses unloaded coordinates. Opening the fingers releases the cloth when compression vanishes or the opening threshold is reached. The particle material controls bulk drag. Each stretch and bend spring damps only relative displacement along its current axis. The XPBD step scales this term by spring damping divided by stiffness and microstep duration.

At the start and midpoint of each microstep, an oriented area constraint uses area-weighted normals of edge neighbours to resist collapse and inversion. The lower bound is the smaller of half the rest area and the magnitude of the initial projected area. Self-contact refreshes at the midpoint. After compression, each vertex keeps the two deepest distinct directions from separating-axis tests against nearby pad boxes. If one vertex overhangs a pad corner and the other two are between the jaws with at least one over the pad, the contact plane pivots around the anchored edge. The support corner is offset by 10 µm along the incoming normal. Only the overhanging vertex moves. On a single rim, each anchor bounds the slope of a support line tangent to a 10 µm circular skin. The tighter bound controls the free vertex. A change of support corner, a step over one particle diameter, an overshoot past the opposite jaw or a degenerate plane falls back to the separating axes. Contacts on one hand use local axes for the angle test so interpolation and rotation preserve perpendicular corners. The deepest contact gets 10 µm of clearance. If the second normal is within 90° and the vertex still penetrates, a tangent step on the first plane clears the second by about 0.48 µm. Opposing contacts or more than two planes can still overlap. The pads receive compression and table support feedback. The model omits impulses from triangle corrections, full garment weight, overload slip and continuous collision detection. The finger shader samples a garment voxel grid and limits grazing highlights by near-field visibility. Rebuild both shared libraries in a new directory after upgrading. Dark arm housings reflect the sky or tabletop according to the reflected ray. A blurred top projection of the moving cloth approximates its contribution. Tilted folds under the hands receive indirect light tinted by the fabric.

For the separate [official X5 RGB-D recording](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=ec971650b4949d81893d5daa0f30f2ae744f9548&FilePath=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000002.hdf5), install `h5py`, use a fresh output path and put the file at `demo` below. The replay checks the HDF5 digest and also accepts the [RGB edition](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/fold_clothes/arx_x5/data/episode_0000002.hdf5). Both have identical JPEGs, camera calibration, 14-component actions and states across 306 frames. The script fits shirt 00004's initial pose and material using this demonstration, starting with a copy of seed 0, layout 1. The original templates stay unchanged. Camera intrinsics come from the recording and wrist poses come from the simulated X5.

```bash
demo=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000002.hdf5
python "$port/replay_fold.py" --assets "$ROBODOJO_ASSETS" --demo "$demo" \
  --out "$build/fold-2" --all-frames
python "$port/check_fold_contact.py" --assets "$ROBODOJO_ASSETS" \
  --finger-surfaces --finger-hulls --trajectory "$build/fold-2/trajectory.npz" --out "$build/fold-2/contact"
python "$port/compare_depth.py" --fold-surface --assets "$ROBODOJO_ASSETS" --demo "$demo" --run "$build/fold-2" --out "$build/fold-depth"
```

The replay stops at the first terminal state. Omitting `--all-frames` saves selected views and prevents full depth comparison. Inspect `layout.json`, `eval.json`, `trajectory.npz`, the original JPEGs in `reference/`, RGB and millimetre depth PNGs in `candidate/` and per-camera RGB errors in `report.json`. `compare_depth.py` requires the RGB-D edition, checks each camera, frame index and JPEG and writes `depth.csv` and a separate `report.json`.

### Five X5 folding replays

Use the RGB-D recordings for [checks 0000000](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=ec971650b4949d81893d5daa0f30f2ae744f9548&FilePath=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000000.hdf5), [green 0000001](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=ec971650b4949d81893d5daa0f30f2ae744f9548&FilePath=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000001.hdf5), [stripes 0000003](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=ec971650b4949d81893d5daa0f30f2ae744f9548&FilePath=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000003.hdf5), [mint 0000004](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=ec971650b4949d81893d5daa0f30f2ae744f9548&FilePath=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000004.hdf5) in the commands above, each in a fresh directory. The script uses file digests to reject mismatched pairs. The recordings lack layout files, so initial poses and materials are estimates. The first three links use shirt 00009 from layout 0. Mint uses shirt 00004 from layout 1. For mint we used only the reset image for fitting and fixed the solver, shading and metrics before replay. The other four recordings informed development.

For stripes, omit `--assets "$ROBODOJO_ASSETS"` only from the `compare_depth.py` command. The gap check rejects this recording because three right wrist depth sections disagree at frames 190 and 191. The six gap fields in the CSV are empty. All cameras retain full RGB-D coverage, with surface, motion and contact data.

Rebuild the libraries with `build_dynamics.sh`. The cloth library must export `advance_cloth_v7`. The X5 `ARX.usd` specifies `convexHull` separately for link7 and link8. The host computes up to 96 supporting planes per USD mesh. AscendC first resolves the pads, bevels and ribs, excluding empty box corners outside bevels. After compression in each microstep it clips adjacent cloth triangles against each full finger hull and corrects position only. A vertex bonded only to the far end of an edge can still contact that edge where the near particle sphere does not cover the contact region.

`--finger-surfaces` counts strict triangle crossings against all four complete STL shells. `--finger-hulls` independently builds hulls from the matching STL vertices and counts cloth triangles entering each hull, including fully embedded faces. Pad boxes also cover empty corners outside bevels. All three tests apply at sampled states only. The raw hulls do not establish a match to the cooked PhysX colliders.

The renderer selects texture levels from the minor axis of the visible triangle's UV gradient and applies trilinear filtering in linear light on Ascend. It samples fabric coverage 3.5 voxels along the visible normal to estimate ambient light blocked by folds. Fill light depends on albedo, roughness, orientation and hand visibility. Direct light uses the shadow map. The wood panel blends floor and wall reflections. Dark arm housings retain ambient diffuse light. Dark housing reflections use USD roughness and the HDR dome longitude, preserving narrow highlights above the broad return.

When a vertex contacts an edge, the near endpoint records the contact. The far endpoint gathers it from the adjacent vertex even outside the particle search radius. Both endpoints share the reaction according to the contact location. The solver projects the previous normal onto the plane perpendicular to the moving edge. A change in the closest point's edge coordinate gives the sliding distance. Particle friction limits the tangential correction.

The host prefilters the dome at the extrema of the tabletop roughness map, weighting texels by solid angle. The filter widths approximate GGX reflection variance. Ascend blends the reflections per pixel and applies Smith visibility at grazing angles.

The `previous_` columns use prior [stars](isaac-fold-stars-slide.csv), [checks](isaac-fold-checks-slide.csv), [green](isaac-fold-green-slide.csv) and [stripes](isaac-fold-stripes-slide.csv) results with hulls measured on the saved trajectories. The `shader_only_` columns change shading with the earlier joints, vertices and cameras fixed. Unprefixed values update both contact and shading. Mint has only the current run.

| Per-frame data | [Stars 0000002](isaac-fold-stars-hull.csv) | [Checks 0000000](isaac-fold-checks-hull.csv) | [Green 0000001](isaac-fold-green-hull.csv) | [Stripes 0000003](isaac-fold-stripes-hull.csv) | [Mint 0000004](isaac-fold-mint-hull.csv) |
|---|---:|---:|---:|---:|---:|
| First step passing the development check / RGB-D pairs | 298 / 897 | 292 / 879 | 294 / 885 | 292 / 879 | 295 / 888 |
| RGB MAE out of 255, prior / shading only / current | 14.577 / 14.567 / 14.613 | 16.426 / 16.404 / 16.422 | 14.113 / 14.095 / 14.077 | 14.749 / 14.729 / 14.867 | 13.620 |
| RGB MAE, head / left wrist / right wrist | 11.31 / 16.44 / 16.09 | 12.07 / 18.30 / 18.90 | 11.33 / 15.03 / 15.87 | 11.27 / 16.03 / 17.31 | 11.38 / 14.10 / 15.38 |
| Full-view optical depth MAE / P95 (mm) | 3.890 / 16 | 4.013 / 18 | 4.531 / 22 | 4.561 / 22 | 3.873 / 17 |
| Within 5 mm / head garment depth MAE (mm) | 85.81% / 4.80 | 85.47% / 4.19 | 84.36% / 5.17 | 84.76% / 4.56 | 85.85% / 4.69 |
| Wrist camera centre / axis error | 1.661 mm / 0.285° | 1.695 mm / 0.299° | 1.704 mm / 0.296° | 1.677 mm / 0.292° | 1.611 mm / 0.270° |
| Pad gap MAE from wrist depth (mm) | 0.328 | 0.464 | 0.462 | N/A | 0.276 |
| Mean per-frame visible height MAE (mm) | 4.11 | 4.22 | 5.11 | 4.96 | 4.22 |
| Final height P95, demo / simulation (mm) | 58.74 / 49.21 | 59.69 / 50.56 | 57.31 / 50.26 | 66.50 / 48.62 | 44.08 / 45.51 |
| Garment mask IoU at last paired frame, prior / current | 80.84% / 83.67% | 62.85% / 71.52% | 69.92% / 71.69% | 74.03% / 70.97% | 71.80% |
| Finger STL crossing pairs, prior / current | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| Triangle and finger hull pairs, prior / current | 110 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| Frames inside pad boxes, prior / current | 0 / 31 | 0 / 99 | 1 / 30 | 0 / 93 | 26 |
| Cloth self-intersection pairs, prior / current | 123 / 74 | 197 / 66 | 683 / 61 | 148 / 146 | 158 |
| Three-view render and readback median / P90 (ms) | 478 / 508 | 495 / 519 | 486 / 511 | 493 / 519 | 486 / 509 |

The four development runs cover 1,180 states and 3,540 RGB-D pairs. All passed at the same steps as before. With the prior trajectories fixed, the housing shader reduced RGB MAE from 14.963 to 14.945. Of the images, 1,020 improved, 268 regressed and 2,252 were unchanged. All depth values were identical. Including the solver changes gives RGB MAE 14.991 and depth MAE 4.247 mm compared with 4.234 mm before. Final mask IoU on stripes fell to 70.97%, with height P95 17.88 mm below the demonstration. The [hem trace](isaac-fold-stripes-hull-hem.csv) meets the geometry check from frame 254. The hands release at 273 and return at 292 with left and right hem offsets of −9.72 and −56.60 mm along the shoulder frame's longitudinal axis.

On the prior stars replay, 110 cloth triangles entered a finger hull across frames despite zero strict STL crossings. Both counts are zero on all four updated runs. Pad box overlap increased from one frame to 253 frames with peak depth 1.50 mm. Cloth self-intersections fell from 1,151 to 347 pairs, including a decrease from 480 to 20 at frames 246–269 on green. Local overfolding remains. Sampling at control frames cannot rule out penetration between them.

The first mint replay passed at step 295. Across 888 RGB-D pairs, left wrist pixel (481, 56) at frame 128 measured 2,478 mm in the recording and zero on Ascend. The existing depth mask excludes this sample, leaving 272,793,599 valid pixels. Head mask IoU averaged 90.01% and ended at 71.80%. Final simulated height P95 was 1.43 mm higher. There were 158 pairs of self-intersections across 20 frames, none at the end.

Full and sparse rendering used the same build on all five clips. Joints, garment vertices, attachment counts and camera transforms matched exactly at every sampled step. Times exclude the first four samples, physics, scene updates and disk writes. Mask IoU uses color masks before erosion. Heights cover only the common visible cloth. Folding and returning home can pass with different wrinkles. The five replays cannot establish policy success rates or stepwise equivalence to GPU dynamics.

### Finger height during folding

Use [compare_grasp.py](compare_grasp.py) with the five RGB-D files and the corresponding `replay_fold.py` outputs. Repeat `--pair` for each recording. The command checks file hashes, action alignment, camera poses and simulation steps. The nominal tip is the midpoint of the two distal pad faces in link 6. The estimate combines X5 geometry and recorded flange poses with the fitted table plane. It cannot recover the contact force.

```bash
python "$port/compare_grasp.py" --assets "$ROBODOJO_ASSETS" \
  --pair "$demo0" "$run0" --pair "$demo1" "$run1" --pair "$demo2" "$run2" \
  --pair "$demo3" "$run3" --pair "$demo4" "$run4"
```

Among 278 hand samples within 8 mm of the table in the recordings, the median tip height was 1.415 mm in the recording and 8.729 mm on Ascend. The median paired difference was +7.441 mm. In each clip the mean flange distance was lowest at zero lag among offsets of −1, 0 and +1 frames. Where the simulation attached cloth and closed to 2 mm or less, 567 samples had stable estimates from wrist depth. Their median gap was 0.810 mm in the recording and 0.807 mm on Ascend. Unstable right finger edges on stripes excluded that clip from gap statistics only.

[Contact trials](isaac-fold-support.csv) used the same five inputs and 25 Hz sampling. Letting both contact layers compress and estimating extra support from the difference in normal multipliers (`Loaded`) lowered median tip bias to +5.689 mm. All five folds passed, but cloth self-intersection counts rose from 505 to 663. Two cloth triangles crossed the right finger STL at frame 261 on stars, with one finger hull overlap. Letting only the pad yield against a rigid table (`Pad`) passed four folds with a median tip bias of +7.416 mm. The green fold failed at the end of the recording. These are offline experiments. The shipped solver retains v7 and its fixed support.

### X5 shared edges

The five per-frame CSVs above use the previous T2 vendor. For the new vendor, re-render the same trajectories with `--shared-edges` enabled at build time. Stage 04 widens candidate spans. Stage 06 checks each oriented edge directly and keeps the old depth interpolation for nonnegative weights. If the residual weight is negative, the kernel clamps it to zero and normalizes the other two. Both windings of a thin triangle at 2.5 m then give 2.5 m. Uncovered background stays empty.

On 910B3 all 1,360,281,600 depth samples across 4,428 RGB-D pairs were valid. The previously missing wall pixel now reads 2,478 mm. Pixel (0, 191) in that view also changed, from 2,343 to 2,313 mm. Mint is a regression case after this fix. [The 825 changed views](isaac-fold-shared-edges.csv) cover 11,261 changed RGB pixels and 1,234 changed depths. The CSV sums absolute RGB errors over all three channels and depth errors over common valid pixels in millimetres. The recovered pixel adds zero error. Depth MAE fell from 4.172238 to 4.172149 mm. RGB MAE rose from 14.716337 to 14.716339 on a 255 scale, improving in 202 views and worsening in 610. Median readback for all three views ranged from 491 to 506 ms per clip. This replay holds physics fixed.

### Room reflections on fixed X5 poses

The overhead light follows the HDR luminance centroid within its half-power cone, weighted by solid angle. The table shader projects a rough reflection cone past the two lateral walls using the static USD meshes. It assumes the supported axis-aligned X5 room and wood material. This approximates visibility and indirect light. The supported paths still use T2 rasterization.

[Per-camera results](isaac-x5-lighting.csv) compare the same 5,232 views with the previous overhead lighting on a 910B3. MAE fell from 14.302 to 13.703 on a 255 scale. Of these views, 4,736 improved, 486 regressed and 10 tied. The largest increase was 0.680. Neither the camera nor the garment trajectory changed.

| Scene | Views | Head MAE before / after | Left wrist | Right wrist | All |
|---|---:|---:|---:|---:|---:|
| Five shirts | 4,428 | 11.471 / 11.012 | 15.976 / 15.199 | 16.702 / 16.315 | 14.716 / 14.175 |
| Blocks 0000001 | 804 | 11.501 / 10.762 | 10.540 / 9.328 | 14.029 / 13.216 | 12.023 / 11.102 |

All 1,360,281,600 clothing depths matched the previous renderer exactly. The median render and readback time per set of three 640 × 480 views ranged from 498 to 507 ms across the five clips, excluding simulation and PNG encoding. For the blocks only aggregate CPU to NPU depth errors were checked against the previous run. Both had a mean of 0.492921 mm, so the per-image depth change field is empty. These are comparisons with released images. They do not establish agreement with a live GPU run.

[Twelve experimental Ascend replays](isaac-fold-contact-trials.csv) used the same layouts and actions as v7. For green, stripes and mint, replacing the structural point exclusions with the [PhysX rest-distance test](https://github.com/NVIDIA-Omniverse/PhysX/blob/5ca9f472105a90d70d957c243cb0ef36fe251a9f/physx/source/gpusimulationcontroller/src/CUDA/particlesystem.cu#L1119) increased self-intersecting face pairs from 61/146/158 to 277/235/386. A 0.6 mm point-to-face clearance helped stripes but hurt green and mint. Rounded pad normals failed to fold stripes by step 299. Allowing pad clearance to yield on mint reduced pairs at frames 139–151 from 146 to 24 but raised the full count to 183. With a 0.01 mm contact layer the final mint frame still had two pairs. These experiments use sampled contact geometry. The solver stays at v7.

| Mint at frame 153, right wrist | Head at frame 295 |
|---|---|
| ![Right fingers grasping cloth](examples/isaac-mint-right-wrist-153.png) | ![Arms at home](examples/isaac-mint-head-295.png) |

| Green at frame 294 | Stripes at frame 292 |
|---|---|
| ![NPU head view of green](examples/isaac-green-head-294.png) | ![NPU head view of stripes after return](examples/isaac-stripes-head-292.png) |

| Checks at reset | Left wrist at step 65 | Head at step 292 |
|---|---|---|
| ![Checked pattern](examples/isaac-checks-head-0.png) | ![Left sleeve](examples/isaac-checks-left-wrist-65.png) | ![Folded checks](examples/isaac-checks-head-292.png) |

### Earlier solver results for the star pattern (0000002)

All 305 usable actions equal the following state. Each arm's six joint positions and flange pose are [simulated measurements](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/observation_manager/obs_manager.py#L141-L211). Each gripper field holds the [previous command](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/robot_manager/robot_manager.py#L140-L185). We use the first 298 actions as targets. Independent 250 Hz drive commands, finger measurements, contacts and cloth vertex trajectories are unavailable. This fitted replay measures tracking and visible surfaces. It cannot measure policy success or establish GPU physics equivalence.

On a 910B3 the development check passed at step 298. Both arms returned home with open grippers. The 9,455 particles took 6,360 microsteps including 0.8 s of settling. The full run and a second run rendering only 13 steps produced identical joints, mesh vertices, attachment counts and camera transforms at all 299 states. Three-view RGB-D rendering and readback took a median 390 ms and p90 407 ms after four warm-up sets, excluding dynamics, stage updates and file writes.

| Same layout and actions, steps 0–298 | [One-way coupling](isaac-fold.csv) | [Pad feedback and occlusion](isaac-fold-contact.csv) | [Compression and reflection](isaac-fold-pressure.csv) | [Oriented area and release](isaac-fold-area.csv) | [Cloth compression across the pads](isaac-fold-grip.csv) | [Spring damping](isaac-fold-drape.csv) |
|---|---:|---:|---:|---:|---:|---:|
| RGB MAE out of 255, head / left wrist / right wrist | 12.87 / 19.95 / 21.51 | 12.84 / 21.08 / 21.23 | 12.88 / 18.16 / 19.02 | 12.82 / 18.04 / 18.65 | 12.83 / 17.54 / 18.38 | 12.53 / 17.49 / 18.02 |
| Pooled RGB MAE / PSNR, 897 pairs | 18.11 / 17.71 dB | 18.38 / 17.31 dB | 16.69 / 18.31 dB | 16.50 / 18.44 dB | 16.25 / 18.63 dB | 16.02 / 18.76 dB |
| Head garment IoU against a fixed color mask, mean / final | 88.94% / 76.76% | 90.24% / 79.96% | 88.84% / 70.28% | 90.31% / 84.42% | 89.87% / 77.59% | 90.62% / 84.03% |
| Frames inside the pads / mean area inside per frame | 154 / 131.95 mm² | 0 / 0 mm² | 0 / 0 mm² | 0 / 0 mm² | 0 / 0 mm² | 0 / 0 mm² |
| Frames with strict self-crossings / summed triangle pairs | 65 / 259 | 141 / 482 | 157 / 432 | 78 / 287 | 54 / 173 | 27 / 95 |

`check_fold_contact.py` reads `Robots/x5/meshes/link{7,8}.STL` and clips cloth triangles to the four distal pad boxes at each sample. These six historical runs exclude finger housings, cloth thickness and motion between samples. Strict self-crossings count nonadjacent welded triangle pairs with an edge through the other triangle's interior, excluding coplanar and boundary contacts. All six runs ended with zero crossings. The offline head projection uses a color estimate from the recorded JPEG for `head_color_iou`. The `head_visible_iou` estimate also removes projected arms. Neither mask has human labels.

Against the previous compression model, RGB MAE decreased on 626 of 897 images. The largest increase was on the right wrist at step 246, from 23.00 to 26.44. Self-crossings peaked at 9 pairs on frame 45. With the previous geometry and cameras fixed, the housing change alone reduced RGB MAE from 17.231 to 17.136 across 39 views (all cameras at steps 0, 41, 47, 70, 90, 153, 176, 196, 239, 255, 264, 285 and 298). Adding the fold lighting reduced it to 17.095. Against the original 39 views, 33 improved and six regressed. Both shading tests preserved every depth pixel.

Compare optical depth with `approximate_depths` over common hits excluding 0 and 65535, weighted by pixel count. All 275,558,400 fold pixels were valid. NPU truncates to whole millimetres like the recorder. The compression run rounded to the nearest integer, so the comparison includes a quantization change. The head shirt region uses the recorded JPEG alone. Its depth errors include any exposed table or occluders in the candidate.

| Depth error | Compression | Oriented area constraint | Cloth compression across the pads | Spring damping |
|---|---:|---:|---:|---:|
| Head / left wrist / right wrist MAE (mm) | 2.08 / 6.33 / 5.29 | 1.66 / 5.90 / 4.94 | 1.66 / 5.46 / 4.61 | 1.65 / 5.50 / 4.48 |
| Pooled MAE / p95 (mm) | 4.57 / 18 | 4.17 / 17 | 3.91 / 17 | 3.87 / 16 |
| Pixels within 5 mm | 84.54% | 84.97% | 85.51% | 85.80% |
| Head shirt region MAE / p95 (mm) | 5.13 / 20 | 4.82 / 19 | 4.87 / 19 | 4.83 / 19 |

At matching frame indices the 12 arm joints had a mean absolute error of 0.00243 rad. Mean flange position and rotation errors were 1.444 mm and 0.343°. Wrist camera centres and optical axes differed by 1.661 mm and 0.285° on average. Final head shirt depth MAE was 11.65 mm. The model retains an 8 mm table support margin.

`--fold-surface` writes `surface.csv`. It checks the layout digest and fixed head pose, intersects estimated shirt masks from both images, removes one pixel around the edges and projects common depth hits into height above the table. Each pair uses its own visible region. The mean of frame height MAEs fell from 4.17 to 4.10 mm. On 7,352 common pixels at frame 298 the recorded and simulated 95th-percentile heights were 58.69 and 46.85 mm. This measures visible folds only. It cannot identify the same material points or hidden layers.

With `--assets`, `compare_depth.py` also writes `wrist_gap.csv` and `motion.wrist_gap` in the report. It fits each finger independently from depth edges on rows 315–479 of the official wrist images using the calibrated X5 finger meshes at 63, 69 and 75 mm. Missing or unstable edges stop the comparison. Each finger retained at least 57 rows. A one-pixel edge shift plus the spread between cuts gives at most 0.435 mm of sensitivity per gap, excluding calibration and mount errors. Applying the same estimator to the NPU depths gave a mean absolute error of 0.0017 mm against the 598 known simulated gaps. That check shares the mesh and calibration. The estimate on recorded images cannot substitute for joint encoders.

The mean absolute gap error across 598 hand observations changed from 0.326 to 0.327 mm. It remained 0.150 mm on the 144 estimates within 0.5 mm of the closed stop. Of the 598 differences, 93 exceeded the per-sample sensitivity. The largest was 6.58 mm at left step 40. At right step 153 the estimated gap was 0.81 mm and the simulated gap was 1.85 mm. At step 176 the same hand reached 0.81 mm against an estimate of 0.83 mm.

| Current right wrist at step 153 | Head at step 298 |
|---|---|
| ![Simulated pinch](examples/isaac-fold-right-wrist-153.png) | ![Simulated fold](examples/isaac-fold-head-298.png) |

## RGB-D

The host loads assets and prepares static triangles, UV coefficients, textures and the HDR dome. Each changed pose set triggers two T2 depth passes for contact occlusion and directional shadows. The three cameras share these maps. AscendC projects, clips and rasterizes triangles. PyTorch on Ascend evaluates materials, reflections and light visibility. The host reads back RGB bytes and unsigned 16-bit optical-axis depth in millimetres, with zero for a miss. These studio lighting approximations differ from RTX ray tracing.

Each view adds a reflected depth pass across the tabletop. The reflected path length controls the blur of the occlusion. Finger reflections approximate nearby blocks with their mean albedo. Arm housings use interpolated USD normals when available. For flat exports the shader interpolates angle-weighted normals across manifold edges below 25°. Finger pads and sharp edges retain their face normals.

The optional image regression requires the separate CPU reference extensions, CMake, a C++ compiler, Python headers, `pybind11` and `pytest`. Run it in a fresh process. It compares the three 640×480 views at seed 0, layout 0 and the head view after lifting a block 8 cm. It then raises the same block 1 mm per capture, warms up four times and times 20 sets of three synchronous readbacks. Rendering time excludes simulation, stage updates and HTTP.

```bash
bash "$port/build_raster.sh" "$build"
bash "$port/build_physx.sh" "$build"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" STEWARD_TEST_NPU_VIEW=1 STEWARD_TEST_SHARED_EDGES=1 python -m pytest -qs "$port/test_npu_view.py"
```

On an Ascend 910B3 with CANN 9.1.0, PyTorch 2.10.0 and `torch-npu` 2.10.0.post6, the regression read 76 images and ran 52 shadow passes and 76 reflection passes for 981,328 triangles. The median total for three views was 342.9 ms and the 95th percentile was 343.3 ms. The head camera runs first and includes both light passes. Before reflection passes and normal interpolation the median for the same test was 223.4 ms.

| Initial view | Median readback (ms) | RGB MAE vs CPU (0–255) | Mean absolute depth error vs CPU (mm) |
|---|---:|---:|---:|
| Head | 154.3 | 3.03 | 0.00007 |
| Left wrist | 91.9 | 3.97 | 0.00022 |
| Right wrist | 96.6 | 2.80 | 0.00104 |

For layouts with `material_0564`, both views draw the top of the [official ground cube](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/scene_manager/objects/ground.py#L167-L295). USD scales the translation, placing the surface at 47.5 mm in the standard layouts. Keep the entire material folder. Both shaders use a brick-bond approximation of the Fineline base color, normals, roughness and gaps. The rear window frame limits the key light reflection. Other materials retain the room parquet approximation. Lighting development used episode 0000000. Before the ground change three views took a median 322.3 ms.

## Rigid-body dynamics

The host decodes the USD joint frames, mass properties and collider dimensions, submits the 16 joint targets, and copies results back to the stage. The AscendC kernel advances ten 4 ms substeps per 25 Hz action. The first eight use fractions 1/9 through 8/9. Interpolation starts at the measured arm positions and previous commanded gripper opening, as in [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/eval_env.py#L579-L640). The kernel computes articulated mass matrices, implicit drives, contact manifolds, friction impulses and rigid transforms. A device counter must advance by ten before the port accepts a state.

The [RoboDojo controller](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/robot_manager/control_manager.py#L22-L48) limits both fingers to within 10.8 mm of the measured seventh joint at every tick. The next action starts from the last limited command. Each 4 ms tick uses eight 0.5 ms temporal iterations with coupled joint impulses, velocity-dependent inertial forces and patch friction. The [PhysX drive equations](https://github.com/NVIDIA-Omniverse/PhysX/blob/5ca9f472105a90d70d957c243cb0ef36fe251a9f/physx/source/lowleveldynamics/shared/DyCpuGpuArticulation.h#L74-L89) guide the implementation. The NPU holds the mass matrix and contact Jacobians fixed during a tick.

The kernel tests oriented boxes for the table, blocks, links and finger pads. For each finger and cube it also checks a 24-vertex, 44-face hull. A pad within the 2 mm prediction margin can hide a collision farther up the finger. Prefer the clipped pad contacts unless the hull penetrates more than 0.1 mm deeper. For an edge pair with a unique supporting segment, use the closest point on the cube edge to locate the impulse. The hull can bridge grooves. Link collisions skip direct parent-child pairs and use both hulls' face normals, local axes and their cross products. Some edge pairs and native convex decomposition are missing. Rebuild `dynamics.so` with `build_dynamics.sh`. The v4 symbol alone cannot identify the contact algorithm.

The wake timer can expire on a slowly moving block while a gripper keeps it active. The kernel updates the timer from translational and rotational energy and the number of contacts. When a block with an expired timer loses its last contact, it keeps the previous pose, clears velocities and resumes integration on the next tick. This approximates [PhysX sleep](https://github.com/NVIDIA-Omniverse/PhysX/blob/5ca9f472105a90d70d957c243cb0ef36fe251a9f/physx/source/lowleveldynamics/src/DySleep.cpp#L168-L235) only for a newly isolated block.

Use `--match-x5` for the standalone CPU diagnostic. It aligns interpolation and finger limits, configures force limits, table friction and solver iterations, and leaves the normal CPU mode unchanged. Rebuild the CPU extension before running the diagnostic. The 434-action test uses known initial positions. Hardware tests include unconstrained finger motion, dropping a block, driving an open hand through the table, both elbow directions and commanding both wrists to the same pose.

Install `pytest` in both environments. Run the tests on Ascend, capture the reference in the CPU environment with both extensions, then replay it on Ascend.

```bash
STEWARD_TEST_ISAAC_NPU=1 python -m pytest -q "$port/test_isaac_npu.py"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/check_dynamics.py" capture --match-x5 --out "$build/cpu"
python "$port/check_dynamics.py" replay-npu --reference "$build/cpu/reference.npz" --out "$build/npu"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/check_contacts.py" --out "$build/cpu-contacts"
python "$port/check_contacts.py" --reference "$build/cpu-contacts" --out "$build/npu-contacts"
```

## Validation

On Ascend 910B3 the official demonstration replay reached the development stop condition after 261 of 266 available actions. It recorded 2,610 physics substeps and 786 RGB-D images across 262 states including reset. The final centres were 782.50, 817.50 and 852.50 mm high. The last five actions were excluded. The arm tracking RMS was 0.00439 rad and the flange RMS was 1.74 mm and 0.293°. The maximum flange position error was 5.67 mm. This is one scripted replay, with no policy success rate.

| Matched RGB | Frames | MAE (0–255) | PSNR (dB) |
|---|---:|---:|---:|
| Head | 262 | 11.98 | 22.93 |
| Left wrist | 262 | 13.85 | 22.75 |
| Right wrist | 262 | 12.70 | 23.83 |
| All | 786 | 12.84 | 23.14 |

[Per-frame results](isaac-npu-rgb.csv) include frames used to adjust the lighting. The previous lighting pass on this replay gave MAE 15.54 and PSNR 21.16 dB. Differences remain in reflections, contact shadows, highlights and small texture details.

For the earlier [matched views](isaac-matched.csv) with the single-step drive solver, both renderers used the exact same NPU scene transforms and camera calibration at ten checkpoints. Across 30 pairs the RGB MAE between renderers was 4.37. Depth differed by more than 1 mm at 0.00104% of pixels. Against the demonstration at those checkpoints RGB MAE was 15.39 for CPU and 13.54 for NPU.

| View | `isaac-cpu` | `isaac-npu` |
|---|---|---|
| Head, 145 | ![CPU placement](examples/isaac-cpu-head.png) | ![NPU placement](examples/isaac-npu-head.png) |
| Right wrist, 35 | ![CPU grasp](examples/isaac-cpu-wrist.png) | ![NPU grasp](examples/isaac-npu-wrist.png) |
| Head, 261 | ![CPU stack](examples/isaac-cpu-stack.png) | ![NPU stack](examples/isaac-npu-stack.png) |

On the independent 434-action sequence at seed 0, layout 0, both the standalone CPU SDK with `--match-x5` and Ascend reached a three-block stack. Across 435 states the RMS errors were 0.0000103 rad for arm joints, 0.052 mm for fingers, 0.0041 mm for flanges and 0.134 mm for block centres. Maximum block centre error was 0.313 mm. Against the same reference, the single-step drive solver had flange and block centre RMS errors of 0.209 and 0.237 mm. The NPU replay took 3.10 seconds including stage synchronization and state recording, excluding initialization and rendering.

[Six open-loop probes](isaac-contacts.csv) use seed 0 and 607 actions in total. Standalone PhysX with matched parameters records the 16 drive targets. Both Ascend versions replay the same arrays. Distances are Euclidean errors against CPU, including reset. The previous version used the spheres in PR #109. Negative elbow flexion reduced RMS error but increased the peak error at step 2.

| Probe and position (mm) | Previous RMS | Current RMS | Previous max | Current max |
|---|---:|---:|---:|---:|
| Wrist collision, flanges | 14.610 | 0.700 | 28.714 | 1.866 |
| Negative flexion, flanges | 2.244 | 1.164 | 9.333 | 11.505 |
| Positive flexion, flanges | 0.00091 | 0.00091 | 0.00428 | 0.00428 |
| Table contact, flanges | 0.067 | 0.067 | 0.672 | 0.672 |
| 30 mm block trial, centres | 1.302 | 0.070 | 17.860 | 0.240 |
| 40 mm block trial, centres | 1.155 | 0.057 | 18.537 | 0.207 |

Use `h5py` and the [official X5 demonstration](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/stack_blocks/arx_x5/data/episode_0000000.hdf5) for the RGB and state checks. Only the exact HDF5 revision below is accepted. Omit `--all-frames` for ten checkpoints. Each output directory must be new.

```bash
demo=data/RoboDojo/stack_blocks/arx_x5/data/episode_0000000.hdf5
hf download RoboDojo-Benchmark/RoboDojo "$demo" --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --local-dir "$build/data"
python "$port/replay_demo.py" --backend isaac-npu --assets "$ROBODOJO_ASSETS" \
  --demo "$build/data/$demo" --out "$build/replay" --all-frames
```

This RGB file stores the next arm measurements and gripper commands as action targets, three JPEG streams, camera calibration and flange poses. It has no original evaluation layout, drive substeps, independent finger encoders, object poses, depth or device telemetry. The replay estimates block positions by projecting three annotated top-face centres onto the plane 35 mm above the table. The recorded wrist views at steps 35, 120 and 197 match the projected 35 mm silhouettes. Full-frame RGB metrics compare equal frame indices including camera tracking and layout errors. Replaying measured targets measures tracking error.

## Lighting check on blocks

[Episode 0000001](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/stack_blocks/arx_x5/data/episode_0000001.hdf5) was used to compare wood panel reflections. Both views use recorded intrinsics and [synchronized transforms](examples/episode_0000001-poses.npz). Each frame takes all links, fingers, blocks and camera mounts from one Ascend replay tick. We estimated the 35 mm blocks from the head view at reset and wrist silhouettes at frames 35, 118 and 197. The recording lacks block poses. Excluding those four timestamps leaves 792 views with RGB MAE of 13.72 for CPU and 11.10 for NPU.

| View | CPU MAE | NPU MAE | CPU PSNR (dB) | NPU PSNR (dB) |
|---|---:|---:|---:|---:|
| Head | 13.44 | 10.76 | 21.87 | 23.37 |
| Left wrist | 11.96 | 9.33 | 23.94 | 25.09 |
| Right wrist | 15.73 | 13.22 | 21.72 | 22.56 |
| All | 13.71 | 11.10 | 22.40 | 23.55 |

The table above uses the [current room lighting](isaac-x5-lighting.csv). Earlier finger reflection measurements follow. For the [804 pairs](isaac-views-0000001-fingers.csv), both runs reuse the same CPU images and official JPEGs. The NPU shader estimates the block edges and corner radius from mesh vertices. On the inner fingers it projects each moving block into the reflection cone, allows partial occlusion and approximates the opposing finger's shadow. Against the [previous version](isaac-views-0000001-coat.csv), overall MAE fell from 12.045 to 12.023. Of 804 views, 405 improved, 288 regressed and 111 tied. Right wrist MAE fell from 17.137 to 16.327 at frame 51 but increased by 0.321 at frame 198. The NPU beat the CPU in 760 views. All NPU depth pixels were unchanged. The reflection alone cannot establish penetration.

Using gripper targets as finger positions previously gave 17.13 mm maximum pad box overlap. With synchronized poses, four fingers and three 35 mm cubes at 268 samples produced [110 overlaps](isaac-views-0000001-contacts.csv) in 3,216 tests. The separating-axis test gave a maximum pad box overlap of 0.0143 mm. We transformed the full finger STLs into each cube's coordinates and measured the deepest surface point inside the cube with `triangle_depth`. The left hand peaked at 0.0141 mm at frame 132 and the right at 0.0133 mm at frame 51. This check excludes intermediate substeps.

A separate Ascend observer replayed the same 267 actions from copies of the input state. All 416 state floats at each action end matched the uninstrumented kernel bit for bit. All 268 control samples matched the frozen body and camera transforms exactly. Checking every 4 ms including reset gives 2,671 samples and 32,052 finger–cube tests. [The 1,119 rows](isaac-views-0000001-substeps.csv) include every pad or mesh overlap over 0.000001 mm. The full mesh entered a cube in 1,117 tests. The right peak was 0.01545 mm at tick 509 (2.036 s), one tick before frame 51. The left peak was 0.01663 mm at tick 1,319. The maximum pad box overlap was 0.01680 mm. These are discrete samples, with no continuous sweep or measured GPU cube poses.

Use the NPU environment with the CPU raster extension and `h5py`. Add `--frames 35 52 145 210` for a short run. The default only renders. Add `--verify-replay` to replay 267 actions and check every body and camera pose before rendering. Use the updated archive supplied with the code. The earlier one lacks synchronized cameras.

| Camera and frame | `isaac-cpu` | `isaac-npu` |
|---|---|---|
| Head, 145 | ![CPU](examples/episode1-cpu-head.png) | ![NPU](examples/episode1-npu-head.png) |
| Right wrist, 52 | ![CPU](examples/episode1-cpu-wrist.png) | ![NPU](examples/episode1-npu-wrist.png) |

```bash
demo1=data/RoboDojo/stack_blocks/arx_x5/data/episode_0000001.hdf5
hf download RoboDojo-Benchmark/RoboDojo "$demo1" --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --local-dir "$build/data"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/compare_demo_views.py" \
  --assets "$ROBODOJO_ASSETS" --demo "$build/data/$demo1" \
  --poses "$port/examples/episode_0000001-poses.npz" --out "$build/views" --verify-replay
```

Download the [official RGB-D edition](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=7b3c27392d3ffce249a106d0391f3347510a9790&FilePath=data/RoboDojo_depth/stack_blocks/arx_x5/data/episode_0000001.hdf5) to `stack_rgbd` below. It also works as the `--demo` input above. Both editions have identical JPEGs, calibration, actions and states across all 268 frames. We checked body and camera transforms through all 267 actions at an absolute tolerance of 0.000001. Both renderers share the same poses. Wrist camera centres and optical axes differ from the recording by 0.954 mm and 0.173° on average. The pose archive has no joint measurements. The comparator uses only verified transforms.

Over [804 depth pairs](isaac-stack-depth.csv), mean absolute errors against the recorded depth were 1.805 mm on NPU and 2.140 mm on CPU. Both had a p95 of 3 mm. NPU head, left wrist and right wrist errors were 1.39, 1.42 and 2.61 mm respectively. CPU rounds to the nearest integer while NPU and the recorder truncate to whole millimetres. The mean difference of 0.493 mm between backends includes quantization as well as geometry.

Across 536 wrist observations, the mean absolute difference between calibrated depth estimates and the frozen X5 pad gaps was 0.058 mm. This check uses the shared transforms and does not compare the two renderers.

```bash
stack_rgbd=data/RoboDojo_depth/stack_blocks/arx_x5/data/episode_0000001.hdf5
for backend in npu cpu; do
  python "$port/compare_depth.py" --assets "$ROBODOJO_ASSETS" --demo "$stack_rgbd" --run "$build/views" \
    --backend "$backend" --poses "$port/examples/episode_0000001-poses.npz" \
    --out "$build/views-depth-$backend"
done
```

## Executed action replay

The [Hybrid records](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb) are third-party simulations. Each 14-D action differs from the next observation. Group 0 layouts 0–3 for each task give 12 independent open-loop inputs. Fixed limits are 500 controls for folding, 550 for stacking and 400 for ordering. The recordings allowed 200 more per task. Keep the original order and stop at local termination or the end of the input. The conversion checks the Parquet hash, tick numbers and terminal markers. Replay verifies the control, state and flag arrays. Optional video checks cover all three SHA-256 hashes, cadence, dimensions and complete decoded lengths, including unused suffixes.

[All 20 runs](isaac-hybrid.csv) cover 12 NPU and 8 CPU cases. CPU uses `--match-x5` on the two rigid tasks. NPU comparison covers 4,427 controls and 579 images. The three views are paired by control index at reset, every 25 controls and at the last local sample. The 25 Hz H.264 streams contain no depth. The times cover the action loop including sampled RGB and file writes, excluding reset and suffix validation.

| Task | Episodes in layout order | Recorded successes | Reproduced on NPU | Arm RMS (rad) | RGB MAE |
|---|---|---|---|---:|---:|
| Fold | 035, 036, 037, 154 | 035, 154 | 035 | 0.002076 | 20.879 |
| Stack | 116, 117, 118, 211 | 117, 118, 211 | 211 | 0.002647 | 21.966 |
| Order | 119, 120, 191, 192 | 119, 192 | 119 | 0.002149 | 21.919 |

Seven recordings end in success. Six finish within the local limits and three of those six also pass locally. Episode 192 ends at 586 controls, beyond the 400-control limit. Episodes 036, 116, 120 and 191 also stop early. These are development checks. There is no closed-loop policy or verified GPU solver, and no recorded block poses. The two reported openings are rate-limited commands. RMS covers the 12 arm joints at the end of each executed control, excluding reset.

In 154 both arms returned with open grippers and the sleeves passed. The left hem relative to its shoulder reached −99.46 mm along the garment Y axis, missing the −95 mm lower bound by 4.46 mm. In 036 and 037 the hems and right arm return both failed at the last local step. All four garment trajectories and arm measurements matched the previous NPU version exactly. At 232 hand samples with the recorded tip within 8 mm of the table, the simulated tip was higher in every case. Median paired difference was +6.553 mm, using the recorded arm pose for forward kinematics. This is a different sample from the five demonstrations above.

| 035 at control 291, passed | 154 at control 302, hem outside limit |
|---|---|
| ![035](examples/hybrid-npu-035.png) | ![154](examples/hybrid-npu-154.png) |

[Changes from the pad-first solver and previous lighting](isaac-hybrid-delta.csv) show the limits of the improvements. On the 579 Hybrid images, mean RGB error rose from 21.508 to 21.574. The same-index comparison includes timing, lossy compression and motion differences. On the eight rigid recordings arm RMS rose from 0.002397 to 0.002419 rad. In 117 it fell from 0.006316 to 0.002805, but in 192 it increased from 0.000991 to 0.003962. CPU arm RMS was 0.002550 rad and RGB MAE was 25.315 across 378 views. Both backends completed 211 and 119 only.

For the rigid recordings the peak finger depth at the end of each control fell from 9.601 to 0.037 mm. Use the actual USD half extents, including 30 mm blocks in 118 and 211. A separate diagnostic build saved joints and block transforms after each 4 ms tick. Every tenth sample matched the corresponding uninstrumented rollout exactly. At these 28,970 ticks the maximum fell from 10.557 mm in 120 to 0.396 mm in 192. This discrete check still misses motion within a tick. Keeping eight temporal iterations and the original table friction avoids the larger penetrations measured with 16 iterations or reduced friction. The 379-action ordered regression passed with peak sampled depth 0.00416 mm. All 268 archived transforms for the earlier stacking demonstration matched within 1e-6.

Set `records` to the dataset root. For each [listed episode](hybrid-records.json) keep `data/chunk-000/file-NNN.parquet` and `videos/observation.images.{cam_high,cam_left_wrist,cam_right_wrist}/chunk-000/file-NNN.mp4`. Only conversion needs PyArrow. Build both backends first. Omit both video options for state-only replay. Set `STEWARD_TEST_HYBRID="$build"` for the optional 38-control shaft regression in `test_isaac_npu.py`.

```bash
python -m pip install pyarrow==20.0.0
for task in fold_clothes stack_blocks stack_blocks_by_language; do
  case "$task" in
    fold_clothes) episodes=(035 036 037 154) ;;
    stack_blocks) episodes=(116 117 118 211) ;;
    stack_blocks_by_language) episodes=(119 120 191 192) ;;
  esac
  for layout in 0 1 2 3; do
    id="${episodes[$layout]}"
    record="$build/trace$id.npz"
    python "$port/hybrid_reference.py" "$records/data/chunk-000/file-$id.parquet" \
      --task "$task" --layout "$layout" --out "$record"
    for backend in isaac-npu isaac-cpu; do
      if [[ "$task" == fold_clothes && "$backend" == isaac-cpu ]]; then continue; fi
      PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/replay_hybrid.py" "$record" \
        --task "$task" --layout "$layout" --video-root "$records" --every 25 \
        --backend "$backend" --out "$build/$backend-$id"
    done
  done
done
```

## Optional replay experiments

Add `--overhead-irradiance 1` to an NPU `replay_hybrid.py` run with `--video-root` for an extra vertical white light. This is a lighting hypothesis. With identical trajectories, layouts and reference bytes across 579 sampled camera pairs, [mean RGB error](isaac-hybrid-lighting.csv) fell from 21.574 to 18.429 out of 255, and from 20.879 to 17.991 for the 201 shirt views. All 12 episode means improved, but 30 individual views had no improvement. The default is zero and the HDF5 references use the original light.

Use `--compress-table` on `replay_fold.py` or `replay_hybrid.py --task fold_clothes` to test a thinner loaded garment under the fingertips with tangential support. A separate X5 binary preserves the default solver's floating-point order. Only the two coupled cloth microsteps read these height offsets. The [four Hybrid traces](isaac-fold-compression.csv) include 213 matched hand samples with the recorded nominal tip within 8 mm of the table. Mean absolute height error fell from 5.963 to 0.316 mm. Episode 36 stopped at 305 rather than 500 controls with a positive result that disagrees with the recording. Episode 37 has 69 finger hull overlaps across six frames and 2,812 cloth self-crossings. The experiment remains off by default.

## Native comparison

For an exact comparison, capture the same layout and action file separately on Ascend and on a native RTX installation with the [official simulator](README.md). Copy both capture directories to one machine for the final command. The native probe requires GPU physics, three synchronized CUDA render products and a 4 ms timestep. Use the same `--every N` on both capture commands to sample images. All physics states are retained. With Fabric enabled, the probe reads world transforms from the rendered camera in Fabric to avoid stale USD wrist poses. Only a simulated interface test covers this path.

```bash
python "$port/compare_isaac.py" capture --backend isaac-npu --assets "$ROBODOJO_ASSETS" \
  --actions "$build/cpu/reference.npz" --out "$build/ascend"
python "$port/compare_isaac.py" capture --backend isaac --assets "$ROBODOJO_ASSETS" \
  --source "$ROBODOJO_SOURCE" --actions "$build/cpu/reference.npz" --out "$build/rtx"
python "$port/compare_isaac.py" compare --gpu "$build/rtx" --npu "$build/ascend" --out "$build/comparison.json"
```

The comparator checks RGB, metric depth, camera calibration, joints, block poses and 18 block contact pairs at the last substep. Exit status 0 means exact equality on the samples, 1 indicates differences and 2 indicates an invalid comparison. A native RTX capture with matching layout, drives and contact data is still missing.
