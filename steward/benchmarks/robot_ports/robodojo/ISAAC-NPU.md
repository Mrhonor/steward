# RoboDojo on Ascend

English | [中文](ISAAC-NPU.zh.md)

`--bench-set backend=isaac-npu` runs the dual X5 `stack_blocks` and `fold_clothes` pilots on one Ascend device. The patched Isaac Sim 5.1 SimulationApp manages the OpenUSD stage. Steward supplies the AscendC solver and renderer. This path has no dependency on Kit, CUDA or RTX and produces development results only.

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

```bash
t2="$PWD/npu/ascendsim/common/npu_ascriptor_t2"
python -m pip install decorator psutil attrs protobuf cloudpickle six absl-py ml_dtypes
PYTHONPATH="$t2/src_tree/src:$PYTHONPATH" python -m proxy2real_render.custom_op.build \
  --cann-path "$ASCEND_HOME_PATH" --output "$build/t2"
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

The expected renderer is `ascend-t2-isaac-npu`. Use `--bench-mode serve` for an interactive port. If the operator library cannot load, check the CANN version, vendor directory and shared library paths. Missing NPU resources fail the run. There is no CPU rendering fallback.

## Folding a shirt on Ascend

Use one `Garment/Top_Long` item without rigid clutter. Include its `object.usdz`, `metadata.json` and the layout's `Material/Garment` USD and textures. Rebuild with `build_dynamics.sh` in a new directory. Keep `cloth.so` beside `dynamics.so`. If OpenUSD lives outside the Python environment, pass `--extensions /path/to/directory-containing-pxr` to `install.py`. The port has an isolated Python path.

```bash
python -m steward.cli --root "$build/runs" up --scenario bench:robodojo \
  --bench-root "$build/manifest" --bench-mode smoke \
  --bench-set backend=isaac-npu --bench-set task=fold_clothes
```

This checks the default evaluation layout (seed 0, layout 0, shirt 00009). Use `serve` to control both arms. Each 40 ms action runs ten X5 steps. Every 4 ms the hands and garment exchange measured pad poses and contact data on one NPU stream. Each of the two 2 ms cloth steps runs sixteen position iterations. AscendC integrates gravity, stretch, bending, table friction, particle and point-edge self-contact. The host prepares topology, updates the USD stage and evaluates the fold. T2 refreshes mesh normals and culling bounds. The shader estimates occlusion on the shirt from the palms and fingertips.

Particles attach relative to both inner pad faces during closure. AscendC estimates layer count from attached rest area and approximates normal spring stiffness with bending stiffness. Drives compress the layers down to twice the wall rest offset minus one particle diameter, 3 mm here. Velocity uses unloaded coordinates. Opening the fingers releases compressed cloth when pressure drops to zero. The original opening threshold also releases the cloth.

At the start and midpoint of each microstep, an oriented area constraint uses area-weighted normals of edge neighbours to resist local collapse and inversion. The lower bound is the smaller of half the rest area and the initial projected area. Self-contact refreshes at the midpoint. After compression, separating-axis tests against nearby pad boxes apply only the deepest correction per vertex. The pads receive compression and table support feedback. The model omits impulses from triangle corrections, full garment weight, overload slip and continuous collision detection. A voxel grid estimates reflected light from cloth on the four fingers. Rebuild both shared libraries in a new directory after upgrading.

For the separate [official X5 RGB-D recording](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=ec971650b4949d81893d5daa0f30f2ae744f9548&FilePath=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000002.hdf5), install `h5py`, use a fresh output path and put the file at `demo` below. The replay checks the HDF5 digest and also accepts the [RGB edition](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/fold_clothes/arx_x5/data/episode_0000002.hdf5). Both have identical JPEGs, camera calibration, 14-component actions and states across 306 frames. The script fits shirt 00004's initial pose and material using this demonstration, starting with a copy of seed 0, layout 1. The original templates stay unchanged. Camera intrinsics come from the recording and wrist poses come from the simulated X5.

```bash
demo=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000002.hdf5
python "$port/replay_fold.py" --assets "$ROBODOJO_ASSETS" --demo "$demo" \
  --out "$build/fold-2" --all-frames
python "$port/check_fold_contact.py" --assets "$ROBODOJO_ASSETS" \
  --trajectory "$build/fold-2/trajectory.npz" --out "$build/fold-2/contact"
python "$port/compare_depth.py" --demo "$demo" --run "$build/fold-2" --out "$build/fold-depth"
```

The replay stops at the first terminal state. Omitting `--all-frames` saves selected views and prevents full depth comparison. Inspect `layout.json`, `eval.json`, `trajectory.npz`, the original JPEGs in `reference/`, RGB and millimetre depth PNGs in `candidate/` and per-camera RGB errors in `report.json`. `compare_depth.py` requires the RGB-D edition, checks each camera, frame index and JPEG and writes `depth.csv` and a separate `report.json`.

All 305 usable actions equal the following state. Each arm's six joint positions and flange pose are [simulated measurements](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/observation_manager/obs_manager.py#L141-L211). Each gripper field holds the [previous command](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/robot_manager/robot_manager.py#L140-L185). We use the first 298 actions as targets. Independent 250 Hz drive commands, finger measurements, contacts and cloth vertex trajectories are unavailable. This fitted replay measures tracking and visible surfaces. It cannot measure policy success or establish GPU physics equivalence.

On a 910B3 the development check passed at step 298. Both hands opened and returned home after the sleeve and hem checks passed. Replays using the RGB and RGB-D editions had identical joint states, garment coordinates and attachment counts at all 299 states. All 1,794 RGB and depth PNGs matched byte for byte. The 9,455 particles took 6,360 microsteps including 0.8 s of settling. In the RGB-D run, rendering and reading back three views together took a median 385 ms and p90 407 ms after four warm-up sets, excluding dynamics, stage updates and file writes.

| Same layout and actions, steps 0–298 | [One-way coupling](isaac-fold.csv) | [Pad feedback and occlusion](isaac-fold-contact.csv) | [Compression and reflection](isaac-fold-pressure.csv) | [Oriented area and release](isaac-fold-area.csv) |
|---|---:|---:|---:|---:|
| RGB MAE out of 255, head / left wrist / right wrist | 12.87 / 19.95 / 21.51 | 12.84 / 21.08 / 21.23 | 12.88 / 18.16 / 19.02 | 12.82 / 18.04 / 18.65 |
| Pooled RGB MAE / PSNR, 897 pairs | 18.11 / 17.71 dB | 18.38 / 17.31 dB | 16.69 / 18.31 dB | 16.50 / 18.44 dB |
| Head garment IoU against a fixed color mask, mean / final | 88.94% / 76.76% | 90.24% / 79.96% | 88.84% / 70.28% | 90.31% / 84.42% |
| Frames inside the pads / mean area inside per frame | 154 / 131.95 mm² | 0 / 0 mm² | 0 / 0 mm² | 0 / 0 mm² |
| Frames with strict self-crossings / summed triangle pairs | 65 / 259 | 141 / 482 | 157 / 432 | 78 / 287 |

`check_fold_contact.py` reads `Robots/x5/meshes/link{7,8}.STL` and clips cloth triangles to the four distal pad boxes at each sample. It excludes finger housings, cloth thickness and motion between samples. Strict self-crossings count nonadjacent welded triangle pairs with an edge through the other triangle's interior, excluding coplanar and boundary contacts. All four runs ended with zero crossings. The offline head projection uses a color estimate from the recorded JPEG for `head_color_iou`. The `head_visible_iou` estimate also removes projected arms. Neither mask has human labels.

RGB MAE improved on 509 of 897 images over the compression run. The largest regression was right wrist frame 247, from 18.18 to 21.72. Self-crossings peaked at 12 pairs on frame 162. Garment width, creases, arm reflections and shadows still differ in the final frame.

Compare optical depth with `approximate_depths` over common hits excluding 0 and 65535, weighted by pixel count. All 275,558,400 fold pixels were valid. NPU truncates to whole millimetres like the recorder. The compression run rounded to the nearest integer, so the comparison includes a quantization change. The head shirt region uses the recorded JPEG alone. Its depth errors include any exposed table or occluders in the candidate.

| Depth error | Compression | Oriented area constraint |
|---|---:|---:|
| Head / left wrist / right wrist MAE (mm) | 2.08 / 6.33 / 5.29 | 1.66 / 5.90 / 4.94 |
| Pooled MAE / p95 (mm) | 4.57 / 18 | 4.17 / 17 |
| Pixels within 5 mm | 84.54% | 84.97% |
| Head shirt region MAE / p95 (mm) | 5.13 / 20 | 4.82 / 19 |

The mean absolute error over 12 arm joints at matching frame indices was 0.00243 rad. Mean flange position and rotation errors were 1.445 mm and 0.343°. Wrist camera centres and optical axes differed by 1.662 mm and 0.285° on average. Final head shirt region depth MAE was still 11.12 mm.

On rows 335–345 of each 640×480 wrist image (zero-based), keep runs of at least eight pixels with red below 40. Take the median span between the outermost endpoints across these rows. At left step 47 and right steps 153 and 239 the recording spans 173, 173 and 174 pixels. The compression run spans 193, 191 and 190 pixels. The oriented area run spans 193, 192 and 190 pixels. This silhouette measure depends on lighting and occlusion and cannot recover physical finger separation.

| Right wrist at step 153 | Head at step 298 |
|---|---|
| ![Simulated pinch](examples/isaac-fold-right-wrist-153.png) | ![Simulated fold](examples/isaac-fold-head-298.png) |

## RGB-D

The host loads assets and prepares static triangles, UV coefficients, textures and the HDR dome. Each changed pose set triggers two T2 depth passes for contact occlusion and directional shadows. The three cameras share these maps. AscendC projects, clips and rasterizes triangles. PyTorch on Ascend evaluates materials, reflections and light visibility. The host reads back RGB bytes and unsigned 16-bit optical-axis depth in millimetres, with zero for a miss. These studio lighting approximations differ from RTX ray tracing.

Each view adds a reflected depth pass across the tabletop. The reflected path length controls the blur of the occlusion. Finger reflections approximate nearby blocks with their mean albedo. Arm housings use interpolated USD normals when available. For flat exports the shader interpolates angle-weighted normals across manifold edges below 25°. Finger pads and sharp edges retain their face normals.

The optional image regression requires the separate CPU reference extensions, CMake, a C++ compiler, Python headers, `pybind11` and `pytest`. Run it in a fresh process. It compares the three 640×480 views at seed 0, layout 0 and the head view after lifting a block 8 cm. It then raises the same block 1 mm per capture, warms up four times and times 20 sets of three synchronous readbacks. Rendering time excludes simulation, stage updates and HTTP.

```bash
bash "$port/build_raster.sh" "$build"
bash "$port/build_physx.sh" "$build"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" STEWARD_TEST_NPU_VIEW=1 python -m pytest -qs "$port/test_npu_view.py"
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

For table and block contacts the kernel uses oriented boxes, including the links and finger pads. For self and cross-arm collisions it selects 24 convex hull vertices and 44 faces per USD link, excluding direct parent-child pairs. The kernel tests both sets of face normals, local axes and their cross products, with a single contact per link pair. It omits some edge pairs and native convex decomposition. Rebuild `dynamics.so` for the changed model and state buffers. Loading the old library fails before simulation.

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

## Independent lighting check

[Episode 0000001](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/stack_blocks/arx_x5/data/episode_0000001.hdf5) did not inform lighting changes. Both views use recorded intrinsics and [synchronized transforms](examples/episode_0000001-poses.npz). Each frame takes all links, fingers, blocks and camera mounts from one Ascend replay tick. We estimated the 35 mm blocks from the head view at reset and wrist silhouettes at frames 35, 118 and 197. The recording lacks block poses. Excluding those four timestamps leaves 792 views with RGB MAE of 13.72 for CPU and 12.66 for NPU.

| View | CPU MAE | NPU MAE | CPU PSNR (dB) | NPU PSNR (dB) |
|---|---:|---:|---:|---:|
| Head | 13.44 | 12.19 | 21.87 | 22.78 |
| Left wrist | 11.96 | 11.18 | 23.94 | 24.27 |
| Right wrist | 15.73 | 14.57 | 21.72 | 22.09 |
| All | 13.71 | 12.65 | 22.40 | 22.95 |

NPU had lower RGB MAE against the official JPEGs in 788 of [804 views](isaac-views-0000001.csv). CPU and NPU differed by 3.41 RGB levels on average. The earlier run that rounded both depths to the nearest millimetre had a mean difference of 0.00045 mm. Errors against the recording include replay and lighting differences. The previous archive used gripper targets as finger positions. Synchronizing poses cut maximum overlap between four pad boxes and three blocks from 17.13 to 0.0143 mm across 268 frames. This check excludes intermediate substeps.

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

```bash
stack_rgbd=data/RoboDojo_depth/stack_blocks/arx_x5/data/episode_0000001.hdf5
for backend in npu cpu; do
  python "$port/compare_depth.py" --demo "$stack_rgbd" --run "$build/views" \
    --backend "$backend" --poses "$port/examples/episode_0000001-poses.npz" \
    --out "$build/views-depth-$backend"
done
```

## Executed action replay

The [third-party Hybrid records](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb) separate each executed control from the next observation. Both backends replay the original 14 targets per tick from layout group 0. Each stops at a stack with both arms home, the end of the record or 550 controls. CPU uses the drive settings of `--match-x5`. Arm RMS covers the 12 measured joints over the executed prefix, excluding reset. The [eight replays](isaac-hybrid.csv) report the NPU gripper command error separately because the recorded openings are rate-limited commands.

| Layout | Episode | Replayed / available | CPU (rad) | NPU (rad) | Recorded success | Stack and return on CPU / NPU |
|---|---:|---:|---:|---:|---|---|
| 0 | 116 | 550 / 750 | 0.004832 | 0.002891 | No | No / No |
| 1 | 117 | 247 / 247 | 0.001639 | 0.002804 | Yes | No / No |
| 2 | 118 | 428 / 428 | 0.001846 | 0.002131 | Yes | No / No |
| 3 | 211 | 271 / 271 | 0.000159 | 0.000151 | Yes | Yes / Yes |

Both backends reproduced only layout 3 of the three recorded successes. On layout 1 the NPU joint error peaked at 0.05471 rad during the first grasp at step 35. The records used a 750-step limit. The native environment settles the scene before reset observations, while the local pilot starts directly from the layout. These traces lack block poses, contacts and GPU physics evidence. Open-loop replay cannot measure closed-loop policy success or establish GPU parity.

Only conversion requires PyArrow. Download the four Parquet files under `data/chunk-000` at the linked revision and set `records` to that directory. Use an environment with both extensions built.

```bash
python -m pip install pyarrow==20.0.0
episodes=(116 117 118 211)
for layout in 0 1 2 3; do
  file="$records/file-${episodes[$layout]}.parquet"
  record="$build/hybrid-$layout.npz"
  python "$port/hybrid_reference.py" "$file" --layout "$layout" --out "$record"
  for backend in isaac-cpu isaac-npu; do
    PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/replay_hybrid.py" "$record" \
      --layout "$layout" --backend "$backend" --out "$build/$backend-$layout"
  done
done
```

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
