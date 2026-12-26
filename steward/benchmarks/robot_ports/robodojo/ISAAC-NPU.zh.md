# 在昇腾上运行 RoboDojo

[English](ISAAC-NPU.md) | 中文

`--bench-set backend=isaac-npu` 在单张昇腾卡上运行双臂 X5 的 `stack_blocks` 试验场景。打过补丁的 Isaac Sim 5.1 SimulationApp 管理 OpenUSD 场景，Steward 提供 AscendC 求解器和渲染器。该模式无需 Kit、CUDA 或 RTX，结果仅供开发验证。

## 构建和启动

在 Linux 的 `steward/` 目录运行。使用已安装 Steward、NumPy、SciPy、Pillow、OpenCV、`usd-core` 26.11、PyTorch 2.10 和配套 `torch-npu` 的 Python 3.11 环境。安装 CANN、编译工具和对应的 Python 构建依赖。挂载 [RoboDojo 资产](README.zh.md)，包括 X5 USD、支架、积木 USDZ、房间、材质贴图和 HDR 背景。导入 PyTorch 前将 `CARD` 设为空闲物理卡编号，T2 通过逻辑卡 `npu:0` 访问它。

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

要复用兼容的 [T2 算子包](../../../npu/ascendsim/common/npu_ascriptor_t2/README.md)，将 `STEWARD_NPU_TEX_VENDOR` 设为它的绝对目录。从源码构建时使用保留可执行权限的 Linux 检出目录和全新的输出目录。

```bash
t2="$PWD/npu/ascendsim/common/npu_ascriptor_t2"
python -m pip install decorator psutil attrs protobuf cloudpickle six absl-py ml_dtypes
PYTHONPATH="$t2/src_tree/src:$PYTHONPATH" python -m proxy2real_render.custom_op.build \
  --cann-path "$ASCEND_HOME_PATH" --output "$build/t2"
export STEWARD_NPU_TEX_VENDOR="$build/t2/custom_op/vendors/customize"
```

注册清单记录绝对路径，请同时保留清单和构建目录。每次打开新终端后需重新激活 CANN 环境并设置算子路径和设备编号。

```bash
test -f "$STEWARD_NPU_TEX_VENDOR/op_api/lib/libcust_opapi.so"
export ASCEND_CUSTOM_OPP_PATH="$STEWARD_NPU_TEX_VENDOR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
python "$port/install.py" --root "$build/manifest" --assets "$ROBODOJO_ASSETS" \
  --isaac-source "$STEWARD_ISAAC51_SOURCE" --npu-dynamics "$STEWARD_NPU_DYNAMICS"
python -m steward.cli --root "$build/runs" up --scenario bench:robodojo \
  --bench-root "$build/manifest" --bench-mode smoke --bench-set backend=isaac-npu
```

预期渲染器为 `ascend-t2-isaac-npu`。交互运行时改用 `--bench-mode serve`。若算子库加载失败，检查 CANN 版本、算子包目录及动态库搜索路径。缺少 NPU 资源会使启动或渲染失败，不会自动切换至 CPU 渲染。

## RGB-D

主机加载资产，预处理静态三角形、UV 系数、纹理及 HDR 环境光。物体姿态改变后，T2 分别为接触遮蔽和定向阴影绘制深度图，三台相机共用这两张图。AscendC 完成投影、裁剪和光栅化。昇腾上的 PyTorch 计算材质、反射和光照可见性。主机读回 RGB 字节和沿光轴的 16 位无符号毫米深度，未命中时深度为零。摄影棚光照使用近似模型，与 RTX 光线追踪有差异。

可选图像回归测试需要独立的 CPU 参考扩展、CMake、C++ 编译器、Python 头文件、`pybind11` 和 `pytest`。请在新进程运行。测试对比种子 0、布局 0 的三路 640×480 图像以及抬高一块积木 8 厘米后的头部图像。随后每组采集将同一积木抬高 1 毫米，预热 4 组后测量 20 组三路同步读回耗时。渲染耗时不含仿真、场景更新和 HTTP。

```bash
bash "$port/build_raster.sh" "$build"
bash "$port/build_physx.sh" "$build"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" STEWARD_TEST_NPU_VIEW=1 python -m pytest -qs "$port/test_npu_view.py"
```

在昇腾 910B3、CANN 9.1.0、PyTorch 2.10.0 和 `torch-npu` 2.10.0.post6 上，测试场景含 980,936 个三角形，共读回 76 张图像，生成 52 张阴影图。三路总耗时中位数为 223.4 毫秒，95 分位为 223.7 毫秒。头部相机最先运行，耗时包含两次光照投影。

| 初始视角 | 读回中位耗时（毫秒） | 相对 CPU 的 RGB 平均绝对误差（0–255） | 相对 CPU 的深度平均绝对误差（毫米） |
|---|---:|---:|---:|
| 头部 | 103.2 | 7.96 | 0.00011 |
| 左腕 | 58.3 | 3.93 | 0.00022 |
| 右腕 | 61.8 | 2.59 | 0.00858 |

图像对照固定 CPU 场景姿态。昇腾着色器在共面的地板和支撑面上统一应用木地板法线、粗糙度和遮蔽贴图，近似模拟有限距离的摄影棚光源、墙面反射以及 X5 连杆收到的间接光照。光照调整参考了演示 0000000，回放衡量与同一段录像的一致程度。

## 刚体动力学

主机解析 USD 关节坐标系、质量属性和碰撞体尺寸，提交 16 个关节目标并将结果同步到场景。每条 25 Hz 动作由 AscendC 内核执行 10 个 4 毫秒子步。前 8 个子步使用 1/9 至 8/9 的插值比例，机械臂从实测关节位置开始，夹爪从上次指令开始，与 [RoboDojo 的动作插值](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/eval_env.py#L579-L640)相同。内核计算关节质量矩阵、隐式驱动、接触点、摩擦冲量和刚体位姿。设备计数器必须增加 10，端口才会接受新状态。

每个物理子步中，[RoboDojo 控制器](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/robot_manager/control_manager.py#L22-L48)将两指共同目标限制在第七关节实测值的 ±10.8 毫米内。下一条指令从上次限幅后的目标开始。每个 4 毫秒子步分 8 次各 0.5 毫秒的时间迭代，计算耦合关节冲量、速度相关惯性力和接触面摩擦。实现参考 [PhysX 驱动公式](https://github.com/NVIDIA-Omniverse/PhysX/blob/5ca9f472105a90d70d957c243cb0ef36fe251a9f/physx/source/lowleveldynamics/shared/DyCpuGpuArticulation.h#L74-L89)。同一子步内，NPU 固定质量矩阵和接触雅可比矩阵。

桌面、方块、机械臂连杆和指尖与环境的接触使用有向包围盒。自碰撞和双臂互碰对每个连杆使用 12 个从 USD 网格拟合的内切球，排除直接父子连杆。每对连杆取距离最近的一对球，同臂接触计算相对雅可比矩阵。球间空隙、相机外壳和凸分解差异会影响与原生 PhysX 的一致性。新模型和状态缓冲区需要重编 `dynamics.so`，旧库会在仿真前报错。

独立 CPU 诊断使用 `--match-x5` 对齐插值和夹指限幅，配置驱动力上限、桌面摩擦和求解次数，默认 CPU 模式保持不变。诊断前请重编 CPU 扩展。434 条动作的测试使用已知初始位置。硬件测试还覆盖夹指自由运动、方块下落、夹爪压桌、肘关节正反向运动和双腕朝同一处移动。

先在 NPU 环境运行硬件测试，再在安装了两项 CPU 扩展的环境生成参考记录，最后回到 NPU 环境回放。两个环境均需安装 `pytest`。

```bash
STEWARD_TEST_ISAAC_NPU=1 python -m pytest -q "$port/test_isaac_npu.py"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/check_dynamics.py" capture --match-x5 --out "$build/cpu"
python "$port/check_dynamics.py" replay-npu --reference "$build/cpu/reference.npz" --out "$build/npu"
```

## 实测结果

在昇腾 910B3 上回放官方演示，266 条可配对动作中，第 261 步达到开发版终止条件。共执行 2,610 个物理子步，含初始帧在内共 262 个状态，采集 786 张 RGB-D 图像。三块积木的最终中心高度为 782.50、817.50 和 852.50 毫米。末尾 5 条动作未执行。机械臂关节跟踪均方根误差为 0.00439 弧度，末端法兰为 1.74 毫米和 0.293°，末端位置最大误差为 5.67 毫米。本次只回放了一条演示，不能计算策略成功率。

| 同帧 RGB | 帧数 | 平均绝对误差（0–255） | PSNR（dB） |
|---|---:|---:|---:|
| 头部 | 262 | 12.88 | 22.42 |
| 左腕 | 262 | 14.62 | 22.40 |
| 右腕 | 262 | 13.28 | 23.49 |
| 全部 | 786 | 13.59 | 22.74 |

[逐帧结果](isaac-npu-rgb.csv)包含用于调整光照的帧。此前的光照版本回放同一段演示，平均绝对误差为 15.54，PSNR 为 21.16 dB。反射、接触阴影、高光和纹理细节仍有差异。

此前单步驱动求解器的[同姿态渲染对照](isaac-matched.csv)将 10 个时刻的 NPU 场景位姿和相机标定原样交给两个渲染器。30 对图中两端 RGB 平均绝对误差为 4.37，深度差超过 1 毫米的像素占 0.00104%。在同一批时刻对照官方演示，CPU 和 NPU 的 RGB 平均绝对误差分别为 15.39 和 13.54。

| 机位与步数 | `isaac-cpu` | `isaac-npu` |
|---|---|---|
| 头部，第 145 步 | ![CPU 放置](examples/isaac-cpu-head.png) | ![NPU 放置](examples/isaac-npu-head.png) |
| 右腕，第 35 步 | ![CPU 抓取](examples/isaac-cpu-wrist.png) | ![NPU 抓取](examples/isaac-npu-wrist.png) |
| 头部，第 261 步 | ![CPU 堆叠](examples/isaac-cpu-stack.png) | ![NPU 堆叠](examples/isaac-npu-stack.png) |

另用种子 0、布局 0 的 434 条动作对照 `--match-x5`。独立 CPU SDK 和昇腾均完成三层堆叠。全部 435 个状态的关节、夹指、法兰和方块中心均方根误差分别为 0.0000103 弧度、0.052 毫米、0.0041 毫米和 0.134 毫米，方块中心最大误差为 0.313 毫米。相同参考下，单步驱动求解器的法兰和方块中心误差分别为 0.209 和 0.237 毫米。新版 NPU 回放耗时 2.84 秒，包含场景同步和状态采集，不含初始化和渲染。

使用 `h5py` 和[官方 X5 示范](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/stack_blocks/arx_x5/data/episode_0000000.hdf5)核对 RGB 和状态。脚本校验 HDF5 的版本和文件摘要。省略 `--all-frames` 可只采集 10 个检查点。每次使用新的输出目录。

```bash
demo=data/RoboDojo/stack_blocks/arx_x5/data/episode_0000000.hdf5
hf download RoboDojo-Benchmark/RoboDojo "$demo" --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --local-dir "$build/data"
python "$port/replay_demo.py" --backend isaac-npu --assets "$ROBODOJO_ASSETS" \
  --demo "$build/data/$demo" --out "$build/replay" --all-frames
```

演示文件把下一帧实测状态当作当前动作目标，另有三路 JPEG、相机标定和末端法兰位姿。文件不含原评测布局、驱动子步、独立指关节编码器、方块位姿、深度和设备记录。回放将首帧三个方块顶面中心投影到桌面上方 35 毫米的平面，估算初始位置。第 35、120、197 步的腕部图像与 35 毫米方块的投影轮廓吻合。RGB 指标按相同帧号全图计算，包含相机跟踪与布局估算误差。回放实测状态目标只能衡量跟踪误差。

## 独立演示的光照对照

[演示 0000001](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/stack_blocks/arx_x5/data/episode_0000001.hdf5)未参与调光。两端使用录像中的相机内外参和[同一份位姿](examples/episode_0000001-poses.npz)。机械臂位姿由实测关节计算，方块轨迹来自 单步驱动求解器的回放。依据初始头部画面和第 35、118、197 帧腕部轮廓估算 35 毫米方块的布局。录像缺少方块位姿和深度真值。排除以上 4 个时刻后，剩余 792 张图的 RGB 平均绝对误差为 CPU 15.92、NPU 13.98。

| 机位 | CPU MAE | NPU MAE | CPU PSNR（dB） | NPU PSNR（dB） |
|---|---:|---:|---:|---:|
| 头部 | 18.09 | 12.93 | 19.08 | 22.48 |
| 左腕 | 12.31 | 12.09 | 23.37 | 23.35 |
| 右腕 | 17.34 | 16.90 | 19.98 | 20.06 |
| 全部 | 15.92 | 13.97 | 20.46 | 21.73 |

[804 组画面](isaac-views-0000001.csv)中有 713 组的 NPU 结果与官方 JPEG 的 RGB 平均绝对误差更低。CPU 与 NPU 之间的 RGB 平均绝对误差为 4.51，深度平均绝对误差为 0.00106 毫米。在 NPU 环境中加载 CPU 光栅扩展和 `h5py` 即可复现。加 `--frames 0 35 145 267` 可快速试跑。此对照不调用物理求解器。

```bash
demo1=data/RoboDojo/stack_blocks/arx_x5/data/episode_0000001.hdf5
hf download RoboDojo-Benchmark/RoboDojo "$demo1" --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --local-dir "$build/data"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/compare_demo_views.py" \
  --assets "$ROBODOJO_ASSETS" --demo "$build/data/$demo1" \
  --poses "$port/examples/episode_0000001-poses.npz" --out "$build/views"
```

## 原生对照

如需严格配对，在昇腾环境和安装了[官方模拟器](README.zh.md)的 RTX 机器上分别使用相同布局和动作文件采集，将两个目录放到同一机器执行最后一条命令。原生采集要求启用 GPU 物理，三路 CUDA 渲染同步，物理步长为 4 毫秒。两端可设置相同的 `--every N` 抽帧，物理状态仍逐步记录。

```bash
python "$port/compare_isaac.py" capture --backend isaac-npu --assets "$ROBODOJO_ASSETS" \
  --actions "$build/cpu/reference.npz" --out "$build/ascend"
python "$port/compare_isaac.py" capture --backend isaac --assets "$ROBODOJO_ASSETS" \
  --source "$ROBODOJO_SOURCE" --actions "$build/cpu/reference.npz" --out "$build/rtx"
python "$port/compare_isaac.py" compare --gpu "$build/rtx" --npu "$build/ascend" --out "$build/comparison.json"
```

比较器核对 RGB、毫米深度、相机标定、关节、方块位姿和最后一个子步的 18 对方块接触。退出码 0 表示采样值完全相同，1 表示有差异，2 表示对照无效。当前还没有原生 RTX 配对数据。
