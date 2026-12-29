# 在昇腾上运行 RoboDojo

[English](ISAAC-NPU.md) | 中文

`--bench-set backend=isaac-npu` 在单张昇腾卡上运行双臂 X5 的 54 个配置。打过补丁的 Isaac Sim 5.1 SimulationApp 管理 OpenUSD 场景。两个不带杂物的堆叠任务和两种折衣场景使用专用 AscendC 求解器，其余 50 个配置使用下述混合求解器。结果仅供开发验证。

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

下方构建命令启用 X5 共享边修正。复用算子包时可在 `build_record.json` 的 `shared_edge_sha256` 中确认两份头文件的摘要。旧包仍可使用，可能在共边处漏绘。仅在使用新包时启用共享边测试。

```bash
t2="$PWD/npu/ascendsim/common/npu_ascriptor_t2"
python -m pip install decorator psutil attrs protobuf cloudpickle six absl-py ml_dtypes
PYTHONPATH="$t2/src_tree/src:$PYTHONPATH" python -m proxy2real_render.custom_op.build \
  --cann-path "$ASCEND_HOME_PATH" --shared-edges --output "$build/t2"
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

交互运行时改用 `--bench-mode serve`。若算子库加载失败，检查 CANN 版本、算子包目录及动态库搜索路径。缺少 NPU 资源会使启动或渲染失败，不会自动切换至 CPU 渲染。

## 场景覆盖

通用场景需安装 MuJoCo 4，实测版本为 4.0.0。重新构建后，`constraints.so`、`table_dynamics.so` 和 `cloth.so` 应与 `dynamics.so` 同目录。在上面的 Steward 命令末尾加 `--bench-set task=make_toast` 即可换场景。[配置名](dojo_tasks.py)区分大小写。采集种子 0、布局 0 的三机位图像时，每张可见卡使用一个进程。

```bash
python "$port/preview_usd.py" all --backend isaac-npu --assets "$ROBODOJO_ASSETS" --wrists --out "$build/gallery"
python "$port/check_task_dynamics.py" --out "$build/constraints.csv"
```

本轮抓取和布料修改前，[54 个配置](isaac-npu-scenes.csv)均返回三路 640 × 480 RGB-D，左肩目标变化 0.01 弧度后实测关节发生移动。162 张深度图均无缺失像素。加载耗时中位数为 11.22 秒，三路首帧合计耗时中位数为 0.521 秒，含共享光照计算。每项仅覆盖一个存档布局、一个动作和 10 个物理步，不能作为任务成功率。

专用路径报告 `ascend-t2-isaac-npu`。其余任务报告 `ascend-t2-mujoco-pgs`，并在 `eval.json` 中标注 `hybrid=true`。MuJoCo 在主机计算运动学、碰撞、驱动力、偏置力和接触雅可比，NumPy 每步对计入关节和驱动隐式阻尼的质量矩阵求逆一次，接触求解与速度积分共用该逆矩阵。AscendC 用投影高斯–赛德尔法求解多体摩擦棱锥约束，计入关节和驱动隐式阻尼并更新速度。MuJoCo 对位置和自由体四元数积分。T2 渲染实时网格，覆盖铰链、拨杆、按钮和传送带。主机按[开发任务规则](README.zh.md)判定，保留近似碰撞体和脚本对手。液体用不透明小球表示。两种折衣场景均使用可变形布料。`fold_clothes_random` 另用刚体求解器根据实测机械臂运动更新杂物位姿，杂物不会对衣物或机械臂施加反作用力。

本次接触更新前的[配对动力学检查](isaac-npu-constraints.csv)在通用路径和采用相同摩擦棱锥的 MuJoCo 中各发送 25 次相同的双肩小幅动作。NPU 在 12,750 个物理步中处理 3,985,057 行约束，其中 9,030 步达到 256 轮迭代上限。逐场景自由物体中心最大偏差的中位数为 0.0635 毫米。偏差最大的是 `deposit_coin`，为 11.63 毫米。该检查未覆盖完整操作，不能证明与原生 GPU 一致。

## X5 分拣接触与贴图复测

[两局昇腾 910B3 实测](isaac-npu-sorting-materials.csv)均通过了[上一轮](isaac-npu-sorting-replay.csv)未完成的任务。种子和布局均为 0，2,505 条动作、步数上限与评分规则保持不变。这两条[第三方 Hybrid 记录](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb)参与了接触参数校准。控制器不读取参考图像或记录中的物体位姿。结果只衡量这两局的开环回放，尚未验证未见布局、策略成功率或与原生 Isaac Sim 的一致性。

| 记录编号 | 任务 | 上一版 → 本轮 | 动作数 | 回放耗时，秒 | 双臂末端位置均方根误差，毫米 |
|---|---|---|---|---|---|
| 15 | 按语言分类 | 正确入筐 5/6 → 6/6 | 987 | 109.9 | 1.170 → 1.191 |
| 46 | 模仿分拣 | 连续放对 3/5 → 5/5 | 1,518 | 276.2 | 1.683 → 1.752 |

[接触模型](dojo_contact.py)区分了 12 号小车斜车顶和下部车壳的夹持摩擦，允许 4 号手表的表带沿车壳滑动。小车翻面后在第 410 步前入筐，手表留在桌上供后续抓取。15 号玩偶与桌面、指垫分别使用不同的滑动摩擦系数。左指先推动玩偶，随后按顺序抓起第 4 件物体。运动相机仍比参考录像更早入筐，缺少一次换抓。两局双臂均归位，采样的 66 对 RGB-D 图像深度完整。

[共用 USD 加载器](usd_scene.py)从 `st` 或 `uv` 读取逐顶点或逐面角的贴图坐标。玩偶、木制玩具和小车使用 `uv`，此前整件物体只显示贴图的平均色。两局分别对照了只改贴图的效果，运动轨迹文件及首尾共六张深度图均与各自对照逐字节一致。第 46 局对照沿用上轮接触模型，仍然只连续放对三件。

## 早期 X5 分拣复测

[两局昇腾 910B3 实测](isaac-npu-sorting-replay.csv)沿用[上轮指垫测试](isaac-npu-pad-replay.csv)中两局未完成任务的布局、2,505 条动作、预算与判定，两局仍未整局通过。[第三方 Hybrid 记录](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb)参与了接触参数校准。控制器不读取图像或记录中的物体位姿。回放结果不能证明与原生 Isaac Sim 一致，也不能衡量策略成功率。

| 记录编号 | 任务 | 上一版 → 本轮 | 双臂末端位置均方根误差，毫米 | 回放耗时，秒 |
|---|---|---|---|---|
| 15 | 按语言分类 | 正确入筐 5/6 → 5/6 | 1.325 → 1.170 | 91.8 |
| 46 | 模仿分拣 | 连续放对 3/5 → 3/5，最终有四件入筐 | 1.673 → 1.683 | 268.9 |

12 号小车与[指垫](dojo_contact.py)间的滑动摩擦降低。[附加摩擦上限](npu_constraints.py)随较弱侧夹指的载荷增加，始终不超过该侧载荷。第 176 帧小车留在桌面，中心投影与参考头视图绿色区域中心的距离由约 134 像素降至 13 像素。这个单帧估计取自 640 × 480 图像中最大绿色连通区域的质心。到第 288 帧，参考画面已露出车底，仿真中的小车仍然正立，随后夹爪未能抓起它。

1 号运动相机把机身、底座和镜头分开建模，使用常规摩擦锥。2 号手表计入两侧夹指的载荷。第 985–1115 步共 131 次采样中，相机偏离竖直方向不超过 15° 的次数从 0 增至 129。仿真中相机过早入筐，未复现参考中换抓相机时推动玩偶的过程，夹爪随后漏抓玩偶。两局轨迹文件均与各自的独立试跑逐字节一致。首尾共 12 对 RGB-D 图像的深度均完整。

## X5 指垫接触复测

[昇腾 910B3 上的四次回放](isaac-npu-pad-replay.csv)沿用[上一版抓取对照](isaac-npu-grasp-replay.csv)的 3,803 条动作、布局、预算与任务判定。四条轨迹来自[第三方 Hybrid 记录](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb)，种子和布局均为 0。它们参与了接触参数校准。本次开环回放有两项整局通过，尚未验证在未见轨迹上的表现或与原生 Isaac Sim 的一致性。

| 记录编号 | 任务 | 上一版 → 本轮 | 整局通过 | 双臂末端位置均方根误差，毫米 |
|---|---|---|---|---|
| 15 | 按语言分类 | 5/6 → 5/6，绿色小车留在桌上 | 否 | 1.325 → 1.325 |
| 29 | 插笔 | 3/4 → 4/4，笔筒直立 | 是 | 0.946 → 0.892 |
| 46 | 模仿分拣 | 连续 3/5 → 3/5，漏抓玩偶 | 否 | 1.673 → 1.673 |
| 87 | 倒球入瓶 | 1/7 → 7/7，杯子直立放回桌面 | 是 | 0.486 → 0.512 |

两项通过的任务均从初始布局独立复测，运动轨迹文件逐字节一致。另测的第 12 条普通分类记录也用了相同的圆笔杆，837 步后仍然分对了全部 7 件物体。两项分拣任务的轨迹也与上一版逐字节一致。四项合并的双臂末端位置均方根误差从 1.349 降至 1.340 毫米。倒球成功时末端误差略有上升，说明还需单独核对物体的位置。39 对 RGB-D 图像中，仅插笔第 177 步的左腕图有 2,552 个像素缺少深度。控制器不读取图像或记录中的物体位姿。

[指垫接触模型](dojo_contact.py)允许 4 号笔在松开和换抓时滚动。它与指垫之间的扭转和滚动摩擦系数分别为 1 毫米和 0.2 毫米，笔与其他物体的接触保持不变。[昇腾求解器](npu_constraints.py)对该圆笔杆按较弱一侧的压力计算摩擦上限，细笔杆仍计入两侧的压力。夹取 6 号杯时，两侧接触点间距小于 20 毫米视为夹住单层杯沿，摩擦力矩的有效半径取 1.5 毫米。夹住相对两侧杯壁时取 3 毫米。力矩始终受夹指压力限制。

## 早期 X5 抓取轨迹复测

[八条刚体回放结果](isaac-npu-grasp-replay.csv)对比了昇腾 910B3 上抓取求解器的实测结果与[上次回放结果](isaac-npu-contact-replay.csv)。原先通过的四项仍通过，原先失败的四项仍未完成整局。种子和布局均为 0，沿用[第三方 Hybrid 记录](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb)的原始动作。控制器不读取记录中的物体位姿或图像反馈。这四条困难轨迹参与了接触参数校准，结果无法衡量未见任务的表现，也不能证明与原生 Isaac Sim 一致。

| 记录编号 | 原结果 | 抓取版结果 | 双臂末端位置均方根误差，原版 → 现版，毫米 |
|---|---|---|---|
| 15 | 5/6 件分对，手表进了小车筐 | 5/6 件分对，两只手表均分对，绿色小车留在桌面 | 1.443 → 1.325 |
| 29 | 2/4 支笔插入 | 3/4 支笔插入，换抓黑笔时失手，笔筒直立 | 1.330 → 0.946 |
| 46 | 按序完成 1/5 阶段 | 按序完成 3/5 阶段，漏抓玩偶，最终四件物体入筐 | 1.841 → 1.673 |
| 87 | 0/7 颗球留在瓶内，杯子侧倒 | 1/7 颗球留在瓶内，杯子直立 | 2.039 → 0.486 |

四项共 3,803 步，双臂末端位置均方根误差从 1.646 降至 1.349 毫米。每项的最终运动轨迹文件都与相同接触设置下另一次独立回放逐字节一致。CSV 按每对回放共同执行的步数计算误差，八项合计 5,550 步。81 对 RGB-D 图像中有 2,552 个像素缺少深度，均位于第 29 条记录第 177 步的左腕图。独立的布料求解器保持不变。

[抓取场景](dojo_contact.py)采用下文的 X5 插值和夹指行程限制。筐和花瓶固定，杯壁由上宽下窄的扇形碰撞体组成，花瓶下部用相互重叠的壁段封住瓶底缝隙。笔筒壁厚 1.5 毫米，仅在油性笔和指垫之间使用 0.45 毫米的接触余量。双指同时夹紧杯子或油性笔时，每轴最多累计 1 毫米切向位移和 0.06 弧度转角，任一侧脱离即清除累计量。

## 此前九条失败轨迹的复测

[逐条结果](isaac-npu-contact-replay.csv)覆盖下文 13 条轨迹中原先失败的 9 条。昇腾 910B3 实测有 5 条通过开发判定。均使用种子 0、布局 0，原样输入[第三方 Hybrid 记录](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb)的动作。投瓶和叠碗各提前一个控制周期完成。按两版共同执行的 5,859 步统计，双臂末端位置均方根误差从 2.337 降至 1.556 毫米。表中逐项旧值保留原始全长统计。93 对 RGB-D 中，插笔第 177 步的左腕图有 2,563 个像素缺失深度。回放不使用图像反馈。

| 记录编号 | 原动作回放结果 |
|---|---|
| 12 | 7 件物体全部按类别分筐 |
| 15 | 6 件中 5 件分对，一只手表进入小车筐 |
| 29 | 4 支笔中 2 支满足全部插入条件 |
| 32 | 双袖先于下摆折好，双手松开并归位 |
| 38 | 仅剪刀抬升超过 100 毫米 |
| 46 | 依次完成第 1 个阶段，手表未能入筐，后续 4 个阶段未通过 |
| 87 | 左手接到杯子，最终没有球留在花瓶中 |
| 103 | 第 481 步四瓶完整落入内胆 |
| 124 | 第 369 步三个碗套叠完成 |

[抓取场景](dojo_contact.py)读取 X5 质量和惯性张量，按网格凸包近似不规则物体，从碰撞体体积计算质量分布。仅在双指同时受力接触时，NPU 求解器才增加有上限的切向力和力矩。单个圆柱、球体或椭球体使用原有滚动与扭转摩擦。模仿分拣读取 `Traj/RoboDojo/imitate_sorting_sequence/<seed>/<layout>.pkl` 的两组标签，演示动作仍由脚本驱动。判定使用包围盒投影、物体原点高度和各任务的放置规则。叠碗另排除尚在空中、上下分离的情况。

这 9 条记录参与了开发调试，未重跑此前通过的 4 条。第三方记录缺少同条件原生 RTX 实测和物体位姿真值，末端位置误差不能单独说明物体运动一致。随机折衣和倒球的末端误差均有上升。

## 接触、传送带与光照验证

每个配置取种子 0、布局 0 对应的一条[第三方 Hybrid 记录](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb)，比较使用无阻尼质量矩阵计算接触的旧版求解器和隐式接触更新后的结果。原记录成功的 18 条中有 5 条超出本地控制预算。其余 [13 条轨迹](isaac-npu-replay.csv)按原顺序开环回放，每版执行 7,442 个控制周期。本地判定从 2/13 提升至 4/13。保留 `fold_clothes`、`stack_blocks_by_language`，新增 `arrange_largest_number`、`cover_blocks`，该版其余 9 条失败。`fill_pen_holder` 的正向运动学末端位置均方根误差从 1.36 毫米增至 4.80 毫米。该指标只反映对选定成功轨迹的复现能力，本次没有同条件原生 RTX 实测或策略闭环评测。

第 18 条轨迹独立回放两次，含初始帧的 540 组关节、法兰和物体位姿逐项相同。盖杯和揭杯六个阶段分别在第 64、142、238、310、391、539 步达成。第三只杯的最大倾角为 9.812°，接近 10° 上限。单件折衣有一次误用刚体采集器，已剔除并用布料采集器重跑。

[传送带轨迹](isaac-npu-conveyor.csv)在首次控制前预热 320 个物理步，未计入另 200 个启用渲染的物理步。两个任务默认沿世界 X 轴以 +0.10 米/秒移动，与不同布局下的[官方匹配演示](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/match_and_pick_from_conveyor/arx_x5/data/episode_0000000.hdf5)和[按图抓取视频](https://robodojo-benchmark.com/doc/sim-tasks/pick-from-conveyor-by-image/)估速接近。复现 Hybrid 第 64、75 条记录时，可在对应传送带任务的 `port.py --backend isaac-npu` 命令中加 `--conveyor-mode graph`，两项速度分别为 −0.10、−0.01 米/秒。四次回放均执行了 700 步，均未抓取成功。原生环境启用传送带计算图的确切时刻仍待核对。

[重置检查](isaac-npu-reset.csv)覆盖 54 个配置，每项返回三路 640 × 480 RGB-D。相比记录首帧，RGB 平均绝对误差从 27.37 降至 21.64（取值 0–255），亮度 SSIM 从 0.762 升至 0.791。40 个常规场景的 RGB 逐像素不变，两个传送带场景同时调整运动和光照。[单独验证室内光照](isaac-npu-room.csv)时固定求解器，对 12 个随机场景采集第 0、25、100 步的三机位图像。读取 USD 矩形灯后，108 对图像的 RGB 误差全部下降，均值从 55.97 降至 34.46，SSIM 从 0.586 升至 0.670。两次本地运行的法兰位姿和深度图相同，参考视频不含深度。

## 按颜色堆叠

通过 `--bench-set task=stack_blocks_by_language` 选择无杂物的三方块 X5 场景。自下而上按 `block_0`、`block_1`、`block_2` 排列。每份 USDZ 中有两套重合的碰撞体。两端核验它们均为居中的 35 毫米立方体后，按布局质量建立单个盒体，并读取可见网格的材质。开发判定要求相邻方块中心的水平距离不超过 17.5 毫米，按指定顺序逐层升高至少 5 毫米，且双臂在 400 步内归位。没有部分得分。

每个后端在独立进程执行[已知位姿回归](language_rollout.py)。CPU 命令需要[构建 PhysX](README.zh.md) 和 CPU 光栅扩展。每次运行保存 `eval.json`、`motion.npz`，以及初始、六个中间时刻和终止时的三路 RGB-D。

```bash
python "$port/language_rollout.py" --backend isaac-npu --out "$build/ordered-npu"
PYTHONPATH="$build:$PYTHONPATH" python "$port/language_rollout.py" --backend isaac-cpu --out "$build/ordered-cpu"
```

种子 0、布局 0 下，两端都在第 379 步完成蓝、黄、橙的堆叠。379 组指令完全相同。含初始状态的 [380 个时刻](isaac-language-0.csv)共 1,140 组方块中心位置，CPU 与 NPU 的距离均值 0.750 毫米，P95 为 4.810 毫米，最大 6.465 毫米。终止时黄色方块相差 4.795 毫米。24 对画面的 RGB 平均绝对差为 6.201/255，深度为 0.588 毫米。NPU 记录了 3,790 个物理子步和 24 张图。轨迹使用布局位姿，并选择能避开自碰的左臂逆解。这只检验一条已知轨迹的后端表现，未使用策略或 GPU 参照。

原有指垫碰撞盒漏掉了第 259–261 步右指杆与黄色方块的接触。在完全相同的动作下，这对手指与方块的最大穿入从 1.778 毫米降至零。扫描[全部 4,560 个手指与方块组合](isaac-language-contacts.csv)后，左手最大穿入 0.00416 毫米，右手 0.00075 毫米。CPU 最大为 0.12332 毫米。[检查脚本](audit_stacking.py)按 25 Hz 采样，用实际关节角变换四根手指的完整 STL，在每个尖角方块中检测三角形内部的穿入深度。若 NPU 值超过 0.15 毫米，回归测试失败。此检查不覆盖子步及连续运动。原积木演示的 267 步回放仍在 1e-6 绝对容差内与存档位姿相符。

## 在昇腾上折衣

选用仅含一件 `Garment/Top_Long` 上衣且无刚体杂物的布局。准备衣物的 `object.usdz`、`metadata.json` 和布局引用的 `Material/Garment` 材质与纹理。在新目录重新运行 `build_dynamics.sh`，将 `cloth.so` 和 `dynamics.so` 放在一起。端口有独立的 Python 搜索路径，若 OpenUSD 安装在解释器环境之外，注册时给 `install.py` 加上 `--extensions /包含pxr的目录`。

```bash
python -m steward.cli --root "$build/runs" up --scenario bench:robodojo \
  --bench-root "$build/manifest" --bench-mode smoke \
  --bench-set backend=isaac-npu --bench-set task=fold_clothes
```

这条命令检查默认评测布局（种子 0、布局 0、上衣 00009）。改为 `serve` 可控制双臂。每个 40 毫秒动作推进十步 X5 动力学。每步在同一条 NPU 流上交换两指实测位姿和衣物接触信息，布料推进两步，每步 2 毫秒、迭代 16 次。AscendC 计算重力、拉伸、弯曲、桌面摩擦、粒子间和点边自接触。主机准备拓扑、同步 USD 并判定折叠状态。T2 更新网格法线和剔除范围，着色器根据掌部和指尖位置估算衣物遮光。

夹指闭合时，粒子相对两指内壁柔性附着。AscendC 根据附着布面的静止面积估算层数。法向刚度由弯曲刚度乘以粒子直径与指垫跨度之比的平方得到，再按两块指垫和各层串联折算。有桌面支撑时，最小间距取壁面静止偏移减一个实体半径，本布局为 1.5 毫米。悬空时可压缩到机械限位的 0.807 毫米。压缩位移在指垫外平滑衰减。粒子速度按卸载坐标计算。夹指张开时，已压缩的布料在压力消失或达到开度阈值时释放。粒子材质控制整体阻尼。拉伸和弯曲弹簧只衰减沿弹簧当前轴向的相对位移。XPBD 投影时将弹簧阻尼除以刚度与微步时长的乘积。

每个微步开始和中途，用共边邻面的面积加权法向约束三角面的有向面积，减少局部塌缩和翻面。下界取静止面积一半与初始投影面积绝对值的较小值。中途刷新自接触，结束时按压缩后的坐标检查附近三角面和指垫的分离轴，每个顶点保留穿入最深的两个不同方向。遇到三角面绕过指垫角时，若两个顶点位于夹缝内且至少一个落在指垫投影里，尝试绕这条边旋转支撑平面。参考角点沿原法向外移 10 微米，只推开悬出的第三点。只绕过一条棱时，两个固定点各自约束支撑线的斜率，取较小的斜率让支撑线与棱边的 10 微米圆弧相切。支撑角变化、位移超过一个粒子直径、朝另一指穿出或平面退化时，仍用原有分离轴修正。同手接触在指垫坐标系中判断夹角，避免插值和旋转使正交面被误判。先沿主法向多移 10 微米。若次法向与主法向夹角不超过 90° 且仍有穿入，再沿主面的切平面修正，留约 0.48 微米余量。该方法不保证解开相对方向的挤压或更多平面同时接触。指垫接收夹层和桌面支撑反馈，未回传三角面修正冲量或完整衣重，也未模拟过载滑脱和连续碰撞。着色器沿四个指尖的反射方向采样衣物体素，按近处衣物的可见程度限制掠射高光。升级后须在新目录重编两个动态库。深色臂壳按反射方向区分环境光和桌面反光，再按移动衣物的俯视投影近似布料反射。手部遮挡下的倾斜衣褶会受到布料颜色的影响。

另行回放[官方 X5 演示的 RGB-D 版](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=ec971650b4949d81893d5daa0f30f2ae744f9548&FilePath=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000002.hdf5)时先安装 `h5py`，使用新的输出目录。将文件放在下方 `demo` 指定的位置。脚本校验 HDF5 摘要，也接受[仅含 RGB 的版本](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/fold_clothes/arx_x5/data/episode_0000002.hdf5)。两份录像中 306 帧三路 JPEG、相机内外参和 14 维动作及状态逐项相同。脚本复制种子 0、布局 1 的模板，按这段演示拟合上衣 00004 的初始位姿及材质，保留原始布局。相机内参来自录像，腕部外参来自 X5 仿真。

```bash
demo=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000002.hdf5
python "$port/replay_fold.py" --assets "$ROBODOJO_ASSETS" --demo "$demo" \
  --out "$build/fold-2" --all-frames
python "$port/check_fold_contact.py" --assets "$ROBODOJO_ASSETS" \
  --finger-surfaces --finger-hulls --trajectory "$build/fold-2/trajectory.npz" --out "$build/fold-2/contact"
python "$port/compare_depth.py" --fold-surface --assets "$ROBODOJO_ASSETS" --demo "$demo" --run "$build/fold-2" --out "$build/fold-depth"
```

首次终局时停止。省略 `--all-frames` 只保存部分视图，无法计算完整深度指标。输出包含 `layout.json`、`eval.json`、`trajectory.npz`、`reference/` 下的原始 JPEG、`candidate/` 下的 RGB 和毫米深度 PNG，以及 `report.json` 中各相机的 RGB 误差。`compare_depth.py` 需要 RGB-D 版，逐帧核对 JPEG、帧号和相机，另存 `depth.csv` 和 `report.json`。

### 五段 X5 折衣回放

在上方命令中换用 [格子衫 0000000](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=ec971650b4949d81893d5daa0f30f2ae744f9548&FilePath=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000000.hdf5)、[绿衫 0000001](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=ec971650b4949d81893d5daa0f30f2ae744f9548&FilePath=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000001.hdf5)、[条纹衫 0000003](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=ec971650b4949d81893d5daa0f30f2ae744f9548&FilePath=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000003.hdf5)、[薄荷绿衫 0000004](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=ec971650b4949d81893d5daa0f30f2ae744f9548&FilePath=data/RoboDojo_depth/fold_clothes/arx_x5/data/episode_0000004.hdf5) 的 RGB-D 录像。每段使用新输出目录。脚本按文件摘要识别演示，拒绝跨录像配对。录像缺少布局文件，按首帧拟合初始摆位与材质。前三段使用布局 0 的上衣 00009，薄荷绿衫使用布局 1 的上衣 00004。薄荷绿衫只用首帧摆位，固定求解器、渲染和评分方法后才回放动作。其余四段都参与过调试。

条纹衫只在 `compare_depth.py` 命令中省略 `--assets "$ROBODOJO_ASSETS"`。第 190、191 帧右腕深度的三个截面估计不一致，开度检查拒绝这段录像。CSV 的六个开度相关字段留空，保留所有机位的 RGB-D、布面、运动和接触数据。

更新后用 `build_dynamics.sh` 重编相关库。`cloth.so` 需导出 `advance_cloth_v7`。X5 的 `ARX.usd` 为 link7 和 link8 分别指定 `convexHull`。主机从 USD 网格计算每指至多 96 个支撑平面。AscendC 先按指垫、斜面和加强肋求接触，排除指垫盒斜面外的空角。每个微步压缩布面后，再按整指凸包裁剪邻接三角面并只修正位置。若布料顶点仅与一条边的远端相连，近端粒子的球体无法覆盖边上接触区时仍约束点与边的分离。

`--finger-surfaces` 检查四根手指完整 STL 与布料的严格三角面交叉。`--finger-hulls` 以相同顶点的 STL 独立构造凸包，逐指统计进入内部的布面三角形，包含整个三角面落在内部的情况。指垫盒额外覆盖斜面外的空角。三项都只测采样时刻。原始凸包不能代替对 PhysX 实际烘焙结果的核验。

渲染器按可见三角面 UV 梯度的短轴选择纹理层级，在昇腾上对线性光纹理做三线性过滤。沿可见法线在距表面 3.5 个体素处采样邻近布层的覆盖率，估算衣褶对环境光的遮挡。补光随材质反照率、粗糙度、朝向和手部遮挡变化。直射光沿用阴影图。木质背板混合地面与对墙反光。深色臂壳按 USD 粗糙度和 HDR 环境经度计算反射，单独保留窄光源的高光。

布料顶点碰到一条边时，由近端记录接触，远端从相邻顶点读取记录。即使远端超出粒子的近邻搜索半径，两个端点也按接触点位置分担反作用。求解器把上一步的接触法向投影到当前边的垂直平面，用最近点沿边的相对位移估算滑动，按粒子摩擦系数限制切向修正。

主机根据桌面粗糙度贴图的最小值和最大值预滤环境光，按纬度修正采样面积。NPU 按每个像素的粗糙度混合两档反射，再用 Smith 可见度衰减掠射高光。滤波宽度按 GGX 反射方差估算。

逐帧 CSV 的 `previous_` 列来自上版的[星纹衫](isaac-fold-stars-slide.csv)、[格子衫](isaac-fold-checks-slide.csv)、[绿衫](isaac-fold-green-slide.csv)和[条纹衫](isaac-fold-stripes-slide.csv)，整指凸包数据由原轨迹补测。`shader_only_` 固定上版关节、顶点和相机，只改着色。无前缀列同时更新接触和着色。薄荷绿衫只报告本版。

| 逐帧数据 | [星纹衫 0000002](isaac-fold-stars-hull.csv) | [格子衫 0000000](isaac-fold-checks-hull.csv) | [绿衫 0000001](isaac-fold-green-hull.csv) | [条纹衫 0000003](isaac-fold-stripes-hull.csv) | [薄荷绿衫 0000004](isaac-fold-mint-hull.csv) |
|---|---:|---:|---:|---:|---:|
| 首次通过开发判定的步数 / RGB-D 图像对数 | 298 / 897 | 292 / 879 | 294 / 885 | 292 / 879 | 295 / 888 |
| RGB 平均绝对误差（满量程 255），上版 / 仅改渲染 / 本版 | 14.577 / 14.567 / 14.613 | 16.426 / 16.404 / 16.422 | 14.113 / 14.095 / 14.077 | 14.749 / 14.729 / 14.867 | 13.620 |
| 头部 / 左腕 / 右腕 RGB 平均绝对误差 | 11.31 / 16.44 / 16.09 | 12.07 / 18.30 / 18.90 | 11.33 / 15.03 / 15.87 | 11.27 / 16.03 / 17.31 | 11.38 / 14.10 / 15.38 |
| 全图光轴深度平均绝对误差 / P95（毫米） | 3.890 / 16 | 4.013 / 18 | 4.531 / 22 | 4.561 / 22 | 3.873 / 17 |
| 误差不超过 5 毫米的比例 / 头部衣物深度平均绝对误差（毫米） | 85.81% / 4.80 | 85.47% / 4.19 | 84.36% / 5.17 | 84.76% / 4.56 | 85.85% / 4.69 |
| 腕部相机光心 / 光轴误差 | 1.661 mm / 0.285° | 1.695 mm / 0.299° | 1.704 mm / 0.296° | 1.677 mm / 0.292° | 1.611 mm / 0.270° |
| 按腕部深度估计的指垫间距平均绝对误差（毫米） | 0.328 | 0.464 | 0.462 | 缺测 | 0.276 |
| 可见高度平均绝对误差的帧均值（毫米） | 4.11 | 4.22 | 5.11 | 4.96 | 4.22 |
| 末帧高度 P95，录像 / 仿真（毫米） | 58.74 / 49.21 | 59.69 / 50.56 | 57.31 / 50.26 | 66.50 / 48.62 | 44.08 / 45.51 |
| 末次配对的衣物轮廓 IoU，上版 / 本版 | 80.84% / 83.67% | 62.85% / 71.52% | 69.92% / 71.69% | 74.03% / 70.97% | 71.80% |
| 手指 STL 交叉对数，上版 / 本版 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| 整指凸包进入对数，上版 / 本版 | 110 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| 指垫盒穿入帧数，上版 / 本版 | 0 / 31 | 0 / 99 | 1 / 30 | 0 / 93 | 26 |
| 布料自交对数，上版 / 本版 | 123 / 74 | 197 / 66 | 683 / 61 | 148 / 146 | 158 |
| 三机位渲染读回中位数 / P90（毫秒） | 478 / 508 | 495 / 519 | 486 / 511 | 493 / 519 | 486 / 509 |

前四段共 1,180 个时刻、3,540 对 RGB-D。四段均在原步数通过。固定上版轨迹时，深色臂壳着色将 RGB 平均绝对误差从 14.963 降至 14.945，1,020 张改善、268 张退步、2,252 张相同，深度逐像素相同。更新求解器后 RGB 误差为 14.991，深度误差从 4.234 变为 4.247 毫米。条纹衫末帧轮廓 IoU 降至 70.97%，可见高度 P95 低了 17.88 毫米。[下摆记录](isaac-fold-stripes-hull-hem.csv)显示第 254 帧起折叠几何达标，第 273 帧松手。第 292 帧归位时左右下摆相对肩部的纵坐标为 −9.72 和 −56.60 毫米。

上版星纹衫有 110 对布面三角形进入整指凸包，完整 STL 严格交叉为零。新版前四段两项均为零，指垫盒重叠从 1 帧增至 253 帧，峰值 1.50 毫米。布料自交从 1,151 对降至 347 对，绿衫第 246–269 帧从 480 对降至 20 对。仍有局部过折。只在控制帧检查接触，无法排除帧间穿入。

第五段薄荷绿衫首次回放在第 295 步通过。888 对 RGB-D 中，左腕第 128 帧的像素 (481, 56) 在录像中为 2,478 毫米，在 NPU 中为 0。按原规则从深度误差中排除，保留 272,793,599 个有效像素。头部轮廓 IoU 帧均值为 90.01%，末帧降至 71.80%。末帧仿真高度 P95 高出 1.43 毫米。20 帧内有 158 对布料自交，末帧为零。

五段的全帧渲染与稀疏渲染使用相同版本，逐步核对关节、布料顶点、附着数和相机位姿。五段均逐项相同。计时排除前四次采集、物理、场景更新和写盘。轮廓使用内缩前的颜色掩码，高度只取共同可见的布面。折叠和归位判定无法反映全部衣褶差异。这五段录像无法给出策略成功率，也无法核验与 GPU 求解器逐步一致。

### 折衣时的指尖高度

将五份 RGB-D 录像及对应的 `replay_fold.py` 结果传给 [compare_grasp.py](compare_grasp.py)，每段使用一个 `--pair`。脚本核对文件哈希、动作时序、相机位姿及物理步数。指尖取两指垫末端面中心在 link 6 坐标系内的中点。高度由 X5 几何、录像中的法兰位姿与拟合桌面估计，无法还原接触力。

```bash
python "$port/compare_grasp.py" --assets "$ROBODOJO_ASSETS" \
  --pair "$demo0" "$run0" --pair "$demo1" "$run1" --pair "$demo2" "$run2" \
  --pair "$demo3" "$run3" --pair "$demo4" "$run4"
```

五段录像共 278 个指尖距桌面不超过 8 毫米的单手采样。高度中位数为录像 1.415 毫米、昇腾 8.729 毫米，逐对差值的中位数为 +7.441 毫米。分别前移一帧、保持同帧和后移一帧，每段均为同帧法兰平均距离最小。筛选仿真已夹住衣物且开度不超过 2 毫米的样本，有 567 个可用腕部深度稳定估算。开度中位数为录像 0.810 毫米、昇腾 0.807 毫米。条纹衫右指边缘拟合不稳，只在开度统计中排除这段录像。

[接触试验](isaac-fold-support.csv)使用同五份输入，按 25 Hz 采样。让上下接触层均可压缩，按法向乘子差估算额外支撑（`Loaded`）后，指尖高度偏差中位数降至 +5.689 毫米。五段都通过，但布料自交从 505 对增至 663 对。星纹衫第 261 帧有两对布面与右指 STL 相交，另检测到一对手指凸包穿入。保持桌面刚性，仅允许指垫侧让位（`Pad`）时，四段通过，指尖偏差中位数为 +7.416 毫米，绿衫到录像结束仍未通过。两种方案只做离线试验，发布版本继续用 v7 的固定支撑。

### X5 共享边

上方五份逐帧记录使用原版 T2。构建时加 `--shared-edges` 可用新版算子重新渲染相同轨迹。阶段 04 扩大候选行跨度，阶段 06 直接判断三条有向边。非负权重保留原深度插值。第三个权重因减法舍入变成负数时，将它截到零并将另外两个权重归一化。正反两种顶点顺序的薄三角形测试都得到预期的 2.5 米，未覆盖的背景保持空白。

910B3 固定轨迹复测 4,428 对 RGB-D，1,360,281,600 个深度像素全部有效。先前漏绘的墙面像素恢复为 2,478 毫米，同一画面中另一个像素 (0, 191) 从 2,343 变为 2,313 毫米。薄荷绿衫已用于修复验证，后续按回归样本处理。[825 张有变化的画面](isaac-fold-shared-edges.csv)共涉及 11,261 个 RGB 像素和 1,234 个深度像素。CSV 按三通道求颜色绝对误差之和，按共同有效像素求深度绝对误差之和，单位为毫米。补回的像素误差为零。深度平均绝对误差从 4.172238 降至 4.172149 毫米。RGB 平均绝对误差从 14.716337 微升到 14.716339（满量程 255），202 张改善、610 张退步。五段各自的三机位渲染读回中位数为 491–506 毫秒。本轮重绘固定了物理轨迹。

### 固定 X5 位姿下的房间反射

顶部补光方向由 HDR 半功率锥内的亮度重心决定，按立体角加权。桌面着色器读取静态 USD 侧墙的边界，估计粗糙反射锥受两侧墙体遮挡的比例。该近似适用于本次轴对齐的 X5 房间和木桌材质。间接光仍是近似计算，底层用 T2 光栅化。

[逐相机结果](isaac-x5-lighting.csv)在 910B3 上与上一版顶部补光比较同一批 5,232 张图。RGB MAE 按 255 量程从 14.302 降到 13.703，4,736 张改善、486 张退步、10 张持平，单张最大退步 0.680。相机和服装轨迹保持不变。

| 场景 | 图像数 | 头部 MAE，改动前 / 后 | 左腕 | 右腕 | 整体 |
|---|---:|---:|---:|---:|---:|
| 五件上衣 | 4,428 | 11.471 / 11.012 | 15.976 / 15.199 | 16.702 / 16.315 | 14.716 / 14.175 |
| 积木 0000001 | 804 | 11.501 / 10.762 | 10.540 / 9.328 | 14.029 / 13.216 | 12.023 / 11.102 |

折衣的 1,360,281,600 个深度值与前版逐个相同。五段录像分别计时，每组三路 640 × 480 渲染和读回的中位耗时为 498–507 毫秒，不含仿真和 PNG 编码。积木只核对了前后两版深度相对 CPU 的汇总误差，均为 0.492921 毫米，表中逐图深度变化一栏留空。以上对照使用已发布的录像，仍缺少同输入的原生 GPU 运行证据。

[12 次昇腾接触试验](isaac-fold-contact-trials.csv)沿用 v7 的布局和动作。绿衫、条纹衫、薄荷绿衫原有 61、146、158 对自交。仅将粒子间的结构邻点排除改为 [PhysX 静止距离判定](https://github.com/NVIDIA-Omniverse/PhysX/blob/5ca9f472105a90d70d957c243cb0ef36fe251a9f/physx/source/gpusimulationcontroller/src/CUDA/particlesystem.cu#L1119)，分别增至 277、235、386 对。增加 0.6 毫米点面间距只改善条纹衫。指垫改用圆角法向后，条纹衫到第 299 步仍未通过。允许指垫接触余量受压时，薄荷绿衫在第 139–151 帧的自交从 146 对降到 24 对，全程反增到 183 对。接触层减至 0.01 毫米后，薄荷绿衫末帧仍有 2 对。统计只覆盖采样时刻。发布版本保留 v7 求解器。

| 薄荷绿衫第 153 帧右腕 | 第 295 帧头部 |
|---|---|
| ![右指夹住衣袖](examples/isaac-mint-right-wrist-153.png) | ![双臂归位](examples/isaac-mint-head-295.png) |

| 绿衫第 294 帧 | 条纹衫第 292 帧 |
|---|---|
| ![绿衫的 NPU 头部视图](examples/isaac-green-head-294.png) | ![条纹衫双臂归位后的 NPU 头部视图](examples/isaac-stripes-head-292.png) |

| 格子衫第 0 帧头部 | 第 65 帧左腕 | 第 292 帧头部 |
|---|---|---|
| ![初始格纹](examples/isaac-checks-head-0.png) | ![夹持左袖](examples/isaac-checks-left-wrist-65.png) | ![折叠后的格子衫](examples/isaac-checks-head-292.png) |

### 星纹衫 0000002 的历史求解器对照

305 条有效动作逐条等于下一帧的状态。两臂各六个关节及末端法兰是[仿真实测值](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/observation_manager/obs_manager.py#L141-L211)，夹爪字段记录[上次指令](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/robot_manager/robot_manager.py#L140-L185)。本次将前 298 条动作作为目标。记录缺少独立的 250 Hz 驱动指令、指关节实测值、接触和衣物顶点轨迹。这条拟合回放只能评估跟踪及可见表面，不能推算策略成功率或确认 GPU 物理一致性。

910B3 在第 298 步通过开发判定，双臂归位且夹爪张开。9,455 个粒子共推进 6,360 个微步，含 0.8 秒沉降。全帧回放与只渲染 13 个时刻的另一次回放在全部 299 个状态上的关节、网格顶点、附着计数和相机变换逐项相同。去掉前四组预热，三机位 RGB-D 渲染和读回合计中位数 390 毫秒、P90 为 407 毫秒，不含动力学、场景更新和写盘。

| 第 0–298 步，同布局和动作 | [单向驱动](isaac-fold.csv) | [夹持反馈与遮光](isaac-fold-contact.csv) | [压缩与反射](isaac-fold-pressure.csv) | [有向面积约束与释放](isaac-fold-area.csv) | [夹层受压与指垫跨度](isaac-fold-grip.csv) | [弹簧阻尼](isaac-fold-drape.csv) |
|---|---:|---:|---:|---:|---:|---:|
| 头部 / 左腕 / 右腕 RGB 平均绝对误差（满量程 255） | 12.87 / 19.95 / 21.51 | 12.84 / 21.08 / 21.23 | 12.88 / 18.16 / 19.02 | 12.82 / 18.04 / 18.65 | 12.83 / 17.54 / 18.38 | 12.53 / 17.49 / 18.02 |
| 897 对 RGB 整体平均绝对误差 / PSNR | 18.11 / 17.71 dB | 18.38 / 17.31 dB | 16.69 / 18.31 dB | 16.50 / 18.44 dB | 16.25 / 18.63 dB | 16.02 / 18.76 dB |
| 头部衣物与固定颜色掩膜的 IoU，平均 / 末帧 | 88.94% / 76.76% | 90.24% / 79.96% | 88.84% / 70.28% | 90.31% / 84.42% | 89.87% / 77.59% | 90.62% / 84.03% |
| 布面穿入指垫的帧数 / 每帧平均穿入面积 | 154 / 131.95 mm² | 0 / 0 mm² | 0 / 0 mm² | 0 / 0 mm² | 0 / 0 mm² | 0 / 0 mm² |
| 布料严格自交帧数 / 逐帧累计面片对数 | 65 / 259 | 141 / 482 | 157 / 432 | 78 / 287 | 54 / 173 | 27 / 95 |

`check_fold_contact.py` 读取 X5 的 `Robots/x5/meshes/link{7,8}.STL`，逐帧把衣物三角面裁剪到四块指垫的碰撞盒内。这里的六组历史数据只检查指垫盒，不含手指其余部分、布料厚度和帧间运动。严格自交只统计焊接后无共享顶点、边穿过另一三角面内部的面片对，排除共面和边界接触。六版末帧自交均为零。离线投影的 `head_color_iou` 用官方 JPEG 颜色估计衣物区域，`head_visible_iou` 还扣除仿真双臂投影，两者均无人工标注。

与上一版夹层压缩模型相比，897 对图中有 626 对 RGB 误差降低。最大退步出现在第 246 帧右腕，从 23.00 增至 26.44。第 45 帧自交最多，达 9 对。固定上版几何和相机，仅改变臂壳反光时，39 对图的平均绝对误差从 17.231 降至 17.136，再加衣褶光照后降至 17.095。两项一起改动时，33 对改善、6 对退步。两次着色实验的深度均逐像素不变。该对照取第 0、41、47、70、90、153、176、196、239、255、264、285 和 298 帧的三个机位。

按 `approximate_depths` 比较光轴深度。仅计双方都命中且未饱和的像素，排除 0 和 65535，按像素数汇总。折衣的 275,558,400 个像素均有效。NPU 按官方方式截断至整毫米，压缩版取最近整数，版本差异包含量化变化。头部衣物区域按官方 JPEG 颜色固定，候选图中露出的桌面或遮挡也计入误差。

| 深度误差 | 压缩版 | 有向面积约束版 | 夹层受压与指垫跨度 | 弹簧阻尼 |
|---|---:|---:|---:|---:|
| 头部 / 左腕 / 右腕平均绝对误差（毫米） | 2.08 / 6.33 / 5.29 | 1.66 / 5.90 / 4.94 | 1.66 / 5.46 / 4.61 | 1.65 / 5.50 / 4.48 |
| 全图平均绝对误差 / P95（毫米） | 4.57 / 18 | 4.17 / 17 | 3.91 / 17 | 3.87 / 16 |
| 绝对误差不超过 5 毫米的像素 | 84.54% | 84.97% | 85.51% | 85.80% |
| 头部衣物区域平均绝对误差 / P95（毫米） | 5.13 / 20 | 4.82 / 19 | 4.87 / 19 | 4.83 / 19 |

按相同帧号对照录像，12 个臂关节的平均绝对误差为 0.00243 弧度，法兰位置和旋转平均误差分别为 1.444 毫米和 0.343°，腕部相机光心和光轴平均误差分别为 1.661 毫米和 0.285°。末帧头部衣物区域深度平均绝对误差为 11.65 毫米。桌面支撑仍近似保留 8 毫米余量。

`--fold-surface` 生成 `surface.csv`。程序核对布局摘要和固定头部相机位姿，取两张图中估计衣物区域的交集，向内缩一像素，再把共同命中的深度投影为相对桌面的高度。每对图的可见区域可能不同。逐帧高度平均绝对误差的均值从 4.17 降至 4.10 毫米。末帧的 7,352 个共同像素中，录像和仿真的高度 P95 分别为 58.69 和 46.85 毫米。该指标只测可见衣褶，无法追踪同一布料质点或检查被遮挡的夹层。

指定 `--assets` 时，`compare_depth.py` 还会生成 `wrist_gap.csv` 和报告中的 `motion.wrist_gap`。按 X5 标定和指尖网格，在官方腕部深度图第 315–479 行的 63、69、75 毫米截面上分别拟合每根手指的位移。边缘缺失或不稳定时停止比较。每根手指至少保留 57 行。将边缘偏移一个像素的影响与截面间的估计极差相加，指垫间距的灵敏度最大为 0.435 毫米，未计标定和安装误差。用同一方法读取 NPU 深度图，与 598 个已知仿真开度的平均绝对差为 0.0017 毫米。这项自检共用相同网格和标定，录像中的估计值仍不能替代关节编码器。

598 个单手样本的指垫间距平均绝对误差从 0.326 变为 0.327 毫米。估算开度与闭合限位相差不超过 0.5 毫米的 144 个样本中，误差保持在 0.150 毫米。全部样本中有 93 个超出各自的灵敏度，最大差值为第 40 帧左手的 6.58 毫米。第 153 帧右手估计间距为 0.81 毫米，仿真值为 1.85 毫米。第 176 帧同一只手的间距为 0.81 毫米，估计值为 0.83 毫米。

| 第 153 步右腕 | 第 298 步头部 |
|---|---|
| ![仿真夹持](examples/isaac-fold-right-wrist-153.png) | ![仿真折叠结果](examples/isaac-fold-head-298.png) |

## RGB-D

主机加载资产，预处理静态三角形、UV 系数、纹理及 HDR 环境光。物体姿态改变后，T2 分别为接触遮蔽和定向阴影绘制深度图，三台相机共用这两张图。AscendC 完成投影、裁剪和光栅化。昇腾上的 PyTorch 计算材质、反射和光照可见性。主机读回 RGB 字节和沿光轴的 16 位无符号毫米深度，未命中时深度为零。摄影棚光照使用近似模型，与 RTX 光线追踪有差异。

每个机位额外生成一次桌面对称视角的深度，用反射光程估算遮蔽范围。夹指用附近方块的平均反照率近似反射。臂壳优先使用 USD 插值法线，只有平面法线时，沿夹角小于 25° 的流形边按顶角加权平滑。指尖和锐边保留原法线。

可选图像回归测试需要独立的 CPU 参考扩展、CMake、C++ 编译器、Python 头文件、`pybind11` 和 `pytest`。请在新进程运行。测试对比种子 0、布局 0 的三路 640×480 图像以及抬高一块积木 8 厘米后的头部图像。随后每组采集将同一积木抬高 1 毫米，预热 4 组后测量 20 组三路同步读回耗时。渲染耗时不含仿真、场景更新和 HTTP。

```bash
bash "$port/build_raster.sh" "$build"
bash "$port/build_physx.sh" "$build"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" STEWARD_TEST_NPU_VIEW=1 STEWARD_TEST_SHARED_EDGES=1 python -m pytest -qs "$port/test_npu_view.py"
```

在昇腾 910B3、CANN 9.1.0、PyTorch 2.10.0 和 `torch-npu` 2.10.0.post6 上，测试场景含 981,328 个三角形，共读回 76 张图像，生成 52 张阴影图和 76 张反射图。三路总耗时中位数为 342.9 毫秒，95 分位为 343.3 毫秒。头部相机最先运行，耗时包含两次光照投影。相同计时方法下，增加反射与法线插值前的三路中位数为 223.4 毫秒。

| 初始视角 | 读回中位耗时（毫秒） | 相对 CPU 的 RGB 平均绝对误差（0–255） | 相对 CPU 的深度平均绝对误差（毫米） |
|---|---:|---:|---:|
| 头部 | 154.3 | 3.03 | 0.00007 |
| 左腕 | 91.9 | 3.97 | 0.00022 |
| 右腕 | 96.6 | 2.80 | 0.00104 |

对于用 `material_0564` 的布局，两端按[官方地面变换](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/scene_manager/objects/ground.py#L167-L295)加载可见顶面。USD 先缩放后平移的操作顺序让标准布局的顶面位于 47.5 毫米处。请保留整个材质目录。两端从 Fineline 纹理生成错缝木地板的基色、法线、粗糙度和缝隙贴图，根据后窗边框限制反射范围。其他材质沿用室内木地板近似。演示 0000000 用于调光。更改前的三路读回中位数为 322.3 毫秒。

## 刚体动力学

主机解析 USD 关节坐标系、质量属性和碰撞体尺寸，提交 16 个关节目标并将结果同步到场景。每条 25 Hz 动作由 AscendC 内核执行 10 个 4 毫秒子步。前 8 个子步使用 1/9 至 8/9 的插值比例，机械臂从实测关节位置开始，夹爪从上次指令开始，与 [RoboDojo 的动作插值](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/eval_env.py#L579-L640)相同。内核计算关节质量矩阵、隐式驱动、接触点、摩擦冲量和刚体位姿。设备计数器必须增加 10，端口才会接受新状态。

每个物理子步中，[RoboDojo 控制器](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/d419d611ff7c5541be986c43e63420fa70e792c8/env/robot_manager/control_manager.py#L22-L48)将两指共同目标限制在第七关节实测值的 ±10.8 毫米内。下一条指令从上次限幅后的目标开始。每个 4 毫秒子步分 8 次各 0.5 毫秒的时间迭代，计算耦合关节冲量、速度相关惯性力和接触面摩擦。实现参考 [PhysX 驱动公式](https://github.com/NVIDIA-Omniverse/PhysX/blob/5ca9f472105a90d70d957c243cb0ef36fe251a9f/physx/source/lowleveldynamics/shared/DyCpuGpuArticulation.h#L74-L89)。同一子步内，NPU 固定质量矩阵和接触雅可比矩阵。

内核用有向包围盒检查桌面、方块、连杆和指垫，另用 24 个顶点、44 个面的手指凸包检查方块。指垫进入 2 毫米预接触范围时，指杆可能已经碰到方块。保留裁剪后的指垫接触面，只有凸包比指垫深超过 0.1 毫米时才替换接触。棱边碰撞存在唯一支撑线段时，按方块棱上的最近点计算冲量位置。凸包可能填平指面凹槽。连杆间跳过直接父子对，检查双方凸包面法向、局部轴和叉积，尚未覆盖所有棱边组合和原生凸分解。请用 `build_dynamics.sh` 重建 `dynamics.so`。仅凭 v4 接口名无法区分接触算法。

夹爪夹住慢速移动的积木时，积木的唤醒计时器可能归零。计时器按平动和转动能量以及接触数量更新。失去最后一个接触且计时器归零时，内核保留上一子步的位姿，清零速度，下一子步恢复积分。这近似了[PhysX 的休眠处理](https://github.com/NVIDIA-Omniverse/PhysX/blob/5ca9f472105a90d70d957c243cb0ef36fe251a9f/physx/source/lowleveldynamics/src/DySleep.cpp#L168-L235)，仅处理单个积木脱离接触的情形。

独立 CPU 诊断使用 `--match-x5` 对齐插值和夹指限幅，配置驱动力上限、桌面摩擦和求解次数，默认 CPU 模式保持不变。诊断前请重编 CPU 扩展。434 条动作的测试使用已知初始位置。硬件测试还覆盖夹指自由运动、方块下落、夹爪压桌、肘关节正反向运动和双腕朝同一处移动。

先在 NPU 环境运行硬件测试，再在安装了两项 CPU 扩展的环境生成参考记录，最后回到 NPU 环境回放。两个环境均需安装 `pytest`。

```bash
STEWARD_TEST_ISAAC_NPU=1 python -m pytest -q "$port/test_isaac_npu.py"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/check_dynamics.py" capture --match-x5 --out "$build/cpu"
python "$port/check_dynamics.py" replay-npu --reference "$build/cpu/reference.npz" --out "$build/npu"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/check_contacts.py" --out "$build/cpu-contacts"
python "$port/check_contacts.py" --reference "$build/cpu-contacts" --out "$build/npu-contacts"
```

## 实测结果

在昇腾 910B3 上回放官方演示，266 条可配对动作中，第 261 步达到开发版终止条件。共执行 2,610 个物理子步，含初始帧在内共 262 个状态，采集 786 张 RGB-D 图像。三块积木的最终中心高度为 782.50、817.50 和 852.50 毫米。末尾 5 条动作未执行。机械臂关节跟踪均方根误差为 0.00439 弧度，末端法兰为 1.74 毫米和 0.293°，末端位置最大误差为 5.67 毫米。本次只回放了一条演示，不能计算策略成功率。

| 同帧 RGB | 帧数 | 平均绝对误差（0–255） | PSNR（dB） |
|---|---:|---:|---:|
| 头部 | 262 | 11.98 | 22.93 |
| 左腕 | 262 | 13.85 | 22.75 |
| 右腕 | 262 | 12.70 | 23.83 |
| 全部 | 786 | 12.84 | 23.14 |

[逐帧结果](isaac-npu-rgb.csv)包含用于调整光照的帧。此前的光照版本回放同一段演示，平均绝对误差为 15.54，PSNR 为 21.16 dB。反射、接触阴影、高光和纹理细节仍有差异。

此前单步驱动求解器的[同姿态渲染对照](isaac-matched.csv)将 10 个时刻的 NPU 场景位姿和相机标定原样交给两个渲染器。30 对图中两端 RGB 平均绝对误差为 4.37，深度差超过 1 毫米的像素占 0.00104%。在同一批时刻对照官方演示，CPU 和 NPU 的 RGB 平均绝对误差分别为 15.39 和 13.54。

| 机位与步数 | `isaac-cpu` | `isaac-npu` |
|---|---|---|
| 头部，第 145 步 | ![CPU 放置](examples/isaac-cpu-head.png) | ![NPU 放置](examples/isaac-npu-head.png) |
| 右腕，第 35 步 | ![CPU 抓取](examples/isaac-cpu-wrist.png) | ![NPU 抓取](examples/isaac-npu-wrist.png) |
| 头部，第 261 步 | ![CPU 堆叠](examples/isaac-cpu-stack.png) | ![NPU 堆叠](examples/isaac-npu-stack.png) |

另用种子 0、布局 0 的 434 条动作对照 `--match-x5`。独立 CPU SDK 和昇腾均完成三层堆叠。全部 435 个状态的关节、夹指、法兰和方块中心均方根误差分别为 0.0000103 弧度、0.052 毫米、0.0041 毫米和 0.134 毫米，方块中心最大误差为 0.313 毫米。相同参考下，单步驱动求解器的法兰和方块中心误差分别为 0.209 和 0.237 毫米。新版 NPU 回放耗时 3.10 秒，包含场景同步和状态采集，不含初始化和渲染。

[6 组开环接触对照](isaac-contacts.csv)使用种子 0，共 607 条动作。CPU 先用匹配参数的独立 PhysX SDK 记录 16 路驱动目标，两个 NPU 版本原样回放。表中误差均为相对 CPU 的三维欧氏距离，包含初始状态。旧版为合入 PR #109 的球形近似。负向折肘的均方根误差下降，但第 2 步的最大误差上升。

| 场景和测量部位（毫米） | 旧版 RMS | 新版 RMS | 旧版最大值 | 新版最大值 |
|---|---:|---:|---:|---:|
| 双腕相碰，法兰 | 14.610 | 0.700 | 28.714 | 1.866 |
| 负向折肘，法兰 | 2.244 | 1.164 | 9.333 | 11.505 |
| 正向折肘，法兰 | 0.00091 | 0.00091 | 0.00428 | 0.00428 |
| 压桌，法兰 | 0.067 | 0.067 | 0.672 | 0.672 |
| 30 毫米积木中心 | 1.302 | 0.070 | 17.860 | 0.240 |
| 40 毫米积木中心 | 1.155 | 0.057 | 18.537 | 0.207 |

使用 `h5py` 和[官方 X5 示范](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/stack_blocks/arx_x5/data/episode_0000000.hdf5)核对 RGB 和状态。脚本校验 HDF5 的版本和文件摘要。省略 `--all-frames` 可只采集 10 个检查点。每次使用新的输出目录。

```bash
demo=data/RoboDojo/stack_blocks/arx_x5/data/episode_0000000.hdf5
hf download RoboDojo-Benchmark/RoboDojo "$demo" --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --local-dir "$build/data"
python "$port/replay_demo.py" --backend isaac-npu --assets "$ROBODOJO_ASSETS" \
  --demo "$build/data/$demo" --out "$build/replay" --all-frames
```

这份 RGB 文件将下一帧的手臂实测值与夹爪指令作为动作目标，另有三路 JPEG、相机标定和末端法兰位姿。文件不含原评测布局、驱动子步、独立指关节编码器、方块位姿、深度和设备记录。回放将首帧三个方块顶面中心投影到桌面上方 35 毫米的平面，估算初始位置。第 35、120、197 步的腕部图像与 35 毫米方块的投影轮廓吻合。RGB 指标按相同帧号全图计算，包含相机跟踪与布局估算误差。回放实测状态目标只能衡量跟踪误差。

## 积木演示的光照对照

[演示 0000001](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo/stack_blocks/arx_x5/data/episode_0000001.hdf5)用于核对木质背板的反射。两端使用录像内参和[同一步的位姿](examples/episode_0000001-poses.npz)。机器人、两指、积木及相机外参全部来自一次昇腾回放。根据初始头部画面和第 35、118、197 帧腕部轮廓估算 35 毫米积木的布局。录像缺少积木位姿。排除这 4 个时刻后，剩余 792 张图的 RGB 平均绝对误差为 CPU 13.72、NPU 11.10。

| 机位 | CPU MAE | NPU MAE | CPU PSNR（dB） | NPU PSNR（dB） |
|---|---:|---:|---:|---:|
| 头部 | 13.44 | 10.76 | 21.87 | 23.37 |
| 左腕 | 11.96 | 9.33 | 23.94 | 25.09 |
| 右腕 | 15.73 | 13.22 | 21.72 | 22.56 |
| 全部 | 13.71 | 11.10 | 22.40 | 23.55 |

上表采用[当前房间光照](isaac-x5-lighting.csv)。下文保留上一版指面反射的对照。[804 组画面](isaac-views-0000001-fingers.csv)复用同一批 CPU 图和官方 JPEG。NPU 根据网格估计积木边长与圆角。针对金属指内壁，把移动积木投影到反射锥中，计算部分遮挡，并近似考虑对侧手指的遮光。与[上一版](isaac-views-0000001-coat.csv)相比，总体 MAE 从 12.045 降到 12.023。405 张改善，288 张退步，111 张持平。右腕第 51 帧从 17.137 降到 16.327，第 198 帧反而上升 0.321。760 张 NPU 图比 CPU 更接近官方。两版 NPU 深度逐像素相同，仅凭反光无法判断穿模。

先前用夹爪指令代替手指位置时，指垫盒与方块最大重叠 17.13 毫米。改用同步位姿后，268 帧、四根手指、三个 35 毫米立方体共 3,216 组中有 [110 组重叠](isaac-views-0000001-contacts.csv)。分离轴法测得指垫盒最大重叠 0.0143 毫米。再把完整手指 STL 变换到各方块坐标系，用 `triangle_depth` 计算手指表面侵入方块的最大深度，左手第 132 帧为 0.0141 毫米，右手第 51 帧为 0.0133 毫米。未检查相邻帧间的子步。

用独立观测内核从每个动作开始时的状态副本重放这 267 条动作。每条动作结束时的 416 个浮点状态值与原内核逐位一致，268 个控制时刻的物体和相机位姿与冻结轨迹完全相同。每 4 毫秒检查一次，含初始状态共 2,671 个时刻、32,052 组指块组合。[1,119 条记录](isaac-views-0000001-substeps.csv)包含指垫盒或网格重叠超过 0.000001 毫米的全部组合。完整网格有 1,117 组进入方块。右指在第 509 个子步（2.036 秒）穿入最深，距第 51 帧还有一个子步，深度为 0.01545 毫米。左指峰值为第 1,319 个子步的 0.01663 毫米。指垫盒最大重叠为 0.01680 毫米。相邻子步间没有连续扫掠检查，录像也缺少 GPU 方块位姿。

在 NPU 环境中加载 CPU 光栅扩展和 `h5py`。加 `--frames 35 52 145 210` 可快速试跑。默认只渲染。加 `--verify-replay` 可在渲染前重放 267 条动作，校验全部物体和相机位姿。旧版档案缺少同步相机数据，请用随代码提供的新版档案。

| 机位和帧号 | `isaac-cpu` | `isaac-npu` |
|---|---|---|
| 头部，第 145 帧 | ![CPU](examples/episode1-cpu-head.png) | ![NPU](examples/episode1-npu-head.png) |
| 右腕，第 52 帧 | ![CPU](examples/episode1-cpu-wrist.png) | ![NPU](examples/episode1-npu-wrist.png) |

```bash
demo1=data/RoboDojo/stack_blocks/arx_x5/data/episode_0000001.hdf5
hf download RoboDojo-Benchmark/RoboDojo "$demo1" --repo-type dataset --revision 7289160159f99f9a65d3dc56921b053e14676326 --local-dir "$build/data"
PYTHONPATH="$build:$PWD/src:$PYTHONPATH" python "$port/compare_demo_views.py" \
  --assets "$ROBODOJO_ASSETS" --demo "$build/data/$demo1" \
  --poses "$port/examples/episode_0000001-poses.npz" --out "$build/views" --verify-replay
```

另下载[官方 RGB-D 版](https://modelscope.cn/api/v1/datasets/RoboDojo-Benchmark/RoboDojo/repo?Revision=7b3c27392d3ffce249a106d0391f3347510a9790&FilePath=data/RoboDojo_depth/stack_blocks/arx_x5/data/episode_0000001.hdf5)到下方 `stack_rgbd` 路径。它也可以直接用于上方 `--demo`。两版 268 帧的三路 JPEG、标定、动作和状态逐项相同。回放核对了全部 267 条动作后的连杆和相机变换，绝对容差为 0.000001。两端共用同一组位姿，双腕光心和光轴相对录像的平均误差为 0.954 毫米和 0.173°。位姿包不含关节读数，比较器只使用校验过的变换。

[804 对深度图](isaac-stack-depth.csv)中，NPU 相对官方深度的平均绝对误差为 1.805 毫米，CPU 为 2.140 毫米，P95 均为 3 毫米。NPU 的头部、左腕和右腕分别为 1.39、1.42 和 2.61 毫米。CPU 取最近整数，NPU 和官方记录截断至整毫米。两端平均相差 0.493 毫米，量化会影响比较，不能把差值全部归因于几何精度。

对照 536 个单手样本，腕部深度估算的指垫间距与固定 X5 位姿计算值平均绝对差 0.058 毫米。这项检查使用两种渲染器共享的位姿，无法区分渲染器表现。

```bash
stack_rgbd=data/RoboDojo_depth/stack_blocks/arx_x5/data/episode_0000001.hdf5
for backend in npu cpu; do
  python "$port/compare_depth.py" --assets "$ROBODOJO_ASSETS" --demo "$stack_rgbd" --run "$build/views" \
    --backend "$backend" --poses "$port/examples/episode_0000001-poses.npz" \
    --out "$build/views-depth-$backend"
done
```

## 实际控制指令回放

[Hybrid 记录](https://huggingface.co/datasets/shuaishuaicdp/robodojo-hybrid-episodes/tree/5db2dcf5d8edd917cb9b1ed722e5a58da97751eb)来自第三方仿真。每条 14 维控制指令都与下一步观测不同。三项任务各取第 0 组布局 0–3，共 12 段独立的开环输入。折衣、堆叠、按颜色排序的本地上限分别为 500、550、400 步，录像各多允许 200 步。保持指令原顺序，到达本地终止条件或指令末尾即停止。转换时检查 Parquet 摘要、步号和终止标记，回放前核验指令、状态与结果数组。启用视频时核验三路 SHA-256、帧率、分辨率和全部解码帧数，包括本地提前终止后的剩余帧。

[20 次运行](isaac-hybrid.csv)包含 12 次 NPU 和 8 次 CPU。CPU 在两类刚体任务上使用 `--match-x5`。NPU 共执行 4,427 步，配对 579 张图。三台相机都按控制编号对齐复位、每 25 步和最后一次本地观测。原视频为 25 Hz H.264，没有深度。计时包含动作循环内的抽帧和写图，不含复位和末尾剩余帧校验。

| 任务 | 按布局排列的录像 | 记录成功 | NPU 复现成功 | 手臂 RMS（弧度） | RGB MAE |
|---|---|---|---|---:|---:|
| 折衣 | 035、036、037、154 | 035、154 | 035 | 0.002076 | 20.879 |
| 堆叠 | 116、117、118、211 | 117、118、211 | 211 | 0.002647 | 21.966 |
| 排序 | 119、120、191、192 | 119、192 | 119 | 0.002149 | 21.919 |

7 段成功录像中，6 段在本地上限内结束，本地复现其中 3 段。192 的成功出现在第 586 步，超过 400 步上限。036、116、120 和 191 也被截断。这是开发回放，没有闭环策略、原生 GPU 求解证据或录制的方块位姿。两路开度读数是限速后的指令。RMS 使用每步执行后的 12 个手臂关节，不含复位。

154 末帧双臂归位、夹爪张开、袖口通过。左侧衣摆相对同侧肩部沿衣服 Y 轴偏移 −99.46 毫米，比下限 −95 毫米多偏 4.46 毫米。036 和 037 最后一步的衣摆与右臂归位均未通过。四段服装轨迹和关节读数与前版 NPU 逐值相同。由记录手臂位姿做正运动学，在指尖距离桌面 8 毫米以内的 232 个单手采样中，仿真指尖全部偏高，配对偏差中位数为 +6.553 毫米。此批样本与上文五段官方演示分开统计。

| 035 第 291 步，通过 | 154 第 302 步，衣摆超出范围 |
|---|---|
| ![035](examples/hybrid-npu-035.png) | ![154](examples/hybrid-npu-154.png) |

[与指垫优先及原光照版本的逐段对照](isaac-hybrid-delta.csv)显示，Hybrid 的 579 张图上 RGB 平均误差由 21.508 升至 21.574。同编号比较同时包含时序、有损压缩和运动差异。八段刚体手臂 RMS 由 0.002397 升至 0.002419 弧度。117 从 0.006316 降至 0.002805，192 从 0.000991 升至 0.003962。CPU 的手臂 RMS 为 0.002550 弧度，378 张图的 RGB MAE 为 25.315。两端都只完成了 211 与 119。

刚体各控制步末尾的整指最大穿入由 9.601 降到 0.037 毫米。检测使用实际 USD 半尺寸，118 和 211 的方块边长为 30 毫米。独立诊断构建每 4 毫秒保存关节和方块位姿，每十步与正常运行的对应读数逐值相同。28,970 个子步的最大穿入从 120 的 10.557 毫米降至 192 的 0.396 毫米。离散采样仍无法覆盖子步内的连续运动。保留每步 8 次迭代和原桌面摩擦，实测 16 次迭代或降低摩擦时穿入更深。另一次 379 步有序堆叠回归通过，最大采样穿入 0.00416 毫米。早期堆叠演示的 268 组存档位姿也在 1e-6 容差内通过。

把 `records` 设为数据集根目录。按[清单](hybrid-records.json)下载 `data/chunk-000/file-NNN.parquet` 和 `videos/observation.images.{cam_high,cam_left_wrist,cam_right_wrist}/chunk-000/file-NNN.mp4`。仅转换需要 PyArrow。先构建两端，省略两个视频选项可仅回放状态。设置 `STEWARD_TEST_HYBRID="$build"` 可在 `test_isaac_npu.py` 中执行前 38 步指杆碰撞回归。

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

## 可选回放实验

给带 `--video-root` 的 NPU `replay_hybrid.py` 命令加 `--overhead-irradiance 1` 可测试一盏竖直白光。此光源来自画面推测。在布局、物理轨迹和参考图逐字节相同的条件下，579 对采样图的 [RGB 平均绝对误差](isaac-hybrid-lighting.csv)从 21.574 降至 18.429，满量程为 255。201 对折衣图从 20.879 降至 17.991。12 段回放的均值都改善了，单图仍有 30 对未改善。默认值为零，HDF5 演示沿用原光照。

在 `replay_fold.py` 或 `replay_hybrid.py --task fold_clothes` 后加 `--compress-table` 可测试指尖下更薄的受压布层和切向支撑。实验单独编译，保留默认 X5 求解器的浮点运算顺序。只有与刚体耦合的两个布料微步读取压缩高度。[四段 Hybrid 对照](isaac-fold-compression.csv)共有 213 个配对样本的参考指尖距桌面不超过 8 毫米，高度平均绝对误差从 5.963 降至 0.316 毫米。第 36 段从 500 步缩短到 305 步，提前判成功，与录制结果不符。第 37 段有 6 帧共 69 对夹指凸包重叠、2,812 对布料自交。此选项默认关闭。

## 原生对照

如需严格配对，在昇腾环境和安装了[官方模拟器](README.zh.md)的 RTX 机器上分别使用相同布局和动作文件采集，将两个目录放到同一机器执行最后一条命令。原生采集要求启用 GPU 物理，三路 CUDA 渲染同步，物理步长为 4 毫秒。两端可设置相同的 `--every N` 抽帧，物理状态仍逐步记录。开启 Fabric 后，采集器从渲染相机的 Fabric 世界矩阵读取外参，避免读取未同步的 USD 手腕位姿。该路径只通过了模拟接口测试。

```bash
python "$port/compare_isaac.py" capture --backend isaac-npu --assets "$ROBODOJO_ASSETS" \
  --actions "$build/cpu/reference.npz" --out "$build/ascend"
python "$port/compare_isaac.py" capture --backend isaac --assets "$ROBODOJO_ASSETS" \
  --source "$ROBODOJO_SOURCE" --actions "$build/cpu/reference.npz" --out "$build/rtx"
python "$port/compare_isaac.py" compare --gpu "$build/rtx" --npu "$build/ascend" --out "$build/comparison.json"
```

比较器核对 RGB、毫米深度、相机标定、关节、方块位姿和最后一个子步的 18 对方块接触。退出码 0 表示采样值完全相同，1 表示有差异，2 表示对照无效。目前仍缺少同布局、同驱动且带接触信息的原生 RTX 采集。
