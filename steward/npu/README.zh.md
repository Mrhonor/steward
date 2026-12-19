# 可选的昇腾 NPU 后端

[English](README.md) | 中文

这是面向 toy 装配配置的一个新增可选 Python 包，对应提交 `07147e7764f5dce30838a9f3632d497f8067aeb8`。
它不修改原有的 Steward/GPU 源码、装配策略、技能、任务或成功判据。
使用原来的 Steward 入口不会开启 NPU；只有显式使用本包入口才开启。不包含模型权重。

## 组成

- `renderer/kernels.py`：盒子/圆柱求交、分块候选剔除、RGB 着色、深度、物体编号、立方体纹理采样。
- `renderer/dynamic_renderer.py`：MuJoCo 适配与工作进程管理。
- `renderer/render_worker.py`：在独立 Python 进程里执行 NPU 张量计算。
- `perception/sam3_api_srv.py`：可配置的 SAM 3 文本提示分割服务，支持 CUDA 或 NPU。
- `perception/graph_accel.py`、`decoder_meta.py`：可选的 NPU 图回放和主机侧元数据缓存，用开关显式启用。

物理和场景元数据仍在 CPU 上；像素求交、阴影、光照和纹理采样在 NPU 上执行。

## 安装和启用

验证环境：910B3 64 GiB、CANN 8.5.2、Python 3.11、torch/torch_npu 2.10.0，
模拟端 MuJoCo 3.17.0。分割端还需 SAM 3 和本地 `sam3.pt`。
先按机器实际环境准备 CANN、动态库、匹配的 PyTorch/NPU 依赖；本包不会自动升级这些。
SAM 需要四处兼容改动：固定官方版本与补丁见 `dependencies/README.md`，
补丁的前后文件哈希也已记录。不要直接用任意未修改的 SAM 安装代替。

在需要导入本包的 Python 环境中执行（依赖已准备好时）：

```sh
python -m pip install --no-deps -e /path/to/this/directory
```

模拟进程与 NPU 工作进程可以使用不同 Python 环境，两边均需安装本包或配置 `PYTHONPATH`。
模拟端需要原 Steward 和 MuJoCo；工作进程需要 NumPy、torch、torch_npu。

```sh
export STEWARD_ASSEMBLY_PROFILE=toy
export NPU_DEVICE=0
# 只有使用独立 NPU Python 环境时才需要：
export STEWARD_NPU_PYTHON=/path/to/npu/environment/bin/python
python -m steward_npu --help
```

把 `--help` 换成原来传给 `python -m steward.cli` 的参数即可。入口默认开启已测量的
A800 深度采样对齐（`STEWARD_NPU_MATCH_A800_DEPTH=1`）；仅支持 0/4 采样模式。
显卡编号是物理卡号，工作进程内部映射为逻辑 0 号。
可调参数：`STEWARD_NPU_RENDER_TILE=512`、`STEWARD_NPU_RENDER_THREADS=4`、
`STEWARD_NPU_RENDER_MEMORY_FRACTION=0.25`。显存比例是分配器上限，不是实测占用，
也不代表预留了整张卡。每个实验进程启动一个渲染工作进程，同进程相机共用。

启动分割服务：

```sh
export ASCEND_RT_VISIBLE_DEVICES=0
python -m steward_npu.perception.sam3_api_srv \
  --device-type npu --devices 0 --ckpt /path/to/sam3.pt \
  --host 127.0.0.1 --port 18230 --memory-fraction 0.45 \
  --npu-text-cache 16 --npu-empty-box-fastpath --npu-empty-geometry \
  --npu-shared-geometry --npu-batched-postprocess --npu-graphs
```

`--devices` 为可见设备中的逻辑编号；兼容旧参数名 `--gpus`。不加优化开关则走普通
推理路径。CUDA 模式用 `--device-type cuda`，不能带 NPU 专用开关。接口是 `/api/health` 与 `/api/segment`；具体请求格式、
缓存限制、日志参数见英文 README。服务没有鉴权，按原部署方式放在可信网络中。

## 速度与成绩

同场景、单路渲染耗时，包含场景更新及 RGB/深度/编号回传，单位秒/帧：

| 画面 | A800 SXM4 80GB | Kunpeng 920 CPU | 910B3 NPU |
| --- | ---: | ---: | ---: |
| 头部 2560×1920 | 0.2561 | 1.3095 | 0.6702 |
| 广角 480×360 | 0.00535 | 0.1410 | 0.1859 |
| 手部 848×480 | 0.01158 | 0.1600 | 0.2122 |

CPU 用 OSMesa/llvmpipe、8 线程；机器为四路 Kunpeng 920，共 192 核。
GPU 主机为双路 Xeon Platinum 8358P，共 64 核。
NPU 在头部大图上比 CPU 快，小图更慢；三种画面均比 A800 慢。

另一次一/二路并发测试中，NPU 单路延迟分别为头部 0.723/0.949 秒、广角
0.198/0.239 秒、手部 0.237/0.265 秒，总吞吐提高约 1.52/1.58/1.75 倍。
对应 CPU 延迟为 1.328/1.301、0.171/0.155、0.191/0.168 秒。
没有同条件 GPU 双路结果。原始汇总 CSV 在 `validation/`。

**装配策略不变的首批 8 局，四卡、每卡两路、每局最多 180 分钟：20 毫米判据 1 局成功，
6 毫米判据 0 局成功。** 成功局约 81.7 分钟首次达到四颗，131.1 分钟结束，
最大横向误差 16.55 毫米。32 局的批次正在进行。

渲染仍有限制：仅针对不透明盒子/圆柱、透视相机、方向光与 RGB 立方体纹理。
不支持通用网格、透明材质、完整 OpenGL 阴影/抗锯齿等效果。NPU 与 GPU/CPU 的图像
不是逐像素一致，边缘可能有很大的深度误差。

## T2 贴图白模渲染（`npu_tex`）

`renderer_tex/` 是另一个独立的渲染后端，用 AscendSim 的 Ascriptor T2 渲染器（Ascend C 算子）绘制实时 MuJoCo 场景：不打光的贴图白模，即材质颜色或贴图颜色乘一个固定方向的白模系数，没有光源、阴影和高光。深度（米，与 MuJoCo 相同）和分割（每像素 `objid`、`objtype`）与 `mujoco.Renderer` 一致。不限于 toy 配置，支持长方体、圆柱、球、胶囊、平面和网格（含网格 UV 贴图和立方体贴图；2D 自动贴图坐标已导出，但尚未与原生图像对照）。与 MuJoCo 一样剔除背面，`STEWARD_NPU_TEX_CULL=0` 改为双面绘制；不绘制 `mjGEOM_SDF`、高度场、天空盒和 site 贴图。

`steward/npu/ascendsim/` 存放 `npu_tex` 使用的 T2 渲染器和场景导出代码，源自 AscendSim（Apache-2.0，见 `ascendsim/LICENSE`）：`common/npu_ascriptor_t2/`（`src_tree/src` 下的 Python 包 `proxy2real_render`、Ascend C 算子工程和 `compile.sh`）供 NPU worker 使用，`libero/torch_gpu/fast_tex/{mj_dump,mjx_dump,mujoco_export}.py` 用于仿真进程里的场景导出。`STEWARD_ASCENDSIM_DIR` 可让后端改用别处的副本。

Ascend C 算子编译一次：

```sh
cd steward/npu/ascendsim/common/npu_ascriptor_t2
ASCEND_TOOLKIT_HOME=/path/to/cann ASCENDSIM_NPU_PYTHON=/path/to/python ./compile.sh
```

`ASCEND_TOOLKIT_HOME` 默认是 `/usr/local/Ascend/cann-8.5.2`。`ASCENDSIM_NPU_PYTHON` 是装有 torch_npu 的解释器；也可以改用 `ASCENDSIM_CONDA` 指定 conda 根目录，使用其中的 `ta_sam3` 环境。算子包输出到 `common/npu_ascriptor_t2/build/custom_op/vendors/customize`，即 `STEWARD_NPU_TEX_VENDOR` 的默认值；只有在别处编译时才需要设置这个变量。

```sh
source /path/to/cann/set_env.sh
source "$STEWARD_NPU_TEX_VENDOR/bin/set_env.bash"
export NPU_DEVICE=0 STEWARD_RENDER_BACKEND=npu_tex
python -m steward_npu.renderer_tex <steward.cli 参数>
```

模型的第一帧在仿真进程里把编译后的 `MjModel`（几何、逐三角形材质、贴图）导出到 `STEWARD_NPU_TEX_CACHE`（默认在系统临时目录下按用户区分），键为模型数组、可见 geom/site 组、MuJoCo 版本和导出代码的哈希；改动单个 geom 的颜色、组、尺寸或位置会重新导出。之后每帧只发送导出物体的世界位姿和相机（取自 `mjv_updateScene` 的视锥，自由相机和各传感器的近平面都适用）。每个仿真进程一个常驻 worker 进程独占一张卡并保留已上传的场景；一帧的 RGB、深度和分割一次算出，经共享内存返回。`STEWARD_NPU_TEX_PYTHON`（或 `STEWARD_NPU_PYTHON`）指定 worker 的解释器，需要 NumPy、PyTorch、torch_npu 和本包。测试：`tests/test_renderer_tex.py`（只用 CPU）；硬件对照：`tests/compare_renderer_tex.py`。

worker 把显存上限设为整卡的 `STEWARD_NPU_TEX_MEMORY_FRACTION`（默认 0.4）。MuJoCo 的批量分配检查沿用该额度，适用于 RoboCasa 厨房等大贴图场景。其他 T2 调用方的显存预算默认为 7680 MiB。可用正整数 `STEWARD_NPU_HBM_BUDGET_MB` 按 MiB 设置预算，MuJoCo 仍受 worker 额度限制。渲染器在创建时的 NPU 流上复用相同规格的相机批次缓冲区。结束使用时调用 `close()` 释放资源。绘制哪些 geom 由调用方的 `MjvOption.geomgroup` 决定，与 `mujoco.Renderer` 相同：第 0 组的碰撞 geom 会被画出，除非调用方像 robosuite 那样隐藏该组。与 worker 之间的消息只含普通 Python 值（像素走共享内存），所以仿真进程和 worker 可以用不同的 NumPy 版本，例如 RoboCasa 用 NumPy 2、worker 用 NumPy 1.26。`install()`（`python -m steward_npu.renderer_tex` 会调用）在设置了 `NPU_DEVICE` 时启动 worker 并等它导入完 torch_npu/CANN，使导入不拖慢第一帧（任务线程最多等 10 秒）；`STEWARD_NPU_TEX_EAGER=0` 改为在第一次渲染时启动。fork 出的子进程会启动自己的 worker。

## 在昇腾上运行 RoboTwin 渲染

在装有 SAPIEN 3、RoboTwin 2.0 及其资产的 Linux 环境中，进入 `steward/npu` 运行评测。按上文步骤编译包含 PBR 算子的 T2 包。将 `ASCEND_TOOLKIT_HOME` 指向配套的 CANN 安装目录，将 `RT_ROBOTWIN_ROOT` 指向 RoboTwin 仓库。渲染子进程需要装有 torch_npu 的 Python 环境。

```sh
export STEWARD_NPU_PYTHON=/path/to/npu/python
export STEWARD_NPU_TEX_VENDOR="$PWD/ascendsim/common/npu_ascriptor_t2/build/custom_op/vendors/customize"
export NPU_DEVICE=0
export STEWARD_NPU_PBR_BACKEND=ascendc
python benchmarks/robotwin_bench.py --robotwin-root "$RT_ROBOTWIN_ROOT" --renderer tex_lit --tasks place_empty_cup --seed 100000 --camera-type D435 --no-shadows --warmup 5 --steps 30 --physics-steps 50 --action-steps 0 --save-snapshot run/frames --out run/result.json
```

`tex_lit` 批量渲染多相机几何信息，再执行 PBR 延迟着色。用 `STEWARD_NPU_PBR_BACKEND=torch` 运行 PyTorch 参考实现。未设置时允许回退到 PyTorch。评测算子时用 `ascendc`，算子不可用就报错。查看 `runtime` 中各后端的采集次数及 `shadows_active` 的实际值。评测脚本默认给 `tex_lit` 开启阴影，传入 `--no-shadows` 可关闭。评测以外的渲染器默认关闭阴影，可用 `SAPIEN3_NPU_SHADOWS=1` 开启。

渲染器通过共享内存传输图像，在 `SAPIEN3_NPU_CACHE_DIR` 或渲染工作目录中缓存场景，并在同一宿主进程内复用渲染子进程。设置 `SAPIEN3_NPU_RESIDENT_WORKER=0` 后，关闭渲染器会停止子进程。`SAPIEN3_NPU_REQUEST_TIMEOUT_S` 默认为 180 秒。

`total_obs` 统计每次物理步进后的渲染更新及 RGB-D 采集耗时，不含场景初始化、预热、物理步进和动作执行。传入 `--concurrency 4 --cards 0,1,2,3` 可并行运行。按实际经过时间计算的吞吐量包含物理步进。同步吞吐量用相同帧序号的最大耗时估算，进程之间不逐帧同步。使用 `benchmarks/compare_reports.py` 的 `--reports`、`--ref-snapshot`、`--test-snapshots` 比较任务及种子相同的目录，例如 `run/frames/place_empty_cup/tex_lit`。单独运行 `benchmarks/kunpeng_phys_bench.py --urdf /path/to/X5A.urdf` 可测量合成双臂场景。

## 离线渲染 OpenUSD 场景

在 `steward/npu` 目录下，用安装了 NumPy、Pillow 和 OpenUSD（`usd-core`）的 Python 环境导出场景。示例按米读取仓库中的 AgileX 机器人，增加一盏平行光，并根据机身和双腕上的相机生成三个 320×240 的针孔视图。渲染使用上文配置的 T2 算子目录和 NPU 解释器。跨机器运行时只需复制导出的场景包。

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python benchmarks/agilex_usd_fixture.py --out-dir run/usd
python -m steward_npu.sim_bridge.usd_export --usd run/usd/agilex.usda --cameras-json run/usd/cameras.json --camera-name head --task agilex --episode pose0 --out-pack-dir run/pack
STEWARD_NPU_PBR_BACKEND=ascendc "$STEWARD_NPU_PYTHON" benchmarks/isaac_npu_eval.py --pack-dir run/pack --npu-device 0 --warmup 5 --steps 30 --out-dir run/npu
python benchmarks/compare_reports.py --reports run/npu/isaac_npu_eval.json
```

如需 RTX 参考帧，在带有 RoboDojo 资产的 Isaac Sim 5.1 和 Isaac Lab 环境中运行 `python benchmarks/isaac_bench.py --robodojo-root /path/to/RoboDojo --task-name stack_bowls --resolution 320x240 --save-snapshot run/rtx --out run/rtx.json`，使用新的快照目录。在能访问引用资产的机器上，用 `run/rtx/scene_flat.usdc`、对应的 `run/rtx/cameras.json` 和实际任务名另行导出场景包。将这个包和 `--gt-dir run/rtx` 一起传给 NPU 评测脚本。相机平移量和深度均以米为单位。

每次计时覆盖固定姿态下的全部相机，包括设备同步和 RGB-D 回读，排除场景初始化、物理步进和策略推理。没有参考帧时只报告性能。有参考帧时，先确认 `parity_valid`，再看 RGB 峰值信噪比、深度误差和轮廓交并比。视角或通道缺失、深度图没有共同命中像素都会使对比无效。材质和灯光转换只能近似还原 RTX 的着色效果。

## 验证

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

检查范围和在 NPU 机器上的回归结果见 `validation/README.md`。
