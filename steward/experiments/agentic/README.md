# Steward 在线 Python、三插件与 RSI

本目录提供三种可切换的机器人控制方式和一套基于 Bridge 的三角色迭代实验。它们使用同一批公开 Robot Port 的传感器、独立评分器和在线 Python 沙箱。常规 Steward 保留原来的默认引擎。实验脚本 `boot.sh` 默认选择 `bridge`。

| 实验 | 选择方式 | 动作与感知 |
| --- | --- | --- |
| [修复后的极简 Bridge](hooks/bridge.py) | `STEWARD_EGO_ENGINE=bridge` | Agent 从 RGB-D 和 SAM 3 编写估计程序，通过显式路点或本轮的 `program_id` 规划。使用独立的 HTTP Bridge。 |
| [Universal Plus](../../src/steward/ego/universal_plus.py) | `STEWARD_EGO_ENGINE=universal_plus` | 保留 Universal 原生估计与高层技能，允许 Python 修正对象和三插件干预。放置等原生技能可能带动底盘。 |
| [Universal Lite](../../src/steward/ego/universal_lite.py) | `STEWARD_EGO_ENGINE=universal_lite` | 在原生感知上增加显式路点、末端微调、夹爪和底盘控制。操作技能不自动重新选择底盘站位。 |
| [三角色 RSI](RSI.md) | `STEWARD_EGO_ENGINE=bridge` 加 `campaign96.py` | Explorer 使用 DeepSeek 运行任务。Evolver 和 Verifier 用独立 Codex 会话改进共享函数、插件组件和经验。 |

## 运行一个验证任务

使用独立 Linux 副本。先按 [工具安装](TOOLS.md) 构建 DSH 并执行一次 `install_dsh.py`。按 [NPU 与 SAM](NPU.md) 准备镜像、模型、数据、虚拟环境、`profile/` 和仅本机使用的 `agentic.local.sh`。通过受信任的环境提供 `DEEPSEEK_API_KEY`。重建 DSH 后要重新运行工具安装器。

以下示例在本目录执行，假设已分配设备 0，37220 和 37221 端口可用。验证任务使用 PR #96 的 [18 个 v2 选择器](validation_cases.py)。请勿在本机配置中固定引擎变量，以免覆盖单次命令的选择。

```bash
bash boot.sh port96.py check
bash sam/serve.sh start 0
bash sam/serve.sh probe 0
STEWARD_EGO_ENGINE=bridge bash boot.sh trial.py libero 1 0 37220 bridge-lb1
STEWARD_EGO_ENGINE=universal_plus bash boot.sh trial.py libero 1 0 37220 plus-lb1
STEWARD_EGO_ENGINE=universal_lite bash boot.sh trial.py libero 1 0 37220 lite-lb1
bash sam/serve.sh stop 0
```

[统一入口](trial.py) 的五个参数依次是基准名称、分集内索引、物理卡号、起始端口和本局唯一标签。单局模型时间上限为 1,800 秒，并受端口物理步数限制。每局创建独立目录。验证时请清除 RSI 工作队列的环境变量。训练任务由 [RSI 控制器](RSI.md) 选择，训练和验证分开运行。

## 验收与复核

* 每局结果见 `runs/<tag>/result.json`。`official_success` 来自独立仿真端口。`success` 还要求存在有效运行证据、一次成功的带 SAM 的 Python 调用，以及 `on_estimate`、`on_plan` 和 `on_motion` 的调用记录。进程正常退出并不代表任务成功。使用自定义 NPU 渲染的实验不作为官方榜单结果。
* [在线程序](../../docs/perception-python.md) 只能处理提供给沙箱的数据。[三插件](../../docs/runtime-plugins.md) 在估计、规划和运动边界参与决策。Bridge 与 Lite 每次复用程序前撤销上一次路点和相应回执。即使新程序报错或没有给出路点，也不能继续执行旧结果。
* Bridge 的 `hooks/bridge.py` 使用两机 RSI 版本，包含按需拼接共享函数的接口。未设置 `RSI_REV` 时不注入。运行期选择的组件交给现有沙箱，控制器不在宿主执行模型提交的函数。
* 本分支在仓库 `master` 的 `d2c1d7b0a6` 上移植隔离实验代码，保留上游原生感知更新。Lite 使用修复过程序复用的开发版。此前隔离实验的成绩仅供选型，迁移后的代码需要独立复测。

## 离线检查

从仓库内的 `steward/` 子目录执行，使用已安装 Steward、RSI 与测试依赖的 Python 3.11 以上环境。测试使用模拟端口和合成记录，不启动训练、SAM 或 NPU 服务。

```bash
export STEWARD_SOURCE="$PWD"
export PYTHONPATH="$PWD/src:$PWD/rsi/src:$PWD"
python -B -m pytest -q experiments/agentic
python -B experiments/agentic/catalog96.py --check
```

Git 只跟踪代码、提示、静态清单和空的初始策略。请保持模型权重、数据集、登录信息、设备配置、训练日志及生成的策略在本地。
