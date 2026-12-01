# 数据集四角色迭代

[English](README.md) | 中文

## 运行多轮迭代

在仓库根目录使用已安装 `steward-rsi` 的 Steward Python 环境。使用[迭代配置示例](../iteration.example.toml)，并在 `steward/rsi/rsi.toml` 中配置 Advisor。示例采用两个种子，使用[现有数据划分的有评分子集](../iteration-scenes.json)，包含 10 个训练、8 个验证、3 个测试场景。

```sh
python -m steward_rsi --config steward/rsi/rsi.toml iterate --plan steward/rsi/iteration.example.toml --dry-run
```

去掉 `--dry-run` 即可启动。中断后重跑同一命令，会从 `state.json` 和已完成的轮次产物恢复。尚未完成的尝试也会计入预算。修改计划时使用新的输出目录。`HEAD` 等 Git 引用在读配置时解析为完整提交，切换分支后续跑时请使用原始完整哈希。

| 阶段 | 实际运行内容 |
| --- | --- |
| Explorer | 用当前基线运行训练集，收集 World 检查结果和会话引用。 |
| Verifier | 从训练失败检查出发，调整机器人起点或获准的干扰物，用两个种子复跑。对同一物品同时要求持有和未持有可构成有证明的无解探针。探针通过时冻结，缺乏证明的假设保留为 `UNKNOWN`。 |
| Creator | 减少环境物体数量，用多个种子验证同一个 World 检查仍失败，再交给 Evolver。相同检查可作为可观测的复现证据。 |
| Evolver | 根据训练证据从源码允许清单选择可写窗口，也可由操作者设置 `edit_sources`。候选提交保留在本地 RSI 引用中。重复的 Git 树和超出改动预算的候选会在回归前结束当轮。 |
| 晋升 | 每个种子都运行配对训练和验证评测，并要求通过两条生成探针。验收检查代码改动规模，以及双方都通过的场景上工具调用次数是否增长过多。只为进入晋升阶段的候选运行测试集，使用独立的 `max_test_checks` 预算。 |

`state.json` 中已接受的提交成为下一轮基线，工作分支保持原状。被拒绝的候选和训练发现保留供回溯。Advisor 只接收训练证据和近期训练发现。验证和测试结果留在本地产物。实验状态由原子写入和操作系统文件锁保护。耗尽预算、连续未晋升或有证明的无解场景被判成功时停止。

原生评估器冻结 World 源码和初始 Ego 配置副本，通过单独进程加载各提交的 Python Ego 代码，并在 DSH 树变化时独立构建 Harness 依赖和配置。原生模式用于可信本地环境。如需操作系统级隔离，可将 `evaluator` 设为由操作者维护的命令数组，首项为可执行文件的绝对路径。框架追加请求与结果 JSON 路径。请求包含 `commit`、`seed`、`timeoutS`、`workers`、`splits`、`variants`，结果是附带对应提交并在已评分行记录 `toolCalls` 的 Steward 批跑摘要。外部评估器负责隔离候选代码、可信 World 和结果存储。

## 从已有证据运行一轮

在 Git 仓库根目录执行 `collaborate`，输入 `steward batch --splits train` 生成的训练集 `summary.json`。Explorer 导入实际评分，保留已有的会话 ID 和输出路径。Verifier 选择一个有评分的失败案例并提出更难的任务和环境变体。Creator 给出最小复现场景和用于识别相同失败机制的可观测检查。Evolver 按复用、组合、修复、泛化、新建的优先级提出一项改进，并估计 Skill、Harness 和计划的复杂度变化。

```sh
python -m steward_rsi --config steward/rsi/rsi.toml collaborate --summary <summary.json> --baseline-commit <full-git-hash> --use-advisor --out round.json
```

可重复使用 `--source`，指定基线提交里受 Git 跟踪的 Skill 或 Harness 文件。可通过 `--trace-digests` 提供以训练场景 ID 为键的 JSON，值为动作和状态变化摘要。该模式最多发送三次请求，输入是所选源码和训练证据。每个请求的输入长度和输出 Token 分别由 `--max-input-chars` 和 `--max-tokens` 限制，超时取服务商配置。本地回放可用 `--responses <file.json>` 替换 `--use-advisor`，JSON 对象的 `verifier`、`creator` 和 `evolver` 键分别对应角色输出。

Verifier 的提案初始标为 `UNKNOWN`。如果怀疑场景无解，本轮暂停，等待可解性证据。已知无解场景可通过 `--impossible-evidence` 提供可信 JSON。键为训练场景 ID，值包含 `variable`、`minimum`、`maximum` 和 `reference`。程序检查同一变量的两个界限是否矛盾，证据提供者负责从指定场景推导界限。确认无解的场景一旦被评为成功，本轮或验收结果即冻结。

## Evolver 代码编辑

给 `collaborate` 加上 `--apply-edits`，并用一个或多个 `--edit-source` 选择本轮可改文件。下面的例子只允许替换 `pose_ekf.py` 的第 1 到 60 行内的一段文本。省略行号时可以选择整份源码。

```sh
python -m steward_rsi --config steward/rsi/rsi.toml collaborate --summary <summary.json> --baseline-commit <full-git-hash> --use-advisor --apply-edits --edit-source steward/src/steward/ego/pose_ekf.py@1:60 --out round.json
```

| 范围 | 可写示例 |
| --- | --- |
| ES（Ego-State） | 机器人侧的位姿融合、抓取身份绑定、会话内观测与记忆 |
| EH（Ego Runtime 行为策略） | 运动恢复、导航脱困、观测超时和反思策略 |
| Skill | 抓放、装配、清洁等技能及获准的规划和执行模块 |
| Harness | `dsh-ego-reflection/src/` 下已有的 TypeScript 反思和会话延续代码 |

路径必须同时出现在本轮选择和[源码允许清单](../src/steward_rsi/candidate.py)中。World 模拟器、场景和资产、Observer、评分器、数据划分、测试及 RSI 自己的代码只读。机器人与 World 共用的 `scene/`、`estimator.py` 和标定代码也只读。Ego API、工具执行入口、安全插件和 Harness 权限配置同样受保护。

Evolver 交给程序的是文本替换，模型没有终端或任意文件写入权限。程序先校验替换位置、Python 语法和完整 Git 差异，再用独立索引从基线生成候选提交。每个文件只能替换一个匹配片段，文件须为已有的普通源码。候选保存在 `round.json` 的 `candidate.commit`，并由 `refs/steward-rsi/candidates/` 下的本地引用保留。当前分支、工作区和暂存区保持原状。该步骤只生成候选，待执行代码仍需在独立评估环境中审查与运行。

## A/B 验收

对基线与候选提交运行 [Steward A/B](../../README.zh.md)。沿用训练轮的种子、超时和 Ego 配置，并使用同一可信清单的完整训练集与留出验证集。请选择 World 有目标评分的场景组成清单。

```sh
python -m steward_rsi gate --round round.json --report <report.json> --manifest <scene-splits.json> --candidate-commit <full-git-hash> --out decision.json
```

验收程序在本地读取验证集结果。候选版本必须通过原始失败场景、至少新增一项留出验证通过、保持原先已通过的场景、没有新增违规，并让两个版本在每个所选场景上都有评分。验收程序复用源码允许清单，并在本轮已生成候选时核对提交号。`blocked` 和 `frozen` 的退出码为 2。

场景变体和最小复现方案由操作者落实。`eligible_for_review` 表示通过自动检查，合入由操作者决定。现有 A/B 要求两个版本的 `steward/dsh` 树一致。它可使用已安装的 Harness 验证 Python 改动，包含 Harness 源码改动的候选需要独立构建和评估。每次运行使用新的输出文件名。
