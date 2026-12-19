---
kind: upgrade-guide
description: "Steward 默认采用 v2 划分，场景编号发生变化，更多任务只用于评测。"
---

# Steward 在 v2 中调整 benchmark 场景编号

[English](guide.md) | 中文

## 变更

Steward 的已发布目录和含有 `config/benchmark-splits.v2.json` 的安装目录默认在 `--split` 和控制台使用 v2。v1 的编号可能指向其他任务，或已不存在。例如，MetaWorld 的 `bin-picking-v3` 从训练集第 25 号移到测试集第 0 号。只有 v1 文件的安装目录仍使用 v1。

## 迁移

1. 复现 v1 实验时，在 `steward benchmark list --split train` 和对应的 `steward up` 命令中都加上 `--split-version v1`。核对 `manifestSha256` 是否与已保存的结果一致。
2. 迁移到 v2 时，按所需的划分和集合运行 `steward benchmark list --split test --benchmark metaworld --split-version v2`。用原场景名和参数找到对应条目，再使用新编号。使用控制台时，先刷新目录再选择场景。
3. 报告留出集成绩前，请用新测试集核查之前使用过的训练样本。切换划分无法消除已参与模型训练的任务对结果的影响。
