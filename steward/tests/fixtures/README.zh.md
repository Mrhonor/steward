# 装配参考夹具

[English](README.md) | 中文

`upstream-defaults.json` 记录上游 [Steward 批量 A/B 测试合入](https://github.com/hengliao1972/steward/pull/54)时的默认配置，覆盖机器人与 Cobot 模型、运行时与紧固默认值、带抽屉的 sideboard、螺钉驱动调用轨迹、默认分支 AST 指纹，以及 Harness 工具和相机参考。SAM 客户端指纹覆盖对提示词及置信度字段的请求与对无效掩码的校验。读取存在缩进缺陷的旧参考时，生成器也可修正无抽屉 sideboard 的返回语句。

将 `STEWARD_REFERENCE_REF` 设为已确认的上游 Git 引用。从仓库根目录执行以下命令，需要 Python 3.11、NumPy、pytest 和 Node.js。

```sh
mkdir -p steward/var/upstream-reference
git archive "${STEWARD_REFERENCE_REF:?choose an upstream Git ref}" steward/src \
  steward/dsh/packages/dsh-tool-ego/src steward/dsh/packages/dsh-ego-runtime-client/src \
  | tar -x -C steward/var/upstream-reference
PYTHONPATH=steward/src python steward/tests/fixtures/generate_upstream_defaults.py \
  steward/var/upstream-reference
```

只有上述手动生成步骤需要上游历史，测试不会调用它。重新生成的期望值必须独立审查，不能靠更新参考让实现回归通过。生成器从导出的上游树读取参考实现，执行其构造函数和驱动例程，并使用与测试相同的观察过程及 AST 投影。AST 指纹使用 Python 的 AST 表示，并忽略 Python 3.12 引入的空类型参数列表。本参考由 Python 3.11 生成和验证。
