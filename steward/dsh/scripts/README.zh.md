# 核验 Universal 的工具请求

[English](README.md) | 中文

构建 DSH 并为 `ego` 配置安装 `@steward/dsh-bundle-ego` 后，在 `steward/` 目录下运行核验命令。将 `DSH_HOME` 指向已准备好的机器人配置主目录。核验时使用与评测相同的代码版本和模型配置。可选 CI 镜像通过 [node.sh](../../ci/node.sh) 准备这个目录。

```sh
python -I -B dsh/scripts/check_universal_tools.py --profile-dir "$DSH_HOME" --explicit
```

核验脚本将配置复制到临时目录，应用[评测驱动的配置补丁](../../rsi/src/steward_rsi/bench_driver.py)，再启动已安装的 DSH CLI（命令行界面）。本机回环服务声明本次核验指定的 Ego 能力，捕获发给模型服务的首个工具数组，随后在模型执行前返回错误。脚本使用离线占位密钥，无需仿真器、加速卡或模型账号。

省略 `--explicit` 可核验全部四种组合。使用 `--ordinary` 可选择不支持路点的机体。选择单种机体时，添加 `--locate` 可启用点选分割。添加 `--discover` 后，脚本启动 DSH 时不设置 `STEWARD_EGO_ENGINE`，由 DSH 通过 `/ego/control` 识别机体能力。

| 机体能力 | 未启用定位 | 启用 `ego_locate` |
| --- | ---: | ---: |
| 原生技能和在线 Python | 29 | 30 |
| 另支持显式路点 | 32 | 33 |

每行输出包含机体能力、按顺序排列的工具名、工具数量和整组有序工具定义的 SHA-256 摘要。添加 `--definitions` 可同时输出发给 DeepSeek 的工具名、说明和输入 schema。报告不含提示词、凭据或会话数据。计算摘要时使用紧凑的 UTF-8 JSON，按键名排序对象字段并保留数组顺序。

如果工具缺失、重复、多出，或顺序、定义发生变化，脚本会以非零状态退出。若确实要变更工具，请先对照 [agentic 快照](../../experiments/agentic/check_request.py) 审查，再更新预期摘要。以下测试无需预先构建配置。

```sh
python -I -B dsh/test/test_universal_tools.py
```
