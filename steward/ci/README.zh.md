# Steward CI 服务器

[English](README.md) | 中文

服务器接收私有 GitHub App 发送的带签名 Webhook，运行[必需测试](../README.zh.md)，再以该应用的身份写入 `steward checks passed` 提交状态。无需启用 GitHub Actions、注册运行器或配置仓库密钥。

## 接入仓库

默认实例服务于 `hengliao1972/steward`。接入 `Mrhonor/steward` 前，请先按下文配置对应实例。

1. 为服务器的 `/usr/bin/python3` 安装 `PyJWT[crypto]` 2.x。将至少 32 字节的随机密钥保存在 `/etc/steward-ci/webhook-secret`。凭据文件仅允许 root 读写。
2. 创建私有 GitHub App，授予 **Pull requests** 读取权限和 **Commit statuses** 写入权限。订阅 `pull_request`，启用 SSL 验证，将应用的 Webhook 地址设为 `https://linxlab-research.com/steward_data/ci/webhook`。填入同一份 Webhook 密钥。带签名的 ping 应返回 HTTP 200 和 `pong`。
3. 仅为该仓库安装应用并生成私钥。在服务器私密终端中运行 `sudo python3 /opt/steward-ci/configure_status.py --github-app`。[配置工具](configure_status.py)使用客户端 ID 和 PEM 私钥查询安装 ID 并验证访问权限。切勿将凭据写入命令参数、日志或 PR（Pull Request）。
4. 确认[健康检查](https://linxlab-research.com/steward_data/ci/health)返回 worker 为 `ok`、reporter 为 `ready`。更新一个 PR，确认应用已在最新 SHA 上写入状态。在 `master` 上将 `steward checks passed` 设为必需检查，选择该应用作为来源。

如需使用合并队列，还要授予该应用合并队列读取权限并订阅 [merge_group](https://docs.github.com/en/webhooks/webhook-events-and-payloads#merge_group) 事件。

## Mrhonor 实例

在四个 systemd 单元中设置 `Environment=STEWARD_CI_INSTANCE=mrhonor`，选择 [jobs.py](jobs.py) 中对应的仓库名、数字 ID 和公开地址。单元名前缀为 `steward-ci-mrhonor-`，在 `/opt`、`/var/lib`、`/var/cache` 和 `/etc` 下分别使用独立的 `steward-ci-mrhonor` 目录。

让 HTTP 服务监听 `127.0.0.1:18764`，在 Nginx 中将 `/steward_data/ci-mrhonor/` 转发到此地址。将该实例的应用 Webhook 地址设为 `https://linxlab-research.com/steward_data/ci-mrhonor/webhook`，使用独立密钥。运行 `sudo env STEWARD_CI_INSTANCE=mrhonor python3 /opt/steward-ci-mrhonor/configure_status.py --github-app`。配置 `--deepseek` 时沿用该环境变量与脚本路径。

## 可选的在线验证

每次收到带签名的 PR 事件，[Steward extensions](optional.py) 独立运行 [18 个验证样例](cases.py)。在分支保护中将 `Steward extensions` 保持为可选项。

按 [Steward 场景分类](../src/steward/world/scene_taxonomy.json)，这些样例覆盖三个 v2 验证集中的全部 11 类任务。每次运行前校验划分清单摘要、任务标识和覆盖范围。索引从零计数。

| 数据集 | 验证集索引 | 覆盖范围 |
| --- | --- | --- |
| RoboTwin | 0、1、2、3、6、7 | 按铃、双臂交接麦克风、同时提起双瓶、将汉堡和薯条摆上托盘、按颜色匹配鼠标垫、水平摇瓶。覆盖全部五类任务。 |
| LIBERO | 1、10、11、21、22、24 | 移放两把摩卡壶、收纳黄油并关抽屉、将平底锅放上柜顶、开炉灶、选取牛奶、按相对位置选碗。六类任务覆盖全部五个子套件。 |
| RoboCasa | 6、9、11、16、41、48 | 按大小选量杯、关冰箱抽屉、取咖啡杯、清洗沥水、使用锅铲、推拉烤架。六个区域使用不同的厨房布局，种子依次为 0、1、6、10、2、4。 |

在服务器的私密终端执行 `sudo python3 /opt/steward-ci/configure_status.py --deepseek`，输入专用 DeepSeek API 密钥。命令会重启扩展服务。缺少密钥时扩展检查会报错，配置完成后更新或重新打开 PR。来自复刻仓库的 PR 也会产生 API 费用。[转发服务](relay.py)原样转发项目配置的 DeepSeek Flash 输出和推理词元预算。每局同时只处理一个模型请求，流式响应沿用提供方的 300 秒空闲超时。CI 不额外限制词元预算、请求间隔、流总时长或单局请求次数。SAM 沿用项目的超时、并发和批量配置。

[执行脚本](episode.sh)为每个样例启动独立容器，使用原生 Ego 工具和 CPU 渲染。密钥只保留在主机上，容器使用占位密钥，不挂载加速卡。分割请求发给回环地址端口 18100 上的一个现有 SAM 实例。样例依次执行。[CI 适配器](driver.py)将 v2 场景目录中的任务参数传给[外部基准执行器](../rsi/src/steward_rsi/bench_driver.py)，包括 RoboCasa 的 `pretrain` 划分。模拟器和 Ego 各有最多 240 秒启动时间，随后智能体有 1800 秒执行任务。容器另设 45 分钟保护时限，包含环境准备和清理，卡死超时按基础设施故障处理。

通过 `GET /steward_data/ci/jobs/<id>/extensions` 查看当前任务、两种服务的响应次数、模拟器步数及官方步数上限。只有官方判定成功且两种服务均有响应才通过。模拟器结束或步数耗尽（`horizon_done`）、智能体自行结束（`agent_done`）、智能体用时耗尽（`timeout`）时，尚未成功的样例记为任务未完成。缺少响应、启动失败和进程崩溃单独记为错误。详细日志保存在 `/var/cache/steward-ci/extensions` 下。新投递 ID 会重新执行，重复投递相同 ID 会复用结果。

## 运行与恢复

[HTTP 服务](api.py)校验原始请求体的 SHA-256 签名、仓库名和数字 ID。它接收面向 master 的 PR 新建、同步、重新打开、转为可审查事件，以及合并队列的 `checks_requested` 事件。PR 测试头提交，合并队列测试合成提交。同一投递 ID 只入 SQLite 队列一次。HTTP 失败后可从 GitHub 重新投递。需要重新测试时可重新打开或更新 PR。

[执行服务](worker.py)从固定的公开仓库下载源码归档。任务串行运行，最多再排队 12 个。容器限制为 8 个 CPU、16 GiB 内存，使用只读根文件系统、临时存储与回环网络，不挂载凭据或加速卡。测试最长运行 120 分钟，任务总预算 140 分钟。执行服务重启会把中断的任务标记为错误。

[测试脚本](run.sh)在 ARM64 上使用 Mesa，通过用户态 x86-64 模拟运行完整 USD 测试文件，其余核心用例、toy 套件和 CPU 纹理测试原生运行。执行服务为每个任务向扩展检查使用的同一个本地 SAM 实例发送一次固定图片。容器内的 PR 客户端必须构造相同请求，解码本次实时响应，并通过掩码断言。服务故障或依赖文件不匹配会使任务失败。

[回写服务](report.py)使用短期[安装令牌](github_app.py)写入等待状态和最终结果。令牌仅有该仓库的提交状态写入权限。服务在令牌过期前刷新，收到 HTTP 401 时换用新令牌重试一次。每个 SHA 只有最新任务能更新对应回写记录。写入失败时逐步延长重试间隔。必需检查自投递起最多重试一天，扩展检查自最近一次进度更新起最多重试三天。

可查看 `steward-ci-api`、`steward-ci-worker` 和 `steward-ci-report` 的系统日志。执行服务记录任务 ID。状态链接展示摘要，测试输出保存在 `/var/cache/steward-ci/<id>.log`。后续任务清理超过七天的记录和日志，保留排队中和运行中的扩展记录。

## 服务器维护

受信任代码放在 `/opt/steward-ci`。systemd 通过 `LoadCredential` 从 `/etc/steward-ci` 读取凭据，向 HTTP 服务提供 `webhook-secret`，向回写服务提供 `github-client-id`、`github-app-key.pem` 和 `github-installation-id`。

HTTP 服务使用安装了[固定依赖](api.lock)的虚拟环境。四个 systemd 单元通过 `steward-ci` 组共享 `/var/lib/steward-ci`。仅两个执行服务可访问 Docker 及其私有缓存。[Nginx 配置](steward-ci.location.conf)把 CI 前缀转发到回环地址，并复用现有数据服务的连接数限制。数据下载路径保持只读。

依赖变更经审查后，在执行服务空闲时进入可信 CI 目录运行 `bash build.sh /path/to/reviewed/steward`。Linux ARM64 主机需要 Docker、Python 3.11 slim 镜像、curl、tar 和 xz。构建过程校验 Node 24 和锁定的安装包，准备 USD 动态库链接并生成 SAM 输入。禁止直接用未经审查的 PR 重建镜像。

在测试环境中安装 `PyJWT[crypto]` 2.x，再运行 `venv/bin/python -B -m unittest -v test_api test_github_app test_report test_sam test_optional test_relay` 可用临时数据库测试接入和回写逻辑，期间不会写入 GitHub。

构建必需检查的镜像后，在启动 `steward-ci-extensions.service` 前运行 `bash build-extensions.sh /path/to/reviewed/steward`。它使用 `/mnt/sfs_steward/steward-benchmarks` 下受信任的 ARM64 运行库和锁定的数据压缩包。重建时保持扩展执行服务空闲。每个任务用离线依赖编译提交的 Harness。锁定依赖有变更时，需经审查后重建。
