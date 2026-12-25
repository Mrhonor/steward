# Steward CI 服务器

[English](README.md) | 中文

服务器接收私有 GitHub App 发送的带签名 Webhook，运行[必需测试](../README.zh.md)，再以该应用的身份写入 `steward checks passed` 提交状态。无需启用 GitHub Actions、注册运行器或配置仓库密钥。

## 接入仓库

[仓库配置](jobs.py)绑定到 `Siliconagent218/steward`（ID `1434272176`）。该实例独立保存凭据、任务队列与日志。

1. 为服务器的 `/usr/bin/python3` 安装 `PyJWT[crypto]` 2.x。将至少 32 字节的随机密钥保存在 `/etc/steward-ci-siliconagent218/webhook-secret`。凭据文件仅允许 root 读写。
2. 创建私有 GitHub App，授予 **Pull requests** 读取权限和 **Commit statuses** 写入权限。订阅 `pull_request`，启用 SSL 验证，将应用的 Webhook 地址设为 `https://linxlab-research.com/steward_data/ci/webhook`。填入同一份 Webhook 密钥。带签名的 ping 应返回 HTTP 200 和 `pong`。
3. 仅为目标仓库安装应用。将 Client ID 和下载的 PEM 私钥分别存入凭据目录的 `github-client-id` 和 `github-app-key.pem`。运行 `sudo /usr/bin/python3 /opt/steward-ci-siliconagent218/configure_status.py --github-app`。[配置工具](configure_status.py)验证仓库授权后写入安装 ID，并重启接收和回写服务。密钥不得出现在命令参数、日志或 PR 中。
4. 确认[健康检查](https://linxlab-research.com/steward_data/ci/health)返回 worker 为 `ok`、reporter 为 `ready`。更新一个 PR，确认应用已在最新 SHA 上写入状态。在 `master` 上将 `steward checks passed` 设为必需检查，选择该应用作为来源。

如需使用合并队列，还要授予该应用合并队列读取权限并订阅 [merge_group](https://docs.github.com/en/webhooks/webhook-events-and-payloads#merge_group) 事件。

## 可选的在线验证

每次收到带签名的 PR 事件，[Steward extensions](optional.py) 独立运行 [18 个验证样例](cases.py)。在分支保护中将 `Steward extensions` 保持为可选项。

按 [Steward 场景分类](../src/steward/world/scene_taxonomy.json)，这些样例覆盖三个 v2 验证集中的全部 11 类任务。每次运行前校验划分清单摘要、任务标识和覆盖范围。索引从零计数。

| 数据集 | 验证集索引 | 覆盖范围 |
| --- | --- | --- |
| RoboTwin | 0、1、2、3、6、7 | 按铃、双臂交接麦克风、同时提起双瓶、将汉堡和薯条摆上托盘、按颜色匹配鼠标垫、水平摇瓶。覆盖全部五类任务。 |
| LIBERO | 1、10、11、21、22、24 | 移放两把摩卡壶、收纳黄油并关抽屉、将平底锅放上柜顶、开炉灶、选取牛奶、按相对位置选碗。六类任务覆盖全部五个子套件。 |
| RoboCasa | 6、9、11、16、41、48 | 按大小选量杯、关冰箱抽屉、取咖啡杯、清洗沥水、使用锅铲、推拉烤架。六个区域使用不同的厨房布局，种子依次为 0、1、6、10、2、4。 |

在服务器的私密终端执行 `sudo python3 /opt/steward-ci-siliconagent218/configure_status.py --deepseek`，输入专用 DeepSeek API 密钥。命令会重启扩展服务。缺少密钥时扩展检查会报错，配置完成后更新或重新打开 PR。来自复刻仓库的 PR 也会产生 API 费用。[转发服务](relay.py)原样转发项目配置的 DeepSeek Flash 输出和推理词元预算。每局同时只处理一个模型请求，流式响应沿用提供方的 300 秒空闲超时。CI 不额外限制词元预算、请求间隔、流总时长或单局请求次数。SAM 沿用项目的超时、并发和批量配置。

[扩展执行服务](optional.py)串行运行 v2 验证集，沿用 `splitV2` 和当前分类表中相同的 18 个任务。每个样例使用隔离的模拟器和 [Universal 客户端](driver.py)。[渲染服务](t2_ci.py)只访问 0 号 NPU，SAM 通过回环端口 18100 使用 1 号 NPU。收到 `npu_tex` 实际图像后才启动客户端。渲染失败时报告异常，不切换到 CPU。PR 容器只读成绩目录，无法访问渲染套接字、加速卡或密钥。智能体有 1800 秒执行任务，容器等待上限为 45 分钟。

通过 `GET /steward_data/ci/jobs/<id>/extensions` 查看当前任务、两种服务的响应次数、模拟器步数及官方步数上限。只有官方判定成功且两种服务均有响应才通过。模拟器结束或步数耗尽（`horizon_done`）、智能体自行结束（`agent_done`）、智能体用时耗尽（`timeout`）时，尚未成功的样例记为任务未完成。缺少响应、启动失败和进程崩溃单独记为错误。详细日志保存在 `/var/cache/steward-ci-siliconagent218/extensions` 下。新投递 ID 会重新执行，重复投递相同 ID 会复用结果。

## 运行与恢复

[HTTP 服务](api.py)验证原始请求体的 SHA-256 签名、应用安装 ID、仓库名及仓库 ID。向 `master` 创建、更新、重开 PR 或转为待审时，任务使用最新提交。合并队列的 `checks_requested` 使用合成提交。相同投递 ID 只入队一次。HTTP 请求失败后可在 GitHub 重投，更新或重开 PR 则启动新任务。

[执行服务](worker.py)从固定的公开仓库下载源码归档。任务串行运行，最多再排队 12 个。容器限制为 8 个 CPU、16 GiB 内存，使用只读根文件系统、临时存储与回环网络，不挂载凭据或加速卡。测试最长运行 120 分钟，任务总预算 140 分钟。执行服务重启会把中断的任务标记为错误。

[测试脚本](run.sh)在 ARM64 上使用 Mesa，通过用户态 x86-64 模拟运行完整 USD 测试文件，其余核心用例、toy 套件和 CPU 纹理测试原生运行。执行服务为每个任务向扩展检查使用的同一个本地 SAM 实例发送一次固定图片。容器内的 PR 客户端必须构造相同请求，解码本次实时响应，并通过掩码断言。服务故障或依赖文件不匹配会使任务失败。

[回写服务](report.py)使用短期[安装令牌](github_app.py)写入等待状态和最终结果。令牌仅有该仓库的提交状态写入权限。服务在令牌过期前刷新，收到 HTTP 401 时换用新令牌重试一次。每个 SHA 只有最新任务能更新对应回写记录。写入失败时逐步延长重试间隔。必需检查自投递起最多重试一天，扩展检查自最近一次进度更新起最多重试三天。

两条提交状态均链接到 `GET /steward_data/ci/reports/<id>` 的 [HTML 报告](templates/details.html)。任一任务尚在排队或运行时，页面每 30 秒刷新。ARM 检查通过且日志统计完整时展示各组通过数，否则保留原结论并省略分组统计。扩展评测全部结束后按数据集汇总成功数。筛选只改变样例表格，破折号表示计数未采集。无需授予 Checks API 权限。

任务和扩展接口默认仍返回 JSON。优先请求 HTML 的浏览器会重定向到报告页。要在浏览器中查看原始 JSON，可在接口地址末尾添加 `?format=json`。

可查看 `steward-ci-siliconagent218-api`、`steward-ci-siliconagent218-worker` 和 `steward-ci-siliconagent218-report` 的系统日志。执行服务记录任务 ID。测试输出保存在 `/var/cache/steward-ci-siliconagent218/<id>.log`。后续任务清理超过七天的记录和日志，保留排队中和运行中的扩展记录。

## 服务器维护

把可信 CI 代码放在 `/opt/steward-ci-siliconagent218`。将四个 `steward-ci-<角色>.service` 单元安装为 `steward-ci-siliconagent218-<角色>.service`。systemd 用 `LoadCredential` 从 `/etc/steward-ci-siliconagent218` 分发凭据。接收服务读取 Webhook 密钥和安装 ID，回写服务读取客户端 ID、PEM 和安装 ID，扩展服务读取 `deepseek-key`。

HTTP 服务复用 `/opt/steward-ci/venv` 中的[固定依赖](api.lock)。单元通过 `steward-ci` 组共享 `/var/lib/steward-ci-siliconagent218`。仅两个执行服务可访问 Docker 和私有缓存。先验证 `127.0.0.1:18765/health`，再启用 [Nginx 配置](steward-ci.location.conf) 代理 `/steward_data/ci/`。

依赖变更经审查后，在执行服务空闲时进入可信 CI 目录运行 `bash build.sh /path/to/reviewed/steward`。Linux ARM64 主机需要 Docker、Python 3.11 slim 镜像、curl、tar 和 xz。构建过程校验 Node 24 和锁定的安装包，准备 USD 动态库链接并生成 SAM 输入。禁止直接用未经审查的 PR 重建镜像。

在受信任的检出目录安装 API 依赖和 `PyJWT[crypto]` 2.x。在仓库根目录运行 `python -B -m unittest discover -s steward/ci -p "test_*.py"`，校验场景、隔离、接入与回写。测试使用临时数据库，不写入 GitHub。

构建必需检查的镜像后，在启动 `steward-ci-siliconagent218-extensions.service` 前运行 `bash build-extensions.sh /path/to/reviewed/steward`。它使用 `/mnt/sfs_steward/steward-benchmarks` 下受信任的 ARM64 运行库和锁定的数据压缩包。重建时保持扩展执行服务空闲。每个任务用离线依赖编译提交的 Harness。锁定依赖有变更时，需经审查后重建。

在已配置升腾 CANN 8.5.2 的主机上，将 [T2 启动脚本](t2/worker.sh)、[渲染入口](t2/render.py) 和 `t2/sim` 安装至 `/opt/steward-ci-t2`，保留 `sim/socket-python` 的执行权限。该目录还需要已审核的 `npu` 源码、`vendor` 算子、`py` 环境及 `sapien3_renderer.py`。用[相机探测](t2/sim/probe.py)确认图像来自 NPU。
