# Steward 仿真中的感知、规划与执行插件

目标是让 Agent 写一次 Python，在同一次技能执行中反复使用新的传感器读数。三个回调彼此可选，放在同一份源码中，共用本回合的一个隔离 Python 进程。一个机器人每次运行一个版本。安装、更新、回滚、卸载和切换回合都会清除运行时记忆。回滚只恢复代码。

## 如何启用

使用包含这份补丁的独立 Steward 副本、已有的感知 Docker 镜像和配置。先在副本里构建 DSH。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export STEWARD_ASSEMBLY_PROFILE=off
(cd dsh && pnpm run build)
```

| 实验模式 | 启动前设置的环境变量 | 可用信息 |
| --- | --- | --- |
| 纯 Python 对照 | `STEWARD_PYTHON_BELIEF_MODE=python-only`，不设 `STEWARD_RUNTIME_PLUGINS` | 保持原来的一次性编程接口 |
| 纯 Python 持续感知 | `STEWARD_PYTHON_BELIEF_MODE=python-only` 和 `STEWARD_RUNTIME_PLUGINS=1` | 机器人本体、标定、主相机 RGB-D 和自编程序的结果 |
| Estimator 矫正 | `STEWARD_PYTHON_BELIEF_MODE=correct-egostate` 和 `STEWARD_RGBD_ESTIMATOR=measured` | 还可以在同一份程序中定义原来的检测、关联、测量、合并等回调 |

这两种纯 Python 对照均不设置 `STEWARD_RGBD_ESTIMATOR`。启动世界后通过 `GET /ego/control` 检查 `runtimePlugins`。此声明与旧端点的 `estimatorPlugins` 分开。没有安装插件时，普通技能没有额外 RGB-D 采样。

## 极简组合

在新终端中进入本副本的 `steward/`，激活已有 Python 环境并完成上面的 DSH 构建。运行 `source scripts/activate-minimal.sh`，随后在同一终端启动常规 Steward 机器人。脚本选择 `stock` 入口、关闭装配特化、同时设置 `python-only`、`tracks` 和 `STEWARD_RUNTIME_PLUGINS=1`。用新终端启动普通配置即可保留上游默认行为。Doro、PandaOmron 等专用入口沿用各自的控制路径。

通过 `GET /ego/control` 确认 `pythonBeliefMode=python-only`、`rgbdEstimator=tracks` 和 `runtimePlugins=true`。本体状态自动更新，物体由 Agent 的 Python 观测创建或更新。规划器采用这些轨迹的测量几何，执行反馈保留未验证状态。Agent 按需安装 `on_estimate`、`on_plan`、`on_motion` 的任意组合。回合切换会清空轨迹和已安装代码。若中途暂停触发了动作复查，先用新帧提交复查证据再预测。

用两个尚不存在的结果目录和两组空闲的连续端口做仿真验证。在本目录执行以下命令。测试使用隔离的 Python worker 和公开 HTTP 接口，无须调用语言模型。

```bash
python experiments/runtime_plugins/smoke.py /tmp/steward-nav-$$ 24760
python experiments/runtime_plugins/smoke.py /tmp/steward-place-$$ 24770 --place
```

## Agent 的调用顺序

1. 调用 `ego_estimator_inspect` 获取本端支持的回调和版本号。可以用 `ego_run_python` 离线研究单帧、请求 SAM 或写入带证据的物体测量。
2. 将回调写成同一份 Python 字符串，使用 `ego_plugin_test(name, source, revision)` 预演。纯 Python 使用当前一帧，矫正组使用最近的原生帧。预演使用示例导航目标，`ctx["execution"].get("preview")` 为真。请单独验证其他技能分支。
3. 用 `ego_plugin_install(name, source, revision)` 安装。程序在新的隔离进程中启动，预演状态不会算作实时证据。调用 `ego_predict`，检查返回的路径和风险，然后调用 `skill_run`。运动中无需反复询问语言模型。
4. 从 `skill_status`、`ego_state` 和 `ego_plugin_status` 读取停止原因、最近提议、障碍层、调用次数及故障。暂停会结束当前技能。检查新证据后，重新预测再执行。
5. 技能结束后可调用 `ego_plugin_update`、`ego_plugin_rollback` 或 `ego_plugin_remove`。传入当前名称和版本号，更新时还需完整源码。版本变动会使旧计划失效。底层共用 `POST /ego/estimator/plugin` 接口，操作名为 `inspect/status/test/install/update/rollback/remove`。原生插件选择 `select` 仅用于矫正组。

## 回调约定

每次预测先调用 `on_estimate(ctx)` 再调用 `on_plan(ctx)`。技能开始及后续控制循环中按约 0.10 秒仿真时间的间隔调用 `on_estimate(ctx)` 和 `on_motion(ctx)`。同一轮两个回调使用同一份图像。仅安装规划回调时，执行阶段跳过图像读取。该机制按技能和预测触发，空闲时不持续推理。回调同步运行，不承诺物理机器人实时性能。

| 回调 | 可返回的字典 | 宿主如何处理 |
| --- | --- | --- |
| `on_estimate` | `{"obstacles":[[x,y,w,h]],"note":"..."}` | 在里程计坐标系添加轴对齐的导航占用矩形，中心和完整边长单位为米。每次传入完整附加层，空列表清空附加层。既有障碍和原生轨迹保持不变 |
| `on_plan` | `{"via":[[x,y]]}` 或 `{"reject":"..."}` | 允许为导航添加最多 12 个中间点或否决预测。宿主逐段运行 A* 并检查净空 |
| `on_plan` | `{"top_grasp":true}` 或 `{"offset":[dx,dy],"yaw":radians}` | 对 pick 提出顶部抓取偏好，对 place 提出支撑面内偏移和朝向。仍由对应原生技能处理参数与约束，专用测量规划器可能有自己的抓取策略 |
| `on_motion` | `{"action":"continue"}` 或 `{"action":"slow_down","scale":0.5}` | 在下一次采样前维持速度比例。仅作用于底盘平移，范围 0.25 至 1 |
| `on_motion` | `{"action":"pause","reason":"..."}` 或 `{"action":"request_agent","reason":"..."}` | 保持底盘位置，停止本次技能并返回原因。对正在驱动的抬升、伸缩和腕关节发送当前位置，不主动打开夹爪。Agent 通过技能结果接手 |
| `on_motion` | `{"action":"replan"}` 或 `{"action":"update_target","target_xy":[x,y]}` | 导航先停车再申请新计划，单次技能最多两次。改变目标相对最初位置最多 0.20 米。其他技能结束并交回 Agent |

`ctx` 提供 `rgb`、`depth_mm`、`K`、`T_odom_camera`、`stamp`、`fresh`、`camera`、`robot`、`skill`、`params`、`remaining_path`、`world`、`execution`、`history` 和进程内 `state`。沙箱已导入 `np`。主相机的长边采样到最多 320 像素，内参同步调整。深度是 uint16 毫米，光学坐标轴向右、向下、向前。机器人位置和路径使用里程计坐标系的米值。执行时 `execution` 包含 job、started、replans 和 sweep_m。

使用 `state` 传递点云、目标估计及其不确定性，依据 `fresh` 避免把同一时间戳计为多次证据。需要向 Agent 解释结果时可返回不超过 240 字符的 note。这里的附加障碍只约束导航，正式的物体身份和几何更新仍通过已有的测量协议管理。运动回调不自动调用 SAM，不暴露仿真标签和直接控制命令。

如果回调没有新提议，可以返回 None 或空字典。已发布的障碍层超过 0.6 仿真秒未刷新会报错。RGB-D 帧相对本体状态可迟至 0.24 秒、超前至 0.04 秒，时间倒退或跨回合帧均拒绝。新障碍与剩余路径冲突时会触发重新规划，即使执行插件返回 continue 也会检查。每次重规划都重新检查回合、有效期、碰撞和风险。回调请求沿用现有 worker 的 250 毫秒超时。异常、过期或非法输出会隔离出错的运行时插件，运动中触发时停止技能。检查故障后更新、回滚或卸载插件。

## 复现验证

`experiments/runtime_plugins/depth_guard.py` 是可直接安装的示例。它反投影深度，用下一段路线筛选点，先减速再根据近处深度暂停。距离阈值只属于这个示例。它没有识别障碍物类别，不能替代完整的碰撞检查。

```bash
# 在独立副本根目录执行。需要可用的 Steward 仿真配置、感知镜像和三个空闲端口。
export STEWARD_PYTHON_BELIEF_MODE=python-only
unset STEWARD_RGBD_ESTIMATOR
python experiments/runtime_plugins/smoke.py "../probe-$(date +%s)" 20780

# 单元测试及真实 Docker 回调测试
unset STEWARD_PYTHON_BELIEF_MODE STEWARD_RUNTIME_PLUGINS
STEWARD_TEST_PLUGIN_DOCKER=1 python -m pytest -q tests/test_runtime_hooks.py
(cd dsh && node --test test/tools.test.mjs test/runtime-profile.test.mjs)
```

仿真使用 test-obstacle-detour、phase1-sam 和种子 0。第一段用测试程序按时间要求更换路线，第二段检查主动暂停，第三段卸载后导航，第四段根据实际深度减速停车。日志位于世界目录下的 `runs/*/ego-robot-1/estimator-plugins.jsonl`。示例程序由开发者编写，未调用 DeepSeek 或 Codex 作在线决策。该验证不包含抓碗和交付，不能用于推断任务成功率。
