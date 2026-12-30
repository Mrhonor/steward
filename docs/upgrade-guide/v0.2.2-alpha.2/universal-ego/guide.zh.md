---
kind: upgrade-guide
description: "Universal Ego 统一原生技能与实测路点，动作前要求完成一次 SAM 观测并安装三个回调。"
---

# Universal Ego 的动作前置条件

[English](guide.md) | 中文

## 变更

`STEWARD_EGO_ENGINE` 接受 `universal`、`stock` 和 `bridge`。普通场景的 `steward up` 和 `steward ego` 默认使用 `universal`。玩具装配配置与演示、搬运和家务脚本保留原有的专用执行方式。PandaOmron 专用运行时及机体控制模式保留各自的接口。Universal 提供原生技能、在线 Python 和运行时插件。LIBERO、RoboCasa、RoboTwin 和 RoboDojo 还支持实测路点。四类机体的原生操作技能需要显式请求底盘移动，抓空后交还控制权。

Universal 在预测或运动前要求成功完成一次启用 SAM 的 Python 观测，并安装同时定义三个回调的有效插件。插件故障、观测更新或计划修改后可能需要重新预测。World-ICL 和记忆检索保持各自的默认设置。

## 迁移

1. 将 `universal_lite`、`universal_plus` 或 `direct_macro` 改为 `universal`。Python 入口改用 `from steward.ego.universal import UniversalEgoRuntime`，传入本回合输出目录。重新构建 Steward DSH 包。研究任务使用新版引擎前需重新生成源码指纹。
2. 配置 SAM，在执行服务所在主机构建[隔离 Python 镜像](../../../../steward/docker/perception-python/Dockerfile)。在容器中运行验证任务时，将 `STEWARD_CELL_BROKER` 指向本回合的专用套接字，由单独部署的可信[执行服务](../../../../steward/experiments/agentic/research_cells.py)处理请求。
3. 读取 `GET /ego/control` 和 `GET /ego/body`。用 `ego_run_python` 设置 `sam=true`，用 `ego_estimator_inspect` 查看插件接口，再用 `ego_plugin_install` 一次安装 `on_estimate`、`on_plan` 和 `on_motion`。插件或状态更新后重新预测。仅在机体声明支持时使用 `move_arms`。调度器仍用 `POST /ego/control` 领取和释放控制权。
