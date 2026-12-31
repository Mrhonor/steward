---
kind: upgrade-guide
description: "Universal Ego combines native skills and measured waypoints and requires a SAM observation and three callbacks before motion."
---

# Universal Ego motion requirements

English | [中文](guide.zh.md)

## Change

`STEWARD_EGO_ENGINE` accepts `universal`, `stock` and `bridge`. Ordinary `steward up` and `steward ego` runs default to `universal`. The toy assembly profile and scripted demo, shuttle and chores controllers retain their specialized behavior. The existing dedicated PandaOmron and body-control runtimes keep their own interfaces. Universal exposes native skills, online Python and runtime plugins. Its LIBERO, RoboCasa, RoboTwin and RoboDojo adapters also expose measured waypoints. Native manipulation on those adapters leaves base motion to explicit commands and hands control back after a missed grasp.

Universal requires a successful SAM-enabled Python observation and an active plugin defining all three callbacks before prediction or motion. A failed plugin, changed observation or edited plan can require a new prediction. World-ICL and memory defaults are unchanged.

## Migration

1. Replace `universal_lite`, `universal_plus` or `direct_macro` with `universal`. Update Python imports to `from steward.ego.universal import UniversalEgoRuntime`. Supply an episode output directory. Rebuild the Steward DSH packages. Refresh research fingerprints before using the updated engine.
2. Configure SAM and build the [isolated Python image](../../../../steward/docker/perception-python/Dockerfile) on the worker host. For containerized validation, set `STEWARD_CELL_BROKER` to the private socket of a trusted, separately deployed [worker broker](../../../../steward/experiments/agentic/research_cells.py).
3. Read `GET /ego/control` and `GET /ego/body`. Use `ego_run_python` with `sam=true`, inspect the plugin API with `ego_estimator_inspect` and install `on_estimate`, `on_plan` and `on_motion` together with `ego_plugin_install`. Predict again after plugin or state updates. Use `move_arms` only if advertised. The operator still acquires and releases control with `POST /ego/control`.
