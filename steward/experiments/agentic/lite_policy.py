"""Agentic experiment profiles and reversible reductions of optional guidance."""

import os
from pathlib import Path

PROMPTS = {"bridge": "hooks", "universal": "universal"}


def tool_overlay() -> str:
    """Keep the native tool profile identical for the console, CI and Explorer."""
    template = (Path(__file__).parent / "profile" / "tools.yml").read_text(encoding="utf-8")
    runtime, marker, policy = template.partition("\n- id: tools\n")
    if not marker or not runtime.startswith("- id: steward-ego-runtime\n") or "mode: native" not in policy:
        raise ValueError("Invalid Universal DSH tool profile")
    return marker.lstrip("\n") + policy


def experiment_engine():
    engine = os.environ.get("STEWARD_EGO_ENGINE", "bridge").strip().lower()
    if engine not in PROMPTS:
        raise ValueError(f"Choose one of {', '.join(PROMPTS)}")
    return engine


OPTIONAL = {
    "inspect": "，ego_estimator_inspect 核对接口",
    "review": "直到有充分证据为止，继续观测、验证和改进。",
}
BEHAVIOR = {"recent": "省去 ego_state 每次构造和附带的 recent_programs 列表。执行单元仍返回 program_id，旧回执强制撤销。"}
LOCATION = (
    "可按需调用 ego_locate(target,camera?)，用当前 RGB 让 VLM 和 SAM 3 定位。"
    "confirmed 是候选证据，mixed 或 relative 要用 RGB-D 复核，abstain 没有坐标。"
    "它不代替在线 Python 的 sam=true，不写入跟踪，不能直接执行。"
)


def split_guidance(text):
    first, _, rest = text.partition("\n")
    if not first.startswith("@omit="):
        if "@omit" in text:
            raise ValueError("An optional reduction must be on the first line")
        return set(), text
    items = first[6:].split(",")
    if (not set(items) <= (OPTIONAL.keys() | BEHAVIOR.keys()) or len(items) != len(set(items))
            or "@omit" in rest or items != sorted(items)):
        raise ValueError("Expected a sorted, unique subset of optional guidance")
    return set(items), rest


def compose(instructions, guidance):
    omitted, body = split_guidance(guidance)
    for name in omitted.intersection(OPTIONAL):
        if instructions.count(OPTIONAL[name]) != 1:
            raise ValueError(f"Changed Universal prompt atom: {name}")
        instructions = instructions.replace(OPTIONAL[name], "")
    return instructions + "\n" + LOCATION + "\n" + body


def render(instruction, template, guidance, *, bidirectional, wall_s=1800):
    """Render only the editable body and host rules before inserting the port's task verbatim."""
    suffix = (
        f"\n请在模拟器中实际完成该任务。正式计时 {wall_s:g} 秒，步数上限以 ego_state 和 trialClock 为准。"
        "你只能使用公开的 Ego 工具。根据自己的传感器观测决定每个动作，不允许查询仿真器内部状态、源码文件或评分信息。"
        "每次运行图像算法都需要用 result 返回对决策有用的数值、坐标和诊断。请使用当前传感器标定。"
        "不可把规划可行或技能执行完毕当成任务成功。直到有充分证据为止，继续观测、验证和改进。"
        "不要直接放弃，不要无限重试无效动作。最终答复第一行单独写 TASK_COMPLETE 或 TASK_UNCONFIRMED，再概述可见证据。\n"
        + template + "\n"
    )
    suffix = compose(suffix, guidance) if bidirectional else suffix + guidance
    return "操作员任务：" + instruction + suffix
