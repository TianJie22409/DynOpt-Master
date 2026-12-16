"""外接第三方 Agent 插件的 MiniMax 兼容 `@function_tool(strict_mode=False)` 工具封装。"""

from __future__ import annotations

import json

from agents import function_tool

from dynopt.hitl import make_sdk_needs_approval_hook
from dynopt.plugins.registry import (
    check_plugin_status,
    invoke_external_plugin,
    load_plugins_registry,
)


@function_tool(strict_mode=False)
def list_external_agent_plugins() -> str:
    """列出全部已配置的外接 Agent 工具插件（Codex / Qoder / 豆包工作 / Antigravity / DSH / Claude 等）及其在线状态。"""
    statuses = [check_plugin_status(cfg).model_dump(mode="json") for cfg in load_plugins_registry()]
    return json.dumps({"status": "ok", "plugins": statuses}, ensure_ascii=False, indent=2)


@function_tool(
    strict_mode=False,
    needs_approval=make_sdk_needs_approval_hook("delegate_to_external_agent"),
)
def delegate_to_external_agent(plugin_id: str, task_prompt: str, cwd: str = "") -> str:
    """将指定子任务委派给已配置且本机可用的外接 Agent 插件（如 dsh / codex / qoder / doubao / antigravity / claude）。

    Args:
        plugin_id: 插件标识（先通过 list_external_agent_plugins 查看）。
        task_prompt: 发给外接 Agent 的具体任务说明。
        cwd: 可选运行工作目录，留空默认项目根目录。

    Returns:
        包含执行状态与返回输出的 JSON 字符串。
    """
    res = invoke_external_plugin(plugin_id, task_prompt, cwd=cwd or None)
    return json.dumps(res.model_dump(mode="json"), ensure_ascii=False, indent=2)
