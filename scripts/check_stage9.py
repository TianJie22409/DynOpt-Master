"""第 9 关真实环境联调验收脚本：双协议热插拔（stdio arXiv + Streamable HTTP Lacuna）+ 单点故障隔离 + MiniMax-M4 实测。"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynopt.agents import build_research_team
from dynopt.config import load_settings
from dynopt.context import RunState
from dynopt.mcp_client import MCPServerEntry, MCPServersConfig, ResearchMCPManager, load_mcp_config
from dynopt.runner import render_event_to_console, stream_agent_turn
from dynopt.tracing import enable_local_jsonl_tracing


async def check_1_missing_config_graceful_skip() -> None:
    print("\n================ [检查 1] 无配置文件优雅降级 ================")
    async with ResearchMCPManager.from_config_file(PROJECT_ROOT / "nonexistent_mcp_demo.json") as mgr:
        assert mgr.active_servers == []
        assert mgr.statuses == []
    print("  [通过] 缺失配置文件时零报错空降级。")


async def check_2_live_dual_transport_and_fault_isolation() -> None:
    print("\n================ [检查 2] stdio(arXiv) + streamable_http(Lacuna) + 故障隔离实测 ================")
    settings = load_settings(project_root=PROJECT_ROOT)
    base_cfg = load_mcp_config(PROJECT_ROOT / "mcp_servers.json", settings=settings)

    # 故意混入一个不可达的坏服务，验证它被单点优雅降级且绝不影响 arXiv 和 Lacuna 两个正常服务
    mixed_cfg = MCPServersConfig(
        servers=list(base_cfg.servers)
        + [
            MCPServerEntry(
                name="broken_remote_demo",
                transport="streamable_http",
                enabled=True,
                url="http://127.0.0.1:1/dead_mcp_endpoint",
                timeout_seconds=2.0,
            )
        ]
    )

    async with ResearchMCPManager(mixed_cfg, connect_timeout_seconds=25.0) as mgr:
        print("  当前 MCP 连接状态：")
        for line in mgr.format_status_lines():
            print("  " + line)

        by_name = {s.name: s for s in mgr.statuses}
        assert by_name["arxiv_research"].connected is True, f"arXiv stdio MCP 连接失败: {by_name['arxiv_research']}"
        assert "search_arxiv_papers" in by_name["arxiv_research"].tool_names
        assert by_name["lacuna_research"].connected is True, f"Lacuna Streamable HTTP MCP 连接失败: {by_name['lacuna_research']}"
        assert "search_lacuna" in by_name["lacuna_research"].tool_names
        assert by_name["broken_remote_demo"].connected is False
        print("  [通过] 双协议（stdio + streamable_http）并发握手成功，坏服务已单点隔离降级。")

        team = build_research_team(settings=settings, mcp_servers=mgr.active_servers)
        state = RunState()

        # 实测 A：MiniMax-M4 通过 stdio MCP 检索真实 arXiv 论文
        print("\n================ [检查 3] MiniMax-M4 调用 stdio arXiv MCP 实测 ================")
        bag_a: dict = {"inline_text": False}
        tools_a: list[str] = []
        ans_a = ""
        prompt_a = (
            "请调用外部 arXiv MCP 工具 `search_arxiv_papers`（不要只查本地库），"
            "帮我检索 2 篇关于 'mean field games optimal control' 的真实 arXiv 论文，简短列出它们的 arXiv ID 和标题。"
        )
        async for ev in stream_agent_turn(team.coordinator, prompt_a, run_state=state, max_turns=6):
            render_event_to_console(ev, state_bag=bag_a)
            if ev.event_type == "tool_call":
                tools_a.append(ev.content)
            if ev.event_type == "done":
                ans_a = ev.content

        assert any("arxiv" in t.lower() for t in tools_a), f"未调用 arXiv MCP 工具，实际调用: {tools_a}"
        assert re.search(r"\d{4}\.\d{4,5}", ans_a), f"回复中未包含真实 arXiv ID: {ans_a}"
        assert "**" not in ans_a and "——" not in ans_a, f"回复含 AI 味符号: {ans_a}"
        print(f"  [通过] stdio arXiv MCP 实测成功（调用工具={tools_a}）。")

        # 实测 B：MiniMax-M4 通过 Streamable HTTP MCP 检索 Lacuna Research 科研知识图谱
        print("\n================ [检查 4] MiniMax-M4 调用 Streamable HTTP Lacuna MCP 实测 ================")
        bag_b: dict = {"inline_text": False}
        tools_b: list[str] = []
        ans_b = ""
        prompt_b = (
            "请调用外部 Lacuna 科研图谱 MCP 工具 `search_lacuna`，"
            "帮我检索 'physics-informed neural networks' 相关的研究方向或代表论文，给出 2 条简明中文介绍。"
        )
        async for ev in stream_agent_turn(team.coordinator, prompt_b, run_state=state, max_turns=6):
            render_event_to_console(ev, state_bag=bag_b)
            if ev.event_type == "tool_call":
                tools_b.append(ev.content)
            if ev.event_type == "done":
                ans_b = ev.content

        assert any("lacuna" in t.lower() or t in by_name["lacuna_research"].tool_names for t in tools_b), (
            f"未调用 Lacuna MCP 工具，实际调用: {tools_b}"
        )
        assert len(ans_b.strip()) >= 40
        assert "**" not in ans_b and "——" not in ans_b, f"回复含 AI 味符号: {ans_b}"
        print(f"  [通过] Streamable HTTP Lacuna MCP 实测成功（调用工具={tools_b}）。")


async def main() -> None:
    enable_local_jsonl_tracing()
    await check_1_missing_config_graceful_skip()
    await check_2_live_dual_transport_and_fault_isolation()
    print("\n============================================================")
    print("第 9 关（配置驱动外部科研 MCP：stdio arXiv + Streamable HTTP Lacuna）验收全部通过。")
    print("============================================================")


if __name__ == "__main__":
    asyncio.run(main())
