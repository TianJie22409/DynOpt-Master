"""DynOpt-Master 正式命令行科研工作台入口（CLI）。

启动方式（使用本机 MyPytorch 环境）：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe main.py

内置能力：
    - 完整 7 人科研团队（Coordinator / Formulator / Solver / Debugger / Analyst / Illustrator / PaperWriter）；
    - 确定性五阶段科研状态机（`/solve <科研题目>` 一键走完查文献、SymPy、沙盒求解、硬校验、排障与出图）；
    - 实时逐字流式去 AI 味输出；
    - 科学护栏（Tool 算力上限与写保护 / Output 防 E6 数值幻觉；过严正则 Input 护栏已移入 README 待做）；
    - 分级 HITL 交互审批（长耗时 GPU/RL 或删文献时弹出 `[y/n]` 确认后原生断点续跑）；
    - 自动开启本地 JSONL 轨迹落盘（`data/traces/trace_YYYYMMDD.jsonl`，零 OpenAI 云端上报）；
    - 支持 `prompt_toolkit` 的 `/` 快捷命令自动补全。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynopt.agents import build_research_team
from dynopt.config import load_settings
from dynopt.context import RunState
from dynopt.context_compact import CompactionConfig, compact_history_async, estimate_history_chars
from dynopt.hitl import ApprovalRequest
from dynopt.knowledge import KnowledgeBase, set_default_knowledge_base
from dynopt.mcp_client import MCPServersConfig, ResearchMCPManager
from dynopt.memory import ResearchMemoryStore, set_default_memory_store
from dynopt.plugins import check_plugin_status, invoke_external_plugin, load_plugins_registry
from dynopt.runner import render_event_to_console, stream_agent_turn
from dynopt.sandbox import LocalCudaSandbox, set_default_sandbox
from dynopt.skills import discover_skills, load_skill_content
from dynopt.tracing import enable_local_jsonl_tracing
from dynopt.verifiers import set_default_verifier_runs_dir
from dynopt.workflow import WorkflowEngine

SLASH_COMMANDS: dict[str, str] = {
    "/solve": "启动确定性五阶段科研闭环（用法: /solve <最优控制/博弈题目>）",
    "/skills": "查看本地 .agents/skills 全部已导入技能目录（支持 /skills <关键词>）",
    "/skill": "加载并启用指定本地技能（用法: /skill <技能名> [附带任务]）",
    "/plugins": "查看或调用外接 Agent 插件（codex/qoder/doubao/antigravity/dsh/claude）",
    "/state": "查看当前共享实验白板 RunState 摘要与产物路径",
    "/memory": "管理长期科研记忆（/memory 查看 | /memory add <key> <内容> | /memory search <词> | /memory del <key>）",
    "/compact": "手动触发轮次级安全上下文压缩（不拆散工具调用对）",
    "/mcp": "查看外部科研 MCP（arXiv stdio / Lacuna Streamable HTTP）在线状态与工具清单",
    "/runs": "列出最近沙盒求解目录与生成的图表",
    "/traces": "查看今日本地 JSONL 追踪轨迹文件路径与事件条数",
    "/sync": "增量同步 data/papers 与 data/knowledge 文献库",
    "/ingest": "即时单篇导入本地 PDF/.tex/.md 文献（用法: /ingest \"文件路径\" [cite_key]）",
    "/reset": "清空对话历史并重置当前 RunState（保留长期科研记忆）",
    "/help": "显示全部快捷命令说明",
    "/exit": "退出 DynOpt-Master CLI",
}


def _configure_console_utf8() -> None:
    """尽量将 Windows 控制台标准输入输出切到 UTF-8，避免中文或数学符号打印报错。"""
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _make_prompt_reader():
    """在交互终端下启用 prompt_toolkit 的异步 / 命令自动补全，异常或非交互环境自动回退标准 input()。"""
    async def _fallback_input(prompt_text: str) -> str:
        return await asyncio.to_thread(input, prompt_text)

    if not sys.stdin.isatty():
        return _fallback_input
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import WordCompleter

        completer = WordCompleter(list(SLASH_COMMANDS.keys()), ignore_case=True, sentence=True)
        session = PromptSession(completer=completer)

        async def _pt_read(prompt_text: str) -> str:
            try:
                return await session.prompt_async(prompt_text)
            except (EOFError, KeyboardInterrupt):
                raise
            except Exception:
                return await _fallback_input(prompt_text)

        return _pt_read
    except Exception:
        return _fallback_input


def _cli_approval_prompt(req: ApprovalRequest) -> bool:
    """命令行交互审批回调：高风险工具执行前由用户明确输入 y/n 决定。"""
    print(f"\n风险等级: {req.risk_level} | 工具: {req.tool_name}")
    print(f"审批原因: {req.reason}")
    while True:
        ans = input("是否批准继续执行？请输入 y(批准) 或 n(拒绝): ").strip().lower()
        if ans in {"y", "yes"}:
            print("已批准执行，继续运行...")
            return True
        if ans in {"n", "no"}:
            print("已拒绝执行，工具调用已中止。")
            return False


async def run_cli(model_override: str | None = None, *, disable_mcp: bool = False) -> int:
    _configure_console_utf8()
    settings = load_settings(project_root=PROJECT_ROOT)
    tracer = enable_local_jsonl_tracing(settings)

    kb = KnowledgeBase.from_settings(settings)
    set_default_knowledge_base(kb)
    memory_store = ResearchMemoryStore.from_settings(settings)
    set_default_memory_store(memory_store)
    sandbox = LocalCudaSandbox.from_settings(settings)
    set_default_sandbox(sandbox, templates_dir=PROJECT_ROOT / "templates")
    set_default_verifier_runs_dir(settings.resolved_runs_dir)

    mcp_manager = (
        ResearchMCPManager(MCPServersConfig(servers=[]))
        if disable_mcp
        else ResearchMCPManager.from_config_file(settings=settings)
    )
    async with mcp_manager:
        team = build_research_team(
            settings=settings,
            model_name=model_override,
            mcp_servers=mcp_manager.active_servers,
        )
        engine = WorkflowEngine(team=team, settings=settings)
        run_state = RunState()
        active_agent = team.coordinator
        history: list[Any] | None = None
        read_line = _make_prompt_reader()

        target_model = model_override or settings.llm_model
        mem_count = len(memory_store.list_memories(limit=200))
        enabled_mcp = sum(1 for s in mcp_manager.statuses if s.enabled)
        online_mcp = len(mcp_manager.active_servers)
        print(
            f"DynOpt-Master 科研工作台已启动（模型: {target_model}，长期记忆: {mem_count} 条，"
            f"外部 MCP: {online_mcp}/{enabled_mcp} 在线，本地轨迹: {tracer.current_log_path}）"
        )
        for st in mcp_manager.statuses:
            if st.enabled and not st.connected:
                print(f"[MCP 降级提示] {st.name} ({st.transport}) 连接失败已自动跳过：{st.error}")
        print("当前在线 7 人团队: Coordinator / Formulator / Solver / Debugger / Analyst / Illustrator / PaperWriter")
        print("直接提问即可对话；输入 /solve <题目> 可走确定性五阶段科研闭环；输入 /help 查看全部命令。")

        while True:
            try:
                print()
                user_text = (await read_line("你: ")).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已退出 DynOpt-Master。")
                return 0

            if not user_text:
                continue
            if user_text.lower() in {"/exit", "exit", "quit", "q"}:
                print("已退出 DynOpt-Master。")
                return 0

            if user_text == "/help":
                for cmd, desc in SLASH_COMMANDS.items():
                    print(f"  {cmd:<10} {desc}")
                continue

            if user_text == "/mcp":
                print("外部科研 MCP 状态清单（配置来源 mcp_servers.json）：")
                for line in mcp_manager.format_status_lines():
                    print(line)
                continue

            if user_text == "/skills" or user_text.startswith("/skills "):
                q = user_text[len("/skills") :].strip()
                items = discover_skills(query=q)
                print(f"本地技能库共命中 {len(items)} 项（展示前 30 条）：")
                for s in items[:30]:
                    print(f"  - {s.name} ({s.source_root}): {s.description[:72]}")
                continue

            if user_text.startswith("/skill "):
                parts = user_text[len("/skill ") :].strip().split(maxsplit=1)
                s_name = parts[0]
                s_task = parts[1] if len(parts) > 1 else "请先按该技能规范了解流程并告诉我如何开始。"
                loaded = load_skill_content(s_name)
                if loaded is None:
                    print(f"未找到本地技能 '{s_name}'，可用 /skills <关键词> 检索。")
                    continue
                user_text = (
                    f"请严格遵循以下本地技能 `{loaded['name']}` 的完整规范完成任务：\n\n"
                    f"--- SKILL ({loaded['name']}) ---\n{loaded['content']}\n--- END SKILL ---\n\n"
                    f"用户任务：{s_task}"
                )

            if user_text == "/plugins" or user_text.startswith("/plugins "):
                rest = user_text[len("/plugins") :].strip()
                if not rest:
                    for cfg in load_plugins_registry():
                        st = check_plugin_status(cfg)
                        mark = "可用" if st.available else "未就绪"
                        print(f"  [{mark}] {st.plugin_id} ({st.display_name}, {st.kind}) - {st.status_note}")
                else:
                    parts = rest.split(maxsplit=1)
                    if len(parts) < 2:
                        print("用法: /plugins 查看清单 | /plugins <plugin_id> <任务描述>")
                    else:
                        res = invoke_external_plugin(parts[0], parts[1])
                        print(res.output if res.ok else f"调用失败: {res.error}\n{res.stderr}")
                continue

            if user_text == "/reset":
                history = None
                active_agent = team.coordinator
                run_state = RunState()
                print("已清空对话上下文并重置 RunState，当前主管回到 Coordinator。")
                continue

            if user_text == "/state":
                print(json.dumps(run_state.compact_summary(), ensure_ascii=False, indent=2))
                continue

            if user_text.startswith("/memory"):
                rest = user_text[len("/memory") :].strip()
                if not rest or rest == "list":
                    entries = memory_store.list_memories(limit=30)
                    if not entries:
                        print("当前长期记忆库为空。用法: /memory add <key> <内容>（或在对话中直接让我记住偏好）。")
                    else:
                        print(f"当前长期科研记忆（共 {len(entries)} 条，库路径 {memory_store.db_path}）：")
                        for e in entries:
                            print(f"  [{e.category} | P{e.importance}] {e.key}: {e.content}")
                elif rest.startswith("add "):
                    parts = rest[4:].strip().split(maxsplit=1)
                    if len(parts) < 2:
                        print("用法: /memory add <短键名> <记忆内容>")
                    else:
                        entry = memory_store.upsert(parts[0], parts[1], category="preference", importance=4)
                        print(f"已保存长期记忆: [{entry.category} | P{entry.importance}] {entry.key} = {entry.content}")
                elif rest.startswith("search "):
                    q = rest[7:].strip()
                    hits = memory_store.search(q, limit=15)
                    if not hits:
                        print(f"未检索到包含“{q}”的长期记忆。")
                    else:
                        for e in hits:
                            print(f"  [{e.category} | P{e.importance}] {e.key}: {e.content}")
                elif rest.startswith("del "):
                    del_key = rest[4:].strip()
                    ok = memory_store.delete(del_key)
                    print(f"已删除长期记忆: {del_key}" if ok else f"未找到键名为 {del_key} 的记忆。")
                else:
                    print("用法: /memory | /memory add <key> <内容> | /memory search <关键词> | /memory del <key>")
                continue

            if user_text == "/compact":
                if not history:
                    print("当前尚无多轮对话历史，无需压缩。")
                    continue
                before_chars = estimate_history_chars(history)
                compacted_list, c_rep = await compact_history_async(
                    history,
                    config=CompactionConfig(target_keep_turns=2),
                    force=True,
                    mode="llm",
                    settings=settings,
                )
                if c_rep.compacted:
                    history = compacted_list
                    print(
                        f"上下文安全压缩完成（模式={c_rep.mode}）："
                        f"{c_rep.original_items} -> {c_rep.compacted_items} 条，"
                        f"{before_chars} -> {c_rep.compacted_chars} 字符，"
                        f"已摘要前 {c_rep.summarized_turns} 轮，完整保留最近 {c_rep.kept_turns} 轮。"
                    )
                    print(f"摘要预览: {c_rep.summary_preview}")
                else:
                    print(f"当前仅 {c_rep.kept_turns} 轮对话，暂无需压缩（总计 {before_chars} 字符）。")
                continue

            if user_text == "/traces":
                log_file = tracer.current_log_path
                lines = sum(1 for _ in log_file.open("r", encoding="utf-8")) if log_file.is_file() else 0
                print(f"本地 JSONL 轨迹文件: {log_file}（累计 {lines} 条事件）")
                continue

            if user_text == "/runs":
                runs_dir = settings.resolved_runs_dir
                items = sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:10] if runs_dir.is_dir() else []
                print(f"最近 {len(items)} 次运行目录（{runs_dir}）:")
                for p in items:
                    art = p / "artifacts"
                    files = [f.name for f in sorted(art.iterdir())] if art.is_dir() else []
                    print(f"  {p.name}: {files}")
                continue

            if user_text == "/sync":
                results = kb.sync_directories(settings.resolved_data_dir)
                new_cnt = sum(1 for r in results if r.status == "ingested")
                skip_cnt = sum(1 for r in results if r.status == "skipped_unchanged")
                print(f"文献库同步完成：共扫描 {len(results)} 篇，新入库/更新 {new_cnt} 篇，跳过 {skip_cnt} 篇。")
                continue

            if user_text.startswith("/ingest"):
                try:
                    parts = shlex.split(user_text, posix=False)
                    if len(parts) < 2:
                        print('用法: /ingest "文件路径" [可选 cite_key]')
                        continue
                    raw_path = parts[1].strip('"').strip("'")
                    ck = parts[2].strip('"').strip("'") if len(parts) >= 3 else None
                    res = kb.ingest_file(raw_path, corpus_type="paper", cite_key=ck)
                    print(f"文献入库完成：status={res.status}, cite_key={res.cite_key}, chunks={res.chunk_count}")
                except Exception as exc:
                    print(f"入库失败: {type(exc).__name__}: {exc}")
                continue

            if user_text.startswith("/solve"):
                problem_text = user_text[len("/solve") :].strip()
                if not problem_text:
                    print("请在 /solve 后面输入具体的最优控制、微分博弈或科学计算问题描述。")
                    continue
                bag: dict[str, Any] = {"inline_text": False}
                async for ev in engine.run_streamed(
                    problem_text,
                    state=run_state,
                    approval_handler=_cli_approval_prompt,
                ):
                    render_event_to_console(ev, state_bag=bag)
                continue

            # 常规多轮对话：经零 Token 前置意图路由解析最合适的起始专员（高置信单领域直达，复合任务由 Coordinator 统筹）
            active_agent, route_dec = team.resolve_starting_agent_with_route(
                "auto",
                active_agent_name=active_agent.name,
                has_history=history is not None,
                user_message=user_text,
            )
            if route_dec.auto_routed:
                print(f"[自动意图路由 -> {active_agent.name}] {route_dec.reason}")
            run_input = user_text if history is None else history + [{"role": "user", "content": user_text}]
            bag = {"inline_text": False}
            async for ev in stream_agent_turn(
                active_agent,
                run_input,
                run_state=run_state,
                approval_handler=_cli_approval_prompt,
            ):
                render_event_to_console(ev, state_bag=bag)
                if ev.event_type == "done":
                    if ev.metadata.get("input_list"):
                        history = ev.metadata["input_list"]
                    if ev.metadata.get("active_agent") is not None:
                        active_agent = ev.metadata["active_agent"]


def main() -> int:
    parser = argparse.ArgumentParser(description="DynOpt-Master 垂直科研智能体命令行工作台")
    parser.add_argument("--model", type=str, default=None, help="临时覆盖主对话模型名称")
    parser.add_argument("--no-mcp", action="store_true", help="离线快速启动，跳过所有外部 MCP 连接")
    args = parser.parse_args()
    return asyncio.run(run_cli(model_override=args.model, disable_mcp=args.no_mcp))


if __name__ == "__main__":
    raise SystemExit(main())
