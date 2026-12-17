"""多智能体公共封装：MiniMax 兼容 as_tool/handoff、共享 RunState 同步与受护栏/HITL 保护的工具工厂。"""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

from agents import (
    Agent,
    FunctionTool,
    Handoff,
    RawResponsesStreamEvent,
    RunContextWrapper,
    RunItemStreamEvent,
    function_tool,
    handoff,
)
from agents.exceptions import MaxTurnsExceeded
from agents.items import ToolCallItem, ToolCallOutputItem

from dynopt.budget import get_active_budget_ledger
from dynopt.context import RunState, emit_live_subagent_event
from dynopt.guardrails import compute_budget_tool_guardrail
from dynopt.hitl import HitlPolicy, make_sdk_needs_approval_hook
from dynopt.knowledge.tools import get_default_knowledge_base
from dynopt.sandbox.tools import get_default_sandbox
from dynopt.schemas import ProblemSpec, SymbolicDerivation


def _make_subagent_error_handler(agent_name: str, tool_name: str):
    """构造透明、可感知 RunState 的子专家异常回传处理器，彻底杜绝黑盒报错诱发主管盲目重试。"""

    def _handle_subagent_error(ctx: RunContextWrapper[Any], error: Exception) -> str:
        state = getattr(ctx, "context", None)
        recovered: dict[str, Any] = {}
        summary: dict[str, Any] = {}
        if state is not None and hasattr(state, "compact_summary"):
            try:
                summary = state.compact_summary()
            except Exception:
                summary = {}

        if state is not None:
            if agent_name == "Formulator" and getattr(state, "symbolic_derivation", None) is not None:
                if getattr(state, "problem_spec", None) is not None:
                    recovered["problem_spec"] = state.problem_spec.model_dump(mode="json")
                recovered["symbolic_derivation"] = state.symbolic_derivation.model_dump(mode="json")
            elif agent_name == "Solver" and getattr(state, "artifacts_dir", None):
                recovered["run_id"] = state.run_id
                recovered["artifacts_dir"] = state.artifacts_dir
                recovered["latest_metrics"] = state.latest_metrics
            elif agent_name == "Analyst" and getattr(state, "research_report", None) is not None:
                recovered["research_report"] = state.research_report.model_dump(mode="json")

        is_max_turns = isinstance(error, MaxTurnsExceeded)
        if recovered:
            payload = {
                "status": "completed_via_run_state",
                "subagent": agent_name,
                "tool_name": tool_name,
                "error_type": type(error).__name__,
                "do_not_blind_retry": True,
                "instruction": (
                    f"{agent_name} 已将核心结果写入共享白板，仅在后续额外检查时触发步数上限。"
                    f"禁止重复调用 `{tool_name}`，请直接基于下方 `recovered_from_state` 整理最终回答。"
                ),
                "recovered_from_state": recovered,
                "run_state_summary": summary,
            }
        else:
            detail = (
                f"{agent_name} 达到单次调用步数上限（MaxTurnsExceeded）"
                if is_max_turns
                else f"{type(error).__name__}: {str(error)[:240]}"
            )
            payload = {
                "status": "subagent_failed",
                "subagent": agent_name,
                "tool_name": tool_name,
                "error_type": type(error).__name__,
                "message": detail,
                "do_not_blind_retry": True,
                "instruction": (
                    f"禁止原样盲目重复调用 `{tool_name}`。"
                    "请先检查 run_state_summary；若仍缺信息，最多精简目标后重试一次或直接向用户说明卡点。"
                ),
                "run_state_summary": summary,
            }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    return _handle_subagent_error


def _forward_subagent_stream(stream_ev: Any) -> None:
    """将 as_tool 内部子专家的工具调用与思考增量实时透传到外层 StreamEvent，消除黑盒等待感。"""
    try:
        nested_agent = stream_ev.get("agent") if isinstance(stream_ev, dict) else getattr(stream_ev, "agent", None)
        ev = stream_ev.get("event") if isinstance(stream_ev, dict) else getattr(stream_ev, "event", None)
        ag_name = getattr(nested_agent, "name", "SubAgent")
        if isinstance(ev, RunItemStreamEvent):
            if ev.name == "tool_called" and isinstance(ev.item, ToolCallItem):
                raw = ev.item.raw_item
                t_name = str(getattr(raw, "name", None) or getattr(ev.item, "_resolved_tool_name", "tool"))
                t_args = str(getattr(raw, "arguments", ""))[:240]
                emit_live_subagent_event(
                    {
                        "event_type": "tool_call",
                        "agent_name": ag_name,
                        "stage": "子专家执行",
                        "content": t_name,
                        "metadata": {"arguments": t_args, "nested": True},
                    }
                )
            elif ev.name == "tool_output" and isinstance(ev.item, ToolCallOutputItem):
                emit_live_subagent_event(
                    {
                        "event_type": "tool_result",
                        "agent_name": ag_name,
                        "stage": "子专家执行",
                        "content": str(ev.item.output)[:240],
                        "metadata": {"nested": True},
                    }
                )
        elif isinstance(ev, RawResponsesStreamEvent):
            ev_cls = type(ev.data).__name__
            ev_type = str(getattr(ev.data, "type", "") or "")
            if ev_type in ("response.completed", "response.incomplete"):
                ledger = get_active_budget_ledger()
                if ledger is not None:
                    resp_obj = getattr(ev.data, "response", None)
                    if resp_obj is not None:
                        ledger.record_usage_from_response(
                            resp_obj,
                            is_subagent=True,
                            agent_name=ag_name,
                        )
            if "Reasoning" in ev_cls:
                r_delta = getattr(ev.data, "delta", None)
                if isinstance(r_delta, str) and r_delta:
                    emit_live_subagent_event(
                        {
                            "event_type": "thinking",
                            "agent_name": ag_name,
                            "stage": "思考过程",
                            "content": r_delta,
                            "metadata": {"nested": True},
                        }
                    )
    except Exception:
        pass


def make_compat_as_tool(
    agent: Agent[Any],
    *,
    tool_name: str,
    tool_description: str,
    max_turns: Optional[int] = None,
) -> FunctionTool:
    """将子 Agent 包装为严格遵守 MiniMax 铁律的工具（纯英文 ASCII + strict_json_schema=False + 透明异常回传 + 实时进度透传）。"""
    if not tool_name.isascii():
        raise ValueError(f"as_tool 名称必须为纯英文 ASCII，收到: {tool_name}")
    tool = agent.as_tool(
        tool_name=tool_name,
        tool_description=tool_description,
        max_turns=max_turns,
        on_stream=_forward_subagent_stream,
        failure_error_function=_make_subagent_error_handler(agent.name, tool_name),
    )
    tool.strict_json_schema = False
    return tool


def make_compat_handoff(
    agent: Agent[Any],
    *,
    tool_name: str,
    tool_description: str,
) -> Handoff[Any, Agent[Any]]:
    """构造严格遵守 MiniMax 铁律的移交对象（纯英文 ASCII + strict_json_schema=False）。"""
    if not tool_name.isascii():
        raise ValueError(f"handoff 工具名必须为纯英文 ASCII，收到: {tool_name}")
    h = handoff(
        agent,
        tool_name_override=tool_name,
        tool_description_override=tool_description,
    )
    h.strict_json_schema = False
    return h


@function_tool(strict_mode=False)
def read_run_state(ctx: RunContextWrapper[RunState]) -> str:
    """读取当前多智能体共享实验白板（RunState）的精简摘要与产物路径指针（无大数组）。"""
    state = getattr(ctx, "context", None)
    if state is None:
        return json.dumps({"status": "no_context"}, ensure_ascii=False)
    return json.dumps(state.compact_summary(), ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def update_task_checklist(
    ctx: RunContextWrapper[RunState],
    steps: list[dict[str, str]],
) -> str:
    """更新面向用户的实时运行任务列表，每项包含 title 与 status（pending/in_progress/done/failed）。

    Args:
        steps: 有序步骤列表，例如 [{"title": "检索相关文献", "status": "done"}, {"title": "SymPy 推导方程", "status": "in_progress"}]。
    """
    state = getattr(ctx, "context", None)
    if state is None:
        return json.dumps({"status": "no_context"}, ensure_ascii=False)
    cleaned = state.set_task_steps(steps, manual=True)
    return json.dumps({"status": "ok", "count": len(cleaned), "steps": cleaned}, ensure_ascii=False)


@function_tool(strict_mode=False)
def save_formulation_to_state(
    ctx: RunContextWrapper[RunState],
    problem_spec_json: str,
    symbolic_derivation_json: Optional[str] = None,
) -> str:
    """将经核验的 ProblemSpec 与 SymbolicDerivation 写入共享 RunState 白板供下游专员直接读取。"""
    state = getattr(ctx, "context", None)
    if state is None:
        return json.dumps({"status": "error", "message": "缺少 RunState 上下文"}, ensure_ascii=False)
    try:
        raw_spec = json.loads(problem_spec_json)
        if isinstance(raw_spec, dict):
            raw_spec.setdefault("problem_id", "adhoc_problem")
            raw_spec.setdefault("title", "Dynamical Optimization Problem")
        spec = ProblemSpec.model_validate(raw_spec)
        state.problem_spec = spec
        if spec.literature_citations:
            state.literature_citations = list(dict.fromkeys(state.literature_citations + spec.literature_citations))
        if symbolic_derivation_json and symbolic_derivation_json.strip():
            raw_d = json.loads(symbolic_derivation_json)
            if isinstance(raw_d, dict):
                raw_d.setdefault("sympy_check_passed", False)
            state.symbolic_derivation = SymbolicDerivation.model_validate(raw_d)
        return json.dumps(
            {
                "status": "ok",
                "problem_id": spec.problem_id,
                "saved_symbolic": state.symbolic_derivation is not None,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"status": "error", "message": str(exc)}, ensure_ascii=False)


def make_guarded_sandbox_tool(hitl_policy: Optional[HitlPolicy] = None) -> FunctionTool:
    """创建挂载 ToolGuardrail（算力硬上限）与 HITL 审批钩子的 CUDA 沙盒执行工具，并自动同步 RunState。"""
    pol = hitl_policy or HitlPolicy()

    @function_tool(
        name_override="run_in_cuda_sandbox",
        strict_mode=False,
        tool_input_guardrails=[compute_budget_tool_guardrail],
        needs_approval=make_sdk_needs_approval_hook("run_in_cuda_sandbox", pol),
    )
    def _guarded_run_in_cuda_sandbox(
        ctx: RunContextWrapper[RunState],
        code: str,
        run_id: Optional[str] = None,
        timeout_seconds: float = 90.0,
    ) -> str:
        """将科学计算或绘图脚本提交到受限 CUDA 沙盒执行，自动把产物路径与紧凑指标同步至共享 RunState。

        Args:
            code: 仅在 `# [AGENT_EDIT_ZONE]` 改编后的完整 Python 代码。
            run_id: 可选沙盒目录 ID；留空则复用当前 RunState.run_id 或自动生成。
            timeout_seconds: 单次超时上限（秒，硬上限 300s；超过 120s 或重训练参数将触发人工审批）。
        """
        state = getattr(ctx, "context", None)
        target_run_id = run_id or (state.run_id if state is not None else None)
        safe_timeout = max(2.0, min(300.0, float(timeout_seconds)))
        sandbox = get_default_sandbox()
        result = sandbox.execute(code, run_id=target_run_id, timeout_seconds=safe_timeout)

        # 将文件指针与精简指标写回共享白板（大数组不进 LLM 上下文）
        if state is not None:
            state.run_id = result.run_id
            state.artifacts_dir = result.artifacts_dir
            state.latest_code = code
            state.latest_stderr = result.stderr_tail
            if result.metrics is not None:
                state.latest_metrics = result.metrics
            if result.figure_files:
                merged = list(dict.fromkeys(state.figure_paths + result.figure_files))
                state.figure_paths = merged

        return json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)

    return _guarded_run_in_cuda_sandbox


def make_delete_literature_tool(hitl_policy: Optional[HitlPolicy] = None) -> FunctionTool:
    """创建受 HITL 强制人工审批保护的删除本地文献库条目工具。"""
    pol = hitl_policy or HitlPolicy()

    @function_tool(
        name_override="delete_indexed_literature",
        strict_mode=False,
        needs_approval=make_sdk_needs_approval_hook("delete_indexed_literature", pol),
    )
    def _delete_indexed_literature(cite_key: str) -> str:
        """从本地科研文献知识库删除指定 cite_key 的文献与全部切块（破坏性操作，必经人工审批）。

        Args:
            cite_key: 待删除文献的唯一引用键。
        """
        kb = get_default_knowledge_base()
        deleted = kb.store.delete_document(cite_key.strip())
        return json.dumps(
            {"deleted": deleted, "cite_key": cite_key.strip()},
            ensure_ascii=False,
        )

    return _delete_indexed_literature


ExecutionMode = Literal["standard", "plan", "goal"]

TargetAgentName = Literal[
    "auto",
    "Coordinator",
    "Formulator",
    "Solver",
    "Coder",
    "Debugger",
    "Analyst",
    "Illustrator",
    "PaperWriter",
    "Reviewer",
]

_TARGET_AGENT_ALIASES: dict[str, TargetAgentName] = {
    "auto": "auto",
    "自动": "auto",
    "默认": "auto",
    "coordinator": "Coordinator",
    "coord": "Coordinator",
    "总控": "Coordinator",
    "formulator": "Formulator",
    "建模": "Formulator",
    "推导": "Formulator",
    "solver": "Solver",
    "求解": "Solver",
    "coder": "Coder",
    "code": "Coder",
    "coding": "Coder",
    "engineer": "Coder",
    "编程": "Coder",
    "写代码": "Coder",
    "代码": "Coder",
    "代码专员": "Coder",
    "编程专员": "Coder",
    "科研编程": "Coder",
    "debugger": "Debugger",
    "排障": "Debugger",
    "analyst": "Analyst",
    "分析": "Analyst",
    "illustrator": "Illustrator",
    "绘图": "Illustrator",
    "画图": "Illustrator",
    "paperwriter": "PaperWriter",
    "paper_writer": "PaperWriter",
    "paper-writer": "PaperWriter",
    "paper": "PaperWriter",
    "论文": "PaperWriter",
    "写作": "PaperWriter",
    "reviewer": "Reviewer",
    "review": "Reviewer",
    "referee": "Reviewer",
    "审查": "Reviewer",
    "审查员": "Reviewer",
    "审稿": "Reviewer",
    "审稿人": "Reviewer",
    "内审": "Reviewer",
    "外审": "Reviewer",
}


def normalize_target_agent(raw: Any) -> TargetAgentName:
    """规范化用户指定的起始执行专员（默认 auto，由 Coordinator 自动调度）。"""
    cleaned = str(raw or "auto").strip()
    if not cleaned:
        return "auto"
    key = cleaned.lower().replace(" ", "")
    return _TARGET_AGENT_ALIASES.get(key, "auto")

KNOWN_RESEARCH_MCP_ALIASES: dict[str, str] = {
    "arxiv": "arxiv_research",
    "arxiv_research": "arxiv_research",
    "lacuna": "lacuna_research",
    "lacuna_research": "lacuna_research",
    "elsevier": "elsevier_research",
    "sciencedirect": "elsevier_research",
    "scopus": "elsevier_research",
    "elsevier_research": "elsevier_research",
    "academic": "academic_mcp",
    "academic-mcp": "academic_mcp",
    "academic_mcp": "academic_mcp",
    "academic_research": "academic_mcp",
}

MCP_DISPLAY_LABELS: dict[str, str] = {
    "arxiv_research": "arXiv MCP",
    "lacuna_research": "Lacuna MCP",
    "elsevier_research": "Elsevier ScienceDirect",
    "academic_mcp": "Academic MCP",
}

ELSEVIER_LITERATURE_TOOLS: frozenset[str] = frozenset(
    {
        "search_elsevier_literature",
        "fetch_and_ingest_elsevier_article",
    }
)

# 未勾选外部检索源时，剥离外部学术论文检索/下载工具，确保文献检索严格仅走本地数据库
LOCAL_ONLY_BLOCKED_LITERATURE_TOOLS: frozenset[str] = frozenset(
    {
        "search_academic_papers",
        "download_and_ingest_arxiv",
        "search_elsevier_literature",
        "fetch_and_ingest_elsevier_article",
    }
)

# 计划模式（Plan Mode）下严格屏蔽一切落盘修改、编译与重算力执行工具，保证先规划确认、绝不误改文件
PLAN_MODE_BLOCKED_TOOLS: frozenset[str] = frozenset(
    {
        "edit_workspace_file",
        "clone_code_recipe_to_workspace",
        "register_local_code_recipe",
        "run_workspace_command",
        "start_background_job",
        "cancel_background_job",
        "run_in_cuda_sandbox",
        "run_python_analysis",
        "delete_indexed_literature",
        "fetch_and_ingest_elsevier_article",
        "download_and_ingest_arxiv",
        "init_latex_project",
        "write_tex_section",
        "compile_latex_pdf",
        "package_arxiv_submission",
        "run_diagram_script",
        "plot_control_trajectories",
        "save_review_report",
        "delegate_to_external_agent",
        "call_solver",
        "call_analyst",
    }
)


def normalize_enabled_mcps(raw: Any) -> list[str]:
    """将用户勾选的外部 MCP 列表规范化并去重（如 arxiv -> arxiv_research, lacuna -> lacuna_research）。"""
    if not raw:
        return []
    if isinstance(raw, str):
        items = [s.strip() for s in raw.split(",") if s.strip()]
    elif isinstance(raw, (list, tuple, set)):
        items = [str(x).strip() for x in raw if str(x).strip()]
    else:
        return []
    out: list[str] = []
    for it in items:
        canonical = KNOWN_RESEARCH_MCP_ALIASES.get(it.lower(), it)
        if canonical not in out:
            out.append(canonical)
    return out


def normalize_execution_mode(raw: Any) -> ExecutionMode:
    """规范化执行模式：standard / plan / goal。"""
    val = str(raw or "standard").strip().lower()
    if val in ("plan", "planning", "计划", "计划模式"):
        return "plan"
    if val in ("goal", "autonomous", "目标", "目标模式"):
        return "goal"
    return "standard"


def filter_agent_tools(
    tools: list[Any],
    *,
    local_literature_only: bool = False,
    execution_mode: ExecutionMode = "standard",
    enabled_mcps: Optional[list[str]] = None,
) -> list[Any]:
    """按检索范围与执行模式对 Agent 工具列表做确定性过滤（零副作用、100% 硬隔离）。"""
    blocked: set[str] = set()
    if local_literature_only:
        blocked.update(LOCAL_ONLY_BLOCKED_LITERATURE_TOOLS)
    elif enabled_mcps is not None:
        norm = set(normalize_enabled_mcps(enabled_mcps))
        if "elsevier_research" not in norm:
            blocked.update(ELSEVIER_LITERATURE_TOOLS)
    if execution_mode == "plan":
        blocked.update(PLAN_MODE_BLOCKED_TOOLS)
    if not blocked:
        return list(tools)
    return [t for t in tools if str(getattr(t, "name", "") or "") not in blocked]


def render_runtime_mode_block(state: Optional[RunState]) -> str:
    """根据当前 RunState 的外部检索开关与执行模式（plan / goal）生成紧凑动态运行时约束块。"""
    if state is None:
        return ""
    blocks: list[str] = []

    enabled_mcps = normalize_enabled_mcps(getattr(state, "enabled_mcps", []))
    scope_controlled = bool(getattr(state, "retrieval_scope_controlled", False))
    if scope_controlled or enabled_mcps:
        if enabled_mcps:
            labels = " + ".join(MCP_DISPLAY_LABELS.get(m, m) for m in enabled_mcps)
            extra_notes: list[str] = []
            if "elsevier_research" in enabled_mcps:
                extra_notes.append(
                    "- 已开启 Elsevier ScienceDirect 校园网官方接口：请优先使用 `search_elsevier_literature` 按期刊/年份精准检索，并用 `fetch_and_ingest_elsevier_article` 拉取最相关 1~3 篇全文 XML 自动写入本地文献库（严禁批量扫库）。"
                )
            if "academic_mcp" in enabled_mcps:
                extra_notes.append(
                    "- 已开启 Academic MCP 多源聚合服务：可调用 `academic_paper_search` 跨 CrossRef / Semantic Scholar / arXiv / PubMed / Springer / IEEE / ScienceDirect / Scopus / Google Scholar 等 18 源并行查文献，调用 `academic_paper_read` 读取正文或 `academic_paper_download(ingest_to_rag=True)` 下载 PDF 并沉淀到本地文献库。"
                )
            extra_block = ("\n" + "\n".join(extra_notes)) if extra_notes else ""
            blocks.append(
                f"【外部科研检索已开启：{labels}】\n"
                f"文献检索阶段请先查本地科研文献库，同时主动结合已开启的 {labels} 外部检索源补充最新相关论文与知识图谱线索。{extra_block}"
            )
        else:
            blocks.append(
                "【检索范围限定：仅本地科研文献库】\n"
                "用户未开启 Academic MCP / Elsevier / arXiv / Lacuna 外部检索。文献检索阶段请仅使用本地数据库（`search_research_literature` / `list_indexed_literature`），"
                "切勿主动触发外部 Academic MCP、Elsevier、arXiv、Lacuna 或在线学术检索；若本地库缺少所需文献，请直接如实说明并提示用户可在输入框左下角「+」菜单勾选开启对应外部检索源。"
            )

    mode = normalize_execution_mode(getattr(state, "execution_mode", "standard"))
    if mode == "plan":
        blocks.append(
            "【当前模式：计划模式（Plan Mode · 只读规划）】\n"
            "本轮仅负责调研现状与制定可执行方案，严禁直接修改文件、运行写命令或启动耗时仿真/论文编译：\n"
            "1. 先使用只读工具摸清代码、文献与约束；\n"
            "2. 调用 `update_task_checklist` 列出清晰的有序实施步骤；\n"
            "3. 输出结构化《执行计划》（目标与假设、分步方案、涉及文件、确定性验收标准与风险点）；\n"
            "4. 结尾用 `ask_user_options` 或清晰提示请用户确认或微调方案，并说明确认后取消计划模式即可开始落地执行。"
        )
    elif mode == "goal":
        blocks.append(
            "【当前模式：目标模式（Goal Mode · 闭环达成）】\n"
            "请以「最终目标彻底达成并通过确定性验收」为唯一收尾标准，切忌半途停止或只给思路框架：\n"
            "1. 立即将最终目标拆解为可验收里程碑，并用 `update_task_checklist` 全程跟踪状态；\n"
            "2. 持续推进直到全部交付物（代码、数据、图表、框架图或 LaTeX 论文）真实落盘；遇报错或校验不通过时主动定位根因并反复自修；\n"
            "3. 宣称完成前务必执行对应确定性验证（物理校验、单测、引文配额/PDF 审计或框架图审计），确认全绿后再输出完整交付清单与文件路径。"
        )

    return "\n\n".join(blocks)
