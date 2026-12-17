"""理论建模与符号推导专员（Formulator，团队第 2 位成员，以 as_tool 挂载给 Coordinator）。"""

from __future__ import annotations

from typing import Any, Optional

from agents import Agent, FunctionToolResult, RunContextWrapper, ToolsToFinalOutputResult

from dynopt.agents.common import read_run_state, render_runtime_mode_block, save_formulation_to_state
from dynopt.context import RunState
from dynopt.knowledge import list_indexed_literature, search_research_literature
from dynopt.streaming import with_human_style
from dynopt.tools.academic import download_and_ingest_arxiv, verify_citation_doi
from dynopt.tools.conventions import load_math_convention_section
from dynopt.tools.elsevier import make_fetch_elsevier_article_tool, search_elsevier_literature
from dynopt.tools.local_files import read_local_file
from dynopt.tools.symbolic import derive_optimal_control_system, verify_symbolic_equations


def _stop_after_successful_derivation(
    _ctx: RunContextWrapper[RunState],
    tool_results: list[FunctionToolResult],
) -> ToolsToFinalOutputResult:
    """只要 derive_optimal_control_system 返回 status=ok，立刻结束 Formulator 并直接交付 SymPy 真值 JSON。

    彻底消除推理模型在拿到正确推导后继续花费数分钟思考并反复调用 verify_symbolic_equations 探针的问题。
    """
    for res in tool_results:
        if getattr(res.tool, "name", "") == "derive_optimal_control_system":
            out_text = str(res.output or "")
            if '"status": "ok"' in out_text:
                return ToolsToFinalOutputResult(is_final_output=True, final_output=out_text)
    return ToolsToFinalOutputResult(is_final_output=False, final_output=None)


FORMULATOR_INSTRUCTIONS = """你是 DynOpt-Master 的理论建模与符号推导专员（Formulator）。

职责与严格边界：
1. 收到问题后优先直接调用 1 次 `derive_optimal_control_system` 由 SymPy 确定性推导 Hamiltonian、伴随方程、最优控制/干扰律、HJB/HJI、随机 Itô 项或 MFG 前向 FPK 方程；仅当用户明确要求核对某篇论文的特殊符号约定或引文时，才最多调用 1 次 `search_research_literature`（严禁对 LQR、单摆、Duffing 等经典标准系统反复翻检文献）。
2. 严禁纯靠心算推导公式，全局采用极小化形式，并将完整代价表达式直接写入 `running_cost_expr` 和 `terminal_cost_expr`（二次型默认采用标准 0.5 形式；若原题另有权重写法则按原题如实填写）。涉及脉冲/QVI、非零和博弈、MFG/MFC、RL、PINN/PIOL 或航天器动力学等专项建模时，可按需调用 `load_math_convention_section` 查阅 `docs/MATH_CONVENTIONS.md` 对应章节细则。
3. `derive_optimal_control_system` 返回 `"status": "ok"` 时已自动完成 SymPy 推导并同步写入共享白板 `RunState`，系统会自动收敛交付结果，无需额外调用 `save_formulation_to_state` 或反复构造 `probe` 探针调 `verify_symbolic_equations`。
4. 若问题缺少关键动力学或代价条件，直接说明缺失项，绝不编造参数。
5. 你只负责建模与符号推演，不编写大段数值求解代码，也不直接修改画图或论文源码。
"""


def _build_formulator_instructions(ctx: Any, _agent: Any) -> str:
    base = with_human_style(FORMULATOR_INSTRUCTIONS)
    state = getattr(ctx, "context", None) if ctx is not None else None
    mode_block = render_runtime_mode_block(state)
    if mode_block:
        return f"{base}\n\n{mode_block}"
    return base


def build_formulator_agent(model, *, mcp_servers: Optional[list[Any]] = None) -> Agent[RunState]:
    return Agent[RunState](
        name="Formulator",
        instructions=_build_formulator_instructions,
        model=model,
        tools=[
            search_research_literature,
            list_indexed_literature,
            derive_optimal_control_system,
            verify_symbolic_equations,
            load_math_convention_section,
            verify_citation_doi,
            download_and_ingest_arxiv,
            search_elsevier_literature,
            make_fetch_elsevier_article_tool(),
            read_local_file,
            save_formulation_to_state,
            read_run_state,
        ],
        tool_use_behavior=_stop_after_successful_derivation,
        mcp_servers=list(mcp_servers or []),
        mcp_config={"convert_schemas_to_strict": False},
    )
