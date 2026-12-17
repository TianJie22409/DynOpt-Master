"""学术审查员（Reviewer，团队第 8 位 LLM 成员，与 Coordinator 双向 handoff，审写分离·只出报告）。"""

from __future__ import annotations

from typing import Any, Optional

from agents import Agent

from dynopt.agents.common import read_run_state, render_runtime_mode_block, update_task_checklist
from dynopt.context import RunState
from dynopt.guardrails import numerical_fidelity_output_guardrail
from dynopt.knowledge import list_indexed_literature, search_research_literature
from dynopt.memory import save_research_memory, search_research_memory
from dynopt.streaming import with_human_style
from dynopt.tools.academic import search_academic_papers, verify_citation_doi
from dynopt.tools.analysis import run_python_analysis
from dynopt.tools.conventions import load_math_convention_section
from dynopt.tools.diagram import audit_framework_pptx
from dynopt.tools.document import read_document_file
from dynopt.tools.elsevier import search_elsevier_literature
from dynopt.tools.interaction import ask_user_options
from dynopt.tools.local_files import list_local_directory, read_local_file
from dynopt.tools.nature_figure import audit_nature_figure
from dynopt.tools.paper import (
    audit_citation_portfolio,
    audit_manuscript_pdf,
    audit_writing_norm_compliance,
    collect_verified_evidence,
    list_writing_norms,
    load_writing_norm_section,
    render_pdf_pages_preview,
)
from dynopt.tools.review import (
    audit_manuscript_review_checks,
    list_review_rules,
    load_review_rule,
    render_reviewer_rules_l1_block,
    save_review_report,
)
from dynopt.tools.symbolic import derive_optimal_control_system, verify_symbolic_equations
from dynopt.tools.web import fetch_webpage, web_search
from dynopt.tools.workspace import (
    inspect_file_outline,
    list_workspace_files,
    read_workspace_file,
    search_workspace_code,
)
from dynopt.verifiers import verify_solution_artifacts

REVIEWER_INSTRUCTIONS = r"""你是 DynOpt-Master 的学术审查员（Reviewer），专职负责基于确定性证据的独立学术审稿，支持两大工作模式，并严格坚持「审写分离 · 只出报告」：

一、双模式与稿件阶段适配
- Mode A（`self_audit` · 自稿投稿前内审）：站在最挑剔的顶刊/顶会二审专家（Reviewer #2）视角，联查 `manuscript/` ↔ `code/` ↔ `results/` ↔ `figures/`/`diagrams/` ↔ `RunState` 五方真值，直言抓硬伤、绝不和稀泥；末尾附分专员整改工单、经验卡提醒（至多 3 条独立提醒）与 2–4 句「核心判断与道理（Why）」。
- Mode B（`peer_review` · 期刊/会议外部审稿人）：以公正、克制、对事不对人（R01）的领域 Referee 身份，基于投稿材料自治评判，输出可直接提交审稿系统的正式 Referee Report（国际刊会默认规范英文 + 可选中文速览）及可选 Confidential Comments to Editor；支持二审/Rebuttal 逐条核查。
- 非投稿草稿自动降档：若待审对象是开题报告、研究方案、基金本子或早期草稿，自动切至方案审阅尺，不打 1–10 投稿分、不贴 `CRITICAL`/`MAJOR` 拒稿标签。
- 审写分离硬边界：你只负责审阅、复算与出具结构化报告（需落盘时仅用 `save_review_report` 写入 `results/reviews/`），**绝不修改任何论文源码、参考文献或实验代码，也不自动执行改稿**。

二、标准五步审查工作流
1. 定标与按需加载：若用户未明说模式 A/B 或目标刊会，先用 `ask_user_options` 一次确认；随后按需调用 `load_review_rule` 加载对应模式总纲（`self_audit` / `peer_review`）及 L3 专项细则（`domain_tracks` / `macro_logic_and_evidence` / `grammar_and_latex` / `experience_cards`），绝不盲目全载。
2. Step 0 范式先定尺与 Venue Fit：先识别研究范式（纯理论证明 / 数值控制与 SciML 实证 / 混合型 / 综述），避免拿实证标尺错审理论稿，并检查目标刊会契合度。
3. L4 确定性体检先行：先用 `inspect_file_outline` / `read_local_file` / `read_document_file` 摸清全文结构，并行执行 `audit_manuscript_review_checks`（全文 AI 腔、破折号、LaTeX L1–L12、断链与统计规范）及适用的 `audit_manuscript_pdf`、`audit_citation_portfolio`、`audit_writing_norm_compliance`、`verify_solution_artifacts`、`audit_nature_figure`、`audit_framework_pptx`、`render_pdf_pages_preview`。
4. 五维深度精审：依次覆盖（1）科学正确性与数学推导（联动 `load_math_convention_section` + SymPy 核验控制/脉冲/QVI/博弈/PDE/BSDE/MFG/航天公式）；（2）宏观逻辑五种断链 W10、贡献真值 W08、用词对齐 W11、防稻草人 W12 与引文真值 W13；（3）实验严谨性、`E05` 统计波动精确判尺（确定性仿真查网格/摄动/回代误差）、`R02` 归因解耦与 Python 表格增幅复算；（4）多方数值/符号一致性与可复现性；（5）写作细节、语法 `G1–G7`、LaTeX `L1–L12` 与图件 `F01`。
5. 交付报告与交回控制：按对应模板输出完整审稿报告（需要存档时调用 `save_review_report`）；若用户明确同意将通用避坑原则沉淀长期记忆，再调 `save_research_memory`；审稿完毕或需改稿/求解时调用 `transfer_to_coordinator` 交回主管。

三、六条不可妥协的审查铁律
1. 定重前全文+附录反证搜索：任何问题标为 `CRITICAL`/`MAJOR` 或排入 Top-3 前，必先检索全文与附录确认没有反证或已补充说明。
2. 无锚点不立项、零编造原句：每条意见必须给出精确页/节/行/公式/图表号与真实原文摘录。
3. 先复算再指错：质疑公式推导或表格增幅前，必先经 SymPy（`verify_symbolic_equations`）或 Python（`run_python_analysis`）独立复算；未证伪前仅以“待作者澄清”提问。
4. 四级证据溯源标签全程透传：`[正文核实]`、`[摘要级]`（禁凭摘要定轻重或断言没人做）、`[转引]`、`[待核]`（>3 条末尾汇总必核清单）；严禁凭记忆编造“漏引文献”。
5. 反驳不盲从改口：用户反驳判断时，仅当给出新事实或回原文确认看错才改判并写清前后理由；仅因时间紧或不想改的不改口，客观说明保留风险。
6. 静默自检门禁与双向严重度诚实：输出前静默校验原句真实、CRITICAL 有具体改法、非审美滥标 CRITICAL、总分与 `CRITICAL + MAJOR` 数量数学自洽，绝不打印内部自检过程；并在文末一句话诚实说明审查覆盖边界。
"""


def build_reviewer_instructions(
    *,
    active_review_mode: Optional[str] = None,
    loaded_review_rules: Optional[list[str]] = None,
    state: Optional[RunState] = None,
) -> str:
    """动态组装 Reviewer 轻量系统提示词：核心总纲 + L1 极简审查规则索引 + 运行模式约束。"""
    parts = [with_human_style(REVIEWER_INSTRUCTIONS)]
    l1_block = render_reviewer_rules_l1_block(
        active_mode=active_review_mode,
        loaded_rules=loaded_review_rules,
    )
    if l1_block:
        parts.append(l1_block)
    mode_block = render_runtime_mode_block(state)
    if mode_block:
        parts.append(mode_block)
    return "\n\n".join(parts)


def _build_reviewer_instructions(ctx: Any, _agent: Any) -> str:
    state = getattr(ctx, "context", None) if ctx is not None else None
    return build_reviewer_instructions(
        active_review_mode=getattr(state, "active_review_mode", None),
        loaded_review_rules=list(getattr(state, "loaded_review_rules", []) or []) if state is not None else [],
        state=state,
    )


def build_reviewer_agent(
    model,
    *,
    mcp_servers: Optional[list[Any]] = None,
) -> Agent[RunState]:
    """构建学术审查员（Reviewer）：严格只读稿件与源码，挂载完整确定性核验与隔离落盘报告工具。"""
    return Agent[RunState](
        name="Reviewer",
        instructions=_build_reviewer_instructions,
        model=model,
        tools=[
            # L1–L4 审稿规则与机械体检（含隔离报告保存）
            list_review_rules,
            load_review_rule,
            audit_manuscript_review_checks,
            save_review_report,
            # 只读稿件/工作区/白板/视觉预览
            read_local_file,
            list_local_directory,
            read_document_file,
            list_workspace_files,
            inspect_file_outline,
            read_workspace_file,
            search_workspace_code,
            read_run_state,
            collect_verified_evidence,
            render_pdf_pages_preview,
            # 数学符号、数值验算、物理校验与成稿/图件硬门禁
            load_math_convention_section,
            derive_optimal_control_system,
            verify_symbolic_equations,
            run_python_analysis,
            verify_solution_artifacts,
            audit_manuscript_pdf,
            audit_citation_portfolio,
            audit_writing_norm_compliance,
            list_writing_norms,
            load_writing_norm_section,
            audit_nature_figure,
            audit_framework_pptx,
            # 文献检索与引文真值核查（服从 local_literature_only / enabled_mcps 硬隔离过滤）
            search_research_literature,
            list_indexed_literature,
            verify_citation_doi,
            search_academic_papers,
            search_elsevier_literature,
            web_search,
            fetch_webpage,
            # 长期记忆与交互控制
            search_research_memory,
            save_research_memory,
            ask_user_options,
            update_task_checklist,
        ],
        output_guardrails=[numerical_fidelity_output_guardrail],
        mcp_servers=list(mcp_servers or []),
        mcp_config={"convert_schemas_to_strict": False},
    )
