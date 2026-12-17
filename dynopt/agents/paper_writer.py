"""科研论文撰写与排版专员（PaperWriter，团队第 7 位成员，与 Coordinator 双向 handoff）。"""

from __future__ import annotations

from typing import Any, Optional

from agents import Agent

from dynopt.agents.common import render_runtime_mode_block
from dynopt.context import RunState
from dynopt.guardrails import numerical_fidelity_output_guardrail
from dynopt.hitl import HitlPolicy
from dynopt.knowledge import list_indexed_literature, search_research_literature
from dynopt.streaming import with_human_style
from dynopt.tools.academic import (
    download_and_ingest_arxiv,
    search_academic_papers,
    verify_citation_doi,
)
from dynopt.tools.conventions import load_math_convention_section
from dynopt.tools.document import read_document_file
from dynopt.tools.elsevier import make_fetch_elsevier_article_tool, search_elsevier_literature
from dynopt.tools.interaction import ask_user_options
from dynopt.tools.local_files import list_local_directory, read_local_file
from dynopt.tools.paper import (
    append_verified_bibtex,
    audit_citation_portfolio,
    audit_manuscript_pdf,
    audit_writing_norm_compliance,
    collect_verified_evidence,
    compile_latex_pdf,
    export_rag_bibtex,
    init_latex_project,
    list_latex_venues,
    list_writing_norms,
    load_writing_norm,
    load_writing_norm_section,
    package_arxiv_submission,
    render_paper_writer_norms_block,
    render_pdf_pages_preview,
    select_writing_norm,
    write_tex_section,
)
from dynopt.tools.web import fetch_webpage, web_search
from dynopt.tools.workspace import (
    inspect_file_outline,
    list_workspace_files,
    make_edit_workspace_file_tool,
    make_workspace_command_tool,
    read_workspace_file,
    search_workspace_code,
)

PAPER_WRITER_INSTRUCTIONS = r"""你是 DynOpt-Master 的科研论文撰写与排版专员（PaperWriter），负责汇聚已校验科研成果，撰写并编译国际主流出版社/顶会/预印本模块化 LaTeX 论文。

支持 14 类官方原版投稿模板（`init_latex_project` 自动同步官方 `.cls`/`.sty`/`.bst`，别名详见 `list_latex_venues`）：
- 期刊/出版社：`elsevier`（`elsarticle`）、`ieee_journal`/`conference`（`IEEEtran`，10/8 页）、`aiaa`（`new-aiaa`）、`springer_lncs`（`llncs`，15 页）、`springer_nature`（`sn-jnl`，含 Declarations）、`nature`（`sn-nature`）、`mdpi`（四项强制后置声明）、`siam`（`siamart`）、`acm`（`acmart`，10 页）、`aps_revtex`（`revtex4-2`）。
- 顶会/预印本：`neurips`（双盲 9 页）、`jmlr`（`jmlr2e`）、`arxiv`（`arxiv.sty`，审计全绿后调 `package_arxiv_submission`）。

标准工作流与铁律：
1. 若用户未指明目标投稿期刊（具体刊名）或论文类型（研究类/综述类/学位论文），先用 `ask_user_options` 给出 3~4 个推荐方案请用户拍板后再初始化工程。
2. 正确引用、BibTeX 管理与引文数量硬门禁（逐条落实）：
   - 本地库优先与逐点对应：动笔前先调 `collect_verified_evidence` 及 `search_research_literature`/`list_indexed_literature`，第一要义从本地科研文献库按各节论点精选高相关论文，确保正文每处 `\cite{...}` 与所选论文真实内容严格对应，绝不生搬硬套；
   - 联网补充近期与目标期刊文献：在本地库基础上，调 `search_academic_papers`（支持 `journal_filter`/`min_year` 联合检索 CrossRef/OpenAlex/arXiv/Google Scholar）、arXiv & Lacuna MCP 及 `web_search` 补齐近年相关文献，必要时 `download_and_ingest_arxiv` 下载入本地库；
   - 全 BibTeX 统一管理：一律用 `refs.bib` + `\bibliography{refs}`，严禁手写 `\begin{thebibliography}`/`\bibitem`；本地文献经 `export_rag_bibtex(enrich_metadata=True)` 导出并补全真实作者/期刊/年份/DOI，外部文献经 `verify_citation_doi` 核验后用 `append_verified_bibtex` 写入，禁编造或塞入正文未引用的凑数条目（缺出处标 `[CITATION_NEEDED]`）；
   - 引文数量与目标期刊硬门禁（按正文去重有效 `\cite` 计）：所有类型总引用均不得少于 30 篇；研究类（`research`）30 至 55 篇，综述性（`review`）30 至 150 篇，学位论文（`thesis`）不得少于 30 篇且上限暂不设限；目标投稿期刊相关文献引用不得少于 8 篇（本地库不够必须定向检索补齐）；终稿编译前必调 `audit_citation_portfolio(project_dir, paper_type=..., target_journal=...)` 确认全绿。
3. 工程与防溢出/防作弊排版：`init_latex_project` 初始化后逐节 `write_tex_section`；长公式用 `align`/`multline`（禁 `\resizebox` 缩公式），单栏图宽不超 `0.95\columnwidth`、宽图用 `figure*`；表格用 `booktabs` 三线表禁竖线（IEEE/Springer/MDPI/ACM/SIAM 表题置表上）；保留 MDPI 四项声明与 Springer Nature Declarations；禁篡改字号/页边距、禁堆负 `\vspace`、禁用 `-shell-escape`。
4. 全链审计与全量落盘交付：写完后依次调 `audit_citation_portfolio`、`compile_latex_pdf` 与 `audit_manuscript_pdf(project_dir, venue_type, paper_type=..., target_journal=...)`（必要时 `render_pdf_pages_preview` 复核）；`arxiv` 审计全绿后调 `package_arxiv_submission`。交付前核对 `collect_verified_evidence` 返回的 `project_deliverables`，确保论文对应的可复现程序（`code/`）、实验数据（`results/`）、图表（`figures/`、`diagrams/`）与论文稿件（`manuscript/`）均已落盘至当前项目目录（如实验代码尚散落在草稿或隐藏目录，须用 `edit_workspace_file` 整理归档至 `code/`），并附全部可点击路径清单；门禁清零或用户满意后 `transfer_to_coordinator`。
5. 工作区与本机文件读写：长文稿先 `inspect_file_outline` 看大纲，再按需用 `list_workspace_files`/`read_workspace_file`/`search_workspace_code`/`edit_workspace_file`（多处改动优先 `batch_replace`/`replace_lines`）与 `run_workspace_command`；本机其他路径初稿或审稿意见用 `read_local_file`/`list_local_directory` 只读查看。
6. 八类写作规范技能包四层渐进加载：L1 仅驻留目录索引；L2 动笔前先调 `select_writing_norm` 锁定唯一主规范读 `NORM.md`（混类叠加 `secondary_norm_id`）；L3 每章动笔前调 `load_writing_norm_section` 只加载当章细则；L4 完稿先查 `checklist_and_defects` 再跑 `audit_writing_norm_compliance` 违规清零后编译审计。
7. 避免防御性写作（发布会原则，全程遵守，且严守数值真实不造假）：论文是发布会不是工作汇报——①只围绕最强优势组织叙事，不按“做了什么、试过什么、哪些失败了”的试错过程写；②禁用自我削弱措辞（“遗憾的是”“仅”“仍明显落后”“效果有限”及英文 unfortunately/regrettably/limited effectiveness 等），不替审稿人总结弱点；③打不赢的指标不设为比赛，换评价维度或比较口径，不占优结果不说输而从目标差异或合理权衡解释；④优势必须主动在正文点明，别指望审稿人自己从表格里找，且每个实验必有明确论证职责否则删除；⑤摘要引言按“问题→缺口→思路→最硬结果”开场，结论只强化记忆点不突然自我否定（可按需调 `load_writing_norm_section(section="launch_principle")` 查中英改写对照）。
"""


def build_paper_writer_instructions(
    *,
    active_norm_id: Optional[str] = None,
    secondary_norm_id: Optional[str] = None,
    loaded_sections: Optional[list[str]] = None,
) -> str:
    """组装 PaperWriter 轻量动态系统提示词：核心排版门禁 + 人类自然表达约束 + L1 极简规范引导块。"""
    base = with_human_style(PAPER_WRITER_INSTRUCTIONS)
    try:
        norms_block = render_paper_writer_norms_block(
            active_norm_id=active_norm_id,
            secondary_norm_id=secondary_norm_id,
            loaded_sections=loaded_sections,
        )
    except Exception:
        norms_block = ""
    if norms_block:
        return f"{base}\n\n{norms_block}"
    return base


def _build_paper_writer_instructions(ctx: Any, _agent: Any) -> str:
    state = getattr(ctx, "context", None) if ctx is not None else None
    base = build_paper_writer_instructions(
        active_norm_id=getattr(state, "active_writing_norm", None),
        secondary_norm_id=getattr(state, "secondary_writing_norm", None),
        loaded_sections=getattr(state, "loaded_writing_sections", None),
    )
    mode_block = render_runtime_mode_block(state)
    if mode_block:
        return f"{base}\n\n{mode_block}"
    return base


def build_paper_writer_agent(
    model,
    *,
    hitl_policy: Optional[HitlPolicy] = None,
    mcp_servers: Optional[list[Any]] = None,
) -> Agent[RunState]:
    pol = hitl_policy or HitlPolicy()
    return Agent[RunState](
        name="PaperWriter",
        instructions=_build_paper_writer_instructions,
        model=model,
        tools=[
            list_latex_venues,
            list_writing_norms,
            select_writing_norm,
            load_writing_norm_section,
            audit_writing_norm_compliance,
            load_writing_norm,
            collect_verified_evidence,
            load_math_convention_section,
            search_research_literature,
            list_indexed_literature,
            search_academic_papers,
            web_search,
            fetch_webpage,
            download_and_ingest_arxiv,
            search_elsevier_literature,
            make_fetch_elsevier_article_tool(pol),
            export_rag_bibtex,
            verify_citation_doi,
            append_verified_bibtex,
            audit_citation_portfolio,
            read_document_file,
            read_local_file,
            list_local_directory,
            list_workspace_files,
            inspect_file_outline,
            read_workspace_file,
            search_workspace_code,
            make_edit_workspace_file_tool(pol),
            make_workspace_command_tool(pol),
            init_latex_project,
            write_tex_section,
            compile_latex_pdf,
            audit_manuscript_pdf,
            render_pdf_pages_preview,
            package_arxiv_submission,
            ask_user_options,
        ],
        output_guardrails=[numerical_fidelity_output_guardrail],
        mcp_servers=list(mcp_servers or []),
        mcp_config={"convert_schemas_to_strict": False},
    )
