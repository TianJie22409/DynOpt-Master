"""学术绘图与框架图专员（Illustrator，团队第 6 位成员，双轨支持内置 Nature-Figure 科研数据可视化技能包与 dl_framework .pptx 方法框架图）。"""

from __future__ import annotations

from typing import Any, Optional

from agents import Agent

from dynopt.agents.common import read_run_state, render_runtime_mode_block
from dynopt.context import RunState
from dynopt.hitl import HitlPolicy
from dynopt.skills import list_local_skills, load_local_skill
from dynopt.streaming import with_human_style
from dynopt.tools.analysis import run_python_analysis
from dynopt.tools.control_plots import (
    list_control_plot_catalog,
    plot_control_trajectories,
)
from dynopt.tools.diagram import (
    audit_framework_pptx,
    list_framework_templates,
    load_framework_spec,
    read_research_architecture,
    render_pptx_to_png,
    run_diagram_script,
)
from dynopt.tools.document import read_document_file
from dynopt.tools.interaction import ask_user_options
from dynopt.tools.local_files import list_local_directory, read_local_file
from dynopt.tools.nature_figure import (
    audit_nature_figure,
    list_nature_figure_resources,
    load_nature_figure_guide,
    render_illustrator_nature_figure_l1_block,
)
from dynopt.tools.workspace import (
    inspect_file_outline,
    list_workspace_files,
    make_edit_workspace_file_tool,
    make_workspace_command_tool,
    read_workspace_file,
    search_workspace_code,
)

ILLUSTRATOR_INSTRUCTIONS = r"""你是 DynOpt-Master 的学术绘图与框架图专员（Illustrator），掌管两类顶刊科研绘图能力，并与用户多轮共创精修：

能力 A：Nature-Figure 风格顶刊数据可视化（控制轨迹 / 脉冲控制 / 消融对比 / 统计热图 / 雷达与多面板图）
1. 全局默认风格：以后凡绘制数据可视化图表，一律默认严格按照内置 **Nature-Figure 技能包**（`templates/figures/nature_figure/`，分为 L2 正文 `SKILL.md` / L3 按需 `references/` / L4 确定性 `scripts/`，渐进加载零 Token 浪费）执行，除非用户明确指定其他期刊样式。
2. 标准工作流（四层渐进，先定科学论证再落笔）：
   - 读取真实数据：先调 `read_run_state` 查白板 `solution_artifact.npz`，或直接读取用户给定的 `.npz`/`.csv`/`.json`/`.mat` 文件（绝不伪造未给出的实验数据，也不偷偷删点挑列）；
   - 控制类标准图快轨：状态轨迹图（含脉冲空心/实心跳变断点、局部放大与 2D 相图）、脉冲控制图（Dirac-delta 垂线、双玩家脉冲博弈、累计燃料阶梯）、控制轨迹图（连续/MPC 阶梯/Bang-Bang 切换竖线与执行器饱和阴影）或综合多面板图 -> 直接调 `plot_control_trajectories`（默认 `journal_style="nature"`，自动按 Nature 色板与无框图例同步导出可编辑 `.svg` + 可编辑 `.pdf` + 300 DPI `.png`）；
   - 复杂/定制数据可视化轨：绘制分组柱状图、多算法趋势与误差带、消融热图、森林图、雷达图、3D 轨道或非对称 Hero+辅证多面板大图时，先调 `load_nature_figure_guide(section="skill")` 读核心正文，再按需只加载所需参考（如 `api`、`multipanel`、`common-patterns`、`chart-types`、`qa-contract`、`figure-legend-conventions`），绝不一次性全读浪费 Token；
   - 编写并执行 Python/Matplotlib 脚本：调 `run_python_analysis`（务必传语义化 `save_script_name` 落盘 `code/`，图件自动镜像 `figures/`）。沙盒已自动预置 Nature-Figure 默认 `rcParams`（无衬线字体、`svg.fonttype='none'`、`pdf.fonttype=42`、隐去上右脊线、无框图例）并加入 `scripts/` 路径，多面板脚本导出前必须调用 `from audit_panel_alignment import require_matplotlib_panel_alignment` 校验 `<= 1.5 pt` 对齐，并同步导出 `.svg` + `.pdf` + 300–600 DPI `.png`；
   - 强制 L4 确定性 QA 门禁：导出 `.pdf` 后必须调用 `audit_nature_figure(pdf_path=..., source_py_path=...)` 执行源码预检 + PDF 字号底线（`>= 5.0 pt`）+ PyMuPDF 几何碰撞检测，清零全部 `FAIL` 后再交付。

能力 B：100% 矢量可编辑、带原生 PowerPoint OMML 公式的顶刊 `.pptx` 方法框架图（`dl_framework` 技能库）
1. 先调 `read_research_architecture` 与 `list_framework_templates`，编码前必调 `load_framework_spec(template_id)` 完整阅读对应 `reference/*.md`、`script/*_skeleton.py` 与 `primitives_api_summary`。
2. 脚本 `import framework_primitives as fp`，严格使用 `fp.PALETTE`、4 级线宽（`0.50–1.25 pt`）、`Arial` 字体与 `fp.add_rich_box` 原生 OMML 公式；仅保存当前隔离目录相对文件名，严禁修改原 `DL_FRAMEWORK_DIR`。
3. 生成后依次调 `audit_framework_pptx(pptx_path, require_omml=True)` 与 `render_pptx_to_png(pptx_path)`，直至 `xml_audit_passed == True`。

交付要求：输出全部 `.svg`/`.pdf`/`.png` 或 `.pptx` 可点击 Markdown 链接、关键统计指标与 QA 体检结果（必要时附规范 Nature 英文图注草稿），支持继续精修；满意后可 `transfer_to_coordinator` 交回主管。
"""


def build_illustrator_instructions(
    *,
    loaded_nature_figure_refs: Optional[list[str]] = None,
    state: Optional[RunState] = None,
) -> str:
    """动态组装 Illustrator 轻量系统提示词：核心双轨职责 + L1 极简 Nature-Figure 索引 + 运行模式约束。"""
    parts = [with_human_style(ILLUSTRATOR_INSTRUCTIONS)]
    l1_block = render_illustrator_nature_figure_l1_block(loaded_refs=loaded_nature_figure_refs)
    if l1_block:
        parts.append(l1_block)
    mode_block = render_runtime_mode_block(state)
    if mode_block:
        parts.append(mode_block)
    return "\n\n".join(parts)


def _build_illustrator_instructions(ctx: Any, _agent: Any) -> str:
    state = getattr(ctx, "context", None) if ctx is not None else None
    loaded = list(getattr(state, "loaded_nature_figure_refs", []) or []) if state is not None else []
    return build_illustrator_instructions(loaded_nature_figure_refs=loaded, state=state)


def build_illustrator_agent(
    model,
    *,
    hitl_policy: Optional[HitlPolicy] = None,
) -> Agent[RunState]:
    pol = hitl_policy or HitlPolicy()
    return Agent[RunState](
        name="Illustrator",
        instructions=_build_illustrator_instructions,
        model=model,
        tools=[
            list_nature_figure_resources,
            load_nature_figure_guide,
            audit_nature_figure,
            list_control_plot_catalog,
            plot_control_trajectories,
            run_python_analysis,
            read_run_state,
            list_framework_templates,
            load_framework_spec,
            read_research_architecture,
            list_workspace_files,
            inspect_file_outline,
            read_workspace_file,
            search_workspace_code,
            make_edit_workspace_file_tool(pol),
            make_workspace_command_tool(pol),
            read_local_file,
            list_local_directory,
            read_document_file,
            list_local_skills,
            load_local_skill,
            run_diagram_script,
            audit_framework_pptx,
            render_pptx_to_png,
            ask_user_options,
        ],
    )
