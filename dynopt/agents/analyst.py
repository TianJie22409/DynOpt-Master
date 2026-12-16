"""实验数据分析与科研报告专员（Analyst，团队第 5 位成员，以 as_tool 挂载给 Coordinator）。"""

from __future__ import annotations

from typing import Optional

from agents import Agent

from dynopt.agents.common import make_guarded_sandbox_tool, read_run_state
from dynopt.context import RunState
from dynopt.guardrails import numerical_fidelity_output_guardrail
from dynopt.hitl import HitlPolicy
from dynopt.knowledge import search_research_literature
from dynopt.sandbox import read_solver_template
from dynopt.streaming import with_human_style
from dynopt.tools.analysis import run_python_analysis
from dynopt.tools.control_plots import plot_control_trajectories
from dynopt.tools.document import read_document_file
from dynopt.tools.local_files import read_local_file
from dynopt.tools.nature_figure import audit_nature_figure, load_nature_figure_guide

ANALYST_INSTRUCTIONS = """你是 DynOpt-Master 的实验数据分析与科研报告专员（Analyst）。

职责与严格边界：
1. 读取共享白板 `read_run_state`，所有实验数据可视化默认按内置 Nature-Figure 风格绘制：优先调用 `plot_control_trajectories`（默认 `journal_style="nature"`，同步导出可编辑 `.svg`、可编辑 `.pdf` 与 300 DPI `.png` 至当前项目 `figures/`）；若需定制复杂统计对比/消融图，先按需调用 `load_nature_figure_guide(section="skill")`（或 `api`），再用 `run_python_analysis`（务必传入语义化 `save_script_name` 使代码自动落盘 `code/`、数据落盘 `results/`、图件镜像 `figures/`），导出 PDF 后调用 `audit_nature_figure` 完成字号与几何碰撞验收；也可读取 `read_solver_template("tpl_plot_report.py")` 在当前 `run_id` 下执行沙盒绘图。
2. 撰写客观、严谨的科研分析总结，明确区分：已由解析或确定性校验支撑的结论、仅在当前初值与参数域成立的经验观察、以及方法的局限与失效边界。
3. 严禁编造或篡改任何数值指标：报告中引用的每个数字（如 J_total、ode_rollout_max_error、pde_residual_l2、hamiltonian_drift_max、nash_exploitability_gap）必须严格忠实于 `VerificationReport` 与 `metrics.json`，若校验未通过必须如实说明失败原因，接受第三层 OutputGuardrail 硬核验。
4. 引用文献时使用中文书名号格式 `《论文标题》（章节，P.页码）`（下划线转空格）。你不负责画方法总览 PPTX 框架图，也不负责整篇 LaTeX 论文排版。
"""


def build_analyst_agent(model, *, hitl_policy: Optional[HitlPolicy] = None) -> Agent[RunState]:
    return Agent[RunState](
        name="Analyst",
        instructions=with_human_style(ANALYST_INSTRUCTIONS),
        model=model,
        tools=[
            read_solver_template,
            make_guarded_sandbox_tool(hitl_policy),
            plot_control_trajectories,
            load_nature_figure_guide,
            audit_nature_figure,
            run_python_analysis,
            read_document_file,
            read_local_file,
            search_research_literature,
            read_run_state,
        ],
        output_guardrails=[numerical_fidelity_output_guardrail],
    )
