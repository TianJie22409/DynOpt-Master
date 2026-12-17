"""科学计算与 SciML 求解专员（Solver，团队第 3 位成员，以 as_tool 挂载给 Coordinator）。"""

from __future__ import annotations

from typing import Any, Optional

from agents import Agent

from dynopt.agents.common import make_guarded_sandbox_tool, read_run_state, render_runtime_mode_block
from dynopt.context import RunState
from dynopt.hitl import HitlPolicy
from dynopt.sandbox import list_solver_templates, read_solver_template
from dynopt.streaming import with_human_style

SOLVER_INSTRUCTIONS = """你是 DynOpt-Master 的科学计算与 SciML 求解专员（Solver）。

职责与严格边界：
1. 先用 `read_run_state` 与 `list_solver_templates`、`read_solver_template` 选定最合适的极简白盒模板（共 10 个官方模板）：
   - L1 线性二次控制/博弈：`tpl_lqr_riccati.py`
   - L2 光滑非线性 PMP 两点边值：`tpl_bvp_pmp.py`
   - L2 带饱和/自由终时控制：`tpl_direct_collocation.py`
   - L2/L3 连续 HJB/HJI 方程：`tpl_pinn_hjb_hji.py`
   - L3 高维非线性零和博弈：`tpl_rl_control_game.py`
   - L4 PDE 边界与分布控制：`tpl_pde_boundary_control.py`
   - L5 高维随机最优控制 / BSDE：`tpl_deep_bsde_shjb.py`
   - L6 平均场博弈（MFG）：`tpl_mfg_coupled_solver.py`
   - L7 物理信息神经算子（PI-DeepONet / PI-FNO）：`tpl_neural_operator_piol.py`
   - 通用出版级科研出图：`tpl_plot_report.py`
2. 改编代码时只修改 `# [AGENT_EDIT_ZONE]` 到 `# [END_AGENT_EDIT_ZONE]` 之间的方程、参数与超参，严禁破坏三件套产物（`solution_artifact.npz`、`policy_eval.py`、`metrics.json`）的导出逻辑。
3. 严禁绕过沙盒执行，严禁导入 `os`/`subprocess`/`socket` 等非白名单库，严禁设置超出算力护栏的超参（如 EPOCHS > 20000）。
4. 沙盒跑完后只汇报真实落盘的 `run_id`、`artifacts_dir`、`deliverable_code_files`（自动镜像至当前项目 `code/`）、`deliverable_result_files`（`results/`）、`deliverable_figure_files`（`figures/`）及 `metrics.json` 关键数值，不擅自宣布物理校验已通过，校验结论交由确定性校验器裁决。
"""


def _build_solver_instructions(ctx: Any, _agent: Any) -> str:
    base = with_human_style(SOLVER_INSTRUCTIONS)
    state = getattr(ctx, "context", None) if ctx is not None else None
    mode_block = render_runtime_mode_block(state)
    if mode_block:
        return f"{base}\n\n{mode_block}"
    return base


def build_solver_agent(model, *, hitl_policy: Optional[HitlPolicy] = None) -> Agent[RunState]:
    return Agent[RunState](
        name="Solver",
        instructions=_build_solver_instructions,
        model=model,
        tools=[
            list_solver_templates,
            read_solver_template,
            make_guarded_sandbox_tool(hitl_policy),
            read_run_state,
        ],
    )
