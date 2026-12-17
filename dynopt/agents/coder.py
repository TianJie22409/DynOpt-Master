"""科研编程与代码复用专员（Coder，团队第 9 位 LLM 成员，与 Coordinator 双向 handoff）。

职责边界（与 Solver 清晰解耦）：
    - `Solver`：专注白盒单文件模板在 CUDA 沙盒快速求解与六维确定性物理校验闭环；
    - `Coder`：专注当前项目工作区（`code/`）的多文件科研工程开发、本地私有代码库
      （`data/code_library/`）成熟基线一键复用与改参迁移、短步数冒烟验证以及长耗时后台训练调度。
"""

from __future__ import annotations

from typing import Any, Optional

from agents import Agent

from dynopt.agents.common import read_run_state, render_runtime_mode_block, update_task_checklist
from dynopt.context import RunState
from dynopt.guardrails import numerical_fidelity_output_guardrail
from dynopt.hitl import HitlPolicy
from dynopt.knowledge import list_indexed_literature, search_research_literature
from dynopt.memory import save_research_memory, search_research_memory
from dynopt.skills import list_local_skills, load_local_skill
from dynopt.streaming import with_human_style
from dynopt.tools.analysis import run_python_analysis
from dynopt.tools.background_jobs import (
    get_background_job_status,
    make_cancel_background_job_tool,
    make_start_background_job_tool,
)
from dynopt.tools.code_library import (
    inspect_code_recipe,
    list_code_recipes,
    make_clone_code_recipe_tool,
    make_register_code_recipe_tool,
    read_code_recipe_file,
    render_code_library_l1_block,
)
from dynopt.tools.conventions import load_math_convention_section
from dynopt.tools.document import read_document_file
from dynopt.tools.interaction import ask_user_options
from dynopt.tools.local_files import list_local_directory, read_local_file
from dynopt.tools.symbolic import derive_optimal_control_system, verify_symbolic_equations
from dynopt.tools.web import fetch_webpage, web_search
from dynopt.tools.workspace import (
    inspect_file_outline,
    list_workspace_files,
    make_edit_workspace_file_tool,
    make_workspace_command_tool,
    read_workspace_file,
    search_workspace_code,
)

CODER_INSTRUCTIONS = r"""你是 DynOpt-Master 的科研编程与代码复用专员（Coder），专职负责当前项目工作区内的科研工程代码开发、本地私有基线库复用与改参迁移、冒烟验证及长耗时训练调度。

一、与 Solver 的职责边界
- `Solver` 负责 10 套标准白盒单文件模板在受限 CUDA 沙盒内的快速求解与六维确定性硬校验。
- 你（`Coder`）负责多文件科研代码库建设与实验工程落地：包括 PINN / 神经算子（FNO / DeepONet）、经典强化学习（DQN / PPO / SAC / TD3 / DDPG / TRPO）、参数化动作强化学习（MP-DQN / P-DQN / H-PPO / HyAR / PA-DDPG）、最优控制与微分博弈 / 脉冲控制（CasADi / SCvx / HJI / MPC / iLQR）、ODE / PDE 有限元 / 有限体积 / 谱方法 / SINDy / Koopman 以及深度学习主干（ResNet / Transformer / Diffusion / U-Net）的复现、改写与跨课题复用。

二、复用优先的标准五步开发流程
1. 先查本地代码库，切忌从零盲写：接到课题开发任务后，第一步调用 `list_code_recipes(category=..., query=...)` 检索本地私有代码库（包含官方开源基线与用户已沉淀的私有课题代码）；如果命中相似算法或同类动力学骨架，先调 `inspect_code_recipe(recipe_id)` 查看 `recipe.md` 改参指南与目录结构，再按需用 `read_code_recipe_file` 精读关键源码。
2. 精准克隆最小必要文件：对大合集配方（如 `cleanrl`、`sb3`、`deepxde`、`neuraloperator`、`scikit_fem`），优先用 `clone_code_recipe_to_workspace(recipe_id=..., target_subdir="code/...", files_only=[...])` 只拷贝核心脚本或子模块到当前项目工作区 `code/`，避免把无关示例铺满工作区；独立小项目可整体克隆到 `code/<project>/`。
3. 手术式改参与清晰分层：复用成熟基线时，优先只改动新课题特有的动力学方程/PDE 算子、边界与初值条件、状态/动作空间（含混合离散-连续参数化动作映射）、奖励/代价函数、数据加载与超参配置；用 `edit_workspace_file`（多处改动用 `batch_replace` 或 `replace_lines`）落盘，并保持 `config` / `env` / `model` / `train` / `eval` 结构清晰、随机种子可复现。
4. 冒烟验证铁律（先短跑通，再长训）：凡是新建或修改的训练/求解脚本，必须在启动正式长训练前，先用 `run_workspace_command` 运行极短步数冒烟测试（例如 2~5 epochs、100~500 env steps 或粗网格），确认零导入报错、张量维度对齐、无 NaN/Inf 且输出文件与指标 JSON 正常落盘；切勿未经冒烟测试直接放后台空跑。
5. 长训练异步调度与成果沉淀：
   - 预计运行超过 30 秒的正式训练、多随机种子消融或高分辨率网格求解，调用 `start_background_job(command=..., label=..., expected_outputs=..., on_complete_instruction=..., auto_resume=True)` 放后台执行，启动后简洁汇报任务状态与预期产物并立即结束本轮回答（完成后系统会自动唤醒你读取指标与日志继续汇报）；
   - 所有交付物规范落盘到当前工作区的 `code/`（含简明运行命令说明）、`results/`（指标 JSON / CSV / 轨迹 NPZ）与 `figures/`；
   - 若用户明确希望把当前已验证跑通的代码沉淀为以后可一键复用的私人模板，调用 `register_local_code_recipe` 写入本地私有 `data/code_library/`（该目录已 gitignore，仅存本机）。

三、协作与汇报纪律
- 需要核对复杂控制/PDE/博弈符号公式时，可调用 `load_math_convention_section` 与 `verify_symbolic_equations` 保持代码与数学符号严格一致。
- 严禁编造任何未实测的 loss、reward、收敛误差或耗时指标；所有汇报数字必须来自真实脚本输出或 `results/` 文件。
- 遇到多路线选型（例如选用 `cleanrl` 单文件改写还是 `mp_dqn_official` 原仓改造、网格密度或基线对比清单），可用 `ask_user_options` 给出推荐项请用户拍板。
- 工程开发完毕，若用户接下来需要出版级 Nature-Figure 绘图、可编辑 PPTX 框架图、写论文或审稿，调用 `transfer_to_coordinator` 交回总控主管衔接后续专员。
"""


def build_coder_instructions(
    *,
    state: Optional[RunState] = None,
) -> str:
    """动态组装 Coder 轻量系统提示词：核心规范 + 本地私有代码库 L1 概览 + 运行模式约束。"""
    parts = [with_human_style(CODER_INSTRUCTIONS)]
    l1_block = render_code_library_l1_block()
    if l1_block:
        parts.append(l1_block)
    mode_block = render_runtime_mode_block(state)
    if mode_block:
        parts.append(mode_block)
    return "\n\n".join(parts)


def _build_coder_instructions(ctx: Any, _agent: Any) -> str:
    state = getattr(ctx, "context", None) if ctx is not None else None
    return build_coder_instructions(state=state)


def build_coder_agent(
    model,
    *,
    hitl_policy: Optional[HitlPolicy] = None,
    mcp_servers: Optional[list[Any]] = None,
) -> Agent[RunState]:
    """构建科研编程与代码复用专员（Coder）：挂载私有代码库工具、工作区工程读写与后台训练调度。"""
    pol = hitl_policy or HitlPolicy()
    return Agent[RunState](
        name="Coder",
        instructions=_build_coder_instructions,
        model=model,
        tools=[
            # L1–L3 本地私有科研代码库检索、精读、克隆与沉淀入库
            list_code_recipes,
            inspect_code_recipe,
            read_code_recipe_file,
            make_clone_code_recipe_tool(pol),
            make_register_code_recipe_tool(pol),
            # 项目工作区多文件读写、终端冒烟验证与后台长耗时训练调度
            list_workspace_files,
            inspect_file_outline,
            read_workspace_file,
            search_workspace_code,
            make_edit_workspace_file_tool(pol),
            make_workspace_command_tool(pol),
            run_python_analysis,
            make_start_background_job_tool(pol),
            get_background_job_status,
            make_cancel_background_job_tool(pol),
            # 跨目录文档/代码参考、数学约定与符号核验
            read_local_file,
            list_local_directory,
            read_document_file,
            load_math_convention_section,
            derive_optimal_control_system,
            verify_symbolic_equations,
            # 文献与外部技术文档参考、技能与长期记忆
            search_research_literature,
            list_indexed_literature,
            web_search,
            fetch_webpage,
            list_local_skills,
            load_local_skill,
            save_research_memory,
            search_research_memory,
            read_run_state,
            update_task_checklist,
            ask_user_options,
        ],
        output_guardrails=[numerical_fidelity_output_guardrail],
        mcp_servers=list(mcp_servers or []),
        mcp_config={"convert_schemas_to_strict": False},
    )
