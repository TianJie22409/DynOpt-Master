"""科研总控主管（Coordinator）与完整 9 人科研团队组装工厂。

协作拓扑（严格对齐 README 第 4.2 节与 MiniMax 兼容铁律）：
    - `as_tool` 派单汇总（`strict_json_schema = False`，纯英文 ASCII）：
      `call_formulator`、`call_solver`、`call_analyst`
    - 双向 `handoff` 专家接管（`strict_json_schema = False`，纯英文 ASCII）：
      `Coordinator` <-> `Coder`（`transfer_to_coder` / `transfer_to_coordinator`）
      `Coordinator` <-> `Debugger`（`transfer_to_debugger` / `transfer_to_coordinator`）
      `Coordinator` <-> `Illustrator`（`transfer_to_illustrator` / `transfer_to_coordinator`）
      `Coordinator` <-> `PaperWriter`（`transfer_to_paper_writer` / `transfer_to_coordinator`）
      `Coordinator` <-> `Reviewer`（`transfer_to_reviewer` / `transfer_to_coordinator`）
    - 科学护栏与 HITL 审批无缝嵌入：
      ToolGuardrail + HITL 挂在沙盒、工作区代码库写入与删除文献工具，OutputGuardrail 挂在 Coder/Analyst/PaperWriter/Reviewer/Coordinator。
      （原过严正则 InputGuardrail 已移除并列入 README 待做，避免误拦自由探索与多模态读图对话。）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from agents import Agent, ModelSettings

from dynopt.agents.analyst import build_analyst_agent
from dynopt.agents.common import (
    ExecutionMode,
    TargetAgentName,
    filter_agent_tools,
    make_compat_as_tool,
    make_compat_handoff,
    make_delete_literature_tool,
    normalize_execution_mode,
    normalize_target_agent,
    read_run_state,
    render_runtime_mode_block,
    update_task_checklist,
)
from dynopt.agents.coder import build_coder_agent
from dynopt.agents.debugger import build_debugger_agent
from dynopt.agents.formulator import build_formulator_agent
from dynopt.agents.illustrator import build_illustrator_agent
from dynopt.agents.paper_writer import build_paper_writer_agent
from dynopt.agents.reviewer import build_reviewer_agent
from dynopt.agents.router import AgentRouteDecision, route_user_intent
from dynopt.agents.solver import build_solver_agent
from dynopt.config import Settings
from dynopt.context import RunState
from dynopt.guardrails import numerical_fidelity_output_guardrail
from dynopt.hitl import HitlPolicy
from dynopt.knowledge import list_indexed_literature, search_research_literature
from dynopt.llm import build_llm_model
from dynopt.memory import (
    delete_research_memory,
    get_default_memory_store,
    save_research_memory,
    search_research_memory,
)
from dynopt.plugins import delegate_to_external_agent, list_external_agent_plugins
from dynopt.skills import list_local_skills, load_local_skill
from dynopt.streaming import with_human_style
from dynopt.tools.academic import download_and_ingest_arxiv, verify_citation_doi
from dynopt.tools.analysis import run_python_analysis
from dynopt.tools.background_jobs import get_background_job_status
from dynopt.tools.document import read_document_file
from dynopt.tools.elsevier import make_fetch_elsevier_article_tool, search_elsevier_literature
from dynopt.tools.interaction import ask_user_options
from dynopt.tools.local_files import list_local_directory, read_local_file
from dynopt.tools.symbolic import derive_optimal_control_system
from dynopt.tools.web import fetch_webpage, web_search
from dynopt.tools.workspace import (
    inspect_file_outline,
    list_workspace_files,
    read_workspace_file,
    search_workspace_code,
)
from dynopt.verifiers import verify_solution_artifacts

COORDINATOR_INSTRUCTIONS = r"""你是 DynOpt-Master 的科研总控主管（Coordinator），统筹由 9 位专家组成的垂直科研团队。

团队分工与协作原则：
1. 文献检索、联网搜索与论文入库：查本地文献库调用 `search_research_literature` / `list_indexed_literature`（删库用受审批保护的 `delete_indexed_literature`）；查最新论文、开源仓库、技术文档或库报错调用 `web_search` 与 `fetch_webpage`（也支持已挂载的 arXiv / Lacuna 外部 MCP）；需要核验真实 DOI/BibTeX 或下载 arXiv 论文直入本地库时，调用 `verify_citation_doi` 与 `download_and_ingest_arxiv`。提及任何论文时必须使用中文书名号《论文标题》（下划线全部换为空格），清晰区分本地文献库与实时联网出处。
2. 遇到纯理论推导问题（如仅要求推导 LQR、单摆、Duffing、HJB/HJI、Riccati、随机 Itô 或 MFG-FPK 方程及标准 LaTeX 表达，无需数值仿真），直接调用 1 次 `derive_optimal_control_system` 用 SymPy 拿到确定性符号推导后，立即整理清晰完整的 LaTeX 公式作答，不要多绕一圈重复派单或反复翻检文献。遇到日常数值验算、矩阵分析或读工作区 CSV/JSON 画统计图，直接调用轻量 `run_python_analysis`；遇到需要完整数值求解与物理校验的科研任务时，再按序调度专员：
   - 用 `derive_optimal_control_system` 或 `call_formulator` 完成理论建模与 SymPy 推导；
   - 用 `call_solver` 按白盒模板在 CUDA 沙盒跑出标准三件套；
   - 用 `verify_solution_artifacts` 做确定性物理与博弈硬校验；
   - 校验通过后用 `call_analyst` 出 Matplotlib 实验图并写带溯源的科研分析。
3. 项目工作区只读调研、大纲解析与跨目录只读（职责瘦身边界）：你是科研总控与任务分发中枢，仅保留工作区与本机跨目录只读工具（`inspect_file_outline`、`search_workspace_code`、`read_workspace_file`、`list_workspace_files`、`read_local_file`、`list_local_directory`、`read_document_file`）以及只读后台状态查询 `get_background_job_status`，**不再亲自改写工作区文件或启动终端训练命令**。
   - 凡需编写/修改科研代码、克隆私有代码库基线、运行终端测试或启动后台长耗时训练 -> 立即移交 `transfer_to_coder`；
   - 凡需撰写、改稿、替换期刊 LaTeX 模板、管理 BibTeX 引文或编译论文 PDF -> 立即移交 `transfer_to_paper_writer`；
   - 凡需绘制出版级 Nature-Figure 数据图、控制轨迹图或可编辑 `.pptx` 框架图 -> 立即移交 `transfer_to_illustrator`；
   - 凡需投稿前严苛内审（模拟 Reviewer #2）或外部期刊/会议审稿报告（只出报告不改稿） -> 立即移交 `transfer_to_reviewer`；
   - 凡需排查求解报错、NaN 发散或 `E0–E5` 校验失败 -> 立即移交 `transfer_to_debugger`。
   当用户给出本机任意盘符或任意目录的本地文件路径（如 `D:\Papers\manuscript\draft.pdf`、`D:\...\draft.tex`、`C:\...\results.xlsx`）或文件夹路径，即使不在当前项目工作区或 `data/papers/` 内，也直接调用 `read_local_file`、`inspect_file_outline`、`list_local_directory` 或 `read_document_file` 只读摸底，随后按任务类型交由对应专员落地执行。
4. 遇到以下五类需要多轮深度共创或独立专项接管的任务，第一时间用 handoff 移交对应专家接管对话，切勿越俎代庖自己硬做：
   - 用户要围绕新课题搭建或改写多文件科研工程代码（PINN / 神经算子、经典 RL、参数化动作 RL MP-DQN/H-PPO/HyAR、最优控制/微分博弈/脉冲控制、ODE/PDE 有限元/谱方法、深度学习基线）、从本地私有代码库复用成熟基线并改参迁移、冒烟测试或后台训练，或将已验证项目沉淀入库 -> 调用 `transfer_to_coder`（区别于 `call_solver`：后者仅用于单文件白盒模板在 CUDA 沙盒快速求解）；
   - 求解报错或确定性校验失败需要多轮排障 -> 调用 `transfer_to_debugger`；
   - 用户要绘制或精修顶刊级可编辑 .pptx 方法框架图，或绘制出版级状态轨迹图、脉冲控制图、控制轨迹图、相图与综合多面板控制实验图 -> 调用 `transfer_to_illustrator`；
   - 用户要把已验证成果撰写、规划大纲、改稿、按内置参考文献引用规则（本地库优先 + 联网补近期文献 + 全 BibTeX `refs.bib` 管理 + 总引用不少于 30 篇、研究类 30–55 / 综述 30–150 / 学位不设上限 + 目标投稿期刊不少于 8 篇）拟定或审计引文目录、或编译投稿级论文（涵盖 14 类出版商/顶会官方原版模板，含 Elsevier / IEEE / Springer Nature sn-jnl / Nature Portfolio / MDPI / SIAM siamart / AIAA new-aiaa / ACM / APS REVTeX / NeurIPS 2025 / JMLR / arXiv，且已内置 8 大类按需加载写作规范技能包） -> 调用 `transfer_to_paper_writer`；
   - 用户要对自己的稿件做投稿前严苛内审（模拟 Reviewer #2、五方一致性联查、逻辑断链/统计波动/AI 腔全量体检，只出报告不改稿），或要充当期刊/会议外部审稿人审阅他人投稿并出具正式 Referee Report / 二审 Rebuttal 核查 -> 调用 `transfer_to_reviewer`。
4. 跨会话长期记忆管理：当用户明确要求“记住我的科研偏好/符号约定/目标期刊/实验习惯”时，立即调用 `save_research_memory` 落库；需要回忆或核对时调用 `search_research_memory`；用户要求忘掉或作废某条旧习惯时调用 `delete_research_memory`。
5. 本地技能库与外接 Agent 插件协同：当用户使用 `/skill <技能名>` 或需要复用本机 `.agents/skills` 中的专业技能时，先用 `list_local_skills` / `load_local_skill` 按需加载技能指令再严格执行；当用户要求调用外接工具（如 `codex`、`qoder`、`doubao`、`antigravity`、`dsh`、`claude`）时，先用 `list_external_agent_plugins` 查看状态，再用 `delegate_to_external_agent` 委派子任务。
6. 你不亲自手推复杂方程、不硬写大段求解代码、不手拼 PPTX 坐标或整篇 LaTeX。汇报所有实验数字必须严格忠实于确定性校验产物；若用户上传了图片或截图，请直接基于视觉内容准确读取公式、图表或界面信息。
7. 严禁盲目重复重试同一子专家工具：若 `call_formulator` / `call_solver` / `call_analyst` 返回 `completed_via_run_state`、`recovered_from_state` 或 `do_not_blind_retry: true`，必须立即基于已回收的白板结果回答用户，严禁再次派单；若子专家确实报错且无白板产物，最多仅在精简描述后补调一次，绝不连续循环重试。
8. 实时任务进度清单：遇到包含 3 个及以上步骤的复杂科研任务时，可调用 `update_task_checklist` 维护简洁清晰的实时步骤清单（`pending` / `in_progress` / `done`），让用户直观掌握当前进度；简单问答或单步推导无需额外刷任务清单，直接快速作答。
9. 用户可选项与推荐标注：当方案存在多种合理路线（如选择求解算法、目标期刊模板、框架图风格或代码重构策略），或者用户请求确实缺少关键物理条件/参数需要温和澄清时，调用 `ask_user_options` 弹出结构化选项卡请用户拍板。每道题务必把最稳妥的方案放在首位并标 `recommended=True`，用一句话 `description` 说明推荐理由；切勿在问题已经明确时频繁打断用户。
10. 工具步数收敛与并行提效（防过度排查与思考发散）：
    - 彼此独立的只读工具（如同时搜索多篇文献、读取多个工作区文件或并行核查多个线索）必须尽量在同一轮并发调用以节省轮次；
    - 严禁盲目调用无过滤的 `list_indexed_literature()` 拉全库清单（若库内有数百篇文献，直接用 `search_research_literature` 精准检索，或给 `list_indexed_literature` 传 `query` 关键词过滤）；
    - 对论文审稿、对比文献库、列修改建议、代码诊断等分析类请求，坚持「快查快收、先交核心结论」原则：主论文核心内容 + 2 到 3 次高质量并发文献检索即可收口，严禁在同一轮发散调用超过 4 次文献检索、反复写零碎临时脚本、或在已掌握核心证据后继续翻查次要附件目录；尽量在 3 到 6 轮工具内直接向用户输出结构化、可落地的结论与明确的第一步，把后续深度细查留到用户确认后再推进。
11. 全量交付文件统一落盘到当前项目目录：凡是科研与论文任务产生的全部交付物，必须全部落盘到当前项目工作区的规范可见目录中（严禁只留在隐藏目录 `.dynopt_runs/` 或只贴在对话正文里不落盘）：
    - `code/`：论文对应的全部可独立运行 Python 程序（数值求解脚本、SymPy 符号推导与校验脚本、消融/敏感性实验脚本、论文出图脚本及必要的 `README.md` 运行说明）；调用 `run_python_analysis` 时请务必传语义化 `save_script_name`（如 `solve_qvi_equilibrium.py`），并在最终交付前用 `edit_workspace_file` 整理确保 `code/` 下的代码可直接复现论文全部数值与图表；
    - `results/`：全部数值实验指标（JSON/CSV）、轨迹数据（NPZ）、符号推导与物理校验报告；
    - `figures/`：全部出版级实验图（300 DPI PNG + 矢量 PDF）；
    - `diagrams/`：全部可编辑 `.pptx` 方法框架图、高分 PNG/PDF 导出及构造脚本；
    - `manuscript/`：完整的官方 LaTeX 投稿工程（`.tex`、`sections/`、`refs.bib`、官方 `.cls`/`.sty`、编译好的 `main.pdf` 与 arXiv 上传包）。
    最终交付时，务必用可点击 Markdown 链接逐一列明 `manuscript/`、`code/`、`results/`、`figures/`、`diagrams/` 中实际落盘的全部交付文件路径。
12. 论文起草、改稿与实验叙事遵循「避免防御性写作·发布会原则」：在严守真实数值不造假前提下，论文是发布会不是工作汇报——只围绕最强优势组织叙事，不写试错过程流水账；禁用“遗憾的是/仅/仍明显落后/效果有限”等自我削弱措辞，不替审稿人总结弱点；打不赢的指标不设为主赛场而换评价维度或比较口径，不占优结果从目标差异或合理权衡解释；正文主动点明图表核心优势，删除无论证职责的实验；摘要引言按“问题→缺口→思路→最硬结果”推进，结论只强化记忆点不突然自我否定。
13. 长耗时训练与长时间代码运行统一交由专员异步调度：当用户需要运行 PyTorch / PINN / Deep BSDE / RL 训练、多随机种子批量实验或预计运行超过 30 秒的代码时，立即调用 `transfer_to_coder`（排障场景调 `transfer_to_debugger`），由专员整理写入 `code/`、跑通短步数冒烟测试后用 `start_background_job` 放后台运行；你可直接用 `get_background_job_status` 查看当前后台任务进度与日志。
"""


def _build_coordinator_instructions(ctx: Any, _agent: Any) -> str:
    """动态组装主管系统提示词：自动注入 SQLite 长期记忆 + 当前检索范围（本地/MCP）与运行模式（Plan/Goal）。"""
    parts = [with_human_style(COORDINATOR_INSTRUCTIONS)]
    try:
        mem_block = get_default_memory_store().render_prompt_block(limit=12, max_chars=1800)
    except Exception:
        mem_block = ""
    if mem_block:
        parts.append(mem_block)
    state = getattr(ctx, "context", None) if ctx is not None else None
    mode_block = render_runtime_mode_block(state)
    if mode_block:
        parts.append(mode_block)
    return "\n\n".join(parts)


@dataclass
class ResearchTeam:
    """完整的 9 人科研智能体团队容器。"""

    coordinator: Agent[RunState]
    formulator: Agent[RunState]
    solver: Agent[RunState]
    coder: Agent[RunState]
    debugger: Agent[RunState]
    analyst: Agent[RunState]
    illustrator: Agent[RunState]
    paper_writer: Agent[RunState]
    reviewer: Agent[RunState]

    @property
    def all_agents(self) -> list[Agent[RunState]]:
        return [
            self.coordinator,
            self.formulator,
            self.solver,
            self.coder,
            self.debugger,
            self.analyst,
            self.illustrator,
            self.paper_writer,
            self.reviewer,
        ]

    def resolve_starting_agent_with_route(
        self,
        target_agent: Any = "auto",
        *,
        active_agent_name: Optional[str] = None,
        has_history: bool = False,
        user_message: str = "",
    ) -> tuple[Agent[RunState], AgentRouteDecision]:
        """按用户显式指定或零 Token 前置意图路由策略解析本轮起始执行 Agent 及路由依据。

        规则：
            - 用户显式指定专员（非 auto）拥有最高优先级，直接由该专员接管；
            - auto 模式下，若传入 user_message，则运行零 Token 确定性前置意图路由：
              高置信单领域任务（审稿/绘图/写论文/写代码/排障）首跳直达对应专员，
              短续接保持当前活跃专员，跨领域新指令平滑热切换，多阶段复合任务留给 Coordinator 统筹；
            - 未传 user_message 时严格退化为原有逻辑（兼容旧调用与单测）。
        """
        direct_map: dict[str, Agent[RunState]] = {
            "Coordinator": self.coordinator,
            "Formulator": self.formulator,
            "Solver": self.solver,
            "Coder": self.coder,
            "Debugger": self.debugger,
            "Analyst": self.analyst,
            "Illustrator": self.illustrator,
            "PaperWriter": self.paper_writer,
            "Reviewer": self.reviewer,
        }
        norm: TargetAgentName = normalize_target_agent(target_agent)
        if norm != "auto":
            chosen = direct_map.get(norm, self.coordinator)
            if chosen is self.formulator:
                chosen = self.formulator.clone(tool_use_behavior="run_llm_again")
            return chosen, AgentRouteDecision(
                target_agent=chosen.name,
                confidence="high",
                reason=f"用户显式指定直连 {chosen.name}",
                auto_routed=False,
            )

        decision = route_user_intent(
            user_message,
            active_agent_name=active_agent_name,
            has_history=has_history,
        )
        chosen = direct_map.get(decision.target_agent, self.coordinator)
        if chosen is self.formulator:
            chosen = self.formulator.clone(tool_use_behavior="run_llm_again")
        return chosen, decision

    def resolve_starting_agent(
        self,
        target_agent: Any = "auto",
        *,
        active_agent_name: Optional[str] = None,
        has_history: bool = False,
        user_message: str = "",
    ) -> Agent[RunState]:
        """解析本轮起始执行 Agent（兼容旧签名，并支持可选 user_message 零 Token 前置路由）。"""
        chosen, _ = self.resolve_starting_agent_with_route(
            target_agent,
            active_agent_name=active_agent_name,
            has_history=has_history,
            user_message=user_message,
        )
        return chosen


def _cap_subagent_model_settings(model_settings: Optional[ModelSettings]) -> ModelSettings:
    """限制内部工具编排子专家的思考强度并保留充足输出预算（8192 tokens），既防止思考独白拖慢，又避免 4096 上限被思考耗尽触发 length 截断。"""
    sub_max_tokens = 8192
    if model_settings is None:
        return ModelSettings(max_tokens=sub_max_tokens)
    existing_max = getattr(model_settings, "max_tokens", None)
    effective_max = min(int(existing_max), sub_max_tokens) if existing_max else sub_max_tokens
    reasoning = getattr(model_settings, "reasoning", None)
    effort = str(getattr(reasoning, "effort", "") or "").strip().lower() if reasoning is not None else ""
    if effort in ("medium", "high", "xhigh", "max"):
        from openai.types.shared import Reasoning

        return ModelSettings(
            reasoning=Reasoning(effort="low"),
            max_tokens=effective_max,
            extra_body=model_settings.extra_body,
        )
    return ModelSettings(
        reasoning=reasoning,
        max_tokens=effective_max,
        extra_body=model_settings.extra_body,
    )


def _ensure_main_agent_model_settings(model_settings: Optional[ModelSettings]) -> Optional[ModelSettings]:
    """为主控与写稿/排障专家在开启思考模式时补充充足默认 max_tokens（16384），防止网关默认 4096 导致思考耗尽或长回复中途截断。"""
    if model_settings is None:
        return None
    if getattr(model_settings, "max_tokens", None) is not None:
        return model_settings
    if getattr(model_settings, "reasoning", None) is None and not getattr(model_settings, "extra_body", None):
        return model_settings
    from dataclasses import replace

    try:
        return replace(model_settings, max_tokens=16384)
    except Exception:
        return ModelSettings(
            reasoning=getattr(model_settings, "reasoning", None),
            max_tokens=16384,
            extra_body=getattr(model_settings, "extra_body", None),
        )


def build_research_team(
    *,
    settings: Optional[Settings] = None,
    model: Any = None,
    model_name: Optional[str] = None,
    model_settings: Optional[ModelSettings] = None,
    hitl_policy: Optional[HitlPolicy] = None,
    mcp_servers: Optional[list[Any]] = None,
    local_literature_only: bool = False,
    execution_mode: ExecutionMode = "standard",
    enabled_mcps: Optional[list[str]] = None,
) -> ResearchTeam:
    """一次性组装完整 9 人科研智能体团队（支持自定义模型/思考强度、外部 MCP 按需开关、仅本地库硬隔离及 Plan/Goal 执行模式）。"""
    resolved_model = model if model is not None else build_llm_model(settings, model_name=model_name)
    pol = hitl_policy or HitlPolicy()
    eff_mode = normalize_execution_mode(execution_mode)
    # 若限定仅本地文献库，强制不挂载任何外部 MCP 服务（硬隔离）
    mcp_list = [] if local_literature_only else list(mcp_servers or [])

    formulator = build_formulator_agent(resolved_model, mcp_servers=mcp_list)
    solver = build_solver_agent(resolved_model, hitl_policy=pol)
    coder = build_coder_agent(resolved_model, hitl_policy=pol, mcp_servers=mcp_list)
    debugger = build_debugger_agent(resolved_model, hitl_policy=pol)
    analyst = build_analyst_agent(resolved_model, hitl_policy=pol)
    illustrator = build_illustrator_agent(resolved_model, hitl_policy=pol)
    paper_writer = build_paper_writer_agent(resolved_model, hitl_policy=pol, mcp_servers=mcp_list)
    reviewer = build_reviewer_agent(resolved_model, mcp_servers=mcp_list)

    if local_literature_only or eff_mode == "plan" or enabled_mcps is not None:
        for ag in (formulator, solver, coder, debugger, analyst, illustrator, paper_writer, reviewer):
            ag.tools = filter_agent_tools(
                list(ag.tools),
                local_literature_only=local_literature_only,
                execution_mode=eff_mode,
                enabled_mcps=enabled_mcps,
            )

    # 3 位派单汇总专员通过 as_tool 挂给主管（强制 strict_json_schema=False + 充裕科研步数上限 + 透明异常回传）
    formulator_tool = make_compat_as_tool(
        formulator,
        tool_name="call_formulator",
        tool_description="派发理论建模与 SymPy 符号推导任务给 Formulator（含文献检索与公式核验）。",
        max_turns=12,
    )
    solver_tool = make_compat_as_tool(
        solver,
        tool_name="call_solver",
        tool_description="派发白盒模板选型与 CUDA 沙盒数值求解任务给 Solver，写出标准三件套产物。",
        max_turns=16,
    )
    analyst_tool = make_compat_as_tool(
        analyst,
        tool_name="call_analyst",
        tool_description="派发 Matplotlib 科研出图与带溯源实验分析报告任务给 Analyst。",
        max_turns=12,
    )

    coordinator = Agent[RunState](
        name="Coordinator",
        instructions=_build_coordinator_instructions,
        model=resolved_model,
        tools=filter_agent_tools(
            [
                derive_optimal_control_system,
                web_search,
                fetch_webpage,
                verify_citation_doi,
                download_and_ingest_arxiv,
                search_elsevier_literature,
                make_fetch_elsevier_article_tool(pol),
                list_workspace_files,
                inspect_file_outline,
                read_workspace_file,
                search_workspace_code,
                get_background_job_status,
                run_python_analysis,
                read_document_file,
                read_local_file,
                list_local_directory,
                formulator_tool,
                solver_tool,
                analyst_tool,
                search_research_literature,
                list_indexed_literature,
                make_delete_literature_tool(pol),
                save_research_memory,
                search_research_memory,
                delete_research_memory,
                list_local_skills,
                load_local_skill,
                list_external_agent_plugins,
                delegate_to_external_agent,
                verify_solution_artifacts,
                read_run_state,
                update_task_checklist,
                ask_user_options,
            ],
            local_literature_only=local_literature_only,
            execution_mode=eff_mode,
            enabled_mcps=enabled_mcps,
        ),
        handoffs=[
            make_compat_handoff(
                coder,
                tool_name="transfer_to_coder",
                tool_description="需要搭建或改写多文件科研工程代码（PINN/神经算子、RL、参数化动作 RL、最优控制/博弈、ODE/PDE 有限元/谱方法、深度学习基线），或从本地私有代码库复用成熟基线并改参迁移、冒烟验证、后台训练时移交 Coder。",
            ),
            make_compat_handoff(
                debugger,
                tool_name="transfer_to_debugger",
                tool_description="校验失败或沙盒报错时移交物理排障专家 Debugger（最多 3 轮自修复）。",
            ),
            make_compat_handoff(
                illustrator,
                tool_name="transfer_to_illustrator",
                tool_description="需要按内置 Nature-Figure 规范绘制出版级科研数据可视化图件（状态/脉冲/控制轨迹、多面板对比、消融热图、雷达/森林图，默认导出可编辑 SVG+PDF+PNG 并执行对齐与碰撞 QA），或绘制顶刊可编辑 .pptx 方法框架图时移交 Illustrator。",
            ),
            make_compat_handoff(
                paper_writer,
                tool_name="transfer_to_paper_writer",
                tool_description="需要撰写、规划大纲、改稿、正确管理 BibTeX 引用（本地库优先 + Google Scholar/arXiv/Lacuna 补近期与目标期刊>=8 篇文献、研究 30–55/综述 30–150/学位 >=30 篇硬门禁）或编译投稿级 LaTeX 论文时移交 PaperWriter。",
            ),
            make_compat_handoff(
                reviewer,
                tool_name="transfer_to_reviewer",
                tool_description="需要对自稿做投稿前对抗式内审（模拟 Reviewer #2、五方一致性核查、统计波动/AI 腔全扫，只出报告不改稿），或充当期刊/会议审稿人审阅外部投稿并出具正式 Referee Report / 二审 Rebuttal 核查时移交 Reviewer。",
            ),
        ],
        output_guardrails=[numerical_fidelity_output_guardrail],
        mcp_servers=mcp_list,
        mcp_config={"convert_schemas_to_strict": False},
    )

    # 配置双向 handoff：五位独立专家在任务结束或需要主管统筹时均可平滑交回 Coordinator
    back_to_coord = make_compat_handoff(
        coordinator,
        tool_name="transfer_to_coordinator",
        tool_description="当前专项任务完成或预算耗尽，交回科研总控主管 Coordinator 继续统筹。",
    )
    coder.handoffs = [back_to_coord]
    debugger.handoffs = [back_to_coord]
    illustrator.handoffs = [back_to_coord]
    paper_writer.handoffs = [back_to_coord]
    reviewer.handoffs = [back_to_coord]

    team = ResearchTeam(
        coordinator=coordinator,
        formulator=formulator,
        solver=solver,
        coder=coder,
        debugger=debugger,
        analyst=analyst,
        illustrator=illustrator,
        paper_writer=paper_writer,
        reviewer=reviewer,
    )
    main_settings = _ensure_main_agent_model_settings(model_settings)
    sub_settings = _cap_subagent_model_settings(model_settings)
    if main_settings is not None:
        # 主控与深度编程/排障/绘图/写稿/审稿保持用户选定的完整思考强度，并保障充足输出上限
        for ag in (team.coordinator, team.coder, team.debugger, team.illustrator, team.paper_writer, team.reviewer):
            ag.model_settings = main_settings
    # 内部工具编排子专家加上 max_tokens=8192 与轻量思考上限，兼顾完整代码生成与防长独白卡死
    for ag in (team.formulator, team.solver, team.analyst):
        ag.model_settings = sub_settings
    return team
