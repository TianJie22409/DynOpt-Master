"""确定性五阶段科研主控状态机（WorkflowEngine，第 5 关核心骨架 + 第 6 关护栏闭环）。

确定性流水线设计（绝不允许大模型跳步跳过符号校验或物理硬门禁）：
    Stage 1    : 文献检索 + Formulator 理论建模与 SymPy 符号推导 -> RunState.problem_spec & symbolic_derivation
    Stage 2    : 确定性范式路由 route_problem(spec) -> RunState.routing_plan
    Stage 3    : Solver 选用极简白盒模板仅改 EDIT_ZONE 并在 CUDA 沙盒执行 -> 三件套落盘
    Stage 4    : DeterministicVerifier 多维物理/博弈 Hard Gate 校验；
                 若 FAIL 且 debug_round < 3，移交 Debugger 读排障卡与诊断报告打补丁/范式降级并重验
    Stage 5    : 自动运行 tpl_plot_report.py 生成 Matplotlib 曲线图 + Analyst 写带溯源 ResearchReport
                 + OutputGuardrail 核验数值真实性（拦截 E6_INTERPRETATION_HALLUCINATION）
    说明：原过严正则 InputGuardrail 已移除并列入 README 待做，不再在 Stage 1 前强行拦截探索性或读图请求。
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from agents import Runner

from dynopt.agents import ResearchTeam, build_research_team
from dynopt.config import Settings, get_settings
from dynopt.context import RunState
from dynopt.guardrails import audit_report_numerical_fidelity
from dynopt.runner import ApprovalHandler, StreamEvent, stream_agent_turn
from dynopt.sandbox import LocalCudaSandbox, get_default_sandbox, get_templates_dir
from dynopt.schemas import (
    ProblemSpec,
    ResearchReport,
    RoutingPlan,
    SymbolicDerivation,
    VerificationReport,
)
from dynopt.streaming import clean_human_style_text
from dynopt.tools.symbolic import derive_symbolic_system
from dynopt.tracing import get_active_tracing_processor
from dynopt.verifiers import DeterministicVerifier


def route_problem(spec: ProblemSpec) -> RoutingPlan:
    """确定性求解范式路由器（覆盖阶段一基础 5 范式并预留阶段二 PDE/BSDE/MFG/PIOL 路由）。"""
    n_x = len(spec.state_vars)

    # 参数化多场景或输入函数族任务 -> 物理信息神经算子（第 11 关）
    if spec.parameter_family or spec.input_function_family:
        primary = "pi_fno" if spec.problem_type == "pde_control" else "pi_deeponet"
        return RoutingPlan(
            primary_paradigm=primary,
            baseline_paradigm="direct_collocation",
            fallback_sequence=["pi_deeponet", "pinn_hjb_hji"],
            template_ids=["tpl_neural_operator_piol.py"],
            rationale="检测到参数族或输入函数族泛化需求，优先路由至物理信息神经算子。",
        )

    if spec.problem_type == "pde_control":
        return RoutingPlan(
            primary_paradigm="pde_adjoint_collocation",
            baseline_paradigm="pde_adjoint_collocation",
            fallback_sequence=["pinn_pde_control"],
            template_ids=["tpl_pde_boundary_control.py"],
            rationale="PDE 边界/分布控制首选隐式 Crank-Nicolson 伴随梯度法建立高精度基准。",
        )

    if spec.problem_type == "stochastic_control":
        primary = "deep_bsde" if n_x >= 5 else "pinn_stochastic_hjb"
        return RoutingPlan(
            primary_paradigm=primary,
            baseline_paradigm="lqr_riccati" if spec.is_linear_quadratic else "none",
            fallback_sequence=["pinn_stochastic_hjb", "deep_bsde"],
            template_ids=["tpl_deep_bsde_shjb.py"],
            rationale="高维随机控制路由至 Deep BSDE，低维路由至二阶 Stochastic HJB PINN。",
        )

    if spec.problem_type == "mean_field_game":
        return RoutingPlan(
            primary_paradigm="mfg_hjb_fpk_pinn",
            baseline_paradigm="lqr_riccati" if spec.is_linear_quadratic else "none",
            fallback_sequence=["mfg_fictitious_play_rl"],
            template_ids=["tpl_mfg_coupled_solver.py"],
            rationale="平均场博弈采用耦合 HJB-FPK 守恒参数化求解器与阻尼 Fictitious Play。",
        )

    if spec.is_linear_quadratic and spec.problem_type in ("optimal_control", "zero_sum_game"):
        return RoutingPlan(
            primary_paradigm="lqr_riccati",
            baseline_paradigm="lqr_riccati",
            fallback_sequence=["bvp_pmp", "direct_collocation", "pinn_hjb_hji"],
            template_ids=["tpl_lqr_riccati.py"],
            rationale="线性-二次型结构首选 ARE/DRE 解析与高精度 Radau 求解，并自动监测共轭点。",
        )

    if spec.problem_type == "zero_sum_game":
        if n_x >= 4:
            return RoutingPlan(
                primary_paradigm="rl_self_play",
                baseline_paradigm="none",
                fallback_sequence=["pinn_hjb_hji"],
                template_ids=["tpl_rl_control_game.py"],
                rationale="4D 及以上非线性零和微分博弈优先选用 Gymnasium RK4 + Self-Play 交替最佳响应。",
            )
        return RoutingPlan(
            primary_paradigm="pinn_hjb_hji",
            baseline_paradigm="none",
            fallback_sequence=["rl_self_play"],
            template_ids=["tpl_pinn_hjb_hji.py"],
            rationale="低维非线性零和博弈优先选用 GPU HJI PINN，并保留 Self-Play 作为降级路线。",
        )

    # 确定性非线性最优控制
    if spec.control_bounds or spec.horizon_type == "free_final_time":
        return RoutingPlan(
            primary_paradigm="direct_collocation",
            baseline_paradigm="direct_collocation",
            fallback_sequence=["pinn_hjb_hji", "bvp_pmp"],
            template_ids=["tpl_direct_collocation.py"],
            rationale="带硬控制饱和或自由终端时间约束时首选梯形直接配点法保障零越界。",
        )

    if n_x <= 3:
        return RoutingPlan(
            primary_paradigm="bvp_pmp",
            baseline_paradigm="direct_collocation",
            fallback_sequence=["direct_collocation", "pinn_hjb_hji"],
            template_ids=["tpl_bvp_pmp.py"],
            rationale="低维光滑非线性控制优先用 PMP 两点边值配合同伦延拓求解，发散时自动降级直接配点法。",
        )

    return RoutingPlan(
        primary_paradigm="pinn_hjb_hji",
        baseline_paradigm="direct_collocation",
        fallback_sequence=["direct_collocation", "rl_self_play"],
        template_ids=["tpl_pinn_hjb_hji.py"],
        rationale="中高维非线性最优控制采用纯 PyTorch GPU PINN，支持硬边界 Ansatz 与因果加权。",
    )


def _extract_json_block(text: str) -> Optional[dict[str, Any]]:
    """从模型文本中温和提取第一个合法 JSON 对象（用于兜底解析契约）。"""
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = fenced + re.findall(r"(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", text, flags=re.DOTALL)
    for raw in candidates:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _build_research_report_from_state(
    state: RunState,
    narrative_text: str,
) -> ResearchReport:
    """结合 RunState 真实校验产物与 Analyst 分析文字组装强类型 ResearchReport。"""
    v_rep = state.verification_report
    claimed: dict[str, float] = {}
    if state.latest_metrics:
        for k in ("J_total", "V0_analytic", "eval_pde_residual_l2", "max_bvp_residual", "wall_time_sec"):
            val = state.latest_metrics.get(k)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                claimed[k] = float(val)
    if v_rep is not None:
        for k, val in v_rep.metrics.model_dump().items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                claimed[k] = float(val)

    verified_conclusions = (
        [f"确定性校验通过（Hard Gate PASS），关键误差均在允许阈值内。"]
        if (v_rep is not None and v_rep.passed)
        else [f"当前求解尚未通过确定性校验（归因 {v_rep.error_category if v_rep else 'UNKNOWN'}），结果仅供参考。"]
    )
    return ResearchReport(
        problem_id=state.problem_spec.problem_id if state.problem_spec else (state.run_id or "unknown"),
        verification_passed=bool(v_rep and v_rep.passed),
        claimed_metrics=claimed,
        verified_conclusions=verified_conclusions,
        empirical_observations=[
            f"本次主求解范式为 {state.routing_plan.primary_paradigm if state.routing_plan else 'unknown'}，"
            f"共经历 {state.debug_round} 轮排障修复。"
        ],
        limitations_and_failure_modes=[
            "数值验证结论仅在当前指定的初始状态与时域区间内成立，强外推需重新校核。"
        ],
        citations=list(state.literature_citations),
        figure_paths=list(state.figure_paths),
        markdown_body=clean_human_style_text(narrative_text),
    )


class WorkflowEngine:
    """确定性五阶段科研主控状态机（支持真实 7 人团队运行与零 Token 钩子注入测试）。"""

    def __init__(
        self,
        *,
        team: Optional[ResearchTeam] = None,
        settings: Optional[Settings] = None,
        verifier: Optional[DeterministicVerifier] = None,
        formulate_fn: Optional[Callable[[RunState], Awaitable[None]]] = None,
        solve_fn: Optional[Callable[[RunState], Awaitable[None]]] = None,
        debug_fn: Optional[Callable[[RunState], Awaitable[None]]] = None,
        analyze_fn: Optional[Callable[[RunState], Awaitable[ResearchReport]]] = None,
        plot_enabled: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.team = team
        self.verifier = verifier or DeterministicVerifier()
        self._formulate_fn = formulate_fn
        self._solve_fn = solve_fn
        self._debug_fn = debug_fn
        self._analyze_fn = analyze_fn
        self.plot_enabled = plot_enabled

    def _ensure_team(self) -> ResearchTeam:
        if self.team is None:
            self.team = build_research_team(settings=self.settings)
        return self.team

    async def run_streamed(
        self,
        user_prompt: str,
        *,
        state: Optional[RunState] = None,
        approval_handler: Optional[ApprovalHandler] = None,
        baseline_value: Optional[float] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[StreamEvent]:
        """以统一 StreamEvent 流式执行完整五阶段科研闭环（含实时任务清单、协作式取消打断与最多 3 轮排障）。"""
        run_state = state or RunState()
        run_state.reset_for_new_problem(user_prompt)
        tracer = get_active_tracing_processor()

        steps: list[dict[str, str]] = [
            {"title": "文献检索与 SymPy 符号推导", "status": "in_progress"},
            {"title": "求解范式路由与模板选型", "status": "pending"},
            {"title": "白盒模板适配与 CUDA 沙盒求解", "status": "pending"},
            {"title": "确定性物理与博弈硬校验", "status": "pending"},
            {"title": "实验出图与科研报告审计", "status": "pending"},
        ]

        def _sync_steps(agent_label: str) -> StreamEvent:
            cleaned = run_state.set_task_steps(steps, manual=True)
            return StreamEvent(
                event_type="task_list",
                agent_name=agent_label,
                stage=run_state.current_stage,
                content="",
                metadata={"steps": cleaned},
            )

        def _is_cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        def _cancel_events(agent_label: str) -> list[StreamEvent]:
            for item in steps:
                if item["status"] == "in_progress":
                    item["status"] = "cancelled"
            return [
                _sync_steps(agent_label),
                StreamEvent(
                    event_type="cancelled",
                    agent_name=agent_label,
                    stage="已取消",
                    content="五阶段求解任务已由用户打断取消。",
                    metadata={"run_state_summary": run_state.compact_summary()},
                ),
            ]

        # ---------- Stage 1: 文献检索 + Formulator 理论建模与 SymPy 符号推导 ----------
        run_state.record_stage("stage1_formulation")
        yield _sync_steps("Formulator")
        yield StreamEvent(
            event_type="stage_change",
            agent_name="Formulator",
            stage="1/5 理论建模与符号推导",
            content="正在查阅本地文献库并调用 SymPy 推导理论方程...",
        )
        if self._formulate_fn is not None:
            await self._formulate_fn(run_state)
        else:
            team = self._ensure_team()
            form_prompt = (
                f"用户科研任务：\n{user_prompt}\n\n"
                "请高效完成，不要重复空搜：\n"
                "1) 最多调用 1 次 `search_research_literature` 查相关定理或算例参考（不必先列文献目录，未命中直接继续）；\n"
                "2) 立即调用 `derive_optimal_control_system` 用 SymPy 精确推导 Hamiltonian、伴随方程、最优控制律和 HJB/HJI 方程，"
                "调用时请把 `time_span`、`initial_state`、`parameters`、`control_bounds` 一次填齐（工具会自动同步至共享白板）；\n"
                "3) 推导状态为 ok 后直接简要汇报即可结束。"
            )
            async for ev in stream_agent_turn(
                team.formulator,
                form_prompt,
                run_state=run_state,
                max_turns=10,
                approval_handler=approval_handler,
                cancel_event=cancel_event,
                reset_task_steps=False,
            ):
                if ev.event_type in ("tool_call", "guardrail", "error"):
                    yield ev
        if _is_cancelled():
            for cev in _cancel_events("Formulator"):
                yield cev
            return

        # 确定性兜底：确认 Formulator 已抽取基本数学结构并补齐 SymPy 推导
        if run_state.problem_spec is None:
            msg = "Formulator 未能生成有效的 ProblemSpec，请补充更清晰的动力学与代价定义。"
            yield StreamEvent(event_type="error", agent_name="Formulator", stage="stage1_formulation", content=msg)
            yield StreamEvent(event_type="done", agent_name="WorkflowEngine", stage="failed", content=msg)
            return

        spec = run_state.problem_spec
        missing_fields: list[str] = list(spec.missing_info)
        if not spec.state_vars:
            missing_fields.append("缺少状态变量 state_vars")
        if not spec.dynamics_exprs:
            missing_fields.append("缺少动力学方程 dynamics_exprs")
        if not spec.running_cost_expr.strip() and spec.terminal_cost_expr.strip() in ("", "0"):
            missing_fields.append("运行代价与终端代价不能同时为空")
        if not spec.is_well_posed or missing_fields:
            dedup = list(dict.fromkeys(missing_fields))
            msg = "当前 ProblemSpec 仍缺少必要数学定义，请补充后再继续求解：" + "；".join(dedup)
            yield StreamEvent(
                event_type="error",
                agent_name="Formulator",
                stage="stage1_formulation",
                content=msg,
                metadata={"missing_info": dedup},
            )
            yield StreamEvent(event_type="done", agent_name="WorkflowEngine", stage="failed", content=msg)
            return

        if run_state.symbolic_derivation is None:
            run_state.symbolic_derivation = derive_symbolic_system(run_state.problem_spec)

        # ---------- Stage 2: 确定性范式路由 ----------
        steps[0]["status"] = "done"
        steps[1]["status"] = "in_progress"
        run_state.record_stage("stage2_routing")
        yield _sync_steps("Router")
        run_state.routing_plan = route_problem(run_state.problem_spec)
        yield StreamEvent(
            event_type="stage_change",
            agent_name="Router",
            stage="2/5 求解范式路由",
            content=(
                f"选定主范式 {run_state.routing_plan.primary_paradigm}，"
                f"白盒模板 {run_state.routing_plan.template_ids}，"
                f"备选降级序列 {run_state.routing_plan.fallback_sequence}。"
            ),
            metadata=run_state.routing_plan.model_dump(mode="json"),
        )

        # ---------- Stage 3: Solver 白盒模板与 CUDA 沙盒执行 ----------
        steps[1]["status"] = "done"
        steps[2]["status"] = "in_progress"
        run_state.record_stage("stage3_solving")
        yield _sync_steps("Solver")
        yield StreamEvent(
            event_type="stage_change",
            agent_name="Solver",
            stage="3/5 白盒模板与沙盒求解",
            content=f"正在基于模板 {run_state.routing_plan.template_ids[0]} 适配参数并提交 CUDA 沙盒运行...",
        )
        if self._solve_fn is not None:
            await self._solve_fn(run_state)
        else:
            team = self._ensure_team()
            solve_prompt = (
                f"请严格按以下建模契约与符号推导，直接调用 `read_solver_template` 读取白盒模板 `{run_state.routing_plan.template_ids[0]}`"
                "（不必先列模板目录），只修改 `# [AGENT_EDIT_ZONE]` 到 `# [END_AGENT_EDIT_ZONE]` 区域并提交 `run_in_cuda_sandbox` 运行：\n"
                f"ProblemSpec: {run_state.problem_spec.model_dump_json()}\n"
                f"SymbolicDerivation: {run_state.symbolic_derivation.model_dump_json()}\n"
                "务必完整写出标准三件套（solution_artifact.npz, policy_eval.py, metrics.json），跑完后直接汇报 run_id 与 metrics 摘要。"
            )
            async for ev in stream_agent_turn(
                team.solver,
                solve_prompt,
                run_state=run_state,
                max_turns=14,
                approval_handler=approval_handler,
                cancel_event=cancel_event,
                reset_task_steps=False,
            ):
                if ev.event_type in ("tool_call", "approval_required", "guardrail", "error"):
                    yield ev
        if _is_cancelled():
            for cev in _cancel_events("Solver"):
                yield cev
            return

        # ---------- Stage 4: 确定性 Hard Gate 校验 + 最多 3 轮 Debugger 自修复闭环 ----------
        steps[2]["status"] = "done"
        steps[3]["status"] = "in_progress"
        run_state.record_stage("stage4_verification")
        yield _sync_steps("DeterministicVerifier")
        yield StreamEvent(
            event_type="stage_change",
            agent_name="DeterministicVerifier",
            stage="4/5 确定性物理硬校验",
            content="正在对沙盒产物执行独立 DOP853 闭环积分、守恒律、残差与均衡检验...",
        )

        while True:
            if not run_state.artifacts_dir:
                v_report = VerificationReport(
                    passed=False,
                    failed_checks=["artifacts_missing"],
                    metrics={},  # type: ignore[arg-type]
                    error_category="E0_RUNTIME_CRASH",
                    diagnostic_summary=f"沙盒未产出有效产物目录。最近报错：{run_state.latest_stderr[:400]}",
                    actionable_fix_hints=["检查沙盒脚本语法或运行错误，重新提交完整白盒模板。"],
                )
            else:
                v_report = self.verifier.verify(
                    run_state.problem_spec,
                    run_state.artifacts_dir,
                    derivation=run_state.symbolic_derivation,
                    baseline_value=baseline_value,
                )

            run_state.verification_report = v_report
            if tracer is not None:
                tracer.log_custom_event(
                    "stage4_verification_result",
                    {
                        "debug_round": run_state.debug_round,
                        "passed": v_report.passed,
                        "error_category": v_report.error_category,
                        "failed_checks": v_report.failed_checks,
                    },
                )

            if v_report.passed:
                for it in steps:
                    if it["status"] == "in_progress":
                        it["status"] = "done"
                yield _sync_steps("DeterministicVerifier")
                yield StreamEvent(
                    event_type="stage_change",
                    agent_name="DeterministicVerifier",
                    stage="4/5 硬校验通过",
                    content="全部适用确定性校验通过（Hard Gate PASS）。",
                    metadata=v_report.model_dump(mode="json"),
                )
                break

            if run_state.debug_round >= run_state.max_debug_rounds:
                for it in steps:
                    if it["status"] == "in_progress":
                        it["status"] = "failed"
                yield _sync_steps("Debugger")
                yield StreamEvent(
                    event_type="stage_change",
                    agent_name="Debugger",
                    stage="4/5 排障预算耗尽",
                    content=(
                        f"已完成 {run_state.debug_round}/{run_state.max_debug_rounds} 轮排障仍未通过校验，"
                        f"主归因 {v_report.error_category}，将如实进入报告汇总。"
                    ),
                    metadata=v_report.model_dump(mode="json"),
                )
                break

            # 进入下一轮 Debugger 自修复
            run_state.debug_round += 1
            for it in steps:
                if it["status"] == "in_progress":
                    it["status"] = "done"
            steps.insert(
                len(steps) - 1,
                {
                    "title": f"Debugger 物理排障自修复（第 {run_state.debug_round}/{run_state.max_debug_rounds} 轮）",
                    "status": "in_progress",
                },
            )
            run_state.record_stage(f"stage4_debug_round_{run_state.debug_round}")
            yield _sync_steps("Debugger")
            yield StreamEvent(
                event_type="agent_handoff",
                agent_name="Debugger",
                stage=f"4/5 排障自修复第 {run_state.debug_round}/{run_state.max_debug_rounds} 轮",
                content=(
                    f"校验未通过（归因 {v_report.error_category}，失败项 {v_report.failed_checks}），"
                    f"移交 Debugger 执行第 {run_state.debug_round} 轮诊断与补丁重跑。"
                ),
            )
            if self._debug_fn is not None:
                await self._debug_fn(run_state)
            else:
                team = self._ensure_team()
                fallback_hint = (
                    f"如当前范式反复受阻，可切换备选范式序列：{run_state.routing_plan.fallback_sequence}。"
                    if run_state.debug_round >= 2 and run_state.routing_plan
                    else ""
                )
                debug_prompt = (
                    f"当前为第 {run_state.debug_round}/{run_state.max_debug_rounds} 轮排障。\n"
                    f"ProblemSpec: {run_state.problem_spec.model_dump_json()}\n"
                    f"SymbolicDerivation: {run_state.symbolic_derivation.model_dump_json()}\n"
                    f"VerificationReport: {v_report.model_dump_json()}\n"
                    f"最近沙盒报错摘要: {run_state.latest_stderr[:800]}\n"
                    f"{fallback_hint}\n"
                    "请先查排障经验卡（corpus_type='pitfall_card'），定位根因后修正代码并提交 `run_in_cuda_sandbox` 重跑。"
                )
                async for ev in stream_agent_turn(
                    team.debugger,
                    debug_prompt,
                    run_state=run_state,
                    max_turns=16,
                    approval_handler=approval_handler,
                    cancel_event=cancel_event,
                    reset_task_steps=False,
                ):
                    if ev.event_type in ("tool_call", "approval_required", "guardrail", "error"):
                        yield ev
            if _is_cancelled():
                for cev in _cancel_events("Debugger"):
                    yield cev
                return

        # ---------- Stage 5: Matplotlib 出图 + Analyst 科研报告 + OutputGuardrail 硬核验 ----------
        steps[-1]["status"] = "in_progress"
        run_state.record_stage("stage5_analysis")
        yield _sync_steps("Analyst")
        yield StreamEvent(
            event_type="stage_change",
            agent_name="Analyst",
            stage="5/5 科研出图与报告审计",
            content="正在生成 Matplotlib 实验曲线图并撰写经数值真值审计的科研报告...",
        )

        # 自动在当前 run_id 下跑出版级绘图模板（纯确定性，零额外 Token 浪费）
        if self.plot_enabled and run_state.run_id and run_state.artifacts_dir:
            plot_tpl = get_templates_dir() / "tpl_plot_report.py"
            if plot_tpl.is_file() and (Path(run_state.artifacts_dir) / "solution_artifact.npz").is_file():
                plot_res = get_default_sandbox().execute(
                    plot_tpl.read_text(encoding="utf-8"),
                    run_id=run_state.run_id,
                    timeout_seconds=45.0,
                )
                if plot_res.figure_files:
                    run_state.figure_paths = list(dict.fromkeys(run_state.figure_paths + plot_res.figure_files))

        narrative_text = ""
        if self._analyze_fn is not None:
            report = await self._analyze_fn(run_state)
            run_state.research_report = report
            narrative_text = report.markdown_body
        else:
            team = self._ensure_team()
            figs_ready_note = (
                "Matplotlib 实验曲线图已由确定性模板自动生成并保存在下方 FigurePaths 中，本次你无需再调用沙盒或重复绘图，请直接撰写报告。"
                if run_state.figure_paths
                else "如需补充绘图可调用沙盒，否则直接基于现有数据撰写报告。"
            )
            analyst_prompt = (
                "请基于以下全部已落盘的真实数据，用自然平实、像科研同行讨论一样的中文写一份简明科研分析总结（约 150 到 350 字），"
                "明确区分确定性校验支撑的结论、经验观察与适用边界，所有数字必须与 VerificationReport 和 LatestMetrics 完全一致，"
                f"禁止使用 Markdown 粗体符号或破折号。\n{figs_ready_note}\n"
                f"ProblemSpec: {run_state.problem_spec.model_dump_json()}\n"
                f"SymbolicDerivation: {run_state.symbolic_derivation.model_dump_json()}\n"
                f"VerificationReport: {run_state.verification_report.model_dump_json()}\n"
                f"LatestMetrics: {json.dumps(run_state.latest_metrics or {}, ensure_ascii=False)}\n"
                f"FigurePaths: {run_state.figure_paths}\n"
                f"Citations: {run_state.literature_citations}"
            )
            chunks: list[str] = []
            async for ev in stream_agent_turn(
                team.analyst,
                analyst_prompt,
                run_state=run_state,
                max_turns=10,
                approval_handler=approval_handler,
                cancel_event=cancel_event,
                reset_task_steps=False,
            ):
                if ev.event_type == "text_delta":
                    chunks.append(ev.content)
                    yield ev
                elif ev.event_type in ("tool_call", "guardrail", "error"):
                    yield ev
            if _is_cancelled():
                for cev in _cancel_events("Analyst"):
                    yield cev
                return
            narrative_text = "".join(chunks).strip()
            run_state.research_report = _build_research_report_from_state(run_state, narrative_text)

        # 第三层 OutputGuardrail 确定性兜底复核（防 E6 数值幻觉）
        out_audit = audit_report_numerical_fidelity(
            claimed_metrics=run_state.research_report.claimed_metrics if run_state.research_report else None,
            verification_report=run_state.verification_report,
            latest_metrics=run_state.latest_metrics,
            report_verification_passed=(
                run_state.research_report.verification_passed if run_state.research_report else None
            ),
            text_body=narrative_text,
        )
        if not out_audit.passed:
            run_state.last_guardrail_event = out_audit.summary
            if tracer is not None:
                tracer.log_custom_event("workflow_output_guardrail_blocked", out_audit.model_dump(mode="json"))
            yield StreamEvent(
                event_type="guardrail",
                agent_name="OutputGuardrail",
                stage="stage5_output_guardrail",
                content=out_audit.summary,
                metadata=out_audit.model_dump(mode="json"),
            )

        steps[-1]["status"] = "done" if out_audit.passed else "failed"
        yield _sync_steps("WorkflowEngine")

        yield StreamEvent(
            event_type="done",
            agent_name="WorkflowEngine",
            stage="completed",
            content=narrative_text,
            metadata={"run_state_summary": run_state.compact_summary(), "output_audit_passed": out_audit.passed},
        )
