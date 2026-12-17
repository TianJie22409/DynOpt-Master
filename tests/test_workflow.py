"""第 5 关零 Token 单元测试：7 人团队拓扑、MiniMax 兼容性、确定性路由与 WorkflowEngine 五阶段状态机。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
from agents import FunctionTool, Handoff

from dynopt.agents import build_research_team
from dynopt.context import RunState
from dynopt.sandbox import LocalCudaSandbox, get_templates_dir
from dynopt.schemas import BoxConstraint, ProblemSpec, ResearchReport, VerificationReport
from dynopt.tools.symbolic import derive_symbolic_system
from dynopt.workflow import WorkflowEngine, route_problem


# ============================================================================
# 1. 7 人科研团队拓扑与 MiniMax 兼容铁律核验（零 Token）
# ============================================================================


def test_seven_agent_team_topology_and_minimax_compatibility() -> None:
    """验证完整 7 位专家均已接入，且全部工具与双向 handoff 满足 MiniMax 铁律。"""
    team = build_research_team(model="dummy-minimax-model")

    names = [ag.name for ag in team.all_agents]
    assert names == [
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

    # 验证 Coordinator 挂载了 3 个 as_tool 与 5 个专家 handoff
    coord_tool_names = {t.name for t in team.coordinator.tools if isinstance(t, FunctionTool)}
    assert {"call_formulator", "call_solver", "call_analyst"}.issubset(coord_tool_names)
    assert "delete_indexed_literature" in coord_tool_names

    coord_handoff_names = {h.tool_name for h in team.coordinator.handoffs if isinstance(h, Handoff)}
    assert coord_handoff_names == {
        "transfer_to_coder",
        "transfer_to_debugger",
        "transfer_to_illustrator",
        "transfer_to_paper_writer",
        "transfer_to_reviewer",
    }

    # 验证双向 handoff：五位独立专家均可交回 Coordinator
    for specialist in (team.coder, team.debugger, team.illustrator, team.paper_writer, team.reviewer):
        h_names = {h.tool_name for h in specialist.handoffs if isinstance(h, Handoff)}
        assert "transfer_to_coordinator" in h_names

    # 全员铁律体检：每个 FunctionTool 和 Handoff 必须是 strict_json_schema=False + 纯 ASCII 英文名
    for ag in team.all_agents:
        for t in ag.tools:
            if isinstance(t, FunctionTool):
                assert t.strict_json_schema is False, f"{ag.name}.{t.name} 未关闭 strict_json_schema"
                assert t.name.isascii(), f"{ag.name}.{t.name} 含非 ASCII 字符"
        for h in ag.handoffs:
            if isinstance(h, Handoff):
                assert h.strict_json_schema is False, f"{ag.name} handoff {h.tool_name} 未关闭 strict_json_schema"
                assert h.tool_name.isascii(), f"{ag.name} handoff {h.tool_name} 含非 ASCII 字符"

    # 验证护栏挂载点到位（过严正则 InputGuardrail 已移除并列入 README 待做，OutputGuardrail 保持挂载）
    assert len(team.coordinator.input_guardrails) == 0
    assert len(team.coordinator.output_guardrails) >= 1
    assert len(team.coder.output_guardrails) >= 1
    assert len(team.analyst.output_guardrails) >= 1
    assert len(team.paper_writer.output_guardrails) >= 1
    assert len(team.reviewer.output_guardrails) >= 1


def test_run_state_compact_summary_keeps_context_lightweight() -> None:
    """共享白板 compact_summary 仅返回路径指针与关键指标，绝不塞大段源码或数组。"""
    state = RunState()
    state.reset_for_new_problem("求解 1D LQR 问题")
    state.run_id = "run_demo_001"
    state.artifacts_dir = "runs/run_demo_001"
    state.latest_code = "x = 1\n" * 500
    state.latest_metrics = {"J_total": 1.648, "wall_time_sec": 0.42}

    summary = state.compact_summary()
    assert summary["run_id"] == "run_demo_001"
    assert summary["artifacts_dir"] == "runs/run_demo_001"
    assert "latest_code" not in summary
    assert summary["latest_metrics"]["J_total"] == pytest.approx(1.648)


# ============================================================================
# 2. 确定性范式路由器测试（覆盖 5 领域 + 神经算子）
# ============================================================================


def test_route_problem_deterministic_across_all_paradigms() -> None:
    """验证 route_problem 能根据 ProblemSpec 数学特征零歧义选定对应白盒模板。"""
    # L1 线性-二次型 -> lqr_riccati
    lqr = ProblemSpec(
        problem_id="l1",
        title="1D LQR",
        problem_type="optimal_control",
        horizon_type="finite",
        state_vars=["x"],
        control_vars=["u"],
        dynamics_exprs=["-x + u"],
        running_cost_expr="2*x**2 + u**2",
        is_linear_quadratic=True,
    )
    assert route_problem(lqr).primary_paradigm == "lqr_riccati"

    # L2 低维光滑非线性无盒约束 -> bvp_pmp
    duffing = ProblemSpec(
        problem_id="l2",
        title="Duffing",
        problem_type="optimal_control",
        horizon_type="finite",
        state_vars=["x1", "x2"],
        control_vars=["u"],
        dynamics_exprs=["x2", "-x1 - 0.5*x1**3 + u"],
        running_cost_expr="x1**2 + x2**2 + u**2",
    )
    assert route_problem(duffing).primary_paradigm == "bvp_pmp"

    # 带硬控制饱和约束 -> direct_collocation
    saturated = duffing.model_copy(
        update={"control_bounds": [BoxConstraint(var_name="u", lower=-1.0, upper=1.0)]}
    )
    assert route_problem(saturated).primary_paradigm == "direct_collocation"

    # 2D 非线性零和博弈 -> pinn_hjb_hji；4D 零和博弈 -> rl_self_play
    game_2d = ProblemSpec(
        problem_id="g2",
        title="2D Game",
        problem_type="zero_sum_game",
        horizon_type="finite",
        state_vars=["x1", "x2"],
        control_vars=["u"],
        disturbance_vars=["d"],
        dynamics_exprs=["x2", "-x1**3 + u + d"],
        running_cost_expr="x1**2 + u**2 - 4*d**2",
    )
    assert route_problem(game_2d).primary_paradigm == "pinn_hjb_hji"

    game_4d = game_2d.model_copy(
        update={
            "state_vars": ["x1", "x2", "x3", "x4"],
            "dynamics_exprs": ["x2", "-x1 + u", "x4", "-x3 + d"],
        }
    )
    assert route_problem(game_4d).primary_paradigm == "rl_self_play"

    # PDE 控制 -> pde_adjoint_collocation
    pde = ProblemSpec(
        problem_id="pde",
        title="1D Heat",
        problem_type="pde_control",
        horizon_type="finite",
        state_vars=["y"],
        spatial_vars=["xi1"],
        control_vars=["u"],
        dynamics_exprs=["0.1*y_xi1_xi1 + u"],
        running_cost_expr="y**2 + u**2",
    )
    assert route_problem(pde).primary_paradigm == "pde_adjoint_collocation"

    # 低维随机 -> pinn_stochastic_hjb；高维随机(>=5D) -> deep_bsde
    stoch_1d = ProblemSpec(
        problem_id="s1",
        title="1D Stochastic",
        problem_type="stochastic_control",
        horizon_type="finite",
        state_vars=["x"],
        control_vars=["u"],
        dynamics_exprs=["-x + u"],
        diffusion_exprs=["0.3"],
        running_cost_expr="x**2 + u**2",
    )
    assert route_problem(stoch_1d).primary_paradigm == "pinn_stochastic_hjb"

    stoch_6d = stoch_1d.model_copy(
        update={
            "state_vars": [f"x{i}" for i in range(1, 7)],
            "dynamics_exprs": [f"-x{i} + u" for i in range(1, 7)],
        }
    )
    assert route_problem(stoch_6d).primary_paradigm == "deep_bsde"

    # MFG -> mfg_hjb_fpk_pinn
    mfg = ProblemSpec(
        problem_id="mfg",
        title="1D MFG",
        problem_type="mean_field_game",
        horizon_type="finite",
        state_vars=["x"],
        control_vars=["u"],
        dynamics_exprs=["u"],
        diffusion_exprs=["0.2"],
        mean_field_coupling_expr="m",
        running_cost_expr="u**2",
    )
    assert route_problem(mfg).primary_paradigm == "mfg_hjb_fpk_pinn"

    # 参数族泛化 -> 物理信息神经算子
    piol_ode = duffing.model_copy(update={"parameter_family": {"alpha": [0.1, 1.0]}})
    assert route_problem(piol_ode).primary_paradigm == "pi_deeponet"
    piol_pde = pde.model_copy(update={"input_function_family": "initial_profile_grf"})
    assert route_problem(piol_pde).primary_paradigm == "pi_fno"


# ============================================================================
# 3. WorkflowEngine 确定性五阶段状态机测试（零 Token 钩子 + 真实物理校验器）
# ============================================================================


def _make_2d_lqr_spec() -> ProblemSpec:
    """与 templates/tpl_lqr_riccati.py 默认算例严格一致的 2D 阻尼谐振子 LQR 契约。"""
    return ProblemSpec(
        problem_id="lqr_2d_stage5",
        title="2D Finite-Horizon Damped Oscillator LQR",
        problem_type="optimal_control",
        horizon_type="finite",
        time_span=(0.0, 5.0),
        state_vars=["x1", "x2"],
        control_vars=["u"],
        dynamics_exprs=["x2", "-x1 - 0.2*x2 + u"],
        running_cost_expr="0.5*(x1**2 + x2**2 + u**2)",
        terminal_cost_expr="0.5*(x1**2 + x2**2)",
        initial_state=[1.0, 0.0],
        is_autonomous=True,
        is_linear_quadratic=True,
    )


def _run_real_lqr_template_in_tmp(tmp_path: Path, run_id: str) -> tuple[str, dict]:
    """在临时目录真实跑一遍 LQR 白盒模板，产生 100% 真值三件套产物（零 Token）。"""
    sandbox = LocalCudaSandbox.from_settings(runs_dir=tmp_path / "runs")
    code = (get_templates_dir() / "tpl_lqr_riccati.py").read_text(encoding="utf-8")
    res = sandbox.execute(code, run_id=run_id, timeout_seconds=45.0)
    assert res.success is True, res.stderr_tail
    return res.artifacts_dir, dict(res.metrics or {})


def test_workflow_engine_does_not_preblock_exploratory_input_before_stage1() -> None:
    """移除过严正则 InputGuardrail 后，探索性求解请求直接进入 Stage 1 交由 Formulator 语义处理。"""
    called = {"stage1": False}

    async def should_run(_state: RunState) -> None:
        called["stage1"] = True

    engine = WorkflowEngine(formulate_fn=should_run, plot_enabled=False)

    async def _collect():
        return [ev async for ev in engine.run_streamed("帮我求解一个最优控制问题，算出轨迹")]

    events = asyncio.run(_collect())
    assert called["stage1"] is True
    assert not any(ev.event_type == "guardrail" and ev.stage == "input_guardrail" for ev in events)
    assert events[-1].event_type == "done"


def test_workflow_engine_pass_path_zero_token(tmp_path: Path) -> None:
    """路径 A（一次通过）：Stage 1 -> 2 -> 3 -> 4 PASS -> 5 审计通过，debug_round=0。"""
    spec = _make_2d_lqr_spec()
    deriv = derive_symbolic_system(spec)
    artifacts_dir, metrics = _run_real_lqr_template_in_tmp(tmp_path, "wf_pass_lqr")

    async def fake_formulate(st: RunState) -> None:
        st.problem_spec = spec
        st.symbolic_derivation = deriv

    async def fake_solve(st: RunState) -> None:
        st.run_id = "wf_pass_lqr"
        st.artifacts_dir = artifacts_dir
        st.latest_metrics = metrics

    async def fake_analyze(st: RunState) -> ResearchReport:
        assert st.verification_report is not None and st.verification_report.passed is True
        return ResearchReport(
            problem_id=spec.problem_id,
            verification_passed=True,
            claimed_metrics={"J_total": float(metrics["J_total"])},
            verified_conclusions=["确定性校验通过。"],
            empirical_observations=[],
            limitations_and_failure_modes=[],
            citations=[],
            figure_paths=[],
            markdown_body=f"本次 2D LQR 求解完成，J_total = {metrics['J_total']:.4f}，物理校验全部通过。",
        )

    state = RunState()
    engine = WorkflowEngine(
        formulate_fn=fake_formulate,
        solve_fn=fake_solve,
        analyze_fn=fake_analyze,
        plot_enabled=False,
    )

    async def _collect():
        return [
            ev
            async for ev in engine.run_streamed(
                "求解 1D 有限时域 LQR：dx/dt = -x + u，代价 L = 2*x^2 + u^2，终端 Phi = x^2，x(0) = 1.5，T = 2",
                state=state,
            )
        ]

    events = asyncio.run(_collect())
    assert state.debug_round == 0
    assert state.routing_plan is not None and state.routing_plan.primary_paradigm == "lqr_riccati"
    assert state.verification_report is not None and state.verification_report.passed is True
    assert not any(ev.event_type == "guardrail" for ev in events)
    assert events[-1].event_type == "done"
    assert events[-1].metadata["output_audit_passed"] is True


def test_workflow_engine_debugger_self_repair_on_round_1_zero_token(tmp_path: Path) -> None:
    """路径 B（首轮校验失败 -> Debugger 第 1 轮修复 -> 复验 PASS）。"""
    spec = _make_2d_lqr_spec()
    deriv = derive_symbolic_system(spec)
    good_dir, good_metrics = _run_real_lqr_template_in_tmp(tmp_path, "wf_repair_good")
    bad_dir, bad_metrics = _run_real_lqr_template_in_tmp(tmp_path, "wf_repair_bad")

    # 故意破坏 bad_dir 的轨迹数组（制造动力学 rollout 违例），触发 Stage 4 FAIL
    npz_path = Path(bad_dir) / "solution_artifact.npz"
    data = dict(np.load(npz_path, allow_pickle=False))
    data["x"] = data["x"] + 5.0
    np.savez(npz_path, **data)

    async def fake_formulate(st: RunState) -> None:
        st.problem_spec = spec
        st.symbolic_derivation = deriv

    async def fake_solve_bad(st: RunState) -> None:
        st.run_id = "wf_repair_bad"
        st.artifacts_dir = bad_dir
        st.latest_metrics = bad_metrics

    async def fake_debug_fix(st: RunState) -> None:
        # 模拟 Debugger 定位误差后用正确参数重跑并更新产物目录
        st.run_id = "wf_repair_good"
        st.artifacts_dir = good_dir
        st.latest_metrics = good_metrics

    async def fake_analyze(st: RunState) -> ResearchReport:
        return ResearchReport(
            problem_id=spec.problem_id,
            verification_passed=bool(st.verification_report and st.verification_report.passed),
            claimed_metrics={"J_total": float(good_metrics["J_total"])},
            verified_conclusions=["经第 1 轮排障修复后确定性校验通过。"],
            empirical_observations=[],
            limitations_and_failure_modes=[],
            citations=[],
            figure_paths=[],
            markdown_body=f"首轮失败后经 Debugger 修复，最终 J_total = {good_metrics['J_total']:.4f}。",
        )

    state = RunState()
    engine = WorkflowEngine(
        formulate_fn=fake_formulate,
        solve_fn=fake_solve_bad,
        debug_fn=fake_debug_fix,
        analyze_fn=fake_analyze,
        plot_enabled=False,
    )

    async def _collect():
        return [
            ev
            async for ev in engine.run_streamed(
                "求解 1D LQR dx/dt = -x + u, L = 2*x^2 + u^2",
                state=state,
            )
        ]

    events = asyncio.run(_collect())
    assert state.debug_round == 1
    assert state.verification_report is not None and state.verification_report.passed is True
    assert any(ev.event_type == "agent_handoff" and ev.agent_name == "Debugger" for ev in events)
    assert events[-1].metadata["output_audit_passed"] is True


def test_workflow_engine_halts_honestly_after_3_debug_rounds_zero_token(tmp_path: Path) -> None:
    """路径 C（连续 3 轮排障仍失败 -> 严格停机不死循环，诚实报告 FAIL）。"""
    spec = _make_2d_lqr_spec()
    deriv = derive_symbolic_system(spec)
    bad_dir, bad_metrics = _run_real_lqr_template_in_tmp(tmp_path, "wf_always_bad")

    npz_path = Path(bad_dir) / "solution_artifact.npz"
    data = dict(np.load(npz_path, allow_pickle=False))
    data["x"] = data["x"] + 8.0
    np.savez(npz_path, **data)

    debug_calls = {"count": 0}

    async def fake_formulate(st: RunState) -> None:
        st.problem_spec = spec
        st.symbolic_derivation = deriv

    async def fake_solve_bad(st: RunState) -> None:
        st.run_id = "wf_always_bad"
        st.artifacts_dir = bad_dir
        st.latest_metrics = bad_metrics

    async def fake_debug_still_bad(_st: RunState) -> None:
        debug_calls["count"] += 1

    async def fake_analyze_honest(st: RunState) -> ResearchReport:
        assert st.verification_report is not None and st.verification_report.passed is False
        return ResearchReport(
            problem_id=spec.problem_id,
            verification_passed=False,
            claimed_metrics={},
            verified_conclusions=["3 轮排障后仍未通过校验。"],
            empirical_observations=[],
            limitations_and_failure_modes=[],
            citations=[],
            figure_paths=[],
            markdown_body="本次求解未通过确定性校验，已记录失败归因。",
        )

    state = RunState()
    engine = WorkflowEngine(
        formulate_fn=fake_formulate,
        solve_fn=fake_solve_bad,
        debug_fn=fake_debug_still_bad,
        analyze_fn=fake_analyze_honest,
        plot_enabled=False,
    )

    async def _collect():
        return [
            ev
            async for ev in engine.run_streamed(
                "求解 1D LQR dx/dt = -x + u, L = 2*x^2 + u^2",
                state=state,
            )
        ]

    events = asyncio.run(_collect())
    assert debug_calls["count"] == 3
    assert state.debug_round == 3
    assert state.verification_report is not None and state.verification_report.passed is False
    assert state.research_report is not None and state.research_report.verification_passed is False
    assert events[-1].metadata["output_audit_passed"] is True


def test_workflow_engine_catches_tampered_analyst_report_with_output_guardrail(tmp_path: Path) -> None:
    """OutputGuardrail 核验：若 Analyst 篡改 J_total 数值，必触发 E6_INTERPRETATION_HALLUCINATION。"""
    spec = _make_2d_lqr_spec()
    deriv = derive_symbolic_system(spec)
    good_dir, good_metrics = _run_real_lqr_template_in_tmp(tmp_path, "wf_tamper_e6")

    async def fake_formulate(st: RunState) -> None:
        st.problem_spec = spec
        st.symbolic_derivation = deriv

    async def fake_solve(st: RunState) -> None:
        st.run_id = "wf_tamper_e6"
        st.artifacts_dir = good_dir
        st.latest_metrics = good_metrics

    async def fake_hallucinating_analyst(_st: RunState) -> ResearchReport:
        return ResearchReport(
            problem_id=spec.problem_id,
            verification_passed=True,
            claimed_metrics={"J_total": 999.99},
            verified_conclusions=["假装 J_total 很大"],
            empirical_observations=[],
            limitations_and_failure_modes=[],
            citations=[],
            figure_paths=[],
            markdown_body="本次求解得出 J_total = 999.99，校验全部通过。",
        )

    state = RunState()
    engine = WorkflowEngine(
        formulate_fn=fake_formulate,
        solve_fn=fake_solve,
        analyze_fn=fake_hallucinating_analyst,
        plot_enabled=False,
    )

    async def _collect():
        return [
            ev
            async for ev in engine.run_streamed(
                "求解 1D LQR dx/dt = -x + u, L = 2*x^2 + u^2",
                state=state,
            )
        ]

    events = asyncio.run(_collect())
    guard_events = [ev for ev in events if ev.event_type == "guardrail" and ev.agent_name == "OutputGuardrail"]
    assert len(guard_events) == 1
    assert guard_events[0].metadata["error_category"] == "E6_INTERPRETATION_HALLUCINATION"
    assert events[-1].metadata["output_audit_passed"] is False


def test_subagent_error_recovery_and_effort_capping_prevent_blind_retry_loops() -> None:
    """验证子专家超步数时可从 RunState 直接回收推导结果、不再返回黑盒报错，且子专家思考强度自动收敛。"""
    import json
    from agents import ModelSettings, RunContextWrapper
    from agents.exceptions import MaxTurnsExceeded
    from openai.types.shared import Reasoning

    from dynopt.agents.common import _make_subagent_error_handler

    # 1. Formulator 已写完白板但后续探针触发 MaxTurnsExceeded -> 自动回收白板结果并禁止盲重试
    spec = _make_2d_lqr_spec()
    deriv = derive_symbolic_system(spec)
    state_ok = RunState(problem_spec=spec, symbolic_derivation=deriv)
    handler = _make_subagent_error_handler("Formulator", "call_formulator")
    out_ok = json.loads(handler(RunContextWrapper(state_ok), MaxTurnsExceeded("Max turns (6) exceeded")))
    assert out_ok["status"] == "completed_via_run_state"
    assert out_ok["do_not_blind_retry"] is True
    assert out_ok["recovered_from_state"]["problem_spec"]["problem_id"] == spec.problem_id
    assert out_ok["recovered_from_state"]["symbolic_derivation"]["hamiltonian_expr"] == deriv.hamiltonian_expr

    # 2. 白板为空时触发 MaxTurnsExceeded -> 透传真实异常类型与防盲重试指引，绝不返回脱敏黑盒文本
    state_empty = RunState()
    out_err = json.loads(handler(RunContextWrapper(state_empty), MaxTurnsExceeded("Max turns (6) exceeded")))
    assert out_err["status"] == "subagent_failed"
    assert out_err["error_type"] == "MaxTurnsExceeded"
    assert out_err["do_not_blind_retry"] is True
    assert "An error occurred while running the tool." not in json.dumps(out_err, ensure_ascii=False)

    # 3. 高强度推理仅留给主控与排障/写稿，内部工具编排子专家自动降为 low，避免两层套娃拖慢
    team = build_research_team(
        model="fake-zero-token",
        model_settings=ModelSettings(reasoning=Reasoning(effort="high")),
    )
    assert team.coordinator.model_settings.reasoning is not None
    assert team.coordinator.model_settings.reasoning.effort == "high"
    assert team.coordinator.model_settings.max_tokens == 16384
    assert team.debugger.model_settings.reasoning is not None
    assert team.debugger.model_settings.reasoning.effort == "high"
    assert team.debugger.model_settings.max_tokens == 16384
    assert team.paper_writer.model_settings.reasoning is not None
    assert team.paper_writer.model_settings.reasoning.effort == "high"
    assert team.paper_writer.model_settings.max_tokens == 16384
    for sub in (team.formulator, team.solver, team.analyst, team.illustrator):
        assert sub.model_settings.reasoning is not None
        assert sub.model_settings.reasoning.effort == "low"
        assert sub.model_settings.max_tokens == 8192

    # 4. 验证 Formulator 的确定性早停钩子与 Coordinator 直连 SymPy 快车道
    from agents import FunctionToolResult
    from dynopt.agents.formulator import _stop_after_successful_derivation

    coord_tools = {t.name for t in team.coordinator.tools if isinstance(t, FunctionTool)}
    assert "derive_optimal_control_system" in coord_tools

    fake_tool = next(t for t in team.coordinator.tools if isinstance(t, FunctionTool) and t.name == "derive_optimal_control_system")
    res_ok = _stop_after_successful_derivation(
        RunContextWrapper(state_ok),
        [FunctionToolResult(tool=fake_tool, output='{"status": "ok", "symbolic_derivation": {}}', run_item=None)],  # type: ignore[arg-type]
    )
    assert res_ok.is_final_output is True
    res_err = _stop_after_successful_derivation(
        RunContextWrapper(state_empty),
        [FunctionToolResult(tool=fake_tool, output='{"status": "error", "message": "syntax"}', run_item=None)],  # type: ignore[arg-type]
    )
    assert res_err.is_final_output is False


def test_default_max_turns_budget_and_orphan_stripping(monkeypatch) -> None:
    """验证分层默认步数预算（Plan 24/12、Standard 120/30、Goal 320/40）、环境变量上限（500 步）及孤儿工具清理。"""
    from dynopt.budget import resolve_budget_config
    from dynopt.context_compact import validate_tool_call_pairing
    from dynopt.runner import (
        DEFAULT_MAX_TURNS,
        DEFAULT_SEGMENT_MAX_TURNS,
        _strip_orphan_tool_calls,
        resolve_default_max_turns,
        resolve_segment_max_turns,
    )

    assert DEFAULT_MAX_TURNS == 120
    assert DEFAULT_SEGMENT_MAX_TURNS == 30
    monkeypatch.delenv("DYNOPT_MAX_TURNS", raising=False)
    monkeypatch.delenv("DYNOPT_SEGMENT_MAX_TURNS", raising=False)
    assert resolve_default_max_turns() == DEFAULT_MAX_TURNS
    assert resolve_default_max_turns(15) == 15
    assert resolve_segment_max_turns() == DEFAULT_SEGMENT_MAX_TURNS
    assert resolve_segment_max_turns(20) == 20
    plan_cfg = resolve_budget_config(execution_mode="plan")
    std_cfg = resolve_budget_config(execution_mode="standard")
    goal_cfg = resolve_budget_config(execution_mode="goal")
    assert (plan_cfg.max_turns, plan_cfg.segment_max_turns) == (24, 12)
    assert (std_cfg.max_turns, std_cfg.segment_max_turns) == (120, 30)
    assert (goal_cfg.max_turns, goal_cfg.segment_max_turns) == (320, 40)

    monkeypatch.setenv("DYNOPT_MAX_TURNS", "64")
    assert resolve_default_max_turns() == 64

    monkeypatch.setenv("DYNOPT_MAX_TURNS", "999")
    assert resolve_default_max_turns() == 500

    monkeypatch.setenv("DYNOPT_SEGMENT_MAX_TURNS", "250")
    assert resolve_segment_max_turns() == 100

    monkeypatch.setenv("DYNOPT_MAX_TURNS", "not_a_number")
    assert resolve_default_max_turns() == DEFAULT_MAX_TURNS

    raw_history = [
        {"role": "user", "content": "请调研最优控制文献"},
        {"type": "function_call", "call_id": "call_ok", "name": "probe", "arguments": '{"step": 1}'},
        {"type": "function_call_output", "call_id": "call_ok", "output": "ok_1"},
        {"type": "function_call", "call_id": "call_orphan", "name": "probe", "arguments": '{"step": 2}'},
        {"type": "function_call_output", "call_id": "call_stray_out", "output": "orphan_out"},
    ]
    cleaned = _strip_orphan_tool_calls(raw_history)
    ok, issues = validate_tool_call_pairing(cleaned)
    assert ok is True, issues
    call_ids = [item.get("call_id") for item in cleaned if isinstance(item, dict) and item.get("call_id")]
    assert call_ids == ["call_ok", "call_ok"]


def test_max_turns_exceeded_graceful_synthesis_and_history_preservation() -> None:
    """验证触及 max_turns 上限时不再裸抛 error 中断，而是无工具收尾总结并完整保留所有工具历史供续跑。"""
    import json
    from typing import Any, AsyncIterator

    from agents import Agent, Model, ModelResponse, function_tool
    from agents.usage import Usage
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseTextDeltaEvent,
    )

    from dynopt.context_compact import validate_tool_call_pairing
    from dynopt.runner import stream_agent_turn

    @function_tool(strict_mode=False)
    def probe_step(step: int) -> str:
        """零 Token 确定性测试工具，模拟长链路调研中的多次工具检索。"""
        return json.dumps({"step": step, "finding": f"verified_metric_{step}"}, ensure_ascii=False)

    def _make_response(resp_id: str, output_items: list[Any]) -> Response:
        return Response(
            id=resp_id,
            created_at=0.0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="fake-zero-token",
            object="response",
            output=output_items,
            parallel_tool_calls=False,
            temperature=0.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            status="completed",
        )

    class _LoopThenSynthesizeModel(Model):
        def __init__(self, *, fail_synthesis: bool = False) -> None:
            self.turn = 0
            self.fail_synthesis = fail_synthesis
            self.synthesis_saw_tools: list[Any] | None = None
            self.synthesis_input_snapshot: Any = None
            self.synthesis_instructions: str = ""

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="resp_unused")

        async def stream_response(
            self,
            system_instructions: str | None,
            input: Any,
            model_settings: Any,
            tools: list[Any],
            output_schema: Any,
            handoffs: list[Any],
            tracing: Any,
            *,
            previous_response_id: str | None,
            conversation_id: str | None,
            prompt: Any,
        ) -> AsyncIterator[Any]:
            self.turn += 1
            if tools:
                fc = ResponseFunctionToolCall(
                    id=f"fc_{self.turn}",
                    call_id=f"call_probe_{self.turn}",
                    name="probe_step",
                    arguments=json.dumps({"step": self.turn}),
                    type="function_call",
                    status="completed",
                )
                yield ResponseCompletedEvent(
                    response=_make_response(f"resp_{self.turn}", [fc]),
                    sequence_number=1,
                    type="response.completed",
                )
                return

            # 无工具收尾阶段
            self.synthesis_saw_tools = list(tools)
            self.synthesis_input_snapshot = input
            self.synthesis_instructions = str(system_instructions or "")
            if self.fail_synthesis:
                raise RuntimeError("simulated transient synthesis failure")

            summary_text = (
                "阶段性总结：已完成前两步核查（verified_metric_1 与 verified_metric_2），"
                "所有中间结果已保留，回复继续即可接续。"
            )
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=summary_text,
                item_id="msg_synth",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
            msg = ResponseOutputMessage(
                id="msg_synth",
                role="assistant",
                status="completed",
                type="message",
                content=[ResponseOutputText(annotations=[], text=summary_text, type="output_text")],
            )
            yield ResponseCompletedEvent(
                response=_make_response("resp_synth", [msg]),
                sequence_number=2,
                type="response.completed",
            )

    # 场景 1：正常触发无工具收尾总结
    fake_model = _LoopThenSynthesizeModel(fail_synthesis=False)
    agent = Agent[RunState](
        name="Coordinator",
        instructions="你是科研总控测试智能体。",
        model=fake_model,
        tools=[probe_step],
    )
    state = RunState()

    async def _run_case(target_agent: Agent[RunState], st: RunState):
        return [ev async for ev in stream_agent_turn(target_agent, "帮我执行长链路调研", run_state=st, max_turns=2)]

    events = asyncio.run(_run_case(agent, state))
    assert not [ev for ev in events if ev.event_type == "error"]
    wrap_events = [
        ev for ev in events if ev.event_type == "stage_change" and ev.metadata.get("graceful_wrapup") is True
    ]
    assert len(wrap_events) == 1
    assert fake_model.synthesis_saw_tools == []
    assert "步数上限" in fake_model.synthesis_instructions
    serialized_in = json.dumps(fake_model.synthesis_input_snapshot, ensure_ascii=False, default=str)
    assert "verified_metric_1" in serialized_in and "verified_metric_2" in serialized_in

    done_ev = events[-1]
    assert done_ev.event_type == "done"
    assert done_ev.metadata.get("max_turns_reached") is True
    assert "verified_metric_1" in done_ev.content and "verified_metric_2" in done_ev.content
    saved_history = done_ev.metadata.get("input_list")
    assert isinstance(saved_history, list) and len(saved_history) >= 5
    ok, issues = validate_tool_call_pairing(saved_history)
    assert ok is True, issues
    assert "verified_metric_2" in json.dumps(saved_history, ensure_ascii=False, default=str)

    # 场景 2：收尾模型偶发网络异常 -> 仍降级输出确定性收尾文案且零历史丢失、不抛 error
    fake_model_fail = _LoopThenSynthesizeModel(fail_synthesis=True)
    agent_fail = Agent[RunState](
        name="Coordinator",
        instructions="你是科研总控测试智能体。",
        model=fake_model_fail,
        tools=[probe_step],
    )
    events_fail = asyncio.run(_run_case(agent_fail, RunState()))
    assert not [ev for ev in events_fail if ev.event_type == "error"]
    done_fail = events_fail[-1]
    assert done_fail.event_type == "done"
    assert done_fail.metadata.get("max_turns_reached") is True
    assert "继续" in done_fail.content
    saved_fail_history = done_fail.metadata.get("input_list")
    assert isinstance(saved_fail_history, list) and len(saved_fail_history) >= 5
    ok2, issues2 = validate_tool_call_pairing(saved_fail_history)
    assert ok2 is True, issues2


def test_paper_writer_workspace_tools_and_unknown_tool_self_healing() -> None:
    """验证 PaperWriter/Debugger 已配齐受权限保护的工作区工具，且任意 Agent 误调不存在工具时自动回传错误自愈不崩溃。"""
    import json
    from typing import Any, AsyncIterator

    from agents import Agent, Model, ModelResponse
    from agents.usage import Usage
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseTextDeltaEvent,
    )

    from dynopt.runner import stream_agent_turn

    # 1. 验证 PaperWriter 与 Debugger 已注册工作区读写/检索/终端工具，且全部遵守 MiniMax 铁律
    team = build_research_team(model="fake-zero-token")
    pw_tools = {t.name: t for t in team.paper_writer.tools if isinstance(t, FunctionTool)}
    dbg_tools = {t.name: t for t in team.debugger.tools if isinstance(t, FunctionTool)}
    for required_name in (
        "list_workspace_files",
        "read_workspace_file",
        "search_workspace_code",
        "edit_workspace_file",
        "run_workspace_command",
    ):
        assert required_name in pw_tools, f"PaperWriter missing {required_name}"
        assert pw_tools[required_name].strict_json_schema is False
        assert required_name in dbg_tools, f"Debugger missing {required_name}"
        assert dbg_tools[required_name].strict_json_schema is False

    # 2. 验证即使任意专家在交接后误调了不存在的工具，也不再抛出 ModelBehaviorError 硬崩溃，而是由 SDK 回传错误自愈
    def _make_resp(resp_id: str, output_items: list[Any]) -> Response:
        return Response(
            id=resp_id,
            created_at=0.0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="fake-zero-token",
            object="response",
            output=output_items,
            parallel_tool_calls=False,
            temperature=0.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            status="completed",
        )

    class _HallucinateUnknownToolModel(Model):
        def __init__(self) -> None:
            self.turn = 0
            self.second_turn_input: Any = None

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="resp_unused")

        async def stream_response(
            self,
            system_instructions: str | None,
            input: Any,
            model_settings: Any,
            tools: list[Any],
            output_schema: Any,
            handoffs: list[Any],
            tracing: Any,
            *,
            previous_response_id: str | None,
            conversation_id: str | None,
            prompt: Any,
        ) -> AsyncIterator[Any]:
            self.turn += 1
            if self.turn == 1:
                fc = ResponseFunctionToolCall(
                    id="fc_missing",
                    call_id="call_missing_1",
                    name="ghost_tool_not_in_agent",
                    arguments="{}",
                    type="function_call",
                    status="completed",
                )
                yield ResponseCompletedEvent(
                    response=_make_resp("resp_m1", [fc]),
                    sequence_number=1,
                    type="response.completed",
                )
                return

            self.second_turn_input = input
            answer = "已自动纠正误调用的工具，改用当前专员可用工具顺利完成响应。"
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=answer,
                item_id="msg_recover",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
            msg = ResponseOutputMessage(
                id="msg_recover",
                role="assistant",
                status="completed",
                type="message",
                content=[ResponseOutputText(annotations=[], text=answer, type="output_text")],
            )
            yield ResponseCompletedEvent(
                response=_make_resp("resp_m2", [msg]),
                sequence_number=2,
                type="response.completed",
            )

    fake_m = _HallucinateUnknownToolModel()
    pw_agent = Agent[RunState](
        name="PaperWriter",
        instructions="你是论文写作测试专家。",
        model=fake_m,
        tools=[],
    )

    async def _run():
        return [ev async for ev in stream_agent_turn(pw_agent, "帮我检查论文工程", run_state=RunState(), max_turns=4)]

    events = asyncio.run(_run())
    assert not [ev for ev in events if ev.event_type == "error"]
    assert fake_m.turn == 2
    assert "ghost_tool_not_in_agent" in json.dumps(fake_m.second_turn_input, ensure_ascii=False, default=str)
    assert events[-1].event_type == "done"
    assert "自动纠正" in events[-1].content


def test_runner_empty_reasoning_length_recovery_and_seamless_continuation() -> None:
    """全面验证空回复/纯思考静默断流自愈、finish_reason=length 异常恢复、长回复中途截断自动无缝续写与 RunState 跨轮恢复。"""
    import json
    from typing import Any, AsyncIterator

    from agents import Agent, Model, ModelResponse, ModelSettings, OpenAIChatCompletionsModel, function_tool
    from agents.exceptions import ModelBehaviorError
    from agents.usage import Usage
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseReasoningItem,
        ResponseTextDeltaEvent,
    )
    from openai.types.responses.response import IncompleteDetails
    from openai.types.responses.response_reasoning_item import Summary
    from openai.types.shared import Reasoning

    from dynopt.llm import ResilientChatCompletionsModel, _FinishReasonSpyStream
    from dynopt.runner import stream_agent_turn

    def _make_resp(
        resp_id: str,
        items: list[Any],
        *,
        status: str = "completed",
        incomplete_reason: str | None = None,
    ) -> Response:
        return Response(
            id=resp_id,
            created_at=0.0,
            error=None,
            incomplete_details=IncompleteDetails(reason=incomplete_reason) if incomplete_reason else None,  # type: ignore[arg-type]
            instructions=None,
            metadata={},
            model="fake-zero-token",
            object="response",
            output=items,
            parallel_tool_calls=False,
            temperature=0.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            status=status,  # type: ignore[arg-type]
        )

    def _msg_item(msg_id: str, text: str) -> ResponseOutputMessage:
        return ResponseOutputMessage(
            id=msg_id,
            role="assistant",
            status="completed",
            type="message",
            content=[ResponseOutputText(annotations=[], text=text, type="output_text")],
        )

    def _reasoning_item(rid: str, summary_text: str) -> ResponseReasoningItem:
        return ResponseReasoningItem(
            id=rid,
            summary=[Summary(text=summary_text, type="summary_text")],
            type="reasoning",
        )

    # 场景 A：首轮仅吐 reasoning 思考块、0 正文 0 工具（精准复现 MiniMax high 档静默断流） -> 自动降档 effort=low 并续跑输出完整回答
    class _ReasoningOnlyThenAnswerModel(Model):
        def __init__(self) -> None:
            self.calls = 0
            self.seen_settings: list[Any] = []
            self.seen_inputs: list[Any] = []

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, *, previous_response_id, conversation_id, prompt) -> AsyncIterator[Any]:
            self.calls += 1
            self.seen_settings.append(model_settings)
            self.seen_inputs.append(input)
            if self.calls == 1:
                yield ResponseCompletedEvent(
                    response=_make_resp("r1", [_reasoning_item("reas_1", "Thinking about delay Riccati...")]),
                    sequence_number=1,
                    type="response.completed",
                )
                return
            ans = "降档续跑成功：已给出输入时延广义 Riccati 推导与稳定判据。"
            yield ResponseTextDeltaEvent(content_index=0, delta=ans, item_id="m2", logprobs=[], output_index=0, sequence_number=1, type="response.output_text.delta")
            yield ResponseCompletedEvent(response=_make_resp("r2", [_msg_item("m2", ans)]), sequence_number=2, type="response.completed")

    m_a = _ReasoningOnlyThenAnswerModel()
    ag_a = Agent[RunState](
        name="Coordinator",
        instructions="test",
        model=m_a,
        model_settings=ModelSettings(reasoning=Reasoning(effort="high")),
    )
    async def _run_a():
        return [ev async for ev in stream_agent_turn(ag_a, "继续", run_state=RunState(), max_turns=6)]
    ev_a = asyncio.run(_run_a())
    assert m_a.calls == 2
    assert m_a.seen_settings[1].reasoning.effort == "low"
    assert m_a.seen_settings[1].max_tokens >= 16384
    assert any(ev.event_type == "stage_change" and ev.stage == "自动续跑恢复" for ev in ev_a)
    assert ev_a[-1].event_type == "done"
    assert "降档续跑成功" in ev_a[-1].content
    assert ev_a[-1].metadata["empty_recovery_attempts"] == 1

    # 场景 B：首轮触发 SDK ModelBehaviorError(finish_reason='length' 无可见正文) -> 自动捕获、降档续跑不抛死
    class _LengthErrorThenAnswerModel(Model):
        def __init__(self) -> None:
            self.calls = 0
            self.seen_settings: list[Any] = []

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, *, previous_response_id, conversation_id, prompt) -> AsyncIterator[Any]:
            self.calls += 1
            self.seen_settings.append(model_settings)
            if self.calls == 1:
                raise ModelBehaviorError(
                    "Chat Completions stream terminated with finish_reason='length' but produced no assistant text, tool call, or refusal."
                )
            ans = "已从 length 耗尽中无损恢复并完成作答。"
            yield ResponseTextDeltaEvent(content_index=0, delta=ans, item_id="mb2", logprobs=[], output_index=0, sequence_number=1, type="response.output_text.delta")
            yield ResponseCompletedEvent(response=_make_resp("rb2", [_msg_item("mb2", ans)]), sequence_number=2, type="response.completed")

    m_b = _LengthErrorThenAnswerModel()
    ag_b = Agent[RunState](
        name="Coordinator",
        instructions="test",
        model=m_b,
        model_settings=ModelSettings(reasoning=Reasoning(effort="max"), max_tokens=4096),
    )
    async def _run_b():
        return [ev async for ev in stream_agent_turn(ag_b, "推导方程", run_state=RunState(), max_turns=6)]
    ev_b = asyncio.run(_run_b())
    assert m_b.calls == 2
    assert m_b.seen_settings[1].reasoning.effort == "low"
    assert m_b.seen_settings[1].max_tokens >= 16384
    assert not any(ev.event_type == "error" for ev in ev_b)
    assert "无损恢复" in ev_b[-1].content

    # 场景 C：回答写到一半触发 status='incomplete'(max_output_tokens) -> 自动无缝续写拼成完整答案
    class _TruncatedHalfThenFinishModel(Model):
        def __init__(self) -> None:
            self.calls = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, *, previous_response_id, conversation_id, prompt) -> AsyncIterator[Any]:
            self.calls += 1
            if self.calls == 1:
                p1 = "第一部分：建立耦合 Riccati 方程组；"
                yield ResponseTextDeltaEvent(content_index=0, delta=p1, item_id="mc1", logprobs=[], output_index=0, sequence_number=1, type="response.output_text.delta")
                yield ResponseCompletedEvent(
                    response=_make_resp("rc1", [_msg_item("mc1", p1)], status="incomplete", incomplete_reason="max_output_tokens"),
                    sequence_number=2,
                    type="response.completed",
                )
                return
            p2 = "第二部分：证毕几乎必然稳定与均方稳定分离阈值。"
            yield ResponseTextDeltaEvent(content_index=0, delta=p2, item_id="mc2", logprobs=[], output_index=0, sequence_number=1, type="response.output_text.delta")
            yield ResponseCompletedEvent(response=_make_resp("rc2", [_msg_item("mc2", p2)]), sequence_number=2, type="response.completed")

    m_c = _TruncatedHalfThenFinishModel()
    ag_c = Agent[RunState](name="PaperWriter", instructions="test", model=m_c)
    async def _run_c():
        return [ev async for ev in stream_agent_turn(ag_c, "写出完整证明", run_state=RunState(), max_turns=6)]
    ev_c = asyncio.run(_run_c())
    assert m_c.calls == 2
    assert any(ev.event_type == "stage_change" and ev.stage == "自动续写完整回答" for ev in ev_c)
    assert "第一部分：建立耦合 Riccati 方程组；" in ev_c[-1].content
    assert "第二部分：证毕几乎必然稳定与均方稳定分离阈值。" in ev_c[-1].content
    assert ev_c[-1].metadata["truncation_continuations"] == 1

    # 场景 D：工具调用前说了过渡句，工具返回后只吐 reasoning 静默停住 -> 仍能识别并续跑补出真正结论
    @function_tool(strict_mode=False)
    def quick_check(x: int) -> str:
        """零 Token 测试工具。"""
        return json.dumps({"ok": True, "val": x * 2})

    class _PostToolSilentReasoningModel(Model):
        def __init__(self) -> None:
            self.calls = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, *, previous_response_id, conversation_id, prompt) -> AsyncIterator[Any]:
            self.calls += 1
            if self.calls == 1:
                nar = "我先查一下数值结果。"
                fc = ResponseFunctionToolCall(id="fc_d", call_id="call_d", name="quick_check", arguments='{"x": 21}', type="function_call", status="completed")
                yield ResponseTextDeltaEvent(content_index=0, delta=nar, item_id="md1", logprobs=[], output_index=0, sequence_number=1, type="response.output_text.delta")
                yield ResponseCompletedEvent(response=_make_resp("rd1", [_msg_item("md1", nar), fc]), sequence_number=2, type="response.completed")
                return
            if self.calls == 2:
                # 工具返回后只吐 reasoning，不吐任何正文
                yield ResponseCompletedEvent(
                    response=_make_resp("rd2", [_reasoning_item("reas_d2", "val is 42...")]),
                    sequence_number=1,
                    type="response.completed",
                )
                return
            ans = "工具校验结果 val = 42，推导完整闭合。"
            yield ResponseTextDeltaEvent(content_index=0, delta=ans, item_id="md3", logprobs=[], output_index=0, sequence_number=1, type="response.output_text.delta")
            yield ResponseCompletedEvent(response=_make_resp("rd3", [_msg_item("md3", ans)]), sequence_number=2, type="response.completed")

    m_d = _PostToolSilentReasoningModel()
    ag_d = Agent[RunState](name="Coordinator", instructions="test", model=m_d, tools=[quick_check])
    async def _run_d():
        return [ev async for ev in stream_agent_turn(ag_d, "算一下 21*2", run_state=RunState(), max_turns=6)]
    ev_d = asyncio.run(_run_d())
    assert m_d.calls == 3
    assert "val = 42" in ev_d[-1].content

    # 场景 E：连续空回复达到重试上限 -> 绝不吐空字符串 done，必须给透明兜底文本
    class _AlwaysEmptyModel(Model):
        def __init__(self) -> None:
            self.calls = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, *, previous_response_id, conversation_id, prompt) -> AsyncIterator[Any]:
            self.calls += 1
            yield ResponseCompletedEvent(response=_make_resp(f"re{self.calls}", [_reasoning_item(f"re_r{self.calls}", "...")]), sequence_number=1, type="response.completed")

    m_e = _AlwaysEmptyModel()
    ag_e = Agent[RunState](name="Coordinator", instructions="test", model=m_e)
    async def _run_e():
        return [ev async for ev in stream_agent_turn(ag_e, "继续", run_state=RunState(), max_turns=6)]
    ev_e = asyncio.run(_run_e())
    assert m_e.calls == 3  # 首轮 + 2 次自动续跑
    assert ev_e[-1].event_type == "done"
    assert len(ev_e[-1].content.strip()) > 20
    assert "自动降低思考强度" in ev_e[-1].content

    # 场景 F：验证 _FinishReasonSpyStream 捕获 length + RunState 跨轮恢复活跃专家与写作规范
    class _FakeChoice:
        def __init__(self, fr: str | None) -> None:
            self.finish_reason = fr

    class _FakeChunk:
        def __init__(self, fr: str | None) -> None:
            self.choices = [_FakeChoice(fr)]

    async def _fake_raw_stream():
        yield _FakeChunk(None)
        yield _FakeChunk("length")

    box: dict[str, str | None] = {"finish_reason": None}
    spy = _FinishReasonSpyStream(_fake_raw_stream(), box)
    async def _drain_spy():
        return [c async for c in spy]
    chunks = asyncio.run(_drain_spy())
    assert len(chunks) == 2 and box["finish_reason"] == "length"
    assert issubclass(ResilientChatCompletionsModel, OpenAIChatCompletionsModel)

    st_src = RunState(
        run_id="run_99",
        artifacts_dir="/tmp/run_99",
        active_writing_norm="differential_and_mean_field_games",
        secondary_writing_norm="theory_proof_and_simulation",
        loaded_writing_sections=["differential_and_mean_field_games:03_model_and_assumptions"],
        active_agent_name="PaperWriter",
    )
    st_dst = RunState()
    st_dst.restore_from_summary(st_src.compact_summary())
    assert st_dst.run_id == "run_99"
    assert st_dst.active_agent_name == "PaperWriter"
    assert st_dst.active_writing_norm == "differential_and_mean_field_games"
    assert st_dst.secondary_writing_norm == "theory_proof_and_simulation"
    assert st_dst.loaded_writing_sections == ["differential_and_mean_field_games:03_model_and_assumptions"]


def test_auto_segmented_continuation_mid_run_compaction_and_loop_breaker() -> None:
    """零 Token 端到端验证长任务完整运行机制：
    1. 自动分段无感续跑 + 段间自动安全上下文压缩（跨越多个 segment_max_turns 检查点直达最终完成，绝不中途停在单段上限）；
    2. 同参死循环熔断 -> 首次自动注入纠偏提示促使切换思路并成功交付；
    3. 连续工具报错熔断 -> 纠偏后仍持续失败时触发无工具平滑收尾，保留完整历史且不空转烧额度。
    """
    import json
    from typing import Any, AsyncIterator

    from agents import Agent, Model, ModelResponse, function_tool
    from agents.usage import Usage
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseTextDeltaEvent,
    )

    from dynopt.context_compact import CompactionConfig, validate_tool_call_pairing
    from dynopt.runner import _ToolLoopGuard, _is_tool_error_output, stream_agent_turn

    def _resp(rid: str, output: list[Any]) -> Response:
        return Response(
            id=rid,
            created_at=0.0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="fake-longrun-model",
            object="response",
            output=output,
            parallel_tool_calls=False,
            temperature=None,
            tool_choice="auto",
            tools=[],
            top_p=None,
            status="completed",
        )

    def _text_msg(mid: str, text: str) -> ResponseOutputMessage:
        return ResponseOutputMessage(
            id=mid,
            content=[ResponseOutputText(annotations=[], text=text, type="output_text")],
            role="assistant",
            status="completed",
            type="message",
        )

    def _call_item(cid: str, name: str, args: dict[str, Any]) -> ResponseFunctionToolCall:
        return ResponseFunctionToolCall(
            id=f"fc_{cid}",
            call_id=cid,
            name=name,
            arguments=json.dumps(args, ensure_ascii=False),
            type="function_call",
        )

    # 单元测试 _ToolLoopGuard 与报错判定精度
    assert _is_tool_error_output('{"status": "ok", "value": 1}') is False
    assert _is_tool_error_output('{"status": "error", "message": "boom"}') is True
    assert _is_tool_error_output('{"returncode": 1, "stderr": "syntax error"}') is True
    assert _is_tool_error_output('{"compiled": false, "log": "undefined control sequence"}') is True
    guard = _ToolLoopGuard(max_identical_repeats=3, max_consecutive_errors=5)
    assert guard.observe("search", '{"q": "a"}', '{"status": "ok"}') is None
    assert guard.observe("search", '{"q": "a"}', '{"status": "ok"}') is None
    assert guard.observe("search", '{"q": "a"}', '{"status": "ok"}') is not None

    # 场景 1：5 步长链路任务，单段检查点设为 2 步、总预算 10 步 + 触发段间自动压缩 -> 无感跨 3 段一次性跑完
    @function_tool(strict_mode=False)
    def research_stage_step(stage_id: int) -> str:
        """执行分阶段科研步骤并返回较长结构化结果。"""
        return json.dumps(
            {
                "status": "ok",
                "stage_id": stage_id,
                "finding": f"stage_{stage_id}_verified_result_" + ("data_" * 35),
            },
            ensure_ascii=False,
        )

    class _FiveStageLongRunModel(Model):
        def __init__(self) -> None:
            self.step = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(
            self,
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            *,
            previous_response_id,
            conversation_id,
            prompt,
        ) -> AsyncIterator[Any]:
            self.step += 1
            if self.step <= 5:
                tc = _call_item(f"long_{self.step}", "research_stage_step", {"stage_id": self.step})
                yield ResponseCompletedEvent(
                    response=_resp(f"rl_{self.step}", [tc]),
                    sequence_number=1,
                    type="response.completed",
                )
                return
            final_txt = "全部 5 个科研阶段已一次性无感跨段执行完毕，最终指标全部核验通过。"
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=final_txt,
                item_id="ml_final",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
            yield ResponseCompletedEvent(
                response=_resp("rl_final", [_text_msg("ml_final", final_txt)]),
                sequence_number=2,
                type="response.completed",
            )

    ag_long = Agent[RunState](
        name="Coordinator",
        instructions="你是科研总控智能体。",
        model=_FiveStageLongRunModel(),
        tools=[research_stage_step],
    )
    compact_cfg = CompactionConfig(max_chars=450, min_turns_to_compact=2, target_keep_turns=1, summary_max_chars=400)

    async def _run_long():
        return [
            ev
            async for ev in stream_agent_turn(
                ag_long,
                "完成 5 阶段长链路论文仿真任务",
                run_state=RunState(),
                max_turns=12,
                segment_max_turns=2,
                compaction_config=compact_cfg,
                compaction_mode="rule",
            )
        ]

    ev_long = asyncio.run(_run_long())
    assert not [ev for ev in ev_long if ev.event_type == "error"]
    seg_events = [
        ev for ev in ev_long if ev.event_type == "stage_change" and ev.metadata.get("segment_continuation") is True
    ]
    assert len(seg_events) >= 2, f"应至少跨 2 次自动分段续跑，实际 {len(seg_events)}"
    mid_comp_events = [
        ev for ev in ev_long if ev.event_type == "stage_change" and ev.metadata.get("mid_run") is True
    ]
    assert len(mid_comp_events) >= 1, "分段检查点应触发至少一次段间上下文自动压缩"
    done_long = ev_long[-1]
    assert done_long.event_type == "done"
    assert done_long.metadata.get("max_turns_reached") is False
    assert done_long.metadata.get("auto_segments", 0) >= 2
    assert done_long.metadata.get("mid_run_compactions", 0) >= 1
    assert "一次性无感跨段执行完毕" in done_long.content
    ok_pair, pair_issues = validate_tool_call_pairing(done_long.metadata["input_list"])
    assert ok_pair is True, pair_issues

    # 场景 2：同参死循环 -> 熔断纠偏提示后换思路成功交付
    @function_tool(strict_mode=False)
    def repeat_probe(query: str) -> str:
        """返回固定查询结果。"""
        return json.dumps({"status": "ok", "query": query, "hits": 0}, ensure_ascii=False)

    class _RepeatThenRecoverModel(Model):
        def __init__(self) -> None:
            self.calls = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(
            self,
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            *,
            previous_response_id,
            conversation_id,
            prompt,
        ) -> AsyncIterator[Any]:
            self.calls += 1
            serialized = json.dumps(input, ensure_ascii=False, default=str)
            if "系统死循环熔断纠偏" in serialized:
                ans = "已收到纠偏提示并停止重复查询，直接给出基于现有信息的完整结论。"
                yield ResponseTextDeltaEvent(
                    content_index=0,
                    delta=ans,
                    item_id="m_rec",
                    logprobs=[],
                    output_index=0,
                    sequence_number=1,
                    type="response.output_text.delta",
                )
                yield ResponseCompletedEvent(
                    response=_resp(f"rr_{self.calls}", [_text_msg("m_rec", ans)]),
                    sequence_number=2,
                    type="response.completed",
                )
                return
            tc = _call_item(f"rep_{self.calls}", "repeat_probe", {"query": "exact_same_query"})
            yield ResponseCompletedEvent(
                response=_resp(f"rr_{self.calls}", [tc]),
                sequence_number=1,
                type="response.completed",
            )

    ag_rep = Agent[RunState](
        name="Coordinator",
        instructions="test",
        model=_RepeatThenRecoverModel(),
        tools=[repeat_probe],
    )

    async def _run_rep():
        return [ev async for ev in stream_agent_turn(ag_rep, "查文献", run_state=RunState(), max_turns=20)]

    ev_rep = asyncio.run(_run_rep())
    nudge_evs = [
        ev for ev in ev_rep if ev.event_type == "stage_change" and ev.metadata.get("action") == "nudge"
    ]
    assert len(nudge_evs) == 1
    done_rep = ev_rep[-1]
    assert done_rep.event_type == "done"
    assert done_rep.metadata.get("loop_breaker_nudges") == 1
    assert done_rep.metadata.get("loop_breaker_triggered") is False
    assert "停止重复查询" in done_rep.content

    # 场景 3：连续工具报错（即便不同参数）且纠偏后依然持续失败 -> 触发硬熔断无工具平滑收尾
    @function_tool(strict_mode=False)
    def always_fail_compile(attempt: int) -> str:
        """模拟持续失败的编译命令。"""
        return json.dumps(
            {"status": "error", "returncode": 1, "attempt": attempt, "error": "pdflatex failed"},
            ensure_ascii=False,
        )

    class _AlwaysFailingModel(Model):
        def __init__(self) -> None:
            self.calls = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(
            self,
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            *,
            previous_response_id,
            conversation_id,
            prompt,
        ) -> AsyncIterator[Any]:
            self.calls += 1
            if not tools:
                summary = "已完成前置代码整理，但在 pdflatex 编译阶段连续报错卡死，现将报错原因与已保存进度完整汇报。"
                yield ResponseTextDeltaEvent(
                    content_index=0,
                    delta=summary,
                    item_id="m_wrap",
                    logprobs=[],
                    output_index=0,
                    sequence_number=1,
                    type="response.output_text.delta",
                )
                yield ResponseCompletedEvent(
                    response=_resp(f"rf_{self.calls}", [_text_msg("m_wrap", summary)]),
                    sequence_number=2,
                    type="response.completed",
                )
                return
            tc = _call_item(f"fail_{self.calls}", "always_fail_compile", {"attempt": self.calls})
            yield ResponseCompletedEvent(
                response=_resp(f"rf_{self.calls}", [tc]),
                sequence_number=1,
                type="response.completed",
            )

    m_fail = _AlwaysFailingModel()
    ag_fail = Agent[RunState](
        name="PaperWriter",
        instructions="test",
        model=m_fail,
        tools=[always_fail_compile],
    )

    async def _run_fail():
        return [ev async for ev in stream_agent_turn(ag_fail, "编译论文", run_state=RunState(), max_turns=50)]

    ev_fail = asyncio.run(_run_fail())
    assert m_fail.calls <= 12, f"连续报错熔断应在约 11 次调用内拦截，而不是耗尽 50 步，实际 {m_fail.calls}"
    done_fail = ev_fail[-1]
    assert done_fail.event_type == "done"
    assert done_fail.metadata.get("loop_breaker_triggered") is True
    assert done_fail.metadata.get("loop_breaker_nudges") == 1
    assert "连续" in str(done_fail.metadata.get("loop_breaker_reason") or "")
    assert "pdflatex" in done_fail.content
    ok_fail_pair, fail_pair_issues = validate_tool_call_pairing(done_fail.metadata["input_list"])
    assert ok_fail_pair is True, fail_pair_issues


def test_hitl_resume_preserves_tool_identity_and_never_false_trips_unknown_tool_loop_breaker() -> None:
    """回归验证实机日志根因：带 needs_approval 的工具在 Turbo/Auto 或审批恢复后绝不丢失 tool_name/args，
    不会因被记成 unknown_tool 而把连续 3+ 次不同参数调用误杀为死循环；同时真实相同参数重复调用仍精准识别真实工具名。"""
    import asyncio
    import json
    from typing import Any, AsyncIterator

    from agents import Agent, Model, ModelResponse, Usage, function_tool
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseTextDeltaEvent,
    )

    from dynopt.context import RunState
    from dynopt.hitl import HitlPolicy, make_sdk_needs_approval_hook
    from dynopt.runner import _ToolLoopGuard, stream_agent_turn

    # 1. _ToolLoopGuard 防御性单测：unknown_tool 绝不触发相同参数误熔断
    guard = _ToolLoopGuard(max_identical_repeats=3, max_consecutive_errors=5)
    for _ in range(5):
        assert guard.observe("unknown_tool", "", '{"status": "ok"}') is None
        assert guard.observe("", "{}", '{"status": "ok"}') is None

    def _resp(rid: str, output: list[Any]) -> Response:
        return Response(
            id=rid,
            created_at=0.0,
            model="dummy-hitl-loop",
            object="response",
            output=output,
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
        )

    def _text_msg(mid: str, text: str) -> ResponseOutputMessage:
        return ResponseOutputMessage(
            id=mid,
            content=[ResponseOutputText(annotations=[], text=text, type="output_text")],
            role="assistant",
            status="completed",
            type="message",
        )

    def _call_item(cid: str, name: str, args: dict[str, Any]) -> ResponseFunctionToolCall:
        return ResponseFunctionToolCall(
            id=f"fc_{cid}",
            call_id=cid,
            name=name,
            arguments=json.dumps(args, ensure_ascii=False),
            type="function_call",
        )

    # 模拟真实的 run_python_analysis：带 needs_approval + float 默认参数（传 int 或省略默认值会触发 SDK 0.25 保守中断）
    executed_codes: list[str] = []

    @function_tool(
        strict_mode=False,
        needs_approval=make_sdk_needs_approval_hook("run_python_analysis"),
    )
    def run_python_analysis(code: str, timeout_seconds: float = 30.0) -> str:
        """模拟带 HITL 审批钩子的轻量分析工具。"""
        executed_codes.append(code)
        return json.dumps({"status": "ok", "code": code, "timeout": timeout_seconds}, ensure_ascii=False)

    # 场景 A：6 次连续调用 run_python_analysis，每次 code 不同（交替省略 timeout_seconds 与传整数 90 触发 SDK 中断恢复）
    class _SixDifferentScriptsModel(Model):
        def __init__(self) -> None:
            self.step = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(
            self,
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            *,
            previous_response_id,
            conversation_id,
            prompt,
        ) -> AsyncIterator[Any]:
            self.step += 1
            if self.step <= 6:
                args_dict: dict[str, Any] = {"code": f"print('experiment_step_{self.step}')"}
                if self.step % 2 == 0:
                    args_dict["timeout_seconds"] = 90  # int -> float coercion triggers SDK approval check
                tc = _call_item(f"py_{self.step}", "run_python_analysis", args_dict)
                yield ResponseCompletedEvent(
                    response=_resp(f"r_py_{self.step}", [tc]),
                    sequence_number=1,
                    type="response.completed",
                )
                return
            final_txt = "全部 6 步差异化数值分析已顺利完成，零误熔断。"
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=final_txt,
                item_id="m_py_done",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
            yield ResponseCompletedEvent(
                response=_resp("r_py_done", [_text_msg("m_py_done", final_txt)]),
                sequence_number=2,
                type="response.completed",
            )

    ag_diff = Agent[RunState](
        name="Coordinator",
        instructions="test",
        model=_SixDifferentScriptsModel(),
        tools=[run_python_analysis],
    )

    async def _run_diff():
        return [
            ev
            async for ev in stream_agent_turn(
                ag_diff,
                "依次执行 6 个不同的数值验证脚本",
                run_state=RunState(),
                hitl_policy=HitlPolicy(permission_mode="turbo"),
                max_turns=30,
            )
        ]

    ev_diff = asyncio.run(_run_diff())
    assert len(executed_codes) == 6
    done_diff = ev_diff[-1]
    assert done_diff.event_type == "done"
    assert done_diff.metadata.get("loop_breaker_nudges") == 0
    assert done_diff.metadata.get("loop_breaker_triggered") is False
    assert "零误熔断" in done_diff.content

    # 场景 B：跨 HITL 恢复后若确实以完全相同参数重复调用 3 次，应精准报出真实工具名 run_python_analysis（而非 unknown_tool）
    class _ThreeIdenticalAfterHitlModel(Model):
        def __init__(self) -> None:
            self.step = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(
            self,
            system_instructions,
            input,
            model_settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            *,
            previous_response_id,
            conversation_id,
            prompt,
        ) -> AsyncIterator[Any]:
            self.step += 1
            if self.step <= 3:
                tc = _call_item(f"dup_{self.step}", "run_python_analysis", {"code": "print('stuck')", "timeout_seconds": 90})
                yield ResponseCompletedEvent(
                    response=_resp(f"r_dup_{self.step}", [tc]),
                    sequence_number=1,
                    type="response.completed",
                )
                return
            final_txt = "已收到纠偏提醒，停止重复脚本并直接总结结果。"
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=final_txt,
                item_id="m_dup_done",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
            yield ResponseCompletedEvent(
                response=_resp("r_dup_done", [_text_msg("m_dup_done", final_txt)]),
                sequence_number=2,
                type="response.completed",
            )

    ag_dup = Agent[RunState](
        name="Coordinator",
        instructions="test",
        model=_ThreeIdenticalAfterHitlModel(),
        tools=[run_python_analysis],
    )

    async def _run_dup():
        return [
            ev
            async for ev in stream_agent_turn(
                ag_dup,
                "测试相同参数重复熔断",
                run_state=RunState(),
                hitl_policy=HitlPolicy(permission_mode="turbo"),
                max_turns=30,
            )
        ]

    ev_dup = asyncio.run(_run_dup())
    nudge_evs = [e for e in ev_dup if e.event_type == "stage_change" and e.stage == "死循环熔断纠偏"]
    assert len(nudge_evs) == 1
    assert "run_python_analysis" in nudge_evs[0].content
    assert "unknown_tool" not in nudge_evs[0].content
    assert ev_dup[-1].event_type == "done"
    assert ev_dup[-1].metadata.get("loop_breaker_nudges") == 1
    assert ev_dup[-1].metadata.get("loop_breaker_triggered") is False


def test_mid_run_non_destructive_injection_preserves_old_question_and_coexecutes() -> None:
    """验证内核 stream_agent_turn 运行中无损并入新问题：
    1. 老问题正在调用工具期间，用户追加新问题，绝不触发 immediate 取消，而是等待当前工具安全跑完（after_turn）；
    2. 工具产物与老问题完整上下文 100% 保留，系统发出 user_injected 事件并自动附加“严禁覆盖原问题、新老一并完成”指令；
    3. 续跑轮次完整看到老问题、老问题工具产物以及新问题，无 cancelled 事件，最终同时给出新老问题答案。
    """
    import asyncio
    import json
    from typing import Any, AsyncIterator

    from agents import Agent, Model, ModelResponse, Usage, function_tool
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseTextDeltaEvent,
    )

    from dynopt.context import RunState
    from dynopt.context_compact import validate_tool_call_pairing
    from dynopt.runner import stream_agent_turn

    inject_q: asyncio.Queue[Any] = asyncio.Queue()
    tool_invoked = False

    @function_tool(strict_mode=False)
    async def slow_old_question_tool(topic: str) -> str:
        """模拟老问题正在执行的耗时工具，在工具执行期间用户插入新问题。"""
        nonlocal tool_invoked
        tool_invoked = True
        inject_q.put_nowait({"content": "新问题：顺便补充 2024 年 Automatica 脉冲博弈参考文献", "images": []})
        await asyncio.sleep(0.05)
        return json.dumps({"topic": topic, "old_result": "OLD_ADJOINT_EQUATION_VERIFIED"}, ensure_ascii=False)

    def _resp(resp_id: str, output_items: list[Any]) -> Response:
        return Response(
            id=resp_id,
            created_at=0.0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="fake-zero-token",
            object="response",
            output=output_items,
            parallel_tool_calls=False,
            temperature=0.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            status="completed",
        )

    class _CoExecuteFakeModel(Model):
        def __init__(self) -> None:
            self.calls: list[Any] = []

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(
            self,
            system_instructions: str | None,
            input: Any,
            model_settings: Any,
            tools: list[Any],
            output_schema: Any,
            handoffs: list[Any],
            tracing: Any,
            *,
            previous_response_id: str | None,
            conversation_id: str | None,
            prompt: Any,
        ) -> AsyncIterator[Any]:
            self.calls.append(input)
            call_idx = len(self.calls)
            if call_idx == 1:
                fc = ResponseFunctionToolCall(
                    id="fc_old_1",
                    call_id="call_old_1",
                    name="slow_old_question_tool",
                    arguments=json.dumps({"topic": "LQR伴随方程"}, ensure_ascii=False),
                    type="function_call",
                    status="completed",
                )
                yield ResponseCompletedEvent(
                    response=_resp("resp_old_tool", [fc]),
                    sequence_number=1,
                    type="response.completed",
                )
                return

            # 第二轮模型调用必须完整看到：老问题 + 老问题工具输出 + 追加的新问题与防覆盖指令
            serialized = json.dumps(input, ensure_ascii=False, default=str)
            assert "老问题：推导 LQR 伴随方程" in serialized
            assert "OLD_ADJOINT_EQUATION_VERIFIED" in serialized
            assert "新问题：顺便补充 2024 年 Automatica 脉冲博弈参考文献" in serialized
            assert "严禁打断、覆盖或放弃原问题" in serialized

            final_txt = "1. 老问题已完成：OLD_ADJOINT_EQUATION_VERIFIED。\n2. 新问题已完成：已补充 2024 年 Automatica 文献。"
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=final_txt,
                item_id="msg_both",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
            msg = ResponseOutputMessage(
                id="msg_both",
                role="assistant",
                status="completed",
                type="message",
                content=[ResponseOutputText(annotations=[], text=final_txt, type="output_text")],
            )
            yield ResponseCompletedEvent(
                response=_resp("resp_both", [msg]),
                sequence_number=2,
                type="response.completed",
            )

    fake_model = _CoExecuteFakeModel()
    agent = Agent[RunState](
        name="Coordinator",
        instructions="你是科研总控智能体。",
        model=fake_model,
        tools=[slow_old_question_tool],
    )

    async def _run():
        return [
            ev
            async for ev in stream_agent_turn(
                agent,
                "老问题：推导 LQR 伴随方程",
                run_state=RunState(),
                injected_messages=inject_q,
                max_turns=10,
            )
        ]

    events = asyncio.run(_run())
    assert tool_invoked is True
    assert len(fake_model.calls) == 2
    assert not [e for e in events if e.event_type in ("cancelled", "error")]
    inj_events = [e for e in events if e.event_type == "user_injected"]
    assert len(inj_events) == 1
    assert "Automatica" in inj_events[0].content

    done_ev = events[-1]
    assert done_ev.event_type == "done"
    assert done_ev.metadata.get("injected_messages_count") == 1
    assert "OLD_ADJOINT_EQUATION_VERIFIED" in done_ev.content
    assert "Automatica" in done_ev.content

    hist = done_ev.metadata.get("input_list")
    assert isinstance(hist, list)
    ok, issues = validate_tool_call_pairing(hist)
    assert ok is True, issues


def test_task_steps_sliding_window_keeps_latest_12_and_active_step() -> None:
    """回归验证：超过 12 步时 set_task_steps 与流式任务清单必须滑动保留最近 12 条（含最新 in_progress），绝不冻结在旧的前 12 条。"""
    import asyncio
    import json
    from typing import Any, AsyncIterator

    from agents import Agent, Model, ModelResponse, Usage, function_tool
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseTextDeltaEvent,
    )

    from dynopt.context import RunState
    from dynopt.runner import stream_agent_turn

    # 1. RunState.set_task_steps 单元测试：18 条步骤必须保留最近 12 条（步骤 7..18）
    rs = RunState()
    raw_steps = [{"title": f"步骤 {i}", "status": "done"} for i in range(1, 18)]
    raw_steps.append({"title": "步骤 18", "status": "in_progress"})
    saved = rs.set_task_steps(raw_steps)
    assert len(saved) == 12
    assert saved[0]["title"] == "步骤 7"
    assert saved[-1] == {"title": "步骤 18", "status": "in_progress"}

    # 2. 流式运行 15 个不同工具，验证 task_list 事件始终包含最新的 in_progress 步骤
    tools_list = []
    for idx in range(1, 16):
        def _make_tool(n: int):
            @function_tool(name_override=f"custom_probe_{n}", strict_mode=False)
            def _probe() -> str:
                """测试工具。"""
                return json.dumps({"status": "ok", "step": n})
            return _probe
        tools_list.append(_make_tool(idx))

    def _resp(rid: str, output: list[Any]) -> Response:
        return Response(
            id=rid,
            created_at=0.0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="fake-steps",
            object="response",
            output=output,
            parallel_tool_calls=False,
            temperature=None,
            tool_choice="auto",
            tools=[],
            top_p=None,
            status="completed",
        )

    class _FifteenStepModel(Model):
        def __init__(self) -> None:
            self.step = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            self.step += 1
            if self.step <= 15:
                tc = ResponseFunctionToolCall(
                    id=f"fc_s{self.step}",
                    call_id=f"call_s{self.step}",
                    name=f"custom_probe_{self.step}",
                    arguments="{}",
                    type="function_call",
                )
                yield ResponseCompletedEvent(response=_resp(f"rs_{self.step}", [tc]), sequence_number=1, type="response.completed")
                return
            txt = "全部 15 个工具步骤执行完毕。"
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=txt,
                item_id="ms_done",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
            msg = ResponseOutputMessage(
                id="ms_done",
                content=[ResponseOutputText(annotations=[], text=txt, type="output_text")],
                role="assistant",
                status="completed",
                type="message",
            )
            yield ResponseCompletedEvent(response=_resp("rs_done", [msg]), sequence_number=2, type="response.completed")

    ag = Agent[RunState](name="Coordinator", instructions="test", model=_FifteenStepModel(), tools=tools_list)
    state = RunState()

    async def _run():
        return [ev async for ev in stream_agent_turn(ag, "执行15步任务", run_state=state, max_turns=25)]

    events = asyncio.run(_run())
    task_events = [e for e in events if e.event_type == "task_list"]
    assert any(
        any(s["title"] == "执行工具 custom_probe_15" and s["status"] == "in_progress" for s in te.metadata.get("steps", []))
        for te in task_events
    ), "第 15 步必须出现在 task_list 且处于 in_progress，而不是被 [:12] 丢弃"
    assert len(state.task_steps) <= 12


def test_timer_heartbeat_emits_during_silent_llm_wait_and_long_tool() -> None:
    """回归验证：当 LLM 首字等待（TTFT）或长耗时工具静默执行期间，定时心跳必须照常推送 stage_change(heartbeat=True)。"""
    import asyncio
    import json
    from typing import Any, AsyncIterator

    from agents import Agent, Model, ModelResponse, Usage, function_tool
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseTextDeltaEvent,
    )

    from dynopt.context import RunState
    from dynopt.runner import stream_agent_turn

    @function_tool(strict_mode=False)
    async def slow_compute_probe() -> str:
        """模拟长耗时无输出工具。"""
        await asyncio.sleep(0.22)
        return json.dumps({"status": "ok"})

    def _resp(rid: str, output: list[Any]) -> Response:
        return Response(
            id=rid,
            created_at=0.0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="fake-slow-ttft",
            object="response",
            output=output,
            parallel_tool_calls=False,
            temperature=None,
            tool_choice="auto",
            tools=[],
            top_p=None,
            status="completed",
        )

    class _SlowTTFTModel(Model):
        def __init__(self) -> None:
            self.calls = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            self.calls += 1
            if self.calls == 1:
                await asyncio.sleep(0.22)
                tc = ResponseFunctionToolCall(
                    id="fc_hb1",
                    call_id="call_hb1",
                    name="slow_compute_probe",
                    arguments="{}",
                    type="function_call",
                )
                yield ResponseCompletedEvent(response=_resp("rhb1", [tc]), sequence_number=1, type="response.completed")
                return
            txt = "慢请求与慢工具均已完成。"
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=txt,
                item_id="mhb_done",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
            msg = ResponseOutputMessage(
                id="mhb_done",
                content=[ResponseOutputText(annotations=[], text=txt, type="output_text")],
                role="assistant",
                status="completed",
                type="message",
            )
            yield ResponseCompletedEvent(response=_resp("rhb2", [msg]), sequence_number=2, type="response.completed")

    ag = Agent[RunState](name="Coordinator", instructions="test", model=_SlowTTFTModel(), tools=[slow_compute_probe])

    async def _run():
        return [
            ev
            async for ev in stream_agent_turn(
                ag,
                "测试静默心跳",
                run_state=RunState(),
                max_turns=10,
                heartbeat_interval_seconds=0.08,
            )
        ]

    events = asyncio.run(_run())
    hb_events = [e for e in events if e.event_type == "stage_change" and e.metadata.get("heartbeat") is True]
    phases = {e.metadata.get("phase") for e in hb_events}
    assert "llm_wait" in phases, f"LLM 静默首字等待期间应发出 llm_wait 心跳，实际 {hb_events}"
    assert "tool_execution" in phases, f"长耗时工具执行期间应发出 tool_execution 心跳，实际 {hb_events}"
    assert events[-1].event_type == "done"


def test_hitl_resumes_do_not_double_count_turns_used_across_segments() -> None:
    """回归验证：带 needs_approval 的工具在 Turbo 静默放行恢复并跨越分段检查点时，turns_used 严禁重复累加。"""
    import asyncio
    import json
    from typing import Any, AsyncIterator

    from agents import Agent, Model, ModelResponse, Usage, function_tool
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseFunctionToolCall,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseTextDeltaEvent,
    )

    from dynopt.context import RunState
    from dynopt.hitl import HitlPolicy, make_sdk_needs_approval_hook
    from dynopt.runner import stream_agent_turn

    @function_tool(
        strict_mode=False,
        needs_approval=make_sdk_needs_approval_hook("run_python_analysis"),
    )
    def run_python_analysis(code: str, timeout_seconds: float = 30.0) -> str:
        """触发 SDK 0.25 保守中断检查的分析工具。"""
        return json.dumps({"status": "ok", "code": code, "timeout": timeout_seconds})

    def _resp(rid: str, output: list[Any]) -> Response:
        return Response(
            id=rid,
            created_at=0.0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="fake-turns",
            object="response",
            output=output,
            parallel_tool_calls=False,
            temperature=None,
            tool_choice="auto",
            tools=[],
            top_p=None,
            status="completed",
        )

    class _FiveHitlToolsModel(Model):
        def __init__(self) -> None:
            self.step = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            self.step += 1
            if self.step <= 5:
                tc = ResponseFunctionToolCall(
                    id=f"fc_ht_{self.step}",
                    call_id=f"call_ht_{self.step}",
                    name="run_python_analysis",
                    arguments=json.dumps({"code": f"print({self.step})", "timeout_seconds": 60}),
                    type="function_call",
                )
                yield ResponseCompletedEvent(response=_resp(f"rht_{self.step}", [tc]), sequence_number=1, type="response.completed")
                return
            txt = "5 步 HITL 工具跨段完成，步数精确无双倍扣减。"
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=txt,
                item_id="mht_done",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
            msg = ResponseOutputMessage(
                id="mht_done",
                content=[ResponseOutputText(annotations=[], text=txt, type="output_text")],
                role="assistant",
                status="completed",
                type="message",
            )
            yield ResponseCompletedEvent(response=_resp("rht_done", [msg]), sequence_number=2, type="response.completed")

    ag = Agent[RunState](name="Coordinator", instructions="test", model=_FiveHitlToolsModel(), tools=[run_python_analysis])

    async def _run():
        return [
            ev
            async for ev in stream_agent_turn(
                ag,
                "跨段执行 5 次工具调用",
                run_state=RunState(),
                hitl_policy=HitlPolicy(permission_mode="turbo"),
                max_turns=7,
                segment_max_turns=3,
            )
        ]

    events = asyncio.run(_run())
    seg_events = [e for e in events if e.event_type == "stage_change" and e.metadata.get("segment_continuation") is True]
    assert len(seg_events) == 1
    assert seg_events[0].metadata.get("turns_used") == 3, f"第 1 段满 3 步应计 3 步而非双倍，实际 {seg_events[0].metadata}"
    done_ev = events[-1]
    assert done_ev.event_type == "done"
    assert done_ev.metadata.get("max_turns_reached") is False
    assert done_ev.metadata.get("turns_used") == 6, f"总计应为 6 步，实际 {done_ev.metadata.get('turns_used')}"
    assert "步数精确无双倍扣减" in done_ev.content


def test_terminal_error_marks_had_error_and_returns_empty_input_list() -> None:
    """回归验证：当底层模型抛出 429/网络异常等终端错误时，done 元数据标记 had_error=True，不回传脏历史覆盖调用方。"""
    import asyncio
    from typing import Any, AsyncIterator

    from agents import Agent, Model, ModelResponse, Usage

    from dynopt.context import RunState
    from dynopt.runner import stream_agent_turn

    class _RateLimitModel(Model):
        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            raise RuntimeError("Error code: 429 - Token Plan limit exceeded")
            yield  # pragma: no cover

    ag = Agent[RunState](name="Coordinator", instructions="test", model=_RateLimitModel())
    prior = [
        {"role": "user", "content": "第一轮问题"},
        {"role": "assistant", "content": "第一轮答案"},
        {"role": "user", "content": "第二轮问题"},
    ]

    async def _run():
        return [ev async for ev in stream_agent_turn(ag, prior, run_state=RunState(), max_turns=5)]

    events = asyncio.run(_run())
    err_evs = [e for e in events if e.event_type == "error"]
    assert len(err_evs) == 1
    assert "429" in err_evs[0].content
    done_ev = events[-1]
    assert done_ev.event_type == "done"
    assert done_ev.metadata.get("had_error") is True
    assert done_ev.metadata.get("input_list") == []


def test_reasoning_runaway_search_flood_and_literature_pagination(tmp_path: Path) -> None:
    """回归验证：
    1. MiniMax-M4 默认思考强度回落至 medium（避免默认 max 导致单轮数万字思考失控）；
    2. list_indexed_literature 支持 query 过滤与默认 40 条分页截断（避免百篇文献全量灌爆上下文）；
    3. _ToolLoopGuard 能拦截不同参数但持续发散的 search_research_literature 检索洪峰与连续只读空转；
    4. 单轮内部思考超字符阈值时，stream_agent_turn 立即熔断冗长独白、降档思考强度并自动收尾给出正式答案。
    """
    import asyncio
    import json
    from typing import Any, AsyncIterator

    from agents import Agent, Model, ModelResponse, ModelSettings, Usage, function_tool
    from agents.tool_context import ToolContext
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseFunctionToolCall,
        ResponseOutputItemAddedEvent,
        ResponseOutputItemDoneEvent,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseReasoningTextDeltaEvent,
        ResponseTextDeltaEvent,
    )
    from openai.types.shared import Reasoning

    from app.model_catalog import get_model_capabilities
    from dynopt.context import RunState
    from dynopt.hitl import HitlPolicy
    from dynopt.knowledge import (
        KnowledgeBase,
        KnowledgeStore,
        LocalLexicalReranker,
        list_indexed_literature,
        set_default_knowledge_base,
    )
    from dynopt.runner import _ToolLoopGuard, stream_agent_turn

    # 1. MiniMax-M4 默认思考强度为 medium（仍允许用户手动选 max/xhigh）
    mm4 = get_model_capabilities("MiniMax-M4", "MiniMax", "https://api.minimax.cn/v1")
    assert mm4["default_effort"] == "medium"

    # 2. list_indexed_literature 分页与 query 过滤（造 55 篇文档验证默认截断为 40 条）
    iso_kb = KnowledgeBase(
        store=KnowledgeStore(tmp_path / "kb.sqlite"),
        embedding_client=None,
        rerank_client=LocalLexicalReranker(),
    )
    for i in range(55):
        md = tmp_path / f"paper_{i:02d}.md"
        title = f"Advances in Space Research Rendezvous Paper {i}" if i < 3 else f"Generic Control Note {i}"
        md.write_text(f"# {title}\n\nImpulsive maneuver test {i}.\n", encoding="utf-8")
        iso_kb.ingest_file(md, corpus_type="paper", cite_key=f"p{i:02d}")
    set_default_knowledge_base(iso_kb)
    try:
        ctx_all = ToolContext(
            context=None,
            tool_name=list_indexed_literature.name,
            tool_call_id="c_all",
            tool_arguments="{}",
        )
        raw_page = asyncio.run(list_indexed_literature.on_invoke_tool(ctx_all, "{}"))
        paged = json.loads(raw_page)
        assert paged["total_documents"] == 55
        assert paged["returned_documents"] == 40
        assert paged["truncated"] is True
        assert "hint" in paged

        q_args = json.dumps({"query": "Space Research", "limit": 20})
        ctx_q = ToolContext(
            context=None,
            tool_name=list_indexed_literature.name,
            tool_call_id="c_q",
            tool_arguments=q_args,
        )
        raw_q = asyncio.run(list_indexed_literature.on_invoke_tool(ctx_q, q_args))
        filtered = json.loads(raw_q)
        assert filtered["matched_documents"] == 3
        assert filtered["returned_documents"] == 3
        assert filtered["truncated"] is False
    finally:
        set_default_knowledge_base(None)

    # 3. _ToolLoopGuard 识别“参数不同但反复调用检索工具”与“连续只读探索空转”
    guard = _ToolLoopGuard(max_same_search_calls=5, max_exploration_streak=16)
    for i in range(4):
        assert guard.observe("search_research_literature", json.dumps({"query": f"q{i}"}), '{"grounded": true}') is None
    trip = guard.observe("search_research_literature", json.dumps({"query": "q4"}), '{"grounded": true}')
    assert trip is not None and "发散检索" in trip

    guard2 = _ToolLoopGuard(max_same_search_calls=99, max_exploration_streak=4)
    for i in range(3):
        assert guard2.observe("read_workspace_file", json.dumps({"rel_path": f"f{i}.py"}), '{"status": "ok"}') is None
    # 写入类工具应清空只读探索计数
    assert guard2.observe("edit_workspace_file", json.dumps({"rel_path": "a.py"}), '{"status": "ok"}') is None
    for i in range(3):
        assert guard2.observe("read_workspace_file", json.dumps({"rel_path": f"g{i}.py"}), '{"status": "ok"}') is None
    trip2 = guard2.observe("list_local_directory", json.dumps({"dir_path": "."}), '{"status": "ok"}')
    assert trip2 is not None and "过度调研" in trip2

    # 4. 单轮思考失控熔断：Turn 1 正常查工具，Turn 2 输出超阈值纯思考 -> 立即熔断降档并无工具直接交付最终回答
    @function_tool(strict_mode=False)
    def quick_probe(q: str) -> str:
        """测试用探针工具。"""
        return json.dumps({"status": "ok", "evidence": f"checked:{q}"})

    def _resp(rid: str, output: list[Any]) -> Response:
        return Response(
            id=rid,
            created_at=0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="fake-reasoning",
            object="response",
            output=output,
            parallel_tool_calls=True,
            temperature=0.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            status="completed",
        )

    class _RunawayReasoningModel(Model):
        def __init__(self) -> None:
            self.calls = 0
            self.seen_efforts: list[Optional[str]] = []

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            return ModelResponse(output=[], usage=Usage(), response_id="unused")

        async def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            self.calls += 1
            ms = kwargs.get("model_settings") if "model_settings" in kwargs else (args[2] if len(args) > 2 else None)
            r_obj = getattr(ms, "reasoning", None) if ms is not None else None
            self.seen_efforts.append(getattr(r_obj, "effort", None) if r_obj is not None else None)
            tools = kwargs.get("tools") if "tools" in kwargs else (args[3] if len(args) > 3 else [])

            if self.calls == 1:
                tc = ResponseFunctionToolCall(
                    id="fc_1", call_id="call_1", name="quick_probe", arguments='{"q":"asr"}', type="function_call"
                )
                yield ResponseOutputItemAddedEvent(item=tc, output_index=0, sequence_number=1, type="response.output_item.added")
                yield ResponseOutputItemDoneEvent(item=tc, output_index=0, sequence_number=2, type="response.output_item.done")
                yield ResponseCompletedEvent(response=_resp("r1", [tc]), sequence_number=3, type="response.completed")
                return

            if self.calls == 2:
                # 模拟 MiniMax-M4 陷入无休止单轮思考独白（每次 120 字符，累计超 300 字符上限）
                for idx in range(10):
                    yield ResponseReasoningTextDeltaEvent(
                        content_index=0,
                        delta="Let me re-check every single number in my head again... " * 3,
                        item_id="rs_1",
                        output_index=0,
                        sequence_number=idx + 1,
                        type="response.reasoning_text.delta",
                    )
                    await asyncio.sleep(0.005)
                yield ResponseCompletedEvent(response=_resp("r2", []), sequence_number=99, type="response.completed")
                return

            # 第 3 次为自动收敛无工具收尾：应已降档思考强度且关闭工具
            assert len(tools or []) == 0
            text = "已基于核查证据整理修改清单与第一步建议。"
            msg = ResponseOutputMessage(
                id="m_final",
                role="assistant",
                status="completed",
                type="message",
                content=[ResponseOutputText(annotations=[], text=text, type="output_text")],
            )
            yield ResponseTextDeltaEvent(
                content_index=0, delta=text, item_id="m_final", logprobs=[], output_index=0, sequence_number=1, type="response.output_text.delta"
            )
            yield ResponseCompletedEvent(response=_resp("r3", [msg]), sequence_number=2, type="response.completed")

    fake_model = _RunawayReasoningModel()
    ag = Agent[RunState](
        name="Coordinator",
        instructions="test",
        model=fake_model,
        tools=[quick_probe],
        model_settings=ModelSettings(reasoning=Reasoning(effort="max")),
    )

    async def _run():
        return [
            ev
            async for ev in stream_agent_turn(
                ag,
                "审阅论文并给出第一步修改建议",
                run_state=RunState(),
                hitl_policy=HitlPolicy(permission_mode="turbo"),
                max_turns=10,
                max_turn_reasoning_chars=300,
                max_turn_reasoning_seconds=30.0,
            )
        ]

    events = asyncio.run(_run())
    done_ev = events[-1]
    assert done_ev.event_type == "done"
    assert done_ev.metadata.get("loop_breaker_triggered") is True
    assert "内部思考过长" in str(done_ev.metadata.get("loop_breaker_reason") or "")
    assert "已基于核查证据整理修改清单与第一步建议" in done_ev.content
    # 验证收尾调用已自动降档思考强度（不再是 max）
    assert fake_model.seen_efforts[-1] == "low"


def test_leaked_dsml_tool_markup_suppression_auto_recovery_and_wrapup_flattening() -> None:
    """回归验证 DeepSeek DSML / XML 伪工具调用泄露根治：
    1. HumanStyleStreamFilter 在逐字/3 字符碎片流式输入下，实时吞掉全角/半角 DSML 与 XML 工具标签，绝不泄露给前端，
       同时不误伤正常小于号（x < 5）与围栏代码块；
    2. 正常执行中模型把工具调用写成纯文本 <｜｜DSML｜｜ calls> 时，stream_agent_turn 自动拦截、剥离脏历史并续跑恢复，
       不中途静默/吐标签结束；
    3. 触及步数上限进入无工具收尾（synth_agent）时，历史中的 function_call/function_call_output 必须已展平为纯文本对话、
       且末尾必带 user 总结指令；即便收尾模型仍顽固只吐 DSML，也绝不透出标签并自动落入清晰中文进度汇总。
    """
    from openai.types.responses import (
        Response,
        ResponseCompletedEvent,
        ResponseFunctionToolCall,
        ResponseOutputItemAddedEvent,
        ResponseOutputItemDoneEvent,
        ResponseOutputMessage,
        ResponseOutputText,
        ResponseTextDeltaEvent,
    )
    import json

    from agents import Agent, Model, function_tool
    from dynopt.context import RunState
    from dynopt.hitl import HitlPolicy
    from dynopt.runner import _flatten_history_for_no_tool_summary, stream_agent_turn
    from dynopt.streaming import HumanStyleStreamFilter, strip_leaked_tool_markup

    # 1. 流式与全量 DSML/XML 剥离（复现真实线上全角 U+FF5C 与半角带空格变体）
    exact_dsml = (
        '<｜｜DSML｜｜ calls>\n'
        '<｜｜DSML｜｜ invoke name="edit_workspace_file">\n'
        '<｜｜DSML｜｜ parameter name="rel_path" string="true">results/jgamma.log</｜｜DSML｜｜ parameter>\n'
        '<｜｜DSML｜｜ parameter name="mode" string="true">delete</｜｜DSML｜｜ parameter>\n'
        '</｜｜DSML｜｜ invoke>\n'
        '</｜｜DSML｜｜ calls>'
    )
    spaced_dsml = '< | | DSML | | calls>< | | DSML | | invoke name="foo"></ | | DSML | | invoke></ | | DSML | | calls>'
    mixed = f"当 x < 5 时继续清理。\n{exact_dsml}\n```xml\n<tool_call>doc_example</tool_call>\n```\n<minimax:tool_call>bad</minimax:tool_call>完成。"

    flt = HumanStyleStreamFilter()
    streamed_out = "".join(flt.feed(mixed[i : i + 3]) for i in range(0, len(mixed), 3)) + flt.flush()
    assert flt.saw_leaked_tool_markup is True
    assert "DSML" not in streamed_out
    assert "minimax:tool_call" not in streamed_out
    assert "x < 5" in streamed_out
    assert "<tool_call>doc_example</tool_call>" in streamed_out
    assert "完成。" in streamed_out

    cleaned_spaced, had_spaced = strip_leaked_tool_markup(spaced_dsml)
    assert had_spaced is True and cleaned_spaced == ""

    def _resp(rid: str, output: list[Any]) -> Response:
        return Response(
            id=rid,
            created_at=0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata={},
            model="deepseek-flash",
            object="response",
            output=output,
            parallel_tool_calls=True,
            temperature=0.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            status="completed",
        )

    @function_tool(strict_mode=False)
    def delete_b1_file(path: str) -> str:
        """Delete a file."""
        return json.dumps({"status": "ok", "deleted": path}, ensure_ascii=False)

    # 2. 正常执行中模型第 1 轮泄露纯文本 DSML -> 自动拦截并纠偏，第 2 轮走标准工具调用，第 3 轮输出清晰中文
    class _DsmlRecoveryModel(Model):
        def __init__(self) -> None:
            self.calls = 0
            self.seen_inputs: list[Any] = []

        async def get_response(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
            raise NotImplementedError

        async def stream_response(self, *args: Any, **kwargs: Any):
            input = kwargs.get("input") if "input" in kwargs else (args[1] if len(args) > 1 else [])
            self.calls += 1
            self.seen_inputs.append(input)

            if self.calls == 1:
                msg = ResponseOutputMessage(
                    id="m_dsml",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[ResponseOutputText(annotations=[], text=exact_dsml, type="output_text")],
                )
                for idx in range(0, len(exact_dsml), 11):
                    yield ResponseTextDeltaEvent(
                        content_index=0,
                        delta=exact_dsml[idx : idx + 11],
                        item_id="m_dsml",
                        logprobs=[],
                        output_index=0,
                        sequence_number=idx + 1,
                        type="response.output_text.delta",
                    )
                yield ResponseCompletedEvent(response=_resp("r1", [msg]), sequence_number=99, type="response.completed")
                return

            if self.calls == 2:
                # 校验第 2 次重试历史中不含污染的 DSML assistant 消息，且包含纠偏提示
                serialized = json.dumps(input, ensure_ascii=False, default=str)
                assert "results/jgamma.log" not in serialized
                assert "系统工具调用格式纠偏" in serialized
                tc = ResponseFunctionToolCall(
                    id="fc_1",
                    call_id="call_del_1",
                    name="delete_b1_file",
                    arguments='{"path":"results/jgamma.log"}',
                    type="function_call",
                )
                yield ResponseOutputItemAddedEvent(item=tc, output_index=0, sequence_number=1, type="response.output_item.added")
                yield ResponseOutputItemDoneEvent(item=tc, output_index=0, sequence_number=2, type="response.output_item.done")
                yield ResponseCompletedEvent(response=_resp("r2", [tc]), sequence_number=3, type="response.completed")
                return

            final_txt = "已删除 results/jgamma.log，B1 产物清理完成，下一步开始 B2。"
            msg = ResponseOutputMessage(
                id="m_ok",
                role="assistant",
                status="completed",
                type="message",
                content=[ResponseOutputText(annotations=[], text=final_txt, type="output_text")],
            )
            yield ResponseTextDeltaEvent(
                content_index=0, delta=final_txt, item_id="m_ok", logprobs=[], output_index=0, sequence_number=1, type="response.output_text.delta"
            )
            yield ResponseCompletedEvent(response=_resp("r3", [msg]), sequence_number=2, type="response.completed")

    rec_model = _DsmlRecoveryModel()
    ag_rec = Agent[RunState](name="Coordinator", instructions="test", model=rec_model, tools=[delete_b1_file])

    async def _run_rec():
        return [
            ev
            async for ev in stream_agent_turn(
                ag_rec,
                "删除 B1 全部产物，接下来做 B2",
                run_state=RunState(),
                hitl_policy=HitlPolicy(permission_mode="turbo"),
                max_turns=10,
            )
        ]

    rec_events = asyncio.run(_run_rec())
    err_evs = [ev.content for ev in rec_events if ev.event_type == "error"]
    assert not err_evs, f"Unexpected errors: {err_evs}"
    rec_deltas = "".join(ev.content for ev in rec_events if ev.event_type == "text_delta")
    assert "DSML" not in rec_deltas
    assert "results/jgamma.log" in rec_deltas
    assert any(ev.event_type == "tool_call" and ev.content == "delete_b1_file" for ev in rec_events)
    assert any(ev.event_type == "stage_change" and ev.stage == "工具调用格式自动恢复" for ev in rec_events)
    assert rec_events[-1].event_type == "done"
    assert rec_events[-1].metadata.get("dsml_recovery_attempts") == 1

    # 3. 步数上限进入 synth_agent 无工具收尾：展平纯文本历史 + 即使模型顽固仍吐纯 DSML 也零泄露并输出中文兜底汇报
    class _MaxTurnsStubbornDsmlModel(Model):
        def __init__(self) -> None:
            self.calls = 0
            self.synth_input_seen: Any = None

        async def get_response(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
            raise NotImplementedError

        async def stream_response(self, *args: Any, **kwargs: Any):
            input = kwargs.get("input") if "input" in kwargs else (args[1] if len(args) > 1 else [])
            tools = kwargs.get("tools") if "tools" in kwargs else (args[3] if len(args) > 3 else [])
            self.calls += 1
            if tools:
                tc = ResponseFunctionToolCall(
                    id=f"fc_{self.calls}",
                    call_id=f"call_{self.calls}",
                    name="delete_b1_file",
                    arguments=json.dumps({"path": f"results/b1_{self.calls}.log"}),
                    type="function_call",
                )
                yield ResponseOutputItemAddedEvent(item=tc, output_index=0, sequence_number=1, type="response.output_item.added")
                yield ResponseOutputItemDoneEvent(item=tc, output_index=0, sequence_number=2, type="response.output_item.done")
                yield ResponseCompletedEvent(response=_resp(f"r{self.calls}", [tc]), sequence_number=3, type="response.completed")
                return

            # 进入无工具收尾 synth_agent：记录收到的输入并故意仍只吐纯 DSML 检验双保险
            self.synth_input_seen = list(input) if isinstance(input, list) else input
            msg = ResponseOutputMessage(
                id="m_stubborn",
                role="assistant",
                status="completed",
                type="message",
                content=[ResponseOutputText(annotations=[], text=exact_dsml, type="output_text")],
            )
            yield ResponseTextDeltaEvent(
                content_index=0, delta=exact_dsml, item_id="m_stubborn", logprobs=[], output_index=0, sequence_number=1, type="response.output_text.delta"
            )
            yield ResponseCompletedEvent(response=_resp("rsynth", [msg]), sequence_number=2, type="response.completed")

    stubborn_model = _MaxTurnsStubbornDsmlModel()
    ag_stubborn = Agent[RunState](name="Coordinator", instructions="test", model=stubborn_model, tools=[delete_b1_file])

    async def _run_wrap():
        return [
            ev
            async for ev in stream_agent_turn(
                ag_stubborn,
                "逐个清理 B1 产物",
                run_state=RunState(),
                hitl_policy=HitlPolicy(permission_mode="turbo"),
                max_turns=2,
                segment_max_turns=2,
            )
        ]

    wrap_events = asyncio.run(_run_wrap())
    assert stubborn_model.synth_input_seen is not None
    # 验证展平后不含任何 function_call / function_call_output，且最后一条必为显式 user 总结指令
    assert all(
        (isinstance(item, dict) and item.get("type") not in ("function_call", "function_call_output"))
        for item in stubborn_model.synth_input_seen
    )
    assert stubborn_model.synth_input_seen[-1]["role"] == "user"
    assert "严禁输出任何工具调用" in stubborn_model.synth_input_seen[-1]["content"]

    wrap_deltas = "".join(ev.content for ev in wrap_events if ev.event_type == "text_delta")
    assert "DSML" not in wrap_deltas
    assert "已执行满单轮最大步数上限" in wrap_deltas
    assert "delete_b1_file" in wrap_deltas
    assert wrap_events[-1].event_type == "done"
    assert "DSML" not in wrap_events[-1].content

    # 验证展平辅助直接保留用户目标与工具摘要
    flat = _flatten_history_for_no_tool_summary(
        [
            {"role": "user", "content": "清理 B1"},
            {"type": "function_call", "call_id": "c1", "name": "edit_workspace_file", "arguments": '{"rel_path":"a.log"}'},
            {"type": "function_call_output", "call_id": "c1", "output": '{"status":"ok"}'},
        ]
    )
    assert len(flat) == 2 and flat[0]["role"] == "user" and "edit_workspace_file" in flat[1]["content"]


