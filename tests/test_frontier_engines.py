"""第 10、11、12 关零 Token 单元测试：
1. 全部 10 个官方白盒模板 AST 安全扫描与三区结构检查；
2. 六维前沿硬校验器 6 类典型破坏陷阱 100% 抓包（PDE 边界失配 / Itô 漏项 / BSDE 发散 / MFG 负密度 / MFG 质量漂移 / 神经算子泛化失败）；
3. 全 6 大领域（ODE / Game / PDE / BSDE / MFG / Neural Operator）6 组自修复闭环 trace（首轮失败 -> Debugger 补丁修复 -> Hard Gate PASS）；
4. Debugger `record_pitfall_card` 经验沉淀工具隔离测试与 6 张领域排障卡完整性检查。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from agents.tool_context import ToolContext

from dynopt.agents.debugger import record_pitfall_card, set_default_pitfalls_dir
from dynopt.context import RunState
from dynopt.sandbox import audit_python_code, get_templates_dir
from dynopt.schemas import BoxConstraint, ProblemSpec, ResearchReport
from dynopt.tools.symbolic import derive_symbolic_system
from dynopt.verifiers import DeterministicVerifier
from dynopt.workflow import WorkflowEngine, route_problem

ALL_10_TEMPLATES = [
    "tpl_lqr_riccati.py",
    "tpl_bvp_pmp.py",
    "tpl_direct_collocation.py",
    "tpl_pinn_hjb_hji.py",
    "tpl_rl_control_game.py",
    "tpl_plot_report.py",
    "tpl_pde_boundary_control.py",
    "tpl_deep_bsde_shjb.py",
    "tpl_mfg_coupled_solver.py",
    "tpl_neural_operator_piol.py",
]


def _write_dummy_policy(art_dir: Path, u_val: float = 0.0, d_dim: int = 0) -> None:
    art_dir.mkdir(parents=True, exist_ok=True)
    code = (
        "import numpy as np\n"
        f"def eval_policy(x, t):\n"
        f"    return np.array([{u_val}], dtype=float), np.zeros({d_dim}, dtype=float)\n"
    )
    (art_dir / "policy_eval.py").write_text(code, encoding="utf-8")


# ============================================================================
# 1. 全部 10 个官方白盒模板安全与三区合规检查
# ============================================================================


def test_all_10_templates_pass_ast_and_have_three_zones() -> None:
    tpl_dir = get_templates_dir()
    for name in ALL_10_TEMPLATES:
        p = tpl_dir / name
        assert p.is_file(), f"缺少白盒模板: {name}"
        src = p.read_text(encoding="utf-8")
        audit = audit_python_code(src)
        assert audit.safe, f"模板 {name} 未通过 AST 安全扫描: {audit.violations}"
        for marker in ("# [FIXED_IMPORTS_AND_IO]", "# [AGENT_EDIT_ZONE]", "# [END_AGENT_EDIT_ZONE]", "# [FIXED_SOLVER_DRIVER]"):
            assert marker in src, f"模板 {name} 缺少标准分区标记 {marker}"


def test_all_6_domain_pitfall_cards_exist() -> None:
    pit_dir = Path(__file__).resolve().parents[1] / "data" / "knowledge" / "pitfalls"
    expected = [
        "pitfall_ode_bvp_homotopy_fallback.md",
        "pitfall_pinn_collapse_and_causality.md",
        "pitfall_pde_cfl_and_adjoint_bc.md",
        "pitfall_bsde_ito_and_highdim_variance.md",
        "pitfall_mfg_mass_negativity_fictitious_play.md",
        "pitfall_piol_fno_gibbs_and_deeponet_sampling.md",
    ]
    for fn in expected:
        assert (pit_dir / fn).is_file(), f"缺少排障经验卡: {fn}"


# ============================================================================
# 2. 六维前沿硬校验器 6 类典型破坏陷阱 100% 拦截
# ============================================================================


def test_frontier_verifier_catches_pde_boundary_mismatch(tmp_path: Path) -> None:
    spec = ProblemSpec(
        problem_id="trap_pde",
        title="PDE Boundary Trap",
        problem_type="pde_control",
        horizon_type="finite",
        time_span=(0.0, 1.0),
        state_vars=["y"],
        spatial_vars=["xi1"],
        control_vars=["u"],
        parameters={"alpha": 0.15},
        dynamics_exprs=["alpha * y_xi1_xi1"],
        running_cost_expr="u**2",
        terminal_cost_expr="y**2",
    )
    art = tmp_path / "pde_bad"
    _write_dummy_policy(art)
    t = np.linspace(0, 1, 11)
    xi = np.linspace(0, 1, 11)
    y_field = np.zeros((11, 11))
    u = np.ones((11, 1)) * 2.0  # 故意令右边界 y(1,t)=0 与 u(t)=2.0 严重失配
    np.savez(art / "solution_artifact.npz", t=t, xi=xi, y_field=y_field, u=u, alpha=np.array([0.15]))
    (art / "metrics.json").write_text(json.dumps({"pde_residual_l2": 0.0}), encoding="utf-8")

    rep = DeterministicVerifier().verify(spec, art)
    assert not rep.passed
    assert rep.error_category == "E3_NUMERICAL_BC"
    assert "terminal_bc" in rep.failed_checks


def test_frontier_verifier_catches_missing_ito_term_as_e2(tmp_path: Path) -> None:
    spec = ProblemSpec(
        problem_id="trap_ito",
        title="Missing Ito Trap",
        problem_type="stochastic_control",
        horizon_type="finite",
        time_span=(0.0, 1.0),
        state_vars=["x"],
        control_vars=["u"],
        parameters={"sigma": 1.0},
        dynamics_exprs=["u"],
        diffusion_exprs=["sigma"],
        running_cost_expr="u**2",
        terminal_cost_expr="x**2",
    )
    bad_deriv = derive_symbolic_system(spec)
    bad_deriv.ito_diffusion_term = None  # 故意抹去 Itô 1/2 扩散项

    art = tmp_path / "bsde_ito"
    _write_dummy_policy(art)
    np.savez(
        art / "solution_artifact.npz",
        Y_T_pred=np.ones(64),
        Phi_X_T=np.ones(64),
        Y0_pred=np.array([1.0]),
        V0_analytic=np.array([1.0]),
    )
    rep = DeterministicVerifier().verify(spec, art, derivation=bad_deriv)
    assert not rep.passed
    assert rep.error_category == "E2_SYMBOLIC"


def test_frontier_verifier_catches_bsde_terminal_blowup_as_e4(tmp_path: Path) -> None:
    spec = ProblemSpec(
        problem_id="trap_bsde",
        title="BSDE Blowup Trap",
        problem_type="stochastic_control",
        horizon_type="finite",
        time_span=(0.0, 1.0),
        state_vars=["x"],
        control_vars=["u"],
        parameters={"sigma": 1.0},
        dynamics_exprs=["u"],
        diffusion_exprs=["sigma"],
        running_cost_expr="u**2",
        terminal_cost_expr="x**2",
    )
    art = tmp_path / "bsde_bad"
    _write_dummy_policy(art)
    np.savez(
        art / "solution_artifact.npz",
        Y_T_pred=np.zeros(64),
        Phi_X_T=np.ones(64) * 3.0,  # 终端鞅误差极大
        Y0_pred=np.array([0.2]),
        V0_analytic=np.array([2.0]),
    )
    rep = DeterministicVerifier().verify(spec, art)
    assert not rep.passed
    assert rep.error_category == "E4_SCIML_COLLAPSE"
    assert "bsde_terminal_mse" in rep.failed_checks


def test_frontier_verifier_catches_mfg_negative_density_and_mass_drift_as_e5(tmp_path: Path) -> None:
    spec = ProblemSpec(
        problem_id="trap_mfg",
        title="MFG Physics Trap",
        problem_type="mean_field_game",
        horizon_type="finite",
        time_span=(0.0, 1.0),
        state_vars=["x"],
        control_vars=["u"],
        parameters={"nu": 0.3, "kappa": 1.0},
        dynamics_exprs=["u"],
        diffusion_exprs=["nu"],
        mean_field_coupling_expr="kappa * m",
        running_cost_expr="x**2 + u**2",
        terminal_cost_expr="0.5 * x**2",
    )
    x = np.linspace(-2.0, 2.0, 41)
    t = np.linspace(0.0, 1.0, 11)

    # 陷阱 A：出现负密度
    m_neg = np.full((11, 41), 0.25)
    m_neg[5, 20] = -0.08
    art_neg = tmp_path / "mfg_neg"
    _write_dummy_policy(art_neg)
    np.savez(art_neg / "solution_artifact.npz", t=t, x_grid=x, m_field=m_neg)
    rep_neg = DeterministicVerifier().verify(spec, art_neg)
    assert not rep_neg.passed
    assert rep_neg.error_category == "E5_GAME_EQUILIBRIUM"
    assert "mfg_nonnegativity" in rep_neg.failed_checks

    # 陷阱 B：非负但总质量漂移至 1.35（>1%）
    m_drift = np.full((11, 41), 1.35 / 4.0)
    art_drift = tmp_path / "mfg_drift"
    _write_dummy_policy(art_drift)
    np.savez(art_drift / "solution_artifact.npz", t=t, x_grid=x, m_field=m_drift)
    rep_drift = DeterministicVerifier().verify(spec, art_drift)
    assert not rep_drift.passed
    assert rep_drift.error_category == "E5_GAME_EQUILIBRIUM"
    assert "mfg_mass_conservation" in rep_drift.failed_checks


def test_frontier_verifier_catches_neural_operator_underfit_as_e4(tmp_path: Path) -> None:
    spec = ProblemSpec(
        problem_id="trap_piol",
        title="PIOL Underfit Trap",
        problem_type="optimal_control",
        horizon_type="finite",
        time_span=(0.0, 1.0),
        state_vars=["x"],
        control_vars=["u"],
        parameter_family={"a": (-1.5, -0.2)},
        dynamics_exprs=["a * x + u"],
        running_cost_expr="x**2 + u**2",
        terminal_cost_expr="x**2",
    )
    art = tmp_path / "piol_bad"
    _write_dummy_policy(art)
    np.savez(
        art / "solution_artifact.npz",
        operator_arch=np.array(["pi_deeponet"]),
        test_errors_in_dist=np.full(24, 0.14),  # 14% > 5% 阈值
        test_errors_ood=np.full(4, 0.22),
        operator_inference_speedup=np.array([5.0]),
    )
    rep = DeterministicVerifier().verify(spec, art)
    assert not rep.passed
    assert rep.error_category == "E4_SCIML_COLLAPSE"
    assert "operator_in_dist_generalization" in rep.failed_checks
    assert "operator_ood_generalization" in rep.failed_checks


# ============================================================================
# 3. 第 12 关核心验收：6 大领域 6 组自修复闭环（首轮 FAIL -> 第 1 轮修复 -> PASS）
# ============================================================================


@pytest.mark.parametrize(
    "domain_key,expected_first_err,expected_paradigm",
    [
        ("ode_sat", "E3_NUMERICAL_BC", "direct_collocation"),
        ("game_hji", "E4_SCIML_COLLAPSE", "pinn_hjb_hji"),
        ("pde_heat", "E3_NUMERICAL_BC", "pde_adjoint_collocation"),
        ("bsde_10d", "E4_SCIML_COLLAPSE", "deep_bsde"),
        ("mfg_1d", "E5_GAME_EQUILIBRIUM", "mfg_hjb_fpk_pinn"),
        ("piol_fno", "E4_SCIML_COLLAPSE", "pi_fno"),
    ],
)
def test_six_domain_self_repair_workflow_traces(
    tmp_path: Path,
    domain_key: str,
    expected_first_err: str,
    expected_paradigm: str,
) -> None:
    """验证全部 6 大领域均能通过 WorkflowEngine 捕获首轮物理故障并在 1 轮排障后 Hard Gate PASS。"""

    def _make_spec() -> ProblemSpec:
        if domain_key == "ode_sat":
            return ProblemSpec(
                problem_id="repair_ode",
                title="1D Bounded ODE",
                problem_type="optimal_control",
                horizon_type="finite",
                time_span=(0.0, 1.0),
                state_vars=["x1"],
                control_vars=["u"],
                dynamics_exprs=["u"],
                running_cost_expr="x1**2 + u**2",
                terminal_cost_expr="0",
                initial_state=[1.0],
                control_bounds=[BoxConstraint(var_name="u", lower=-1.0, upper=1.0)],
            )
        if domain_key == "game_hji":
            return ProblemSpec(
                problem_id="repair_game",
                title="1D Nonlinear Game",
                problem_type="zero_sum_game",
                horizon_type="finite",
                time_span=(0.0, 1.0),
                state_vars=["x1"],
                control_vars=["u"],
                disturbance_vars=["d"],
                dynamics_exprs=["-x1**3 + u + d"],
                running_cost_expr="x1**2 + u**2 - 4*d**2",
                terminal_cost_expr="x1**2",
                initial_state=[0.5],
            )
        if domain_key == "pde_heat":
            return ProblemSpec(
                problem_id="repair_pde",
                title="1D Heat Control",
                problem_type="pde_control",
                horizon_type="finite",
                time_span=(0.0, 1.0),
                state_vars=["y"],
                spatial_vars=["xi1"],
                control_vars=["u"],
                parameters={"alpha": 0.15},
                dynamics_exprs=["alpha * y_xi1_xi1"],
                running_cost_expr="u**2",
                terminal_cost_expr="y**2",
            )
        if domain_key == "bsde_10d":
            return ProblemSpec(
                problem_id="repair_bsde",
                title="6D Stochastic Control",
                problem_type="stochastic_control",
                horizon_type="finite",
                time_span=(0.0, 1.0),
                state_vars=[f"x{i}" for i in range(1, 7)],
                control_vars=[f"u{i}" for i in range(1, 7)],
                parameters={"sigma": 1.0},
                dynamics_exprs=[f"u{i}" for i in range(1, 7)],
                diffusion_exprs=["sigma"] * 6,
                running_cost_expr=" + ".join(f"u{i}**2" for i in range(1, 7)),
                terminal_cost_expr=" + ".join(f"x{i}**2" for i in range(1, 7)),
            )
        if domain_key == "mfg_1d":
            return ProblemSpec(
                problem_id="repair_mfg",
                title="1D Congestion MFG",
                problem_type="mean_field_game",
                horizon_type="finite",
                time_span=(0.0, 1.0),
                state_vars=["x"],
                control_vars=["u"],
                parameters={"nu": 0.3, "kappa": 1.0},
                dynamics_exprs=["u"],
                diffusion_exprs=["nu"],
                mean_field_coupling_expr="kappa * m",
                running_cost_expr="x**2 + u**2",
                terminal_cost_expr="0.5 * x**2",
            )
        return ProblemSpec(
            problem_id="repair_fno",
            title="1D PDE PI-FNO",
            problem_type="pde_control",
            horizon_type="finite",
            time_span=(0.0, 1.0),
            state_vars=["y"],
            spatial_vars=["xi1"],
            control_vars=["u"],
            input_function_family="Periodic GRF",
            dynamics_exprs=["0.08 * y_xi1_xi1"],
            running_cost_expr="y**2 + u**2",
            terminal_cost_expr="0",
        )

    spec = _make_spec()
    assert route_problem(spec).primary_paradigm == expected_paradigm

    art_bad = tmp_path / f"{domain_key}_bad"
    art_good = tmp_path / f"{domain_key}_good"
    first_error_seen: list[str] = []

    def _write_artifacts(target: Path, broken: bool) -> None:
        if domain_key == "ode_sat":
            t = np.linspace(0.0, 1.0, 21)
            u_const = -1.8 if broken else -0.5  # 首轮控制越界（|-1.8| > 1.0），修复后合法
            x = (1.0 + u_const * t).reshape(-1, 1)
            u = np.full((21, 1), u_const)
            _write_dummy_policy(target, u_val=u_const)
            np.savez(target / "solution_artifact.npz", t=t, x=x, u=u)
        elif domain_key == "game_hji":
            _write_dummy_policy(target, u_val=0.0, d_dim=1)
            gx = np.linspace(-1.0, 1.0, 32).reshape(-1, 1)
            gt = np.linspace(0.0, 1.0, 32)
            if broken:
                # 零值塌缩陷阱
                np.savez(
                    target / "solution_artifact.npz",
                    eval_grid_x=gx,
                    eval_grid_t=gt,
                    V_pred=np.zeros(32),
                    grad_V_pred=np.zeros((32, 1)),
                    dV_dt_pred=np.zeros(32),
                )
            else:
                # 精确满足 HJI 残差的稳定值场（由局部精确算式构造）
                v_p = np.ones(32) * 2.0
                gv_p = np.ones((32, 1)) * 0.5
                # HJI = V_t + x^2 - x^3 * V_x - 3/16 * V_x^2 = 0 => V_t = -x^2 + x^3 * V_x + 3/16 * V_x^2
                x1 = gx[:, 0]
                vx = gv_p[:, 0]
                vt_p = -(x1**2) + (x1**3) * vx + (3.0 / 16.0) * (vx**2)
                np.savez(
                    target / "solution_artifact.npz",
                    eval_grid_x=gx,
                    eval_grid_t=gt,
                    V_pred=v_p,
                    grad_V_pred=gv_p,
                    dV_dt_pred=vt_p,
                )
        elif domain_key == "pde_heat":
            _write_dummy_policy(target)
            t = np.linspace(0.0, 1.0, 11)
            xi = np.linspace(0.0, 1.0, 11)
            y_field = np.zeros((11, 11))
            u = np.full((11, 1), 1.5 if broken else 0.0)
            np.savez(
                target / "solution_artifact.npz",
                t=t,
                xi=xi,
                y_field=y_field,
                u=u,
                alpha=np.array([0.15]),
                adjoint_kkt_residual=np.array([1e-4]),
            )
        elif domain_key == "bsde_10d":
            _write_dummy_policy(target)
            phi = np.ones(64) * 2.0
            y_t = np.zeros(64) if broken else phi + 0.01
            np.savez(
                target / "solution_artifact.npz",
                Y_T_pred=y_t,
                Phi_X_T=phi,
                Y0_pred=np.array([0.4 if broken else 2.01]),
                V0_analytic=np.array([2.0]),
            )
        elif domain_key == "mfg_1d":
            _write_dummy_policy(target)
            x = np.linspace(-2.0, 2.0, 41)
            t = np.linspace(0.0, 1.0, 11)
            m_field = np.full((11, 41), 0.25)
            if broken:
                m_field[3, 10] = -0.1
            np.savez(
                target / "solution_artifact.npz",
                t=t,
                x_grid=x,
                m_field=m_field,
                pde_residual_l2=np.array([0.01]),
                fpk_residual_l2=np.array([0.02]),
                mfg_exploitability_gap=np.array([0.005]),
            )
        else:
            _write_dummy_policy(target)
            err = 0.15 if broken else 0.012
            np.savez(
                target / "solution_artifact.npz",
                operator_arch=np.array(["pi_fno"]),
                test_errors_in_dist=np.full(24, err),
                test_errors_ood=np.full(24, err * 1.1),
                operator_inference_speedup=np.array([15.0]),
            )

    async def fake_formulate(st: RunState) -> None:
        st.problem_spec = spec
        if domain_key not in ("bsde_10d", "piol_fno"):
            st.symbolic_derivation = derive_symbolic_system(spec)

    async def fake_solve(st: RunState) -> None:
        _write_artifacts(art_bad, broken=True)
        st.run_id = f"{domain_key}_bad"
        st.artifacts_dir = str(art_bad)

    async def fake_debug(st: RunState) -> None:
        assert st.verification_report is not None
        first_error_seen.append(str(st.verification_report.error_category))
        _write_artifacts(art_good, broken=False)
        st.run_id = f"{domain_key}_good"
        st.artifacts_dir = str(art_good)

    async def fake_analyze(st: RunState) -> ResearchReport:
        return ResearchReport(
            problem_id=spec.problem_id,
            verification_passed=bool(st.verification_report and st.verification_report.passed),
            claimed_metrics={},
            verified_conclusions=["经确定性校验器复检通过。"],
            empirical_observations=[],
            limitations_and_failure_modes=[],
            citations=[],
            figure_paths=[],
            markdown_body="已完成修复并通过 Hard Gate 校验。",
        )

    engine = WorkflowEngine(
        formulate_fn=fake_formulate,
        solve_fn=fake_solve,
        debug_fn=fake_debug,
        analyze_fn=fake_analyze,
        plot_enabled=False,
    )
    state = RunState()

    async def _run() -> None:
        async for _ in engine.run_streamed(
            f"请建立并求解 {spec.title}：动力学 dx/dt = f(x, u)，目标泛函 min J = integral(x^2 + u^2)dt，时域 t in [0, 1]，初值 x(0) = 1.0。",
            state=state,
        ):
            pass

    asyncio.run(_run())
    assert first_error_seen == [expected_first_err], f"{domain_key}: 期望首轮归因 {expected_first_err}，实际 {first_error_seen}"
    assert state.debug_round == 1
    assert state.verification_report is not None and state.verification_report.passed


def test_record_pitfall_card_isolated_write(tmp_path: Path) -> None:
    """验证 Debugger 经验沉淀工具在隔离目录正确写出 Markdown 排障卡，不污染真实数据目录。"""
    set_default_pitfalls_dir(tmp_path / "pitfalls")
    try:
        payload_str = json.dumps(
            {
                "slug": "test_fno_mode_clip",
                "error_category": "E4_SCIML_COLLAPSE",
                "symptom": "跨分辨率 32->128 出现高频振铃",
                "root_cause": "FNO_MODES 设置高于 Nyquist 频率",
                "verified_fix": "将 FNO_MODES 限制在 N_COARSE//2 - 2 以下并加频域物理损失",
                "sync_to_kb": False,
            }
        )
        t_ctx = ToolContext(
            context=None,
            tool_name="record_pitfall_card",
            tool_call_id="call_pitfall_1",
            tool_arguments=payload_str,
        )
        raw = asyncio.run(record_pitfall_card.on_invoke_tool(t_ctx, payload_str))
        data = json.loads(raw)
        assert data["status"] == "ok"
        card = Path(data["card_path"])
        assert card.is_file()
        assert card.parent == (tmp_path / "pitfalls").resolve()
        assert "E4_SCIML_COLLAPSE" in card.read_text(encoding="utf-8")
    finally:
        set_default_pitfalls_dir(None)
