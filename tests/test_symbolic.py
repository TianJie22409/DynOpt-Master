"""第 1 关零 Token 单元测试：11 个 Pydantic 契约 + 跨领域 SymPy 符号推演与核验 + MiniMax 工具铁律。

全部用例 100% 离线确定性执行，0 Token 消耗，用 SymPy 严格符号恒等（simplify(lhs - rhs) == 0）
验证正负号、Itô 1/2 系数、Isaacs 鞍点与 MFG 耦合 HJB-FPK 方程。
"""

from __future__ import annotations

import asyncio
import json

import pytest
import sympy as sp
from agents import FunctionTool
from agents.tool_context import ToolContext
from pydantic import ValidationError

from dynopt.schemas import (
    BoxConstraint,
    DiagramAuditReport,
    DiagramPlan,
    ManuscriptAuditReport,
    ManuscriptPlan,
    ProblemSpec,
    ResearchReport,
    RoutingPlan,
    SymbolicDerivation,
    VerificationMetrics,
    VerificationReport,
)
from dynopt.tools.symbolic import (
    _build_local_symbols,
    _parse_sympy_expr,
    derive_optimal_control_system,
    derive_symbolic_system,
    verify_symbolic_derivation,
    verify_symbolic_equations,
)


def _assert_sym_equal(actual_str: str, expected_str: str, spec: ProblemSpec) -> None:
    """用 SymPy 严格断言两个公式符号恒等，不受加减乘除书写顺序影响。"""
    local_dict = _build_local_symbols(spec)
    actual = _parse_sympy_expr(actual_str, local_dict)
    expected = _parse_sympy_expr(expected_str, local_dict)
    diff = sp.simplify(sp.expand(actual - expected))
    assert diff == 0, f"符号不恒等:\n  实测: {actual}\n  预期: {expected}\n  差值: {diff}"


# ============================================================================
# 1. 全部 11 个 Pydantic 强类型数据契约测试
# ============================================================================


def test_all_11_pydantic_schemas_roundtrip() -> None:
    """验证 11 个核心 Pydantic 契约均可正常构建并完成 JSON 序列化/反序列化往返。"""
    box = BoxConstraint(var_name="u", lower=-2.0, upper=2.0)
    spec = ProblemSpec(
        problem_id="L1-01",
        title="1D Finite-Horizon LQR",
        problem_type="optimal_control",
        horizon_type="finite",
        time_span=(0.0, 5.0),
        state_vars=["x"],
        control_vars=["u"],
        parameters={"a": -1.0, "b": 1.0, "q": 2.0, "r": 1.0},
        dynamics_exprs=["a*x + b*u"],
        running_cost_expr="q*x**2 + r*u**2",
        terminal_cost_expr="x**2",
        state_domain=[BoxConstraint(var_name="x", lower=-5.0, upper=5.0)],
        control_bounds=[box],
        is_linear_quadratic=True,
    )
    deriv = SymbolicDerivation(
        hamiltonian_expr="q*x**2 + r*u**2 + lam_x*(a*x + b*u)",
        costate_vars=["lam_x"],
        costate_odes=["-a*lam_x - 2*q*x"],
        optimal_control_law=["-b*lam_x/(2*r)"],
        hjb_or_hji_pde_expr="V_t + q*x**2 + a*x*V_x - b**2*V_x**2/(4*r)",
        transversality_conditions=["lam_x(T) = 2*x"],
        sympy_check_passed=True,
    )
    plan = RoutingPlan(
        primary_paradigm="lqr_riccati",
        baseline_paradigm="lqr_riccati",
        fallback_sequence=["bvp_pmp", "direct_collocation"],
        template_ids=["tpl_lqr_riccati.py"],
        rationale="线性-二次有限时域最优控制首选 DRE 解析/高精度数值积分。",
    )
    metrics = VerificationMetrics(
        ode_rollout_max_error=1e-6,
        hamiltonian_drift_max=1e-7,
        value_vs_baseline_rel_err=1e-6,
    )
    v_report = VerificationReport(
        passed=True,
        failed_checks=[],
        metrics=metrics,
        error_category=None,
        diagnostic_summary="全部适用物理校验通过。",
        actionable_fix_hints=[],
    )
    r_report = ResearchReport(
        problem_id="L1-01",
        verification_passed=True,
        claimed_metrics={"ode_rollout_max_error": 1e-6},
        verified_conclusions=["闭环轨迹误差小于 1e-5。"],
        empirical_observations=["控制量全程未触及饱和边界。"],
        limitations_and_failure_modes=["仅适用于线性标称模型。"],
        citations=[],
        figure_paths=[],
        markdown_body="# 实验报告\n校验通过。",
    )
    d_plan = DiagramPlan(
        template_id="parallel_pinn_adaptive_loss",
        candidate_templates=["parallel_pinn_adaptive_loss", "two_phase_coupled_solver"],
        rationale="匹配并行物理网络架构。",
        component_mapping={"HJB_Net": "center_block"},
        variable_arrow_map={"state": ["x", "t"]},
        omml_equations=["V_t + H*(x, grad_V) = 0"],
    )
    d_audit = DiagramAuditReport(
        pptx_path="runs/r1/diagrams/arch.pptx",
        png_path="runs/r1/diagrams/arch.png",
        xml_audit_passed=True,
        line_widths_pt={"1.0": 12},
        fonts={"Arial": 20, "Cambria Math": 4},
    )
    m_plan = ManuscriptPlan(
        venue_type="ieee_journal",
        max_pages=10,
        title="Physics-Informed Optimal Control",
        abstract_draft="We present...",
        section_budgets={"01_intro": 1.5, "03_method": 2.5},
        included_figures=["runs/r1/diagrams/arch.pdf"],
        verified_cite_keys=["bryson1975"],
    )
    m_audit = ManuscriptAuditReport(
        tex_dir="runs/r1/manuscript/ieee_journal",
        pdf_path="runs/r1/manuscript/ieee_journal/main.pdf",
        compile_success=True,
        total_pages=10,
        body_pages=9,
        page_budget_passed=True,
    )

    all_models = [
        box,
        spec,
        deriv,
        plan,
        metrics,
        v_report,
        r_report,
        d_plan,
        d_audit,
        m_plan,
        m_audit,
    ]
    assert len(all_models) == 11
    for obj in all_models:
        restored = type(obj).model_validate_json(obj.model_dump_json())
        assert restored == obj


def test_schema_validation_rejects_invalid_bounds_and_allows_ill_posed_spec() -> None:
    """验证契约会自动拦截非法上下界、维度错配，并允许合法声明非良定问题。"""
    with pytest.raises(ValidationError):
        BoxConstraint(var_name="u", lower=3.0, upper=-1.0)

    with pytest.raises(ValidationError):
        ProblemSpec(
            problem_id="bad_dim",
            title="Dimension Mismatch",
            problem_type="optimal_control",
            horizon_type="finite",
            state_vars=["x1", "x2"],
            control_vars=["u"],
            dynamics_exprs=["x2"],  # 缺少第 2 个方程
            running_cost_expr="x1**2 + u**2",
            is_well_posed=True,
        )

    # 非良定问题（缺参数/缺方程）应允许安全构建并携带 missing_info
    ill_posed = ProblemSpec(
        problem_id="missing_cost",
        title="Ill-posed Problem",
        problem_type="optimal_control",
        horizon_type="finite",
        state_vars=["x1", "x2"],
        control_vars=["u"],
        dynamics_exprs=[],
        running_cost_expr="",
        is_well_posed=False,
        missing_info=["缺少系统动力学方程与代价函数"],
    )
    assert ill_posed.is_well_posed is False


# ============================================================================
# 2. 五大典型控制/博弈/随机/MFG/PDE 精确符号推导验收
# ============================================================================


def test_lqr_symbolic_derivation_exact_signs() -> None:
    """标杆 1：1D 标准二次型 LQR。"""
    spec = ProblemSpec(
        problem_id="L1-01",
        title="1D LQR",
        problem_type="optimal_control",
        horizon_type="finite",
        time_span=(0.0, 5.0),
        state_vars=["x"],
        control_vars=["u"],
        parameters={"a": -1.0, "b": 1.0, "q": 2.0, "r": 1.0, "s_f": 3.0},
        dynamics_exprs=["a*x + b*u"],
        running_cost_expr="0.5*(q*x**2 + r*u**2)",
        terminal_cost_expr="0.5*s_f*x**2",
        is_linear_quadratic=True,
    )
    deriv = derive_symbolic_system(spec)

    assert deriv.sympy_check_passed is True
    assert deriv.costate_vars == ["lam_x"]
    _assert_sym_equal(deriv.hamiltonian_expr, "0.5*q*x**2 + 0.5*r*u**2 + lam_x*(a*x + b*u)", spec)
    _assert_sym_equal(deriv.costate_odes[0], "-q*x - a*lam_x", spec)
    _assert_sym_equal(deriv.optimal_control_law[0], "-b*lam_x/r", spec)
    _assert_sym_equal(
        deriv.hjb_or_hji_pde_expr,
        "V_t + 0.5*q*x**2 + a*x*V_x - b**2*V_x**2/(2*r)",
        spec,
    )
    assert deriv.transversality_conditions == ["lam_x(T) = s_f*x"]


def test_van_der_pol_nonlinear_costate_signs() -> None:
    """标杆 2：Van der Pol 非线性振子（高发伴随方程正负号出错场景）。"""
    spec = ProblemSpec(
        problem_id="L2-01",
        title="Van der Pol Optimal Stabilization",
        problem_type="optimal_control",
        horizon_type="infinite",
        state_vars=["x1", "x2"],
        control_vars=["u"],
        parameters={"mu": 1.0, "r": 0.5},
        dynamics_exprs=["x2", "mu*(1 - x1**2)*x2 - x1 + u"],
        running_cost_expr="0.5*(x1**2 + x2**2 + r*u**2)",
        is_autonomous=True,
    )
    deriv = derive_symbolic_system(spec)

    assert deriv.sympy_check_passed is True
    assert deriv.costate_vars == ["lam_x1", "lam_x2"]
    # dH/dx1 = x1 + lam_x2*(-2*mu*x1*x2 - 1)  =>  lam_x1_dot = -x1 + lam_x2*(2*mu*x1*x2 + 1)
    _assert_sym_equal(deriv.costate_odes[0], "-x1 + lam_x2*(2*mu*x1*x2 + 1)", spec)
    # dH/dx2 = x2 + lam_x1 + lam_x2*mu*(1 - x1**2) => lam_x2_dot = -x2 - lam_x1 - lam_x2*mu*(1 - x1**2)
    _assert_sym_equal(deriv.costate_odes[1], "-x2 - lam_x1 - lam_x2*mu*(1 - x1**2)", spec)
    _assert_sym_equal(deriv.optimal_control_law[0], "-lam_x2/r", spec)
    # 无穷时域自治系统为静态 HJB（不含 V_t）
    _assert_sym_equal(
        deriv.hjb_or_hji_pde_expr,
        "0.5*x1**2 + 0.5*x2**2 + V_x1*x2 + V_x2*(mu*(1 - x1**2)*x2 - x1) - V_x2**2/(2*r)",
        spec,
    )


def test_zero_sum_h_infinity_game_isaacs_saddle_condition() -> None:
    """标杆 3：双人零和 H_infinity 微分博弈（验证 gamma 不与 sympy.gamma 冲突 + Isaacs 鞍点）。"""
    spec = ProblemSpec(
        problem_id="L1-04",
        title="1D H-infinity Zero-Sum Differential Game",
        problem_type="zero_sum_game",
        horizon_type="infinite",
        state_vars=["x"],
        control_vars=["u"],
        disturbance_vars=["d"],
        parameters={"a": 0.5, "b1": 1.0, "b2": 1.0, "q": 1.0, "r": 1.0, "gamma": 2.0},
        dynamics_exprs=["a*x + b1*u + b2*d"],
        running_cost_expr="0.5*(q*x**2 + r*u**2 - gamma**2*d**2)",
        is_autonomous=True,
        is_linear_quadratic=True,
    )
    deriv = derive_symbolic_system(spec)

    assert deriv.sympy_check_passed is True
    assert deriv.isaacs_condition_verified is True
    # u 极小化 -> 负号；d 极大化 -> 正号
    _assert_sym_equal(deriv.optimal_control_law[0], "-b1*lam_x/r", spec)
    _assert_sym_equal(deriv.optimal_disturbance_law[0], "b2*lam_x/gamma**2", spec)
    _assert_sym_equal(
        deriv.hjb_or_hji_pde_expr,
        "0.5*q*x**2 + a*x*V_x - b1**2*V_x**2/(2*r) + b2**2*V_x**2/(2*gamma**2)",
        spec,
    )


def test_stochastic_hjb_preserves_ito_half_term_and_catches_omission() -> None:
    """标杆 4：随机最优控制 Stochastic HJB（必须精确含 Itô 1/2 项，删掉 1/2 必被拦截）。"""
    spec = ProblemSpec(
        problem_id="L5-02",
        title="Multiplicative-Noise Stochastic Control",
        problem_type="stochastic_control",
        horizon_type="finite",
        time_span=(0.0, 2.0),
        state_vars=["x"],
        control_vars=["u"],
        parameters={"a": -0.5, "b": 1.0, "q": 1.0, "r": 1.0, "sigma": 0.4},
        dynamics_exprs=["a*x + b*u"],
        diffusion_exprs=["sigma*x"],
        running_cost_expr="0.5*(q*x**2 + r*u**2)",
        terminal_cost_expr="0.5*x**2",
    )
    deriv = derive_symbolic_system(spec)

    assert deriv.sympy_check_passed is True
    assert deriv.ito_diffusion_term is not None
    # Itô 二阶扩散项：(1/2) * (sigma*x)^2 * V_xx
    _assert_sym_equal(deriv.ito_diffusion_term, "sigma**2 * x**2 * V_x_x / 2", spec)
    _assert_sym_equal(
        deriv.hjb_or_hji_pde_expr,
        "V_t + 0.5*q*x**2 + a*x*V_x - b**2*V_x**2/(2*r) + sigma**2*x**2*V_x_x/2",
        spec,
    )

    # 人工破坏：漏掉 Itô 系数 1/2 -> 独立校验器必须 100% 检出 E2_SYMBOLIC
    bad_deriv = deriv.model_copy(
        update={
            "ito_diffusion_term": "sigma**2 * x**2 * V_x_x",
            "hjb_or_hji_pde_expr": "V_t + 0.5*q*x**2 + a*x*V_x - b**2*V_x**2/(2*r) + sigma**2*x**2*V_x_x",
        }
    )
    check = verify_symbolic_derivation(spec, bad_deriv)
    assert check.passed is False
    assert check.checks["ito_diffusion_term"] is False
    assert check.error_category == "E2_SYMBOLIC"


def test_stochastic_merton_controlled_diffusion() -> None:
    """进阶标杆：Merton 投资组合问题（扩散项显式依赖控制 pi，自动对含 Itô 项的扩展随机 Hamiltonian 极小化）。"""
    spec = ProblemSpec(
        problem_id="L5-03",
        title="Merton Portfolio Problem (Minimization Form)",
        problem_type="stochastic_control",
        horizon_type="finite",
        time_span=(0.0, 1.0),
        state_vars=["x"],
        control_vars=["pi_w"],
        dynamics_exprs=["(r_f + (mu - r_f)*pi_w)*x"],
        diffusion_exprs=["sigma*pi_w*x"],
        running_cost_expr="0",
        terminal_cost_expr="-log(x)",
    )
    deriv = derive_symbolic_system(spec)

    assert deriv.sympy_check_passed is True
    # 极小化形式下 Merton 最优配置比例：pi* = -(mu - r_f)*V_x / (sigma**2 * x * V_x_x)
    _assert_sym_equal(
        deriv.optimal_control_law[0],
        "-(mu - r_f)*V_x / (sigma**2 * x * V_x_x)",
        spec,
    )


def test_lq_mfg_coupled_hjb_fpk_and_sign_tampering_detection() -> None:
    """标杆 5：1D LQ-MFG 平均场博弈（逆向 HJB +nu^2/2，前向 FPK -nu^2/2 且散度展开精确）。"""
    spec = ProblemSpec(
        problem_id="L6-01",
        title="1D LQ-MFG",
        problem_type="mean_field_game",
        horizon_type="finite",
        time_span=(0.0, 1.0),
        state_vars=["x"],
        control_vars=["u"],
        parameters={"a": 0.0, "b": 1.0, "q": 1.0, "r": 1.0, "kappa": 0.5, "nu": 0.3},
        dynamics_exprs=["a*x + b*u"],
        diffusion_exprs=["nu"],
        running_cost_expr="0.5*(q*x**2 + r*u**2)",
        mean_field_coupling_expr="kappa*m",
        terminal_cost_expr="0.5*x**2",
    )
    deriv = derive_symbolic_system(spec)

    assert deriv.sympy_check_passed is True
    assert deriv.ito_diffusion_term is not None
    assert deriv.fpk_pde_expr is not None

    # 逆向 HJB：+(nu^2 / 2) * V_xx，含平均场耦合项 kappa*m
    _assert_sym_equal(deriv.ito_diffusion_term, "nu**2 * V_x_x / 2", spec)
    _assert_sym_equal(
        deriv.hjb_or_hji_pde_expr,
        "V_t + 0.5*q*x**2 + kappa*m + a*x*V_x - b**2*V_x**2/(2*r) + nu**2*V_x_x/2",
        spec,
    )
    # 前向 FPK：m_t + d/dx(m * (a*x - b^2*V_x/r)) - (nu^2 / 2) * m_xx = 0
    _assert_sym_equal(
        deriv.fpk_pde_expr,
        "m_t + m_x*(a*x - b**2*V_x/r) + m*(a - b**2*V_x_x/r) - nu**2*m_x_x/2",
        spec,
    )

    # 人工破坏：把 FPK 扩散项负号改错成正号 -> 独立校验器必须 100% 拦截
    bad_fpk_deriv = deriv.model_copy(
        update={
            "fpk_pde_expr": "m_t + m_x*(a*x - b**2*V_x/r) + m*(a - b**2*V_x_x/r) + nu**2*m_x_x/2"
        }
    )
    check = verify_symbolic_derivation(spec, bad_fpk_deriv)
    assert check.passed is False
    assert check.checks["mfg_fpk_identity"] is False
    assert check.error_category == "E2_SYMBOLIC"


def test_bang_bang_and_pde_adjoint_support() -> None:
    """扩展验证：双积分器时间最优 Bang-Bang 与 1D 热传导 PDE 伴随方程。"""
    # 1. 双积分器时间最优 Bang-Bang（自由终端时间 + 仿射控制）
    bb_spec = ProblemSpec(
        problem_id="L2-05",
        title="Double Integrator Time-Optimal Control",
        problem_type="optimal_control",
        horizon_type="free_final_time",
        state_vars=["x1", "x2"],
        control_vars=["u"],
        dynamics_exprs=["x2", "u"],
        running_cost_expr="1",
        terminal_cost_expr="0",
        terminal_state_constraints={"x1": 0.0, "x2": 0.0},
        control_bounds=[BoxConstraint(var_name="u", lower=-1.0, upper=1.0)],
    )
    bb_deriv = derive_symbolic_system(bb_spec)
    assert bb_deriv.sympy_check_passed is True
    assert "Piecewise" in bb_deriv.optimal_control_law[0]
    assert any("H*(x(T), lam(T), T) = 0" in c for c in bb_deriv.transversality_conditions)

    # 2. 1D 热传导分布控制形式伴随 PDE
    pde_spec = ProblemSpec(
        problem_id="L4-01",
        title="1D Heat Equation Distributed Control",
        problem_type="pde_control",
        horizon_type="finite",
        time_span=(0.0, 1.0),
        state_vars=["y"],
        spatial_vars=["xi1"],
        control_vars=["u"],
        parameters={"alpha": 0.1, "q": 1.0, "r": 0.5},
        dynamics_exprs=["alpha*y_xi1_xi1 + u"],
        running_cost_expr="0.5*(q*y**2 + r*u**2)",
        terminal_cost_expr="0.5*y**2",
    )
    pde_deriv = derive_symbolic_system(pde_spec)
    assert pde_deriv.sympy_check_passed is True
    assert pde_deriv.adjoint_pde_expr is not None
    _assert_sym_equal(pde_deriv.adjoint_pde_expr, "p_y_t + alpha*p_y_xi1_xi1 + q*y", pde_spec)
    _assert_sym_equal(pde_deriv.optimal_control_law[0], "-p_y/r", pde_spec)


def test_verifier_catches_flipped_costate_sign() -> None:
    """专门测试：若大模型把伴随方程写成了 +dH/dx（漏负号），校验器必须精准报警。"""
    spec = ProblemSpec(
        problem_id="sign_trap",
        title="Costate Sign Trap",
        problem_type="optimal_control",
        horizon_type="finite",
        state_vars=["x"],
        control_vars=["u"],
        dynamics_exprs=["-x + u"],
        running_cost_expr="0.5*(x**2 + u**2)",
    )
    good = derive_symbolic_system(spec)
    # 故意把 -x + lam_x 反号成 x - lam_x
    flipped = good.model_copy(update={"costate_odes": ["x - lam_x"]})
    res = verify_symbolic_derivation(spec, flipped)

    assert res.passed is False
    assert res.checks["costate_ode_signs"] is False
    assert res.error_category == "E2_SYMBOLIC"
    assert any("符号反了" in msg for msg in res.errors)


# ============================================================================
# 3. @function_tool MiniMax 兼容铁律与零 Token 工具调用测试
# ============================================================================


def test_function_tools_follow_minimax_compatibility_rules() -> None:
    """铁律检验：所有工具必须 strict_json_schema=False 且工具名为纯英文 ASCII，并可零 Token 直接调用。"""
    for tool in (derive_optimal_control_system, verify_symbolic_equations):
        assert isinstance(tool, FunctionTool)
        assert tool.strict_json_schema is False
        assert tool.name.isascii()

    # 零 Token 模拟 SDK 调用工具链路（derive -> verify）
    derive_args = json.dumps(
        {
            "problem_type": "optimal_control",
            "state_vars": ["x"],
            "control_vars": ["u"],
            "dynamics_exprs": ["-x + u"],
            "running_cost_expr": "2*x**2 + u**2",
            "terminal_cost_expr": "x**2",
            "horizon_type": "finite",
        }
    )
    derive_ctx = ToolContext(
        context=None,
        tool_name=derive_optimal_control_system.name,
        tool_call_id="call_derive_test",
        tool_arguments=derive_args,
    )
    derive_raw = asyncio.run(derive_optimal_control_system.on_invoke_tool(derive_ctx, derive_args))
    derive_data = json.loads(derive_raw)
    assert derive_data["status"] == "ok"
    assert derive_data["symbolic_derivation"]["sympy_check_passed"] is True

    verify_args = json.dumps(
        {
            "problem_spec_json": json.dumps(derive_data["problem_spec"]),
            "symbolic_derivation_json": json.dumps(derive_data["symbolic_derivation"]),
        }
    )
    verify_ctx = ToolContext(
        context=None,
        tool_name=verify_symbolic_equations.name,
        tool_call_id="call_verify_test",
        tool_arguments=verify_args,
    )
    verify_raw = asyncio.run(verify_symbolic_equations.on_invoke_tool(verify_ctx, verify_args))
    verify_data = json.loads(verify_raw)
    assert verify_data["passed"] is True
    assert verify_data["error_category"] is None


def test_unified_math_conventions_bedrock_and_progressive_loader() -> None:
    """验证统一数学约定根基 docs/MATH_CONVENTIONS.md 无 1/2 冲突、章节完备且支持渐进式按需读取。"""
    from dynopt.agents import build_research_team
    from dynopt.tools.conventions import (
        get_math_conventions_path,
        list_math_convention_sections,
        load_math_convention_section,
        read_math_convention_section,
    )

    doc_path = get_math_conventions_path()
    assert doc_path.is_file(), f"缺少数学根基文档: {doc_path}"
    full_text = doc_path.read_text(encoding="utf-8")

    # 1. 确认已彻底统一为标准二次型 1/2 口径，无旧口径冲突残留
    assert "无隐式 1/2" not in full_text
    assert "无 1/2 前缀" not in full_text
    assert r"V(x) = \frac{1}{2} x^\top P x" in full_text
    assert r"-\frac{3}{2} n c_1 t" in full_text
    assert r"\Delta_d = \max_{d \in \mathcal{D}} J(u^*, d) - J(u^*, d^*)" in full_text
    assert r"- \dfrac{b^2}{2r}\|\nabla_x V\|^2" in full_text

    # 2. 确认 0..14 共 15 章解析完备
    sections = list_math_convention_sections()
    assert [s["chapter_id"] for s in sections] == [str(i) for i in range(15)]

    # 3. 校验按需分章读取（目录 / 编号 / 英文别名 / 中文关键词）
    idx_res = read_math_convention_section("index")
    assert idx_res["status"] == "ok" and len(idx_res["sections"]) == 15
    assert "0. 全局约定" in idx_res["chapter_0_summary"]

    sc_res = read_math_convention_section("spacecraft")
    assert sc_res["status"] == "ok" and sc_res["chapter_id"] == "9"
    assert "HCW" in sc_res["content"] and "ROE" in sc_res["content"]

    imp_res = read_math_convention_section("脉冲")
    assert imp_res["status"] == "ok" and imp_res["chapter_id"] == "4"
    assert "QVI" in imp_res["content"]

    pit_res = read_math_convention_section("pitfalls")
    assert pit_res["status"] == "ok" and pit_res["chapter_id"] == "13"
    assert "E4_SCIML_COLLAPSE" in pit_res["content"]

    # 4. 校验 @function_tool MiniMax 兼容铁律与三类专员挂载
    assert isinstance(load_math_convention_section, FunctionTool)
    assert load_math_convention_section.strict_json_schema is False
    assert load_math_convention_section.name.isascii()

    tool_ctx = ToolContext(
        context=None,
        tool_name=load_math_convention_section.name,
        tool_call_id="call_conv_test",
        tool_arguments='{"section": "mfg"}',
    )
    tool_out = json.loads(
        asyncio.run(load_math_convention_section.on_invoke_tool(tool_ctx, '{"section": "mfg"}'))
    )
    assert tool_out["status"] == "ok" and tool_out["chapter_id"] == "6"

    team = build_research_team(model="dummy-model-zero-token")
    for ag in (team.formulator, team.debugger, team.paper_writer):
        names = {t.name for t in ag.tools if isinstance(t, FunctionTool)}
        assert "load_math_convention_section" in names
