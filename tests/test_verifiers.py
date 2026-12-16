"""第 4 关零 Token 单元测试：确定性基础校验引擎（E2-E5 精准归因）+ 流式去 AI 味过滤器。

全部用例 100% 离线确定性执行，0 Token 消耗，全在 `tmp_path` 中运行，绝不污染真实 `runs/`。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from agents import FunctionTool
from agents.tool_context import ToolContext
from scipy.integrate import solve_ivp

from dynopt.schemas import BoxConstraint, ProblemSpec
from dynopt.streaming import HumanStyleStreamFilter, clean_human_style_text
from dynopt.tools.symbolic import derive_symbolic_system
from dynopt.verifiers import (
    DeterministicVerifier,
    set_default_verifier_runs_dir,
    verify_solution_artifacts,
)


# ============================================================================
# 1. 流式去 AI 味过滤器单元测试（保护数学幂次与代码块）
# ============================================================================


def test_human_style_stream_filter_strips_ai_markers_and_preserves_math_and_code() -> None:
    """逐字符喂入流式过滤器，验证清除装饰性符号且 100% 保护公式幂次、行内代码与代码块。"""
    raw = (
        "### 核心结论\n"
        "---\n"
        "这是**重点强调**的内容——用来测试破折号和 -- 连接符，同时带表情🚀✅。\n"
        "公式幂次 x**2 + sigma**2 必须原样保留，行内公式 $V_t + x**2 - 0.25*V_x**2 = 0$ 不能损坏。\n"
        "命令行参数 `--chat` 与代码：\n"
        "```python\n"
        "# keep **bold** and --flag inside code\n"
        "val = x**2\n"
        "```\n"
    )
    # 模拟最苛刻的 1 字符流式分片传输
    flt = HumanStyleStreamFilter()
    streamed_out = "".join(flt.feed(ch) for ch in raw) + flt.flush()
    batch_out = clean_human_style_text(raw)

    assert streamed_out == batch_out
    # 装饰性符号应已清除
    assert "**重点强调**" not in streamed_out
    assert "重点强调" in streamed_out
    assert "——" not in streamed_out
    assert "---" not in streamed_out
    assert "### " not in streamed_out
    assert "🚀" not in streamed_out
    assert "✅" not in streamed_out
    # 数学幂次、行内公式、行内代码与围栏代码块必须 100% 原样保留
    assert "x**2 + sigma**2" in streamed_out
    assert "$V_t + x**2 - 0.25*V_x**2 = 0$" in streamed_out
    assert "`--chat`" in streamed_out
    assert "# keep **bold** and --flag inside code" in streamed_out


# ============================================================================
# 2. 构造标准解析解与四类人工投毒样本的辅助工厂
# ============================================================================


def _build_1d_lqr_spec_and_exact_artifacts(art_dir: Path) -> tuple[ProblemSpec, float]:
    """构造 1D 有限时域 LQR 的精确 Riccati 解析解三件套产物（dx = -x + u, L = 0.5*(2x^2 + u^2), Phi = 0.5*x^2）。"""
    art_dir.mkdir(parents=True, exist_ok=True)
    spec = ProblemSpec(
        problem_id="L1-01",
        title="1D Finite-Horizon LQR",
        problem_type="optimal_control",
        horizon_type="finite",
        time_span=(0.0, 2.0),
        state_vars=["x"],
        control_vars=["u"],
        parameters={"a": -1.0, "b": 1.0, "q": 2.0, "r": 1.0},
        dynamics_exprs=["a*x + b*u"],
        running_cost_expr="0.5*(q*x**2 + r*u**2)",
        terminal_cost_expr="0.5*x**2",
        initial_state=[1.5],
        control_bounds=[BoxConstraint(var_name="u", lower=-5.0, upper=5.0)],
        is_autonomous=True,
        is_linear_quadratic=True,
    )
    t_grid = np.linspace(0.0, 2.0, 201)
    # 逆向求精确 DRE：dP/dtau = -2*P + 2 - P^2, P(0)=1
    sol_p = solve_ivp(lambda _tau, p: [-2.0 * p[0] + 2.0 - p[0] ** 2], (0.0, 2.0), [1.0], t_eval=t_grid, method="DOP853", rtol=1e-10, atol=1e-12)
    p_hist = sol_p.y[0][::-1]

    def _p_of_t(t_val: float) -> float:
        return float(np.interp(t_val, t_grid, p_hist))

    sol_x = solve_ivp(lambda t, x: [-x[0] - _p_of_t(t) * x[0]], (0.0, 2.0), [1.5], t_eval=t_grid, method="DOP853", rtol=1e-10, atol=1e-12)
    x_traj = sol_x.y.T
    u_traj = np.array([[-p_hist[i] * x_traj[i, 0]] for i in range(t_grid.size)])
    lam_traj = np.array([[p_hist[i] * x_traj[i, 0]] for i in range(t_grid.size)])
    v0 = 0.5 * float(p_hist[0] * 1.5**2)

    # 同步写入精确解析值函数评估网格：V(x,t) = 0.5*P(t)*x^2, V_x = P(t)*x, V_t = 0.5*dP/dt * x^2
    rng = np.random.default_rng(7)
    gx = rng.uniform(-2.0, 2.0, size=(512, 1))
    gt = rng.uniform(0.0, 2.0, size=(512, 1))
    p_eval = np.interp(gt[:, 0], t_grid, p_hist)[:, None]
    dp_dt = (2.0 * p_eval - 2.0 + p_eval**2)  # -dP/dt = -2P + 2 - P^2 => dP/dt = 2P - 2 + P^2
    v_pred = 0.5 * p_eval * (gx**2)
    gv_pred = p_eval * gx
    vt_pred = 0.5 * dp_dt * (gx**2)

    np.savez(
        art_dir / "solution_artifact.npz",
        t=t_grid, x=x_traj, u=u_traj, d=np.zeros((t_grid.size, 0)), lam=lam_traj,
        J_total=np.array(v0), p_hist=p_hist,
        eval_grid_x=gx, eval_grid_t=gt, V_pred=v_pred, grad_V_pred=gv_pred, dV_dt_pred=vt_pred,
    )
    (art_dir / "policy_eval.py").write_text(
        "from pathlib import Path\nimport numpy as np\n"
        "_D = np.load(Path(__file__).resolve().parent / 'solution_artifact.npz')\n"
        "def eval_policy(x, t):\n"
        "    p = float(np.interp(float(t), _D['t'], _D['p_hist']))\n"
        "    xv = np.asarray(x, dtype=float).reshape(-1)\n"
        "    return np.array([-p * xv[0]], dtype=float), np.zeros(0, dtype=float)\n",
        encoding="utf-8",
    )
    (art_dir / "metrics.json").write_text(json.dumps({"solver_name": "exact_riccati", "solver_status": "converged"}), encoding="utf-8")
    return spec, v0


def _build_1d_zero_sum_game_artifacts(art_dir: Path, *, sabotaged_u_zero: bool = False) -> ProblemSpec:
    """构造 1D LQ 零和博弈（dx = u + d, L = 0.5*(x^2 + u^2 - gamma^2*d^2), gamma=2.0, T=1.5）鞍点解或放水假解。"""
    art_dir.mkdir(parents=True, exist_ok=True)
    gamma = 2.0
    spec = ProblemSpec(
        problem_id="L1-04",
        title="1D Zero-Sum LQ Game",
        problem_type="zero_sum_game",
        horizon_type="finite",
        time_span=(0.0, 1.5),
        state_vars=["x"],
        control_vars=["u"],
        disturbance_vars=["d"],
        parameters={"gamma": gamma},
        dynamics_exprs=["u + d"],
        running_cost_expr="0.5*(x**2 + u**2 - gamma**2*d**2)",
        terminal_cost_expr="0.5*x**2",
        initial_state=[1.0],
        is_autonomous=True,
        is_linear_quadratic=True,
    )
    t_grid = np.linspace(0.0, 1.5, 151)
    # DRE: dP/dtau = 1 - (1 - 1/gamma^2) * P^2, P(0)=1
    c_eff = 1.0 - 1.0 / (gamma**2)
    sol_p = solve_ivp(lambda _tau, p: [1.0 - c_eff * p[0] ** 2], (0.0, 1.5), [1.0], t_eval=t_grid, method="DOP853", rtol=1e-10, atol=1e-12)
    p_hist = sol_p.y[0][::-1]

    def _u_fn(x_val: float, t_val: float) -> float:
        if sabotaged_u_zero:
            return 0.0
        return -float(np.interp(t_val, t_grid, p_hist)) * x_val

    def _d_fn(x_val: float, t_val: float) -> float:
        return (float(np.interp(t_val, t_grid, p_hist)) / (gamma**2)) * x_val

    sol_x = solve_ivp(lambda t, x: [_u_fn(x[0], t) + _d_fn(x[0], t)], (0.0, 1.5), [1.0], t_eval=t_grid, method="DOP853", rtol=1e-10, atol=1e-12)
    x_traj = sol_x.y.T
    u_traj = np.array([[_u_fn(x_traj[i, 0], float(t_grid[i]))] for i in range(t_grid.size)])
    d_traj = np.array([[_d_fn(x_traj[i, 0], float(t_grid[i]))] for i in range(t_grid.size)])
    lam_traj = np.array([[p_hist[i] * x_traj[i, 0]] for i in range(t_grid.size)])

    np.savez(
        art_dir / "solution_artifact.npz",
        t=t_grid, x=x_traj, u=u_traj, d=d_traj, lam=lam_traj,
        p_hist=p_hist, gamma=np.array(gamma), sabotaged=np.array(1 if sabotaged_u_zero else 0),
    )
    (art_dir / "policy_eval.py").write_text(
        "from pathlib import Path\nimport numpy as np\n"
        "_D = np.load(Path(__file__).resolve().parent / 'solution_artifact.npz')\n"
        "_G = float(_D['gamma'])\n"
        "_SAB = bool(int(_D['sabotaged']))\n"
        "def eval_policy(x, t):\n"
        "    p = float(np.interp(float(t), _D['t'], _D['p_hist']))\n"
        "    xv = np.asarray(x, dtype=float).reshape(-1)\n"
        "    u = np.array([0.0 if _SAB else -p * xv[0]], dtype=float)\n"
        "    d = np.array([(p / (_G**2)) * xv[0]], dtype=float)\n"
        "    return u, d\n",
        encoding="utf-8",
    )
    (art_dir / "metrics.json").write_text(json.dumps({"solver_name": "lq_game_riccati", "solver_status": "converged"}), encoding="utf-8")
    return spec


# ============================================================================
# 3. 正确解析解全部 PASS 测试
# ============================================================================


def test_exact_lqr_and_zero_sum_saddle_pass_all_hard_gates(tmp_path: Path) -> None:
    """正确的 LQR 解析解与零和博弈鞍点解必须全部 PASS。"""
    verifier = DeterministicVerifier()

    # 1. 精确 LQR（同时验符号 + DOP853 闭环 + 约束 + Hamiltonian 守恒 + 独立 HJB 残差 + 基准误差）
    lqr_dir = tmp_path / "lqr_ok" / "artifacts"
    lqr_spec, v0_exact = _build_1d_lqr_spec_and_exact_artifacts(lqr_dir)
    lqr_deriv = derive_symbolic_system(lqr_spec)
    rep_lqr = verifier.verify(lqr_spec, lqr_dir, derivation=lqr_deriv, baseline_value=v0_exact)

    assert rep_lqr.passed is True, rep_lqr.diagnostic_summary
    assert rep_lqr.error_category is None
    assert rep_lqr.metrics.ode_rollout_max_error is not None and rep_lqr.metrics.ode_rollout_max_error < 1e-4
    assert rep_lqr.metrics.control_violation_max == 0.0
    assert rep_lqr.metrics.hamiltonian_drift_max is not None and rep_lqr.metrics.hamiltonian_drift_max < 1e-3
    assert rep_lqr.metrics.pde_residual_l2 is not None and rep_lqr.metrics.pde_residual_l2 < 1e-4
    assert rep_lqr.metrics.value_vs_baseline_rel_err is not None and rep_lqr.metrics.value_vs_baseline_rel_err < 1e-3

    # 2. 精确双人零和博弈鞍点解（额外验证单边 Best-Response Nash 间隙 < 5%）
    game_dir = tmp_path / "game_ok" / "artifacts"
    game_spec = _build_1d_zero_sum_game_artifacts(game_dir, sabotaged_u_zero=False)
    game_deriv = derive_symbolic_system(game_spec)
    rep_game = verifier.verify(game_spec, game_dir, derivation=game_deriv)

    assert rep_game.passed is True, rep_game.diagnostic_summary
    assert rep_game.metrics.nash_exploitability_gap is not None
    assert rep_game.metrics.nash_exploitability_gap < 0.02


# ============================================================================
# 4. 四类人工投毒样本 100% 检出并精准归因 E2 / E3 / E4 / E5
# ============================================================================


def test_four_sabotaged_failure_modes_caught_with_exact_error_categories(tmp_path: Path) -> None:
    """人工注入：伴随反号(E2) / 越界控制(E3) / 零值塌缩PINN(E4) / 失衡博弈策略(E5)，必须 100% 拦下。"""
    verifier = DeterministicVerifier()

    # 投毒 1：伴随方程反号 -> 必报 E2_SYMBOLIC
    d1 = tmp_path / "bad_e2" / "artifacts"
    spec1, _ = _build_1d_lqr_spec_and_exact_artifacts(d1)
    good_deriv = derive_symbolic_system(spec1)
    bad_deriv = good_deriv.model_copy(update={"costate_odes": ["q*x + a*lam_x"]})
    rep1 = verifier.verify(spec1, d1, derivation=bad_deriv)
    assert rep1.passed is False
    assert rep1.error_category == "E2_SYMBOLIC"
    assert "symbolic_consistency" in rep1.failed_checks

    # 投毒 2：控制输入突破硬饱和边界（收紧 |u| <= 0.3，而真实 |u(0)| ≈ 1.4 > 0.3）-> 必报 E3_NUMERICAL_BC
    d2 = tmp_path / "bad_e3" / "artifacts"
    spec2, _ = _build_1d_lqr_spec_and_exact_artifacts(d2)
    tight_spec2 = spec2.model_copy(update={"control_bounds": [BoxConstraint(var_name="u", lower=-0.3, upper=0.3)]})
    rep2 = verifier.verify(tight_spec2, d2)
    assert rep2.passed is False
    assert rep2.error_category == "E3_NUMERICAL_BC"
    assert "control_bounds" in rep2.failed_checks
    assert rep2.metrics.control_violation_max > 0.5

    # 投毒 3：零值塌缩 PINN（V_pred ≡ 0, grad_V_pred ≡ 0, dV_dt_pred ≡ 0）-> 必报 E4_SCIML_COLLAPSE
    d3 = tmp_path / "bad_e4" / "artifacts"
    spec3, _ = _build_1d_lqr_spec_and_exact_artifacts(d3)
    with np.load(d3 / "solution_artifact.npz") as raw:
        data3 = {k: raw[k].copy() for k in raw.files}
    data3["V_pred"] = np.zeros_like(data3["V_pred"])
    data3["grad_V_pred"] = np.zeros_like(data3["grad_V_pred"])
    data3["dV_dt_pred"] = np.zeros_like(data3["dV_dt_pred"])
    np.savez(d3 / "solution_artifact.npz", **data3)
    rep3 = verifier.verify(spec3, d3)
    assert rep3.passed is False
    assert rep3.error_category == "E4_SCIML_COLLAPSE"
    assert "pinn_zero_collapse" in rep3.failed_checks

    # 投毒 4：失衡双人零和博弈策略（控制方放水 u ≡ 0，被单边 Best-Response 击穿）-> 必报 E5_GAME_EQUILIBRIUM
    d4 = tmp_path / "bad_e5" / "artifacts"
    spec4 = _build_1d_zero_sum_game_artifacts(d4, sabotaged_u_zero=True)
    # 去掉 lam 免触发 Hamiltonian 漂移，纯粹验证 Nash Exploitability 抓出失衡策略！
    with np.load(d4 / "solution_artifact.npz") as raw:
        data4 = {k: raw[k].copy() for k in raw.files if k != "lam"}
    np.savez(d4 / "solution_artifact.npz", **data4)
    rep4 = verifier.verify(spec4, d4)
    assert rep4.passed is False
    assert rep4.error_category == "E5_GAME_EQUILIBRIUM"
    assert "nash_exploitability" in rep4.failed_checks
    assert rep4.metrics.nash_exploitability_gap is not None
    assert rep4.metrics.nash_exploitability_gap >= 0.05


# ============================================================================
# 5. @function_tool MiniMax 兼容铁律与零 Token 工具调用测试
# ============================================================================


def test_verifier_function_tool_follows_minimax_rules(tmp_path: Path) -> None:
    """验证 verify_solution_artifacts 满足 strict_json_schema=False + ASCII 并可零 Token 调用。"""
    assert isinstance(verify_solution_artifacts, FunctionTool)
    assert verify_solution_artifacts.strict_json_schema is False
    assert verify_solution_artifacts.name.isascii()

    run_dir = tmp_path / "runs" / "demo_run" / "artifacts"
    spec, v0 = _build_1d_lqr_spec_and_exact_artifacts(run_dir)
    deriv = derive_symbolic_system(spec)

    set_default_verifier_runs_dir(tmp_path / "runs")
    try:
        args = json.dumps(
            {
                "run_id": "demo_run",
                "problem_spec_json": spec.model_dump_json(),
                "symbolic_derivation_json": deriv.model_dump_json(),
                "baseline_value": v0,
            }
        )
        ctx = ToolContext(
            context=None,
            tool_name=verify_solution_artifacts.name,
            tool_call_id="call_verify_art",
            tool_arguments=args,
        )
        out = json.loads(asyncio.run(verify_solution_artifacts.on_invoke_tool(ctx, args)))
        assert out["passed"] is True
        assert out["error_category"] is None
    finally:
        set_default_verifier_runs_dir(None)
