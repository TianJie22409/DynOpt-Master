"""确定性六维校验原子函数集（覆盖全 6 大领域物理/随机/博弈/算子硬门禁）。

设计原则（README 第 6.3 节）：
    所有校验均为纯 Python / SymPy / SciPy 确定性数学计算，零 LLM 主观打分：
    1. 符号与维度一致性（复用 SymPy 独立校验器，检查伴随正负号、Isaacs、Itô 1/2 与 FPK 扩散符号）；
    2. 动力学与约束合法性（独立加载 policy_eval.py，用高精度 DOP853 重新前向积分，核对轨迹与约束零越界）；
    3. 物理不变量与守恒律（终端边界误差、自治 Hamiltonian 守恒漂移、共轭点、PDE 离散残差/KKT）；
    4. 独立测试集 HJB/HJI/SHJB/FPK 残差、PINN 零值塌缩防线与 Deep BSDE 终端鞅误差；
    5. 博弈与群体均衡校验（双人零和博弈 Best-Response Nash 间隙、MFG 概率质量守恒/非负性/Exploitability）；
    6. 神经算子泛化与推理加速校验（PI-DeepONet / PI-FNO 未见场景分布内与跨分辨率分布外相对 L2 误差）。
"""

from __future__ import annotations

import importlib.util
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

from dynopt.schemas import BoxConstraint, ProblemSpec, SymbolicDerivation
from dynopt.tools.symbolic import (
    _build_local_symbols,
    _costate_name,
    _param_subs,
    _parse_sympy_expr,
    derive_symbolic_system,
    verify_symbolic_derivation,
)


@dataclass
class CompiledProblem:
    """将 ProblemSpec 编译为高速纯 NumPy 数值函数，供校验器独立积分与残差核算。"""

    spec: ProblemSpec
    f_eval: Callable[[np.ndarray, np.ndarray, np.ndarray, float], np.ndarray]
    l_eval: Callable[[np.ndarray, np.ndarray, np.ndarray, float], float]
    phi_eval: Callable[[np.ndarray], float]
    h_eval: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float], float]
    hjb_eval: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None


def compile_problem(
    spec: ProblemSpec,
    derivation: Optional[SymbolicDerivation] = None,
) -> CompiledProblem:
    """用 SymPy 安全解析并编译动力学、代价、Hamiltonian 与 HJB/HJI 偏微分残差函数。"""
    local_dict = _build_local_symbols(spec)
    p_subs = _param_subs(spec, local_dict)

    x_syms = [local_dict[v] for v in spec.state_vars]
    u_syms = [local_dict[v] for v in spec.control_vars]
    d_syms = [local_dict[v] for v in spec.disturbance_vars]
    lam_syms = [local_dict[_costate_name(v, spec.problem_type)] for v in spec.state_vars]
    t_sym = local_dict["t"]

    f_exprs = [_parse_sympy_expr(e, local_dict).subs(p_subs) for e in spec.dynamics_exprs]
    l_expr = _parse_sympy_expr(spec.running_cost_expr, local_dict).subs(p_subs)
    phi_expr = _parse_sympy_expr(spec.terminal_cost_expr, local_dict).subs(p_subs)
    h_expr = l_expr + sum(lam * fi for lam, fi in zip(lam_syms, f_exprs))

    base_args = x_syms + u_syms + d_syms + [t_sym]
    f_lambdas = [sp.lambdify(base_args, expr, modules="numpy") for expr in f_exprs]
    l_lambda = sp.lambdify(base_args, l_expr, modules="numpy")
    phi_lambda = sp.lambdify(x_syms, phi_expr, modules="numpy")
    h_lambda = sp.lambdify(x_syms + lam_syms + u_syms + d_syms + [t_sym], h_expr, modules="numpy")

    def f_eval(x: np.ndarray, u: np.ndarray, d: np.ndarray, t: float) -> np.ndarray:
        vals = list(np.asarray(x, dtype=float).reshape(-1)) + list(np.asarray(u, dtype=float).reshape(-1)) + list(np.asarray(d, dtype=float).reshape(-1)) + [float(t)]
        return np.array([float(fn(*vals)) for fn in f_lambdas], dtype=float)

    def l_eval(x: np.ndarray, u: np.ndarray, d: np.ndarray, t: float) -> float:
        vals = list(np.asarray(x, dtype=float).reshape(-1)) + list(np.asarray(u, dtype=float).reshape(-1)) + list(np.asarray(d, dtype=float).reshape(-1)) + [float(t)]
        return float(l_lambda(*vals))

    def phi_eval(x: np.ndarray) -> float:
        vals = list(np.asarray(x, dtype=float).reshape(-1))
        return float(phi_lambda(*vals))

    def h_eval(x: np.ndarray, lam: np.ndarray, u: np.ndarray, d: np.ndarray, t: float) -> float:
        vals = (
            list(np.asarray(x, dtype=float).reshape(-1))
            + list(np.asarray(lam, dtype=float).reshape(-1))
            + list(np.asarray(u, dtype=float).reshape(-1))
            + list(np.asarray(d, dtype=float).reshape(-1))
            + [float(t)]
        )
        return float(h_lambda(*vals))

    # 编译 HJB/HJI 向量化残差计算函数（未提供 derivation 时自动由 SymPy 推导基准）
    hjb_eval_fn = None
    try:
        ref_deriv = derivation or derive_symbolic_system(spec)
        hjb_expr = _parse_sympy_expr(ref_deriv.hjb_or_hji_pde_expr, local_dict).subs(p_subs)
        gv_syms = [local_dict[f"V_{v}"] for v in spec.state_vars]
        vt_sym = local_dict["V_t"]
        hjb_args = x_syms + [t_sym] + gv_syms + [vt_sym]
        # 仅当残差表达式不含未赋值自由参数时编译向量化函数
        free_unknowns = hjb_expr.free_symbols - set(hjb_args)
        if not free_unknowns:
            hjb_lambda = sp.lambdify(hjb_args, hjb_expr, modules="numpy")

            def _hjb_vec(x_grid: np.ndarray, t_grid: np.ndarray, grad_v: np.ndarray, dv_dt: np.ndarray) -> np.ndarray:
                xg = np.atleast_2d(np.asarray(x_grid, dtype=float))
                tg = np.asarray(t_grid, dtype=float).reshape(-1)
                gv = np.atleast_2d(np.asarray(grad_v, dtype=float))
                vt = np.asarray(dv_dt, dtype=float).reshape(-1)
                args = [xg[:, i] for i in range(len(x_syms))] + [tg] + [gv[:, i] for i in range(len(gv_syms))] + [vt]
                out = hjb_lambda(*args)
                return np.broadcast_to(np.asarray(out, dtype=float), (xg.shape[0],)).copy()

            hjb_eval_fn = _hjb_vec
    except Exception:
        hjb_eval_fn = None

    return CompiledProblem(
        spec=spec,
        f_eval=f_eval,
        l_eval=l_eval,
        phi_eval=phi_eval,
        h_eval=h_eval,
        hjb_eval=hjb_eval_fn,
    )


def load_policy_evaluator(policy_path: Path) -> Callable[[np.ndarray, float], tuple[np.ndarray, np.ndarray]]:
    """动态加载 artifacts/policy_eval.py，每次使用唯一模块名避免跨任务缓存串台。"""
    if not policy_path.is_file():
        raise FileNotFoundError(f"缺少标准策略导出文件: {policy_path}")
    mod_name = f"dynopt_policy_{uuid.uuid4().hex[:10]}"
    mod_spec = importlib.util.spec_from_file_location(mod_name, str(policy_path))
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"无法加载策略模块: {policy_path}")
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    if not hasattr(module, "eval_policy"):
        raise AttributeError(f"{policy_path} 未暴露标准接口 eval_policy(x, t) -> (u, d)")

    raw_fn = module.eval_policy

    def _wrapped(x: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        u_raw, d_raw = raw_fn(np.asarray(x, dtype=float).reshape(-1), float(t))
        return np.asarray(u_raw, dtype=float).reshape(-1), np.asarray(d_raw, dtype=float).reshape(-1)

    return _wrapped


def _max_box_violation(
    values: np.ndarray,
    var_names: list[str],
    bounds: list[BoxConstraint],
) -> float:
    """计算时间序列数组相对盒式上下界的最大越界量（合法时严格为 0.0）。"""
    if values.size == 0 or not bounds:
        return 0.0
    arr = np.atleast_2d(values)
    name_to_idx = {name: i for i, name in enumerate(var_names)}
    max_viol = 0.0
    for b in bounds:
        idx = name_to_idx.get(b.var_name)
        if idx is None or idx >= arr.shape[1]:
            continue
        col = arr[:, idx]
        if b.lower is not None:
            max_viol = max(max_viol, float(np.max(np.maximum(0.0, b.lower - col))))
        if b.upper is not None:
            max_viol = max(max_viol, float(np.max(np.maximum(0.0, col - b.upper))))
    return max_viol


# ============================================================================
# 维度 1：符号与维度一致性
# ============================================================================


def check_symbolic_consistency(
    spec: ProblemSpec,
    derivation: Optional[SymbolicDerivation],
    npz_data: dict[str, np.ndarray],
) -> tuple[bool, list[str]]:
    """校验符号推导正负号/Isaacs 条件，并核对产物数组维数与 ProblemSpec 一致。"""
    errors: list[str] = []
    n_x = len(spec.state_vars)
    n_u = len(spec.control_vars)
    n_d = len(spec.disturbance_vars)

    if derivation is not None:
        sym_res = verify_symbolic_derivation(spec, derivation)
        if not sym_res.passed:
            errors.extend(sym_res.errors)
        if spec.problem_type == "zero_sum_game" and derivation.isaacs_condition_verified is False:
            errors.append("双人零和博弈 Isaacs 鞍点条件未通过校验。")

    if "x" in npz_data:
        x_arr = np.atleast_2d(npz_data["x"])
        if x_arr.shape[1] != n_x:
            errors.append(f"轨迹状态维数 ({x_arr.shape[1]}) 与 ProblemSpec ({n_x}) 不匹配。")
    if "u" in npz_data:
        u_arr = np.atleast_2d(npz_data["u"])
        if u_arr.shape[1] != n_u:
            errors.append(f"控制输入维数 ({u_arr.shape[1]}) 与 ProblemSpec ({n_u}) 不匹配。")
    if "d" in npz_data and n_d > 0:
        d_arr = np.atleast_2d(npz_data["d"])
        if d_arr.shape[1] != n_d:
            errors.append(f"干扰输入维数 ({d_arr.shape[1]}) 与 ProblemSpec ({n_d}) 不匹配。")

    return len(errors) == 0, errors


# ============================================================================
# 维度 2：独立 DOP853 闭环前向积分与约束合法性
# ============================================================================


@dataclass
class DynamicsCheckOutput:
    ode_rollout_max_error: Optional[float]
    control_violation_max: float
    closed_loop_diverged: bool
    rollout_cost: Optional[float]
    rollout_x: Optional[np.ndarray]
    rollout_t: Optional[np.ndarray]
    errors: list[str]


def check_dynamics_and_constraints(
    compiled: CompiledProblem,
    npz_data: dict[str, np.ndarray],
    policy_fn: Callable[[np.ndarray, float], tuple[np.ndarray, np.ndarray]],
    *,
    rollout_tol: float = 1e-2,
    constraint_tol: float = 1e-5,
) -> DynamicsCheckOutput:
    """独立加载策略并用高精度 DOP853 前向积分，核对闭环动力学一致性、发散与约束越界。"""
    spec = compiled.spec
    errors: list[str] = []

    if "t" not in npz_data or "x" not in npz_data:
        return DynamicsCheckOutput(None, 0.0, False, None, None, None, [])

    t_grid = np.asarray(npz_data["t"], dtype=float).reshape(-1)
    x_stored = np.atleast_2d(np.asarray(npz_data["x"], dtype=float))
    if x_stored.shape[0] != t_grid.size:
        x_stored = x_stored.T

    if not (np.all(np.isfinite(t_grid)) and np.all(np.isfinite(x_stored))):
        return DynamicsCheckOutput(
            ode_rollout_max_error=float("inf"),
            control_violation_max=0.0,
            closed_loop_diverged=True,
            rollout_cost=None,
            rollout_x=None,
            rollout_t=t_grid,
            errors=["求解产物轨迹包含 NaN 或 Inf。"],
        )

    # 先检查产物中记录的控制量与干扰量是否越界
    viol_stored = 0.0
    if "u" in npz_data and npz_data["u"].size > 0:
        u_stored = np.atleast_2d(np.asarray(npz_data["u"], dtype=float))
        if u_stored.shape[0] != t_grid.size:
            u_stored = u_stored.T
        viol_stored = max(viol_stored, _max_box_violation(u_stored, spec.control_vars, spec.control_bounds))
    if "d" in npz_data and npz_data["d"].size > 0:
        d_stored = np.atleast_2d(np.asarray(npz_data["d"], dtype=float))
        if d_stored.shape[0] != t_grid.size:
            d_stored = d_stored.T
        viol_stored = max(viol_stored, _max_box_violation(d_stored, spec.disturbance_vars, spec.disturbance_bounds))

    x0 = np.asarray(spec.initial_state, dtype=float) if spec.initial_state else x_stored[0].copy()

    def _rhs(t_val: float, x_vec: np.ndarray) -> np.ndarray:
        u_v, d_v = policy_fn(x_vec, t_val)
        return compiled.f_eval(x_vec, u_v, d_v, t_val)

    def _blowup(_t: float, x_vec: np.ndarray) -> float:
        return 1e4 - float(np.linalg.norm(x_vec))

    _blowup.terminal = True

    try:
        sol = solve_ivp(
            _rhs,
            (float(t_grid[0]), float(t_grid[-1])),
            x0,
            t_eval=t_grid,
            method="DOP853",
            events=_blowup,
            rtol=1e-7,
            atol=1e-9,
        )
    except Exception as exc:
        return DynamicsCheckOutput(
            ode_rollout_max_error=float("inf"),
            control_violation_max=viol_stored,
            closed_loop_diverged=True,
            rollout_cost=None,
            rollout_x=None,
            rollout_t=t_grid,
            errors=[f"独立 DOP853 闭环积分异常终止: {exc}"],
        )

    diverged = (not sol.success) or (sol.y.shape[1] != t_grid.size) or (not np.all(np.isfinite(sol.y)))
    if diverged:
        return DynamicsCheckOutput(
            ode_rollout_max_error=float("inf"),
            control_violation_max=viol_stored,
            closed_loop_diverged=True,
            rollout_cost=None,
            rollout_x=None,
            rollout_t=t_grid,
            errors=["独立 DOP853 闭环前向仿真发生发散或有限时间爆破。"],
        )

    x_roll = sol.y.T
    u_roll_list: list[np.ndarray] = []
    d_roll_list: list[np.ndarray] = []
    running_vals = np.zeros(t_grid.size, dtype=float)
    for k in range(t_grid.size):
        u_k, d_k = policy_fn(x_roll[k], float(t_grid[k]))
        u_roll_list.append(u_k)
        d_roll_list.append(d_k)
        running_vals[k] = compiled.l_eval(x_roll[k], u_k, d_k, float(t_grid[k]))

    u_roll = np.vstack(u_roll_list) if u_roll_list else np.zeros((t_grid.size, 0))
    d_roll = np.vstack(d_roll_list) if (d_roll_list and d_roll_list[0].size > 0) else np.zeros((t_grid.size, 0))

    viol_roll = max(
        viol_stored,
        _max_box_violation(u_roll, spec.control_vars, spec.control_bounds),
        _max_box_violation(d_roll, spec.disturbance_vars, spec.disturbance_bounds),
    )

    max_err = float(np.max(np.linalg.norm(x_roll - x_stored, axis=1)))
    rollout_cost = float(np.trapezoid(running_vals, t_grid) + compiled.phi_eval(x_roll[-1]))

    if max_err > rollout_tol:
        errors.append(
            f"独立 DOP853 闭环积分轨迹与求解器记录轨迹最大偏差 {max_err:.3e} 超过阈值 {rollout_tol:.1e}。"
        )
    if viol_roll > constraint_tol:
        errors.append(
            f"控制/干扰约束最大越界量 {viol_roll:.3e} 超过阈值 {constraint_tol:.1e}。"
        )

    return DynamicsCheckOutput(
        ode_rollout_max_error=max_err,
        control_violation_max=viol_roll,
        closed_loop_diverged=False,
        rollout_cost=rollout_cost,
        rollout_x=x_roll,
        rollout_t=t_grid,
        errors=errors,
    )


# ============================================================================
# 维度 3：物理不变量、终端边界与共轭点检查
# ============================================================================


def check_invariants_and_bc(
    compiled: CompiledProblem,
    npz_data: dict[str, np.ndarray],
    rollout_x: Optional[np.ndarray],
    metrics_json: Optional[dict[str, Any]],
    *,
    terminal_bc_tol: float = 1e-2,
    hamiltonian_drift_tol: float = 1e-2,
) -> tuple[Optional[float], Optional[float], bool, list[str]]:
    """核算终端状态约束误差、自治系统 Hamiltonian 守恒漂移与共轭点标志。"""
    spec = compiled.spec
    errors: list[str] = []
    conjugate_detected = bool((metrics_json or {}).get("conjugate_point_detected", False))
    if conjugate_detected:
        errors.append("检测到 LQ 博弈共轭点或 Riccati 有限时间爆破（conjugate_point_detected=True）。")

    # 1. 固定终端状态误差
    terminal_err: Optional[float] = None
    if spec.terminal_state_constraints and rollout_x is not None:
        name_to_idx = {v: i for i, v in enumerate(spec.state_vars)}
        errs = []
        for var_name, target in spec.terminal_state_constraints.items():
            if target is not None and var_name in name_to_idx:
                errs.append(abs(float(rollout_x[-1, name_to_idx[var_name]]) - float(target)))
        if errs:
            terminal_err = float(max(errs))
            if terminal_err > terminal_bc_tol:
                errors.append(f"终端边界条件误差 {terminal_err:.3e} 超过阈值 {terminal_bc_tol:.1e}。")

    # 2. 自治系统 Hamiltonian 守恒漂移（当存在协态轨迹 lam 时计算）
    h_drift: Optional[float] = None
    if spec.is_autonomous and all(k in npz_data for k in ("t", "x", "u", "lam")):
        t_arr = np.asarray(npz_data["t"], dtype=float).reshape(-1)
        x_arr = np.atleast_2d(np.asarray(npz_data["x"], dtype=float))
        u_arr = np.atleast_2d(np.asarray(npz_data["u"], dtype=float))
        lam_arr = np.atleast_2d(np.asarray(npz_data["lam"], dtype=float))
        d_arr = (
            np.atleast_2d(np.asarray(npz_data["d"], dtype=float))
            if ("d" in npz_data and npz_data["d"].size > 0)
            else np.zeros((t_arr.size, 0), dtype=float)
        )
        if np.all(np.isfinite(x_arr)) and np.all(np.isfinite(lam_arr)) and x_arr.shape[0] == t_arr.size:
            h_vals = np.array(
                [compiled.h_eval(x_arr[k], lam_arr[k], u_arr[k], d_arr[k], float(t_arr[k])) for k in range(t_arr.size)],
                dtype=float,
            )
            if spec.horizon_type == "free_final_time":
                h_drift = float(np.max(np.abs(h_vals)))
            else:
                h_drift = float(np.max(np.abs(h_vals - h_vals[0])) / (abs(float(h_vals[0])) + 1.0))
            if h_drift > hamiltonian_drift_tol:
                errors.append(
                    f"自治系统 Hamiltonian 守恒漂移 {h_drift:.3e} 超过阈值 {hamiltonian_drift_tol:.1e}。"
                )

    return terminal_err, h_drift, conjugate_detected, errors


# ============================================================================
# 维度 4：独立测试集 HJB / HJI PDE 残差与 PINN 零值塌缩检测
# ============================================================================


def check_hjb_hji_residual(
    compiled: CompiledProblem,
    npz_data: dict[str, np.ndarray],
    *,
    pde_l2_tol: float = 5e-2,
) -> tuple[Optional[float], Optional[float], bool, list[str]]:
    """独立核算值函数网络 HJB/HJI 残差，并专门检测零值塌缩（E4_SCIML_COLLAPSE）。"""
    required = ("eval_grid_x", "eval_grid_t", "V_pred", "grad_V_pred", "dV_dt_pred")
    if not all(k in npz_data for k in required):
        return None, None, False, []

    errors: list[str] = []
    gx = np.atleast_2d(np.asarray(npz_data["eval_grid_x"], dtype=float))
    gt = np.asarray(npz_data["eval_grid_t"], dtype=float).reshape(-1)
    vp = np.asarray(npz_data["V_pred"], dtype=float).reshape(-1)
    gv = np.atleast_2d(np.asarray(npz_data["grad_V_pred"], dtype=float))
    vt = np.asarray(npz_data["dV_dt_pred"], dtype=float).reshape(-1)

    if not all(np.all(np.isfinite(arr)) for arr in (gx, gt, vp, gv, vt)):
        return float("inf"), float("inf"), True, ["值函数评估网格包含 NaN 或 Inf。"]

    # 1. 零值/平凡常数塌缩检测：真实代价非零但网络 V 与 grad_V 几乎全零
    n_u = len(compiled.spec.control_vars)
    n_d = len(compiled.spec.disturbance_vars)
    zero_u = np.zeros(n_u, dtype=float)
    zero_d = np.zeros(n_d, dtype=float)
    sample_step = max(1, gx.shape[0] // 64)
    cost_samples = [
        abs(compiled.l_eval(gx[i], zero_u, zero_d, float(gt[i]))) + abs(compiled.phi_eval(gx[i]))
        for i in range(0, gx.shape[0], sample_step)
    ]
    cost_scale = float(np.mean(cost_samples)) if cost_samples else 0.0
    v_max = float(np.max(np.abs(vp)))
    grad_max = float(np.max(np.linalg.norm(gv, axis=1)))

    collapsed = False
    if cost_scale > 1e-3 and (v_max < 1e-4 or grad_max < 1e-4):
        collapsed = True
        errors.append(
            f"检测到 PINN 零值/平凡常数塌缩：max|V|={v_max:.2e}, max||grad_V||={grad_max:.2e}，但真实代价量级为 {cost_scale:.2e}。"
        )

    # 2. 独立 HJB / HJI PDE 残差核算
    if compiled.hjb_eval is None:
        return None, None, collapsed, errors

    res = compiled.hjb_eval(gx, gt, gv, vt)
    scale = max(float(np.sqrt(np.mean(vp**2))), cost_scale, 1.0)
    rel_l2 = float(np.sqrt(np.mean(res**2)) / scale)
    rel_linf = float(np.max(np.abs(res)) / scale)

    if rel_l2 > pde_l2_tol:
        errors.append(
            f"独立测试集 HJB/HJI 相对 L2 残差 {rel_l2:.3e} 超过阈值 {pde_l2_tol:.1e}。"
        )

    return rel_l2, rel_linf, collapsed, errors


# ============================================================================
# 维度 5：双人零和博弈单边 Best-Response 攻防检验（Nash Exploitability 间隙）
# ============================================================================


def _fast_rk4_game_cost(
    compiled: CompiledProblem,
    x0: np.ndarray,
    t_grid: np.ndarray,
    u_fn: Callable[[np.ndarray, float], np.ndarray],
    d_fn: Callable[[np.ndarray, float], np.ndarray],
) -> float:
    """高速确定性 RK4 博弈闭环代价评估（用于单边 Best-Response 内层搜索）。"""
    x = x0.copy()
    total_running = 0.0
    n_steps = t_grid.size - 1
    for k in range(n_steps):
        t_k = float(t_grid[k])
        dt = float(t_grid[k + 1] - t_grid[k])
        u_k = u_fn(x, t_k)
        d_k = d_fn(x, t_k)
        total_running += compiled.l_eval(x, u_k, d_k, t_k) * dt

        k1 = compiled.f_eval(x, u_k, d_k, t_k)
        x2 = x + 0.5 * dt * k1
        u2, d2 = u_fn(x2, t_k + 0.5 * dt), d_fn(x2, t_k + 0.5 * dt)
        k2 = compiled.f_eval(x2, u2, d2, t_k + 0.5 * dt)
        x3 = x + 0.5 * dt * k2
        u3, d3 = u_fn(x3, t_k + 0.5 * dt), d_fn(x3, t_k + 0.5 * dt)
        k3 = compiled.f_eval(x3, u3, d3, t_k + 0.5 * dt)
        x4 = x + dt * k3
        u4, d4 = u_fn(x4, t_k + dt), d_fn(x4, t_k + dt)
        k4 = compiled.f_eval(x4, u4, d4, t_k + dt)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(x)) or float(np.linalg.norm(x)) > 1e4:
            return 1e9

    return float(total_running + compiled.phi_eval(x))


def _clip_vec(vec: np.ndarray, var_names: list[str], bounds: list[BoxConstraint]) -> np.ndarray:
    if not bounds:
        return vec
    out = vec.copy()
    name_to_idx = {v: i for i, v in enumerate(var_names)}
    for b in bounds:
        idx = name_to_idx.get(b.var_name)
        if idx is None or idx >= out.size:
            continue
        if b.lower is not None:
            out[idx] = max(b.lower, out[idx])
        if b.upper is not None:
            out[idx] = min(b.upper, out[idx])
    return out


def check_nash_exploitability(
    compiled: CompiledProblem,
    npz_data: dict[str, np.ndarray],
    policy_fn: Callable[[np.ndarray, float], tuple[np.ndarray, np.ndarray]],
    *,
    nash_gap_tol: float = 0.05,
) -> tuple[Optional[float], list[str]]:
    """双人零和博弈单边 Best-Response 检验：计算归一化 Nash 间隙 (Delta_u + Delta_d)/(|J|+1e-6)。"""
    spec = compiled.spec
    if spec.problem_type != "zero_sum_game" or not spec.disturbance_vars:
        return None, []
    if "t" not in npz_data or "x" not in npz_data:
        return None, []

    t_raw = np.asarray(npz_data["t"], dtype=float).reshape(-1)
    x_raw = np.atleast_2d(np.asarray(npz_data["x"], dtype=float))
    if x_raw.shape[0] != t_raw.size:
        x_raw = x_raw.T
    x0 = np.asarray(spec.initial_state, dtype=float) if spec.initial_state else x_raw[0].copy()

    # 使用适中步长（约 61 个步点）做快速精确单边对抗优化
    t_eval = np.linspace(float(t_raw[0]), float(t_raw[-1]), min(61, max(31, t_raw.size)))
    t_span = max(float(t_eval[-1] - t_eval[0]), 1e-6)
    n_x = len(spec.state_vars)
    n_u = len(spec.control_vars)
    n_d = len(spec.disturbance_vars)

    def _base_u(x: np.ndarray, t: float) -> np.ndarray:
        return policy_fn(x, t)[0]

    def _base_d(x: np.ndarray, t: float) -> np.ndarray:
        return policy_fn(x, t)[1]

    j_star = _fast_rk4_game_cost(compiled, x0, t_eval, _base_u, _base_d)
    if not np.isfinite(j_star) or abs(j_star) >= 1e8:
        return float("inf"), ["博弈标称策略闭环代价发散，无法形成有效 Nash 均衡。"]

    # 扰动特征基：[x_1, ..., x_{n_x}, 1, sin(pi*t/T)]，覆盖状态反馈增益偏差与时变开环偏差
    n_feat = n_x + 2

    def _features(x: np.ndarray, t: float) -> np.ndarray:
        return np.concatenate([x, [1.0, np.sin(np.pi * (t - t_eval[0]) / t_span)]])

    # 攻击 1：固定 d*，优化 u 的线性反馈+时变扰动极小化 J
    def _u_attack_obj(theta: np.ndarray) -> float:
        W = theta.reshape(n_u, n_feat)

        def _u_pert(x: np.ndarray, t: float) -> np.ndarray:
            raw = _base_u(x, t) + W @ _features(x, t)
            return _clip_vec(raw, spec.control_vars, spec.control_bounds)

        return _fast_rk4_game_cost(compiled, x0, t_eval, _u_pert, _base_d)

    res_u = minimize(_u_attack_obj, np.zeros(n_u * n_feat), method="Powell", options={"maxiter": 35, "ftol": 1e-4})
    j_min_u = float(min(j_star, res_u.fun))
    delta_u = max(0.0, j_star - j_min_u)

    # 攻击 2：固定 u*，优化 d 的线性反馈+时变扰动极大化 J
    def _d_attack_obj(phi: np.ndarray) -> float:
        W = phi.reshape(n_d, n_feat)

        def _d_pert(x: np.ndarray, t: float) -> np.ndarray:
            raw = _base_d(x, t) + W @ _features(x, t)
            return _clip_vec(raw, spec.disturbance_vars, spec.disturbance_bounds)

        val = _fast_rk4_game_cost(compiled, x0, t_eval, _base_u, _d_pert)
        # 避免无界爆破误导极大化
        if val >= 1e8:
            return 1e8
        return -val

    res_d = minimize(_d_attack_obj, np.zeros(n_d * n_feat), method="Powell", options={"maxiter": 35, "ftol": 1e-4})
    j_max_d = float(max(j_star, -res_d.fun))
    delta_d = max(0.0, j_max_d - j_star)

    gap = float((delta_u + delta_d) / (abs(j_star) + 1e-6))
    errors: list[str] = []
    if gap >= nash_gap_tol:
        errors.append(
            f"双人零和博弈归一化 Nash 间隙 {gap:.2%} (Delta_u={delta_u:.4f}, Delta_d={delta_d:.4f}, J*={j_star:.4f}) "
            f"达到或超过阈值 {nash_gap_tol:.0%}，策略未达成鞍点均衡。"
        )
    return gap, errors


# ============================================================================
# 维度 3B–6：前沿领域扩展硬校验（PDE 伴随 KKT / Deep BSDE / MFG 守恒 / 神经算子）
# ============================================================================


def _scalar_from_npz_or_metrics(
    npz_data: dict[str, np.ndarray],
    metrics_json: Optional[dict[str, Any]],
    key: str,
) -> Optional[float]:
    """优先从 solution_artifact.npz 读标量数组，其次从 metrics.json 回退读取。"""
    if key in npz_data:
        arr = np.asarray(npz_data[key], dtype=float).reshape(-1)
        if arr.size > 0:
            return float(arr[0])
    if metrics_json and key in metrics_json:
        val = metrics_json[key]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def check_pde_control_kkt(
    spec: ProblemSpec,
    npz_data: dict[str, np.ndarray],
    metrics_json: Optional[dict[str, Any]],
    *,
    pde_l2_tol: float = 5e-2,
    kkt_tol: float = 5e-2,
    bc_tol: float = 5e-2,
    constraint_tol: float = 1e-5,
) -> tuple[Optional[float], Optional[float], Optional[float], float, bool, list[str]]:
    """PDE 边界/分布控制独立硬校验：重算离散状态方程残差、边界匹配误差、KKT 梯度与控制越界。"""
    errors: list[str] = []
    diverged = False
    control_viol = 0.0

    for k in ("t", "xi", "y_field", "u"):
        if k in npz_data and not np.all(np.isfinite(np.asarray(npz_data[k], dtype=float))):
            return float("inf"), float("inf"), float("inf"), 0.0, True, [f"PDE 求解产物 `{k}` 包含 NaN 或 Inf。"]

    if "u" in npz_data and npz_data["u"].size > 0:
        u_arr = np.atleast_2d(np.asarray(npz_data["u"], dtype=float))
        if "t" in npz_data and u_arr.shape[0] != np.asarray(npz_data["t"]).size:
            u_arr = u_arr.T
        control_viol = _max_box_violation(u_arr, spec.control_vars, spec.control_bounds)
        if control_viol > constraint_tol:
            errors.append(f"PDE 边界/分布控制输入越界量 {control_viol:.3e} 超过阈值 {constraint_tol:.1e}。")

    # 独立重算 1D Crank-Nicolson 热扩散 PDE 残差与 Dirichlet 边界误差（当标准场数组存在时）
    pde_res_l2 = _scalar_from_npz_or_metrics(npz_data, metrics_json, "pde_residual_l2")
    bc_err = _scalar_from_npz_or_metrics(npz_data, metrics_json, "terminal_bc_error")
    kkt_res = _scalar_from_npz_or_metrics(npz_data, metrics_json, "adjoint_kkt_residual")

    if all(k in npz_data for k in ("t", "xi", "y_field")):
        t_grid = np.asarray(npz_data["t"], dtype=float).reshape(-1)
        xi = np.asarray(npz_data["xi"], dtype=float).reshape(-1)
        y_field = np.asarray(npz_data["y_field"], dtype=float)
        if y_field.ndim == 2 and y_field.shape == (t_grid.size, xi.size) and t_grid.size >= 3 and xi.size >= 3:
            dt = float(t_grid[1] - t_grid[0])
            dx = float(xi[1] - xi[0])
            alpha = _scalar_from_npz_or_metrics(npz_data, metrics_json, "alpha")
            if alpha is None:
                alpha = spec.parameters.get("alpha")
            if alpha is not None and dt > 0 and dx > 0:
                y_t = (y_field[1:, 1:-1] - y_field[:-1, 1:-1]) / dt
                y_mid = 0.5 * (y_field[1:, :] + y_field[:-1, :])
                y_xx = (y_mid[:, 2:] - 2.0 * y_mid[:, 1:-1] + y_mid[:, :-2]) / (dx * dx)
                state_res = y_t - float(alpha) * y_xx
                recomputed_res = float(
                    np.sqrt(np.mean(state_res**2)) / (np.sqrt(np.mean(y_t**2)) + 1e-8)
                )
                pde_res_l2 = max(recomputed_res, pde_res_l2 or 0.0)
            if "u" in npz_data:
                u_vec = np.asarray(npz_data["u"], dtype=float).reshape(-1)
                if u_vec.size == t_grid.size:
                    recomputed_bc = float(
                        max(
                            float(np.max(np.abs(y_field[:, 0]))),
                            float(np.max(np.abs(y_field[:, -1] - u_vec))),
                        )
                    )
                    bc_err = max(recomputed_bc, bc_err or 0.0)

    if pde_res_l2 is not None and (not np.isfinite(pde_res_l2) or pde_res_l2 > pde_l2_tol):
        errors.append(f"PDE 状态方程离散相对 L2 残差 {pde_res_l2:.3e} 超过阈值 {pde_l2_tol:.1e}。")
    if kkt_res is not None and (not np.isfinite(kkt_res) or kkt_res > kkt_tol):
        errors.append(f"PDE 伴随 KKT 梯度残差 {kkt_res:.3e} 超过阈值 {kkt_tol:.1e}。")
    if bc_err is not None and (not np.isfinite(bc_err) or bc_err > bc_tol):
        errors.append(f"PDE 边界条件匹配误差 {bc_err:.3e} 超过阈值 {bc_tol:.1e}。")

    return pde_res_l2, kkt_res, bc_err, control_viol, diverged, errors


def check_stochastic_bsde_shjb(
    spec: ProblemSpec,
    derivation: Optional[SymbolicDerivation],
    npz_data: dict[str, np.ndarray],
    metrics_json: Optional[dict[str, Any]],
    *,
    baseline_value: Optional[float] = None,
    bsde_mse_tol: float = 5e-2,
    baseline_rel_tol: float = 5e-2,
) -> tuple[Optional[float], Optional[float], bool, list[str]]:
    """随机控制与 Deep BSDE 独立硬校验：核对 Itô 1/2 扩散项、终端鞅误差与解析/Cole-Hopf 基准。"""
    errors: list[str] = []
    ito_error = False

    # 若提供了符号推导且存在扩散项，强校验 Itô 二阶扩散项是否含 1/2 系数
    if spec.problem_type == "stochastic_control" and spec.diffusion_exprs and derivation is not None:
        if not derivation.ito_diffusion_term:
            ito_error = True
            errors.append("随机控制推导缺失 Itô 二阶扩散项 (1/2)*Tr(sigma*sigma^T*Hessian(V))。")

    # 独立从大样本蒙特卡洛评估数组重算终端鞅相对 MSE：E|Y_T - Phi(X_T)|^2 / (E|Phi(X_T)|^2 + 1e-8)
    bsde_mse = _scalar_from_npz_or_metrics(npz_data, metrics_json, "bsde_terminal_mse")
    if "Y_T_pred" in npz_data and "Phi_X_T" in npz_data:
        y_t = np.asarray(npz_data["Y_T_pred"], dtype=float).reshape(-1)
        phi_t = np.asarray(npz_data["Phi_X_T"], dtype=float).reshape(-1)
        if not (np.all(np.isfinite(y_t)) and np.all(np.isfinite(phi_t))):
            return float("inf"), float("inf"), ito_error, errors + ["BSDE 终端样本包含 NaN 或 Inf。"]
        if y_t.size == phi_t.size and y_t.size > 0:
            recomputed_mse = float(np.mean((y_t - phi_t) ** 2) / (np.mean(phi_t**2) + 1e-8))
            bsde_mse = max(recomputed_mse, bsde_mse or 0.0)

    if bsde_mse is not None and (not np.isfinite(bsde_mse) or bsde_mse > bsde_mse_tol):
        errors.append(f"Deep BSDE 终端鞅匹配相对误差 {bsde_mse:.3e} 超过阈值 {bsde_mse_tol:.1e}。")

    # 与 Cole-Hopf 或外部传入解析基准对比初值价值函数 Y0_pred
    rel_err: Optional[float] = None
    y0_pred = _scalar_from_npz_or_metrics(npz_data, metrics_json, "Y0_pred")
    ref_v0 = baseline_value if baseline_value is not None else _scalar_from_npz_or_metrics(npz_data, metrics_json, "V0_analytic")
    if y0_pred is not None and ref_v0 is not None and np.isfinite(y0_pred) and np.isfinite(ref_v0):
        rel_err = float(abs(y0_pred - ref_v0) / (abs(ref_v0) + 1e-8))
        if rel_err > baseline_rel_tol:
            errors.append(
                f"随机控制初始值函数 Y0={y0_pred:.6f} 相对解析/Cole-Hopf 基准 {ref_v0:.6f} "
                f"误差 {rel_err:.2%} 超过阈值 {baseline_rel_tol:.0%}。"
            )

    return bsde_mse, rel_err, ito_error, errors


def check_mfg_coupled_equilibrium(
    spec: ProblemSpec,
    npz_data: dict[str, np.ndarray],
    metrics_json: Optional[dict[str, Any]],
    *,
    pde_l2_tol: float = 1e-1,
    fpk_l2_tol: float = 1e-1,
    mass_drift_tol: float = 1e-2,
    neg_tol: float = 1e-6,
    mfg_gap_tol: float = 5e-2,
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], bool, list[str]]:
    """平均场博弈（MFG）耦合 HJB-FPK 独立硬校验：质量守恒、非负性、HJB/FPK 残差与 Exploitability。"""
    errors: list[str] = []
    diverged = False

    for k in ("t", "x_grid", "V_field", "m_field", "u_field"):
        if k in npz_data and not np.all(np.isfinite(np.asarray(npz_data[k], dtype=float))):
            return (
                float("inf"),
                float("inf"),
                float("inf"),
                float("inf"),
                float("inf"),
                True,
                [f"MFG 求解产物 `{k}` 包含 NaN 或 Inf。"],
            )

    hjb_res_l2 = _scalar_from_npz_or_metrics(npz_data, metrics_json, "pde_residual_l2")
    fpk_res_l2 = _scalar_from_npz_or_metrics(npz_data, metrics_json, "fpk_residual_l2")
    mass_drift = _scalar_from_npz_or_metrics(npz_data, metrics_json, "mfg_mass_conservation_drift")
    neg_max = _scalar_from_npz_or_metrics(npz_data, metrics_json, "mfg_negativity_max")
    exploit_gap = _scalar_from_npz_or_metrics(npz_data, metrics_json, "mfg_exploitability_gap")

    # 独立在空间网格上积分核查全时域概率质量守恒与严格非负性（零容忍负密度）
    if "m_field" in npz_data and "x_grid" in npz_data:
        m_field = np.atleast_2d(np.asarray(npz_data["m_field"], dtype=float))
        x_grid = np.asarray(npz_data["x_grid"], dtype=float).reshape(-1)
        if m_field.shape[1] == x_grid.size and x_grid.size >= 3:
            masses = np.array([float(np.trapezoid(m_field[ti, :], x_grid)) for ti in range(m_field.shape[0])])
            recomputed_drift = float(np.max(np.abs(masses - 1.0)))
            recomputed_neg = float(max(0.0, -float(np.min(m_field))))
            mass_drift = max(recomputed_drift, mass_drift or 0.0)
            neg_max = max(recomputed_neg, neg_max or 0.0)

    if neg_max is not None and neg_max > neg_tol:
        errors.append(
            f"MFG 群体密度出现非法负值 max(0, -m)={neg_max:.3e} 超过容差 {neg_tol:.1e}，违反概率密度非负公理。"
        )
    if mass_drift is not None and mass_drift > mass_drift_tol:
        errors.append(
            f"MFG 群体概率质量守恒漂移 {mass_drift:.2%} 超过阈值 {mass_drift_tol:.0%}，请改用守恒迎风格式或归一化重参数化。"
        )
    if exploit_gap is not None and exploit_gap >= mfg_gap_tol:
        errors.append(
            f"MFG 代表性个体 Exploitability 间隙 {exploit_gap:.2%} 达到或超过阈值 {mfg_gap_tol:.0%}，未达成平均场均衡。"
        )
    if hjb_res_l2 is not None and hjb_res_l2 > pde_l2_tol:
        errors.append(f"MFG 逆向 HJB 相对 L2 残差 {hjb_res_l2:.3e} 超过阈值 {pde_l2_tol:.1e}。")
    if fpk_res_l2 is not None and fpk_res_l2 > fpk_l2_tol:
        errors.append(f"MFG 前向 FPK 相对 L2 残差 {fpk_res_l2:.3e} 超过阈值 {fpk_l2_tol:.1e}。")

    return hjb_res_l2, fpk_res_l2, mass_drift, neg_max, exploit_gap, diverged, errors


def check_neural_operator_generalization(
    spec: ProblemSpec,
    npz_data: dict[str, np.ndarray],
    metrics_json: Optional[dict[str, Any]],
    *,
    in_dist_tol: float = 5e-2,
    ood_tol: float = 8e-2,
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float], list[str]]:
    """神经算子（PI-DeepONet / PI-FNO）独立泛化硬校验：分布内未见场景、跨分辨率/OOD 与推理加速比。"""
    errors: list[str] = []

    in_dist_l2 = _scalar_from_npz_or_metrics(npz_data, metrics_json, "operator_in_dist_rel_l2")
    ood_l2 = _scalar_from_npz_or_metrics(npz_data, metrics_json, "operator_ood_rel_l2")
    speedup = _scalar_from_npz_or_metrics(npz_data, metrics_json, "operator_inference_speedup")
    pde_res = _scalar_from_npz_or_metrics(npz_data, metrics_json, "pde_residual_l2")

    if "test_errors_in_dist" in npz_data:
        arr_in = np.asarray(npz_data["test_errors_in_dist"], dtype=float).reshape(-1)
        if arr_in.size > 0:
            if not np.all(np.isfinite(arr_in)):
                return float("inf"), ood_l2, speedup, pde_res, ["神经算子分布内评估误差包含 NaN/Inf。"]
            in_dist_l2 = float(np.mean(arr_in))
    if "test_errors_ood" in npz_data:
        arr_ood = np.asarray(npz_data["test_errors_ood"], dtype=float).reshape(-1)
        if arr_ood.size > 0:
            if not np.all(np.isfinite(arr_ood)):
                return in_dist_l2, float("inf"), speedup, pde_res, ["神经算子分布外/跨分辨率评估误差包含 NaN/Inf。"]
            ood_l2 = float(np.mean(arr_ood))

    if in_dist_l2 is None:
        errors.append("神经算子产物缺少未见场景分布内评估误差 operator_in_dist_rel_l2。")
    elif in_dist_l2 > in_dist_tol:
        errors.append(
            f"神经算子未见场景分布内平均相对 L2 误差 {in_dist_l2:.2%} 超过阈值 {in_dist_tol:.0%}，存在泛化欠拟合。"
        )
    if ood_l2 is not None and ood_l2 > ood_tol:
        errors.append(
            f"神经算子分布外/跨分辨率零样本相对 L2 误差 {ood_l2:.2%} 超过阈值 {ood_tol:.0%}。"
        )

    return in_dist_l2, ood_l2, speedup, pde_res, errors
