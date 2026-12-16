"""SymPy 符号推演引擎、独立符号核验器与 `@function_tool(strict_mode=False)` 工具封装。

核心设计哲学（AI Agent 工程第 1 关）：
    1. **逻辑与外壳分离**：
       - `derive_symbolic_system(spec)` 与 `verify_symbolic_derivation(spec, deriv)` 是纯 Python
         确定性函数，不依赖大模型，零 Token 秒级可测，也能在第 4 关六维校验器中直接复用；
       - `derive_optimal_control_system` 与 `verify_symbolic_equations` 是给 Agent 调用的
         `@function_tool(strict_mode=False)` 外壳，严格遵守 MiniMax 兼容铁律。
    2. **严格遵守 README 第 5.1 节统一数学约定（根治大模型正负号与推导幻觉）**：
       - 全局极小化代价，完整表达式写入 `running_cost_expr`：
         H(x, lam, u, d, t) = L(x, u, d, t) + lam^T * f(x, u, d, t)
       - 伴随方程严格由 SymPy 求导：d(lam_i)/dt = -dH/dx_i
       - 双人零和博弈自动对比 min_u max_d H 与 max_d min_u H，真实校验 Isaacs 鞍点条件
       - 随机最优控制（Stochastic HJB）固有保留 Itô 二阶项：+(1/2) * Tr(sigma * sigma^T * Hessian(V))
       - 平均场博弈（MFG）同时推导逆向 HJB（+(nu^2/2)*Delta V）与前向 FPK（-(nu^2/2)*Delta m），
         并用 SymPy 函数微分的乘积法则精确展开散度项 div(m * f*(x, grad_V))。
"""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

import sympy as sp
from agents import RunContextWrapper, function_tool
from pydantic import BaseModel, Field
from sympy.parsing.sympy_parser import (
    convert_xor,
    parse_expr,
    rationalize,
    standard_transformations,
)

from dynopt.schemas.problem import BoxConstraint, ProblemSpec, SymbolicDerivation

# SymPy 表达式解析变换：支持 ^ 转 **，并把 0.5 这类十进制小数转成精确有理数 1/2，避免浮点噪声
_PARSE_TRANSFORMATIONS = standard_transformations + (convert_xor, rationalize)

# 受控安全全局符号表：只放常用数学函数与基础构造器，故意不导入 sympy.gamma / Q / S / N / I 等，
# 防止物理/控制里的常见参数名（如 H_inf 的 gamma、LQR 的 Q、S 等）与 SymPy 内置对象冲突！
_SAFE_SYMPY_GLOBALS: dict[str, Any] = {
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Function": sp.Function,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "Min": sp.Min,
    "Max": sp.Max,
    "Piecewise": sp.Piecewise,
    "diff": sp.diff,
    "Derivative": sp.Derivative,
    "pi": sp.pi,
    "E": sp.E,
    "oo": sp.oo,
}


class SymbolicVerificationResult(BaseModel):
    """独立符号一致性核验结果（第 1 关测试与第 4 关六维校验器第 1 维共用）。"""

    passed: bool = Field(description="所有适用的符号核验项是否全部通过")
    checks: dict[str, bool] = Field(description="各项符号校验明细（True=通过，False=失败）")
    errors: list[str] = Field(default_factory=list, description="失败项的具体数学诊断信息")
    error_category: Optional[Literal["E1_FORMULATION", "E2_SYMBOLIC"]] = Field(
        default=None, description="失败时的结构化错误归因（通过时为 None）"
    )


def _costate_name(state_var: str, problem_type: str) -> str:
    """按统一命名规则生成伴随/协态变量名。"""
    if problem_type == "pde_control":
        return f"p_{state_var}"
    return f"lam_{state_var}"


def _build_local_symbols(spec: ProblemSpec) -> dict[str, Any]:
    """为指定 ProblemSpec 构建确定性实数符号字典，覆盖变量、参数及常用导数记号。"""
    local_dict: dict[str, Any] = {
        "t": sp.Symbol("t", real=True),
        "m": sp.Symbol("m", real=True),
        "m_t": sp.Symbol("m_t", real=True),
        "V": sp.Symbol("V", real=True),
        "V_t": sp.Symbol("V_t", real=True),
    }

    for name in (
        list(spec.state_vars)
        + list(spec.spatial_vars)
        + list(spec.control_vars)
        + list(spec.disturbance_vars)
        + list(spec.parameters.keys())
    ):
        local_dict[name] = sp.Symbol(name, real=True)

    # 协态/伴随变量及其一阶时间导数
    for sv in spec.state_vars:
        cname = _costate_name(sv, spec.problem_type)
        local_dict[cname] = sp.Symbol(cname, real=True)
        local_dict[f"{cname}_t"] = sp.Symbol(f"{cname}_t", real=True)
        # 兼容单变量简写 lam（当只有 1 个状态变量时）
        if len(spec.state_vars) == 1 and spec.problem_type != "pde_control":
            local_dict.setdefault("lam", local_dict[cname])

    # 注册值函数 V 与密度 m 的一阶/二阶偏导数符号，并兼容对称下标与 1D 简写（如 V_xx）
    for i, sv_i in enumerate(spec.state_vars):
        local_dict[f"V_{sv_i}"] = sp.Symbol(f"V_{sv_i}", real=True)
        local_dict[f"m_{sv_i}"] = sp.Symbol(f"m_{sv_i}", real=True)
        for j, sv_j in enumerate(spec.state_vars):
            canon_v = f"V_{spec.state_vars[min(i, j)]}_{spec.state_vars[max(i, j)]}"
            canon_m = f"m_{spec.state_vars[min(i, j)]}_{spec.state_vars[max(i, j)]}"
            sym_v = local_dict.setdefault(canon_v, sp.Symbol(canon_v, real=True))
            sym_m = local_dict.setdefault(canon_m, sp.Symbol(canon_m, real=True))
            local_dict[f"V_{sv_i}_{sv_j}"] = sym_v
            local_dict[f"m_{sv_i}_{sv_j}"] = sym_m
        # 1D 常见简写兼容：V_xx -> V_x_x，m_xx -> m_x_x
        if len(sv_i) == 1:
            local_dict.setdefault(f"V_{sv_i}{sv_i}", local_dict[f"V_{sv_i}_{sv_i}"])
            local_dict.setdefault(f"m_{sv_i}{sv_i}", local_dict[f"m_{sv_i}_{sv_i}"])

    # PDE 空间导数记号（如 y_xi1, y_xi1_xi1, p_y_xi1, p_y_xi1_xi1）
    for sv in spec.state_vars:
        cname = _costate_name(sv, spec.problem_type)
        for xi in spec.spatial_vars:
            local_dict[f"{sv}_{xi}"] = sp.Symbol(f"{sv}_{xi}", real=True)
            local_dict[f"{sv}_{xi}_{xi}"] = sp.Symbol(f"{sv}_{xi}_{xi}", real=True)
            local_dict[f"{cname}_{xi}"] = sp.Symbol(f"{cname}_{xi}", real=True)
            local_dict[f"{cname}_{xi}_{xi}"] = sp.Symbol(f"{cname}_{xi}_{xi}", real=True)

    return local_dict


def _parse_sympy_expr(expr_str: str, local_dict: dict[str, Any]) -> sp.Expr:
    """安全解析数学字符串为 SymPy 表达式（支持 `lhs = rhs` 形式并自动转为 `lhs - rhs`）。"""
    text = expr_str.strip()
    if not text:
        raise ValueError("数学表达式不能为空字符串")
    if "=" in text and "==" not in text and "<=" not in text and ">=" not in text:
        parts = text.split("=")
        if len(parts) != 2:
            raise ValueError(f"无法解析含多个等号的表达式: {expr_str}")
        lhs = parse_expr(
            parts[0].strip(),
            local_dict=local_dict,
            global_dict=_SAFE_SYMPY_GLOBALS,
            transformations=_PARSE_TRANSFORMATIONS,
        )
        rhs = parse_expr(
            parts[1].strip(),
            local_dict=local_dict,
            global_dict=_SAFE_SYMPY_GLOBALS,
            transformations=_PARSE_TRANSFORMATIONS,
        )
        return sp.simplify(lhs - rhs)
    return parse_expr(
        text,
        local_dict=local_dict,
        global_dict=_SAFE_SYMPY_GLOBALS,
        transformations=_PARSE_TRANSFORMATIONS,
    )


def _param_subs(spec: ProblemSpec, local_dict: dict[str, Any]) -> dict[sp.Symbol, sp.Expr]:
    """将 spec.parameters 转成精确有理数/浮点替换映射（用于二阶凸凹性数值检查）。"""
    subs: dict[sp.Symbol, sp.Expr] = {}
    for key, val in spec.parameters.items():
        sym = local_dict.get(key, sp.Symbol(key, real=True))
        subs[sym] = sp.nsimplify(val, rational=True)
    return subs


def _build_diffusion_matrix(
    spec: ProblemSpec,
    local_dict: dict[str, Any],
) -> sp.Matrix | None:
    """将 ProblemSpec.diffusion_exprs 规范化为 n_x x n_w 的 SymPy 矩阵 sigma。"""
    if not spec.diffusion_exprs:
        return None

    n_x = len(spec.state_vars)
    parsed = [_parse_sympy_expr(e, local_dict) for e in spec.diffusion_exprs]

    if len(parsed) == 1:
        # 标量或各向同性扩散：sigma * I_{n_x}
        return sp.eye(n_x) * parsed[0]
    if len(parsed) == n_x:
        # 对角扩散矩阵：diag(sigma_1, ..., sigma_{n_x})
        return sp.diag(*parsed)
    if len(parsed) % n_x == 0:
        # 一般 n_x x n_w 扩散矩阵（按行优先展平）
        n_w = len(parsed) // n_x
        return sp.Matrix(n_x, n_w, parsed)
    raise ValueError(
        f"diffusion_exprs 长度 ({len(parsed)}) 必须为 1、n_x ({n_x}) 或 n_x 的整数倍"
    )


def _compute_ito_term(
    sigma_mat: sp.Matrix,
    state_vars: list[str],
    local_dict: dict[str, Any],
) -> sp.Expr:
    """精确计算 Itô 二阶扩散项：(1/2) * Tr(sigma * sigma^T * Hessian(V))。

    铁律：系数 1/2 源于随机微积分 Itô 引理，属于固有数学项，绝不可省略！
    """
    cov = sigma_mat * sigma_mat.T
    n_x = len(state_vars)
    term = sp.Integer(0)
    for i in range(n_x):
        for j in range(n_x):
            if cov[i, j] == 0:
                continue
            v_ij = local_dict[f"V_{state_vars[min(i, j)]}_{state_vars[max(i, j)]}"]
            term += cov[i, j] * v_ij
    return sp.simplify(sp.Rational(1, 2) * term)


def _solve_stationary_vars(
    objective: sp.Expr,
    target_syms: list[sp.Symbol],
    bounds_map: dict[str, BoxConstraint],
    mode: Literal["min", "max"],
    param_subs: dict[sp.Symbol, sp.Expr],
    notes: list[str],
) -> tuple[dict[sp.Symbol, sp.Expr], bool]:
    """求解极小化(min)或极大化(max)目标关于 target_syms 的最优解析律，并检验二阶条件。

    支持两类核心场景：
        1. 光滑二次/非线性驻点：解 grad = 0，校验二阶导数符号，若有盒式约束则施加投影；
        2. 仿射控制（Bang-Bang）：二阶导为 0 时，按切换函数符号给出 Pontryagin 开关律。
    """
    if not target_syms:
        return {}, True

    grad_eqs = [sp.diff(objective, sym) for sym in target_syms]
    hess = sp.hessian(objective, target_syms)

    # 先检查是否存在纯仿射变量（二阶导全为 0 -> Bang-Bang 开关控制）
    is_pure_affine = all(sp.simplify(hess[i, j]) == 0 for i in range(len(target_syms)) for j in range(len(target_syms)))
    if is_pure_affine:
        sol_map: dict[sp.Symbol, sp.Expr] = {}
        for sym, switch_fn in zip(target_syms, grad_eqs):
            s_clean = sp.simplify(switch_fn)
            bound = bounds_map.get(sym.name)
            if bound is not None and bound.lower is not None and bound.upper is not None:
                lo = sp.nsimplify(bound.lower, rational=True)
                hi = sp.nsimplify(bound.upper, rational=True)
                if mode == "min":
                    # 极小化 s * u：s > 0 取下界，s < 0 取上界
                    law = sp.Piecewise((lo, s_clean > 0), (hi, s_clean < 0), (0, True))
                else:
                    # 极大化 s * d：s > 0 取上界，s < 0 取下界
                    law = sp.Piecewise((hi, s_clean > 0), (lo, s_clean < 0), (0, True))
                sol_map[sym] = law
                notes.append(f"变量 {sym.name} 为仿射输入，按 Pontryagin 极值原理导出 Bang-Bang 开关律。")
            else:
                # 未给定上下界时返回 -sign(s) 或 +sign(s) 的符号形式并记录提示
                sol_map[sym] = -sp.sign(s_clean) if mode == "min" else sp.sign(s_clean)
                notes.append(f"警告：仿射输入 {sym.name} 未声明盒式上下界，已暂用符号函数表示开关方向。")
        return sol_map, True

    # 常规驻点求解：解 grad_eqs = 0
    solutions = sp.solve(grad_eqs, target_syms, dict=True)
    if not solutions:
        notes.append(
            f"未能对 {[s.name for s in target_syms]} 求得显式解析驻点，将保留隐式驻点条件。"
        )
        return {}, False

    raw_sol = solutions[0]
    sol_map = {}
    second_order_ok = True

    for idx, sym in enumerate(target_syms):
        if sym not in raw_sol:
            second_order_ok = False
            continue
        expr = sp.simplify(raw_sol[sym])

        # 校验对角二阶导数符号（min 需 > 0，max 需 < 0）
        h_ii = sp.simplify(hess[idx, idx].subs(raw_sol))
        h_ii_eval = sp.simplify(h_ii.subs(param_subs)) if param_subs else h_ii
        if h_ii_eval.is_number:
            val = float(h_ii_eval.evalf())
            if mode == "min" and val <= 0:
                second_order_ok = False
                notes.append(f"二阶极小化条件未满足：d^2H/d{sym.name}^2 = {h_ii_eval} <= 0。")
            elif mode == "max" and val >= 0:
                second_order_ok = False
                notes.append(f"二阶极大化条件未满足：d^2H/d{sym.name}^2 = {h_ii_eval} >= 0。")

        # 若有盒式饱和约束，则对解析律做精确截断投影
        bound = bounds_map.get(sym.name)
        if bound is not None:
            if bound.upper is not None:
                expr = sp.Min(sp.nsimplify(bound.upper, rational=True), expr)
            if bound.lower is not None:
                expr = sp.Max(sp.nsimplify(bound.lower, rational=True), expr)
            notes.append(
                f"已对 {sym.name} 施加盒式饱和约束 [{bound.lower}, {bound.upper}]。"
            )
        sol_map[sym] = sp.simplify(expr)

    return sol_map, second_order_ok


def _flatten_functional_derivatives(
    expr: sp.Expr,
    func_obj: sp.Expr,
    prefix: str,
    state_vars: list[str],
    x_syms: list[sp.Symbol],
    t_sym: sp.Symbol,
    local_dict: dict[str, Any],
) -> sp.Expr:
    """将 SymPy Function 及其偏导数精确替换为扁平符号（如 Derivative(m(x,t), x) -> m_x）。"""
    result = expr.doit()
    # 先替换高阶二阶偏导，再替换一阶偏导，最后替换函数本体，避免局部误替换
    for i, sv_i in enumerate(state_vars):
        for j, sv_j in enumerate(state_vars):
            canon = local_dict[f"{prefix}_{state_vars[min(i, j)]}_{state_vars[max(i, j)]}"]
            result = result.subs(sp.Derivative(func_obj, x_syms[i], x_syms[j]), canon)
            if i != j:
                result = result.subs(sp.Derivative(func_obj, x_syms[j], x_syms[i]), canon)
    for i, sv_i in enumerate(state_vars):
        result = result.subs(sp.Derivative(func_obj, x_syms[i]), local_dict[f"{prefix}_{sv_i}"])
    result = result.subs(sp.Derivative(func_obj, t_sym), local_dict[f"{prefix}_t"])
    result = result.subs(func_obj, local_dict[prefix])
    return sp.simplify(result)


def _derive_mfg_fpk(
    spec: ProblemSpec,
    f_exprs: list[sp.Expr],
    u_star_in_v: dict[sp.Symbol, sp.Expr],
    sigma_mat: sp.Matrix | None,
    local_dict: dict[str, Any],
) -> sp.Expr:
    """使用 SymPy 真实函数微分精确推导 MFG 前向 Fokker-Planck-Kolmogorov (FPK) 方程。

    严格公式（README 第 5.1 节）：
        m_t + sum_i d/dx_i [ m * f_i(x, u*(x, grad_V), t) ] - (1/2) * sum_{i,j} d^2/dx_i dx_j (D_{ij} m) = 0
    其中各向同性噪声 D = nu^2 * I 时，扩散项为 -(nu^2 / 2) * Delta m（符号与逆向 HJB 严格相反！）。
    """
    t_sym = local_dict["t"]
    x_syms = [local_dict[v] for v in spec.state_vars]
    v_func = sp.Function("V")(*x_syms, t_sym)
    m_func = sp.Function("m")(*x_syms, t_sym)

    # 将扁平符号 V_x1, V_x1_x1, m 临时还原为真实函数 V(x, t) 与 m(x, t)，让 SymPy 自动执行乘积法则与链式法则
    to_func_subs: dict[sp.Symbol, sp.Expr] = {
        local_dict["V"]: v_func,
        local_dict["m"]: m_func,
    }
    for i, sv_i in enumerate(spec.state_vars):
        to_func_subs[local_dict[f"V_{sv_i}"]] = sp.diff(v_func, x_syms[i])
        for j, sv_j in enumerate(spec.state_vars):
            canon = local_dict[f"V_{spec.state_vars[min(i, j)]}_{spec.state_vars[max(i, j)]}"]
            to_func_subs[canon] = sp.diff(v_func, x_syms[i], x_syms[j])

    # 计算闭环漂移散度项：div(m * f*(x, grad_V, t))
    div_term = sp.Integer(0)
    for x_i, f_i in zip(x_syms, f_exprs):
        f_closed = f_i.subs(u_star_in_v).subs(to_func_subs)
        div_term += sp.diff(m_func * f_closed, x_i)

    # 计算前向 FPK 扩散项（带负号！）：-(1/2) * sum_{i,j} d^2/dx_i dx_j (D_{ij} * m)
    diff_term = sp.Integer(0)
    if sigma_mat is not None:
        cov = sigma_mat * sigma_mat.T
        n_x = len(x_syms)
        for i in range(n_x):
            for j in range(n_x):
                if cov[i, j] == 0:
                    continue
                d_ij = cov[i, j].subs(u_star_in_v).subs(to_func_subs)
                diff_term += sp.diff(d_ij * m_func, x_syms[i], x_syms[j])
        diff_term = sp.Rational(1, 2) * diff_term

    fpk_func = sp.diff(m_func, t_sym) + div_term - diff_term
    # 还原为可读且可解析的扁平导数符号（m_t, m_x, m_x_x, V_x, V_x_x 等）
    fpk_flat = _flatten_functional_derivatives(
        fpk_func, m_func, "m", spec.state_vars, x_syms, t_sym, local_dict
    )
    fpk_flat = _flatten_functional_derivatives(
        fpk_flat, v_func, "V", spec.state_vars, x_syms, t_sym, local_dict
    )
    return sp.simplify(fpk_flat)


def _derive_pde_adjoint_system(
    spec: ProblemSpec,
    local_dict: dict[str, Any],
    notes: list[str],
) -> SymbolicDerivation:
    """推导一类典型分布/边界 PDE 最优控制问题的形式伴随方程与最优性条件。

    例如 1D 热传导控制：
        状态方程：y_t = alpha * y_xi1_xi1 + b * u
        运行代价：L = q * (y - y_d)^2 + r * u^2
        形式伴随：p_y_t + alpha * p_y_xi1_xi1 + dL/dy = 0（即 -p_t = L*[p] + dL/dy）
    """
    state_var = spec.state_vars[0]
    p_name = _costate_name(state_var, "pde_control")
    y_sym = local_dict[state_var]
    p_sym = local_dict[p_name]
    p_t_sym = local_dict[f"{p_name}_t"]
    u_syms = [local_dict[u] for u in spec.control_vars]
    bounds_map = {b.var_name: b for b in spec.control_bounds}

    rhs = _parse_sympy_expr(spec.dynamics_exprs[0], local_dict)
    running_cost = _parse_sympy_expr(spec.running_cost_expr, local_dict)
    terminal_cost = _parse_sympy_expr(spec.terminal_cost_expr, local_dict)

    # 分布 Hamiltonian 密度：H = L + p * RHS
    hamiltonian = sp.simplify(running_cost + p_sym * rhs)

    # 通过分部积分自动构造形式伴随算子 L*[p]（支持 0/1/2 阶空间偏导）
    adjoint_op = sp.diff(rhs, y_sym) * p_sym
    for xi in spec.spatial_vars:
        y_xi = local_dict[f"{state_var}_{xi}"]
        y_xixi = local_dict[f"{state_var}_{xi}_{xi}"]
        p_xi = local_dict[f"{p_name}_{xi}"]
        p_xixi = local_dict[f"{p_name}_{xi}_{xi}"]
        coeff_1 = sp.diff(rhs, y_xi)
        coeff_2 = sp.diff(rhs, y_xixi)
        # 一阶空间导数分部积分变号：c1 * y_xi -> -c1 * p_xi（若 c1 依赖 xi 需再展导）
        if coeff_1 != 0:
            adjoint_op -= coeff_1 * p_xi + sp.diff(coeff_1, local_dict[xi]) * p_sym
        # 二阶空间导数分部积分两次保号：c2 * y_xixi -> +c2 * p_xixi
        if coeff_2 != 0:
            adjoint_op += coeff_2 * p_xixi

    # 逆向伴随 PDE（= 0 形式）：p_t + L*[p] + dL/dy = 0  <=>  -p_t = L*[p] + dL/dy
    adjoint_pde = sp.simplify(p_t_sym + adjoint_op + sp.diff(running_cost, y_sym))
    costate_ode_rhs = sp.simplify(-(adjoint_op + sp.diff(running_cost, y_sym)))

    # 分布控制驻点（若控制仅作用于边界，RHS 中不含 u，则通过边界条件标注）
    u_sol_map, opt_ok = _solve_stationary_vars(
        hamiltonian, u_syms, bounds_map, "min", _param_subs(spec, local_dict), notes
    )
    opt_u_strs = [str(u_sol_map[u]) if u in u_sol_map else f"boundary_optimality({u.name})" for u in u_syms]
    if not u_sol_map:
        notes.append("控制变量未直接出现在 PDE 内部右端项中，属于纯边界控制，最优性由边界伴随条件决定。")
        opt_ok = True

    transversality = [f"{p_name}(T) = {sp.simplify(sp.diff(terminal_cost, y_sym))}"]
    if spec.boundary_conditions:
        notes.append(f"已登记 {len(spec.boundary_conditions)} 条 PDE 边界条件供伴随边界配对使用。")

    return SymbolicDerivation(
        hamiltonian_expr=str(hamiltonian),
        costate_vars=[p_name],
        costate_odes=[str(costate_ode_rhs)],
        optimal_control_law=opt_u_strs,
        optimal_disturbance_law=[],
        isaacs_condition_verified=None,
        hjb_or_hji_pde_expr=str(adjoint_pde),
        adjoint_pde_expr=str(adjoint_pde),
        ito_diffusion_term=None,
        fpk_pde_expr=None,
        transversality_conditions=transversality,
        sympy_check_passed=opt_ok,
        derivation_notes=notes,
    )


def derive_symbolic_system(spec: ProblemSpec) -> SymbolicDerivation:
    """核心纯 Python / SymPy 符号推演引擎（支持 5 大领域，100% 确定性计算）。"""
    if not spec.is_well_posed:
        raise ValueError(
            f"问题 '{spec.problem_id}' 标记为非良定 (is_well_posed=False)，缺失信息: {spec.missing_info}"
        )

    local_dict = _build_local_symbols(spec)
    notes: list[str] = []

    if spec.problem_type == "pde_control":
        return _derive_pde_adjoint_system(spec, local_dict, notes)

    x_syms = [local_dict[v] for v in spec.state_vars]
    u_syms = [local_dict[v] for v in spec.control_vars]
    d_syms = [local_dict[v] for v in spec.disturbance_vars]
    costate_names = [_costate_name(v, spec.problem_type) for v in spec.state_vars]
    lam_syms = [local_dict[c] for c in costate_names]

    f_exprs = [_parse_sympy_expr(expr, local_dict) for expr in spec.dynamics_exprs]
    running_cost = _parse_sympy_expr(spec.running_cost_expr, local_dict)
    terminal_cost = _parse_sympy_expr(spec.terminal_cost_expr, local_dict)

    # MFG 拥挤/交互耦合项 F(x, m) 并入有效运行代价
    if spec.problem_type == "mean_field_game" and spec.mean_field_coupling_expr:
        coupling_expr = _parse_sympy_expr(spec.mean_field_coupling_expr, local_dict)
        running_cost = sp.simplify(running_cost + coupling_expr)
        notes.append(f"已将平均场耦合项 F(x, m) = {coupling_expr} 并入有效运行代价。")

    # 1. 构造标准 Hamiltonian：H(x, lam, u, d, t) = L + lam^T * f
    hamiltonian = sp.simplify(
        running_cost + sum(lam * f_i for lam, f_i in zip(lam_syms, f_exprs))
    )

    # 2. 伴随方程：d(lam_i)/dt = -dH/dx_i（正负号由 SymPy 确定性求导锁定）
    costate_odes = [sp.simplify(-sp.diff(hamiltonian, x_i)) for x_i in x_syms]

    # 3. 构造扩散矩阵与 Itô / MFG 二阶扩散项
    sigma_mat = _build_diffusion_matrix(spec, local_dict)
    ito_term: sp.Expr | None = None
    if spec.problem_type in ("stochastic_control", "mean_field_game") and sigma_mat is not None:
        ito_term = _compute_ito_term(sigma_mat, spec.state_vars, local_dict)

    # 判断扩散项是否显式依赖控制变量 u（如 Merton 投资组合问题）
    diffusion_depends_on_u = (
        ito_term is not None
        and any(u in ito_term.free_symbols for u in u_syms)
    )

    param_subs = _param_subs(spec, local_dict)
    u_bounds = {b.var_name: b for b in spec.control_bounds}
    d_bounds = {b.var_name: b for b in spec.disturbance_bounds}

    lam_to_grad_v = {
        lam_syms[i]: local_dict[f"V_{spec.state_vars[i]}"]
        for i in range(len(spec.state_vars))
    }

    # 4. 求解最优控制律 u*（以及零和博弈下的最优干扰律 d* 与 Isaacs 鞍点校验）
    isaacs_verified: bool | None = None
    u_sol_map: dict[sp.Symbol, sp.Expr] = {}
    d_sol_map: dict[sp.Symbol, sp.Expr] = {}
    opt_ok = True

    if spec.problem_type == "zero_sum_game" and d_syms:
        # 路径 A：min_u max_d H
        d_inner, d_ok_1 = _solve_stationary_vars(
            hamiltonian, d_syms, d_bounds, "max", param_subs, notes
        )
        h_after_d = sp.simplify(hamiltonian.subs(d_inner))
        u_outer, u_ok_1 = _solve_stationary_vars(
            h_after_d, u_syms, u_bounds, "min", param_subs, notes
        )
        d_final_1 = {k: sp.simplify(v.subs(u_outer)) for k, v in d_inner.items()}
        h_min_max = sp.simplify(hamiltonian.subs({**u_outer, **d_final_1}))

        # 路径 B：max_d min_u H
        u_inner, u_ok_2 = _solve_stationary_vars(
            hamiltonian, u_syms, u_bounds, "min", param_subs, notes
        )
        h_after_u = sp.simplify(hamiltonian.subs(u_inner))
        d_outer, d_ok_2 = _solve_stationary_vars(
            h_after_u, d_syms, d_bounds, "max", param_subs, notes
        )
        u_final_2 = {k: sp.simplify(v.subs(d_outer)) for k, v in u_inner.items()}
        h_max_min = sp.simplify(hamiltonian.subs({**u_final_2, **d_outer}))

        saddle_equal = sp.simplify(h_min_max - h_max_min) == 0
        isaacs_verified = bool(saddle_equal and d_ok_1 and u_ok_1 and u_ok_2 and d_ok_2)
        u_sol_map = u_outer
        d_sol_map = d_final_1
        opt_ok = isaacs_verified
        if isaacs_verified:
            notes.append("Isaacs 鞍点条件已通过 SymPy 严格恒等检验：min_u max_d H == max_d min_u H。")
        else:
            notes.append("警告：Isaacs 鞍点条件未通过恒等校验或二阶凹凸性不满足。")
    else:
        if diffusion_depends_on_u and ito_term is not None:
            # 受控扩散（如 Merton 问题）：需对包含 Itô 项的扩展随机 Hamiltonian 极小化
            stoch_obj = sp.simplify(hamiltonian.subs(lam_to_grad_v) + ito_term)
            u_sol_map, opt_ok = _solve_stationary_vars(
                stoch_obj, u_syms, u_bounds, "min", param_subs, notes
            )
            notes.append("检测到扩散矩阵依赖控制输入 u，已对含 Itô 二阶项的随机 Hamiltonian 求最优控制律。")
        else:
            u_sol_map, opt_ok = _solve_stationary_vars(
                hamiltonian, u_syms, u_bounds, "min", param_subs, notes
            )

    # 5. 构造 H* 与 HJB / HJI / Stochastic HJB / MFG-HJB PDE 表达式（= 0 形式）
    all_opt_subs = {**u_sol_map, **d_sol_map}
    if diffusion_depends_on_u and ito_term is not None:
        h_star_in_v = sp.simplify(
            (hamiltonian.subs(lam_to_grad_v) + ito_term).subs(all_opt_subs)
        )
        ito_term_final = sp.simplify(ito_term.subs(all_opt_subs))
    else:
        h_star_in_lam = sp.simplify(hamiltonian.subs(all_opt_subs))
        h_star_in_v = sp.simplify(h_star_in_lam.subs(lam_to_grad_v))
        ito_term_final = ito_term
        if ito_term_final is not None:
            h_star_in_v = sp.simplify(h_star_in_v + ito_term_final)

    if spec.horizon_type == "infinite" and spec.is_autonomous:
        hjb_pde = sp.simplify(h_star_in_v)
        notes.append("无穷时域自治系统采用静态 HJB/HJI 方程：H*(x, grad_V) = 0。")
    else:
        hjb_pde = sp.simplify(local_dict["V_t"] + h_star_in_v)

    # 6. MFG 前向 FPK 方程推导
    fpk_pde_str: str | None = None
    if spec.problem_type == "mean_field_game":
        u_star_in_v = {k: sp.simplify(v.subs(lam_to_grad_v)) for k, v in u_sol_map.items()}
        fpk_expr = _derive_mfg_fpk(spec, f_exprs, u_star_in_v, sigma_mat, local_dict)
        fpk_pde_str = str(fpk_expr)
        notes.append("已按 SymPy 乘积法则精确导出 MFG 前向 FPK 方程（扩散项为负号 -(nu^2/2)*Delta m）。")

    # 7. 终端横截条件
    transversality: list[str] = []
    if spec.horizon_type == "infinite":
        transversality.append("V(0) = 0 (无穷时域稳态锚定条件)")
    else:
        for sv, cname in zip(spec.state_vars, costate_names):
            fixed_val = spec.terminal_state_constraints.get(sv)
            if fixed_val is not None:
                transversality.append(f"{sv}(T) = {fixed_val} (固定终端状态，{cname}(T) 自由)")
            else:
                d_phi = sp.simplify(sp.diff(terminal_cost, local_dict[sv]))
                transversality.append(f"{cname}(T) = {d_phi}")
        if spec.horizon_type == "free_final_time":
            transversality.append("H*(x(T), lam(T), T) = 0 (自由终端时间横截条件)")

    derivation = SymbolicDerivation(
        hamiltonian_expr=str(hamiltonian),
        costate_vars=costate_names,
        costate_odes=[str(ode) for ode in costate_odes],
        optimal_control_law=[
            str(u_sol_map[u]) if u in u_sol_map else f"implicit_argmin({u.name})"
            for u in u_syms
        ],
        optimal_disturbance_law=[
            str(d_sol_map[d]) if d in d_sol_map else f"implicit_argmax({d.name})"
            for d in d_syms
        ],
        isaacs_condition_verified=isaacs_verified,
        hjb_or_hji_pde_expr=str(hjb_pde),
        adjoint_pde_expr=None,
        ito_diffusion_term=str(ito_term_final) if ito_term_final is not None else None,
        fpk_pde_expr=fpk_pde_str,
        transversality_conditions=transversality,
        sympy_check_passed=bool(opt_ok),
        derivation_notes=notes,
    )

    # 出厂自检：调用独立符号校验器做反向复核
    self_check = verify_symbolic_derivation(spec, derivation)
    derivation.sympy_check_passed = bool(opt_ok and self_check.passed)
    if not self_check.passed:
        derivation.derivation_notes.extend(self_check.errors)

    return derivation


def _expr_equivalent(expr_a: sp.Expr, expr_b: sp.Expr) -> bool:
    """用 SymPy 严格验证两个表达式是否符号恒等（不依赖脆弱的字符串匹配）。"""
    try:
        diff_expr = sp.simplify(sp.expand(expr_a - expr_b))
        if diff_expr == 0:
            return True
        # 兼容 Piecewise / Min / Max 等结构化表达式
        return sp.simplify(expr_a - expr_b) == 0
    except Exception:
        return False


def verify_symbolic_derivation(
    spec: ProblemSpec,
    derivation: SymbolicDerivation,
) -> SymbolicVerificationResult:
    """独立符号一致性核验器（专抓伴随反号、漏 Itô 1/2 项、FPK 扩散符号写反等 E2 错误）。

    说明：
        该函数完全不信任传入的 `derivation.sympy_check_passed` 标记，
        而是根据 `spec` 按第 5.1 节统一约定独立重建理论基准并逐项比对 SymPy 恒等性。
    """
    checks: dict[str, bool] = {}
    errors: list[str] = []

    if not spec.is_well_posed:
        return SymbolicVerificationResult(
            passed=False,
            checks={"well_posed": False},
            errors=[f"问题本身未良定: {spec.missing_info}"],
            error_category="E1_FORMULATION",
        )

    local_dict = _build_local_symbols(spec)
    x_syms = [local_dict[v] for v in spec.state_vars]
    u_syms = [local_dict[v] for v in spec.control_vars]
    d_syms = [local_dict[v] for v in spec.disturbance_vars]
    costate_names = [_costate_name(v, spec.problem_type) for v in spec.state_vars]
    lam_syms = [local_dict[c] for c in costate_names]
    lam_to_grad_v = {
        lam_syms[i]: local_dict[f"V_{spec.state_vars[i]}"]
        for i in range(len(spec.state_vars))
    }

    # 独立重建理论基准
    f_exprs = [_parse_sympy_expr(expr, local_dict) for expr in spec.dynamics_exprs]
    running_cost = _parse_sympy_expr(spec.running_cost_expr, local_dict)
    if spec.problem_type == "mean_field_game" and spec.mean_field_coupling_expr:
        running_cost = sp.simplify(
            running_cost + _parse_sympy_expr(spec.mean_field_coupling_expr, local_dict)
        )
    ref_h = sp.simplify(running_cost + sum(lam * f_i for lam, f_i in zip(lam_syms, f_exprs)))

    # 校验 1：Hamiltonian 恒等性
    try:
        cand_h = _parse_sympy_expr(derivation.hamiltonian_expr, local_dict)
        h_ok = _expr_equivalent(cand_h, ref_h)
    except Exception as exc:
        h_ok = False
        errors.append(f"Hamiltonian 表达式解析失败: {exc}")
    checks["hamiltonian_identity"] = h_ok
    if not h_ok:
        errors.append(f"Hamiltonian 与第 5.1 节定义不匹配，理论基准应为: {ref_h}")

    # PDE 控制单独校验伴随方程，其余领域逐项核验伴随 ODE、最优律、HJB/HJI、Itô 与 FPK
    if spec.problem_type == "pde_control":
        checks["adjoint_pde_present"] = bool(derivation.adjoint_pde_expr)
        if not checks["adjoint_pde_present"]:
            errors.append("PDE 控制缺少逆向伴随方程 adjoint_pde_expr。")
        all_ok = all(checks.values())
        return SymbolicVerificationResult(
            passed=all_ok,
            checks=checks,
            errors=errors,
            error_category=None if all_ok else "E2_SYMBOLIC",
        )

    # 校验 2：伴随方程正负号与维度一致性（d(lam_i)/dt == -dH/dx_i）
    costate_ok = len(derivation.costate_odes) == len(x_syms)
    if not costate_ok:
        errors.append(
            f"伴随方程数量 ({len(derivation.costate_odes)}) 与状态维数 ({len(x_syms)}) 不匹配。"
        )
    else:
        for i, (x_i, cand_ode_str) in enumerate(zip(x_syms, derivation.costate_odes)):
            ref_ode = sp.simplify(-sp.diff(ref_h, x_i))
            try:
                cand_ode = _parse_sympy_expr(cand_ode_str, local_dict)
                if not _expr_equivalent(cand_ode, ref_ode):
                    costate_ok = False
                    # 若刚好差一个负号，给出精准诊断提示！
                    if _expr_equivalent(cand_ode, -ref_ode) and ref_ode != 0:
                        errors.append(
                            f"伴随方程 {costate_names[i]} 符号反了！候选为 {cand_ode}，应为 {ref_ode} (-dH/d{x_i.name})。"
                        )
                    else:
                        errors.append(
                            f"伴随方程 {costate_names[i]} 不匹配：候选为 {cand_ode}，应为 {ref_ode}。"
                        )
            except Exception as exc:
                costate_ok = False
                errors.append(f"伴随方程 {costate_names[i]} 解析失败: {exc}")
    checks["costate_ode_signs"] = costate_ok

    # 准备参考 Itô 项
    sigma_mat = _build_diffusion_matrix(spec, local_dict)
    ref_ito = (
        _compute_ito_term(sigma_mat, spec.state_vars, local_dict)
        if spec.problem_type in ("stochastic_control", "mean_field_game") and sigma_mat is not None
        else None
    )
    diffusion_depends_on_u = (
        ref_ito is not None and any(u in ref_ito.free_symbols for u in u_syms)
    )

    # 校验 3：最优控制律 u*（与干扰律 d*）一阶驻点一致性
    cand_u_map: dict[sp.Symbol, sp.Expr] = {}
    cand_d_map: dict[sp.Symbol, sp.Expr] = {}
    opt_u_ok = len(derivation.optimal_control_law) == len(u_syms)
    if not opt_u_ok:
        errors.append("最优控制律数量与 control_vars 不匹配。")
    else:
        for u_sym, u_str in zip(u_syms, derivation.optimal_control_law):
            try:
                cand_u_map[u_sym] = _parse_sympy_expr(u_str, local_dict)
            except Exception as exc:
                opt_u_ok = False
                errors.append(f"最优控制律 {u_sym.name} 解析失败: {exc}")

    if d_syms:
        if len(derivation.optimal_disturbance_law) != len(d_syms):
            opt_u_ok = False
            errors.append("双人零和博弈缺少与 disturbance_vars 对应的最优干扰律。")
        else:
            for d_sym, d_str in zip(d_syms, derivation.optimal_disturbance_law):
                try:
                    cand_d_map[d_sym] = _parse_sympy_expr(d_str, local_dict)
                except Exception as exc:
                    opt_u_ok = False
                    errors.append(f"最优干扰律 {d_sym.name} 解析失败: {exc}")

    if opt_u_ok and not spec.control_bounds and not spec.disturbance_bounds:
        # 对无饱和约束的光滑问题，直接代入一阶驻点方程检验 dH/du == 0 与 dH/dd == 0
        stationarity_obj = (
            sp.simplify(ref_h.subs(lam_to_grad_v) + ref_ito)
            if (diffusion_depends_on_u and ref_ito is not None)
            else ref_h
        )
        all_subs = {**cand_u_map, **cand_d_map}
        for u_sym in u_syms:
            if not isinstance(cand_u_map[u_sym], sp.Piecewise) and sp.diff(stationarity_obj, u_sym, 2) != 0:
                res = sp.simplify(sp.diff(stationarity_obj, u_sym).subs(all_subs))
                if res != 0:
                    opt_u_ok = False
                    errors.append(
                        f"最优控制律 {u_sym.name}={cand_u_map[u_sym]} 未满足一阶驻点条件 dH/d{u_sym.name}=0（余项={res}）。"
                    )
        for d_sym in d_syms:
            if not isinstance(cand_d_map[d_sym], sp.Piecewise) and sp.diff(stationarity_obj, d_sym, 2) != 0:
                res = sp.simplify(sp.diff(stationarity_obj, d_sym).subs(all_subs))
                if res != 0:
                    opt_u_ok = False
                    errors.append(
                        f"最优干扰律 {d_sym.name}={cand_d_map[d_sym]} 未满足一阶驻点条件 dH/d{d_sym.name}=0（余项={res}）。"
                    )
    checks["optimal_control_stationarity"] = opt_u_ok

    # 校验 4：Stochastic HJB / MFG 的 Itô 二阶扩散项（严防漏写 1/2 或漏写扩散项）
    if spec.problem_type == "stochastic_control" and ref_ito is not None:
        expected_ito = (
            sp.simplify(ref_ito.subs(cand_u_map))
            if (diffusion_depends_on_u and opt_u_ok)
            else ref_ito
        )
        if not derivation.ito_diffusion_term:
            checks["ito_diffusion_term"] = False
            errors.append(
                f"Stochastic HJB 遗漏了 Itô 二阶扩散项！理论基准应为: {expected_ito}"
            )
        else:
            try:
                cand_ito = _parse_sympy_expr(derivation.ito_diffusion_term, local_dict)
                ito_ok = _expr_equivalent(cand_ito, expected_ito)
            except Exception as exc:
                ito_ok = False
                errors.append(f"Itô 二阶扩散项解析失败: {exc}")
            checks["ito_diffusion_term"] = ito_ok
            if not ito_ok:
                errors.append(
                    f"Itô 二阶扩散项错误（常见坑：遗漏 1/2 系数或写反符号）！候选为 {derivation.ito_diffusion_term}，理论基准应为: {expected_ito}"
                )

    # 校验 5：完整 HJB / HJI / Stochastic HJB / MFG-HJB PDE 恒等性
    if opt_u_ok:
        all_subs = {**cand_u_map, **cand_d_map}
        if diffusion_depends_on_u and ref_ito is not None:
            ref_h_star_v = sp.simplify((ref_h.subs(lam_to_grad_v) + ref_ito).subs(all_subs))
        else:
            ref_h_star_v = sp.simplify(ref_h.subs(all_subs).subs(lam_to_grad_v))
            if ref_ito is not None:
                ref_h_star_v = sp.simplify(ref_h_star_v + ref_ito)
        ref_hjb = (
            ref_h_star_v
            if (spec.horizon_type == "infinite" and spec.is_autonomous)
            else sp.simplify(local_dict["V_t"] + ref_h_star_v)
        )
        try:
            cand_hjb = _parse_sympy_expr(derivation.hjb_or_hji_pde_expr, local_dict)
            hjb_ok = _expr_equivalent(cand_hjb, ref_hjb)
        except Exception as exc:
            hjb_ok = False
            errors.append(f"HJB/HJI 方程解析失败: {exc}")
        checks["hjb_or_hji_identity"] = hjb_ok
        if not hjb_ok:
            errors.append(
                f"HJB/HJI 方程与理论基准不一致！候选为 {derivation.hjb_or_hji_pde_expr}，应为: {ref_hjb}"
            )
    else:
        checks["hjb_or_hji_identity"] = False

    # 校验 6：MFG 前向 FPK 方程恒等性与扩散符号核验（必须为 -(nu^2/2)*Delta m）
    if spec.problem_type == "mean_field_game":
        if not derivation.fpk_pde_expr:
            checks["mfg_fpk_identity"] = False
            errors.append("平均场博弈（MFG）缺少前向 FPK 方程 fpk_pde_expr。")
        elif opt_u_ok:
            u_star_in_v = {k: sp.simplify(v.subs(lam_to_grad_v)) for k, v in cand_u_map.items()}
            ref_fpk = _derive_mfg_fpk(spec, f_exprs, u_star_in_v, sigma_mat, local_dict)
            try:
                cand_fpk = _parse_sympy_expr(derivation.fpk_pde_expr, local_dict)
                fpk_ok = _expr_equivalent(cand_fpk, ref_fpk)
            except Exception as exc:
                fpk_ok = False
                errors.append(f"MFG FPK 方程解析失败: {exc}")
            checks["mfg_fpk_identity"] = fpk_ok
            if not fpk_ok:
                errors.append(
                    f"MFG 前向 FPK 方程不匹配（常见坑：扩散项误写为正号或漏掉散度乘积项）！候选为 {derivation.fpk_pde_expr}，应为: {ref_fpk}"
                )
        else:
            checks["mfg_fpk_identity"] = False

    all_passed = all(checks.values())
    return SymbolicVerificationResult(
        passed=all_passed,
        checks=checks,
        errors=errors,
        error_category=None if all_passed else "E2_SYMBOLIC",
    )


# ============================================================================
# 给 OpenAI Agents SDK 注册的 @function_tool(strict_mode=False) 工具外壳
# 铁律：strict_mode=False + 工具名纯英文 ASCII，100% 兼容 MiniMax / DeepSeek / GLM
# ============================================================================


def _detect_linear_quadratic(spec: ProblemSpec) -> bool:
    """基于 SymPy 导数确定性判断问题是否属于线性-二次型（无盒约束、线性动力学、二次代价）。"""
    if spec.problem_type not in ("optimal_control", "zero_sum_game"):
        return False
    if spec.control_bounds or spec.disturbance_bounds:
        return False
    try:
        local_dict = _build_local_symbols(spec)
        vars_all = [local_dict[v] for v in (spec.state_vars + spec.control_vars + spec.disturbance_vars)]
        f_exprs = [_parse_sympy_expr(e, local_dict) for e in spec.dynamics_exprs]
        # 动力学对任意状态/控制/干扰的二阶偏导必须全为 0（严格线性）
        for f_i in f_exprs:
            for v1 in vars_all:
                d1 = sp.diff(f_i, v1)
                if d1 == 0:
                    continue
                for v2 in vars_all:
                    if sp.simplify(sp.diff(d1, v2)) != 0:
                        return False
        # 代价泛函对任意状态/控制/干扰的三阶偏导必须全为 0（至多二次）
        for cost_str in (spec.running_cost_expr, spec.terminal_cost_expr):
            c_expr = _parse_sympy_expr(cost_str, local_dict)
            for v1 in vars_all:
                d1 = sp.diff(c_expr, v1)
                if d1 == 0:
                    continue
                for v2 in vars_all:
                    d2 = sp.diff(d1, v2)
                    if d2 == 0:
                        continue
                    for v3 in vars_all:
                        if sp.simplify(sp.diff(d2, v3)) != 0:
                            return False
        return True
    except Exception:
        return False


@function_tool(strict_mode=False)
def derive_optimal_control_system(
    ctx: RunContextWrapper[Any],
    problem_type: Literal[
        "optimal_control",
        "zero_sum_game",
        "pde_control",
        "stochastic_control",
        "mean_field_game",
    ],
    state_vars: list[str],
    control_vars: list[str],
    dynamics_exprs: list[str],
    running_cost_expr: str,
    terminal_cost_expr: str = "0",
    horizon_type: Literal["finite", "infinite", "free_final_time"] = "finite",
    time_span: list[float] | None = None,
    initial_state: list[float] | None = None,
    disturbance_vars: list[str] | None = None,
    diffusion_exprs: list[str] | None = None,
    spatial_vars: list[str] | None = None,
    boundary_conditions: list[str] | None = None,
    mean_field_coupling_expr: str | None = None,
    parameters: dict[str, float] | None = None,
    control_bounds: list[dict[str, Any]] | None = None,
    disturbance_bounds: list[dict[str, Any]] | None = None,
    is_autonomous: bool = True,
    is_linear_quadratic: bool | None = None,
    literature_citations: list[str] | None = None,
    problem_id: str = "adhoc_problem",
    title: str = "Dynamical Optimization Problem",
) -> str:
    """使用 SymPy 确定性推导最优控制、零和微分博弈、PDE 控制、随机 HJB 或平均场博弈(MFG)的理论方程。

    全局采用极小化形式；随机最优控制会自动补齐 Itô 二阶扩散项 1/2*Tr(sigma*sigma^T*Hessian(V))；
    平均场博弈会自动推导耦合逆向 HJB 与前向 FPK 方程；若当前存在共享 RunState 上下文，推导成功后会自动同步回白板。

    Args:
        problem_type: 问题类别（optimal_control / zero_sum_game / pde_control / stochastic_control / mean_field_game）。
        state_vars: 状态变量符号列表，如 ["x1", "x2"]。
        control_vars: 极小化控制变量符号列表，如 ["u"]。
        dynamics_exprs: 与 state_vars 一一对应的 SymPy 动力学/漂移表达式列表，如 ["x2", "-x1 + u"]。
        running_cost_expr: 运行代价 L(x, u, d, t) 的 SymPy 表达式，如 "0.5*(x1**2 + u**2)"。
        terminal_cost_expr: 终端代价 Phi(x(T)) 表达式，默认为 "0"。
        horizon_type: 时域类型（finite / infinite / free_final_time）。
        time_span: 时域区间 [t0, T]，如 [0.0, 2.0]。
        initial_state: 初始状态向量 x(0)，如 [1.0, 0.0]。
        disturbance_vars: 双人零和博弈极大化干扰变量列表，如 ["d"]。
        diffusion_exprs: 随机最优控制扩散矩阵 sigma 或 MFG 噪声强度 nu 表达式列表，如 ["sigma"] 或 ["nu"]。
        spatial_vars: PDE 控制空间变量列表，如 ["xi1"]。
        boundary_conditions: PDE 边界条件表达式列表。
        mean_field_coupling_expr: MFG 平均场耦合项 F(x, m)，如 "kappa * m"。
        parameters: 已知数值参数字典，如 {"q": 1.0, "r": 1.0}。
        control_bounds: 控制盒式约束列表，元素格式 {"var_name": "u", "lower": -1.0, "upper": 1.0}。
        disturbance_bounds: 干扰盒式约束列表。
        is_autonomous: 系统是否自治（不显含时间 t）。
        is_linear_quadratic: 是否为线性-二次型问题；留空时由 SymPy 导数自动判定。
        literature_citations: 命中的本地文献引用标注列表。
        problem_id: 问题编号。
        title: 问题标题。

    Returns:
        包含 validated `problem_spec` 与 `symbolic_derivation` 的 JSON 字符串。
    """
    try:
        span_tuple: Optional[tuple[float, float]] = None
        if time_span is not None and len(time_span) == 2:
            span_tuple = (float(time_span[0]), float(time_span[1]))
        elif horizon_type == "finite":
            span_tuple = (0.0, 1.0)

        spec = ProblemSpec(
            problem_id=problem_id,
            title=title,
            problem_type=problem_type,
            horizon_type=horizon_type,
            time_span=span_tuple,
            state_vars=state_vars,
            spatial_vars=spatial_vars or [],
            control_vars=control_vars,
            disturbance_vars=disturbance_vars or [],
            parameters=parameters or {},
            dynamics_exprs=dynamics_exprs,
            diffusion_exprs=diffusion_exprs or [],
            boundary_conditions=boundary_conditions or [],
            mean_field_coupling_expr=mean_field_coupling_expr,
            running_cost_expr=running_cost_expr,
            terminal_cost_expr=terminal_cost_expr,
            initial_state=[float(v) for v in (initial_state or [])],
            control_bounds=[BoxConstraint(**b) for b in (control_bounds or [])],
            disturbance_bounds=[BoxConstraint(**b) for b in (disturbance_bounds or [])],
            is_autonomous=is_autonomous,
            is_linear_quadratic=bool(is_linear_quadratic) if is_linear_quadratic is not None else False,
            literature_citations=list(literature_citations or []),
        )
        if is_linear_quadratic is None and _detect_linear_quadratic(spec):
            spec = spec.model_copy(update={"is_linear_quadratic": True})

        derivation = derive_symbolic_system(spec)

        # 若当前在多智能体 RunState 上下文中运行，自动把经核验的契约写进共享白板（防漏调 save 工具）
        run_state = getattr(ctx, "context", None)
        if run_state is not None and hasattr(run_state, "problem_spec") and hasattr(run_state, "symbolic_derivation"):
            run_state.problem_spec = spec
            run_state.symbolic_derivation = derivation
            if spec.literature_citations and hasattr(run_state, "literature_citations"):
                run_state.literature_citations = list(
                    dict.fromkeys(list(run_state.literature_citations) + list(spec.literature_citations))
                )

        payload: dict[str, Any] = {
            "status": "ok",
            "problem_spec": spec.model_dump(mode="json"),
            "symbolic_derivation": derivation.model_dump(mode="json"),
        }
        try:
            from dynopt.tools.workspace import get_external_workspace_root

            ext_ws = get_external_workspace_root()
            if ext_ws is not None:
                safe_pid = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in (spec.problem_id or "symbolic"))
                res_dir = (ext_ws / "results").resolve()
                res_dir.mkdir(parents=True, exist_ok=True)
                sym_file = (res_dir / f"symbolic_{safe_pid}.json").resolve()
                sym_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                payload["saved_result_path"] = str(sym_file)
        except Exception:
            pass
        return json.dumps(payload, ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": str(exc),
            },
            ensure_ascii=False,
        )


@function_tool(strict_mode=False)
def verify_symbolic_equations(
    problem_spec_json: str,
    symbolic_derivation_json: str,
) -> str:
    """使用独立 SymPy 引擎反向核验手推或模型生成的 Hamiltonian、伴随正负号、Itô 项与 FPK 方程是否正确。

    Args:
        problem_spec_json: 符合 ProblemSpec 契约的 JSON 字符串。
        symbolic_derivation_json: 符合 SymbolicDerivation 契约的 JSON 字符串。

    Returns:
        包含 passed、checks、errors 与 error_category 的 JSON 核验报告。
    """
    try:
        spec = ProblemSpec.model_validate_json(problem_spec_json)
        # 候选待核验公式可能尚未填写 sympy_check_passed，默认补 False 减少模型额外重试轮次
        raw_deriv = json.loads(symbolic_derivation_json)
        if isinstance(raw_deriv, dict):
            raw_deriv.setdefault("sympy_check_passed", False)
        derivation = SymbolicDerivation.model_validate(raw_deriv)
        result = verify_symbolic_derivation(spec, derivation)
        return json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps(
            {
                "passed": False,
                "checks": {},
                "errors": [f"输入 JSON 或契约校验失败: {type(exc).__name__}: {exc}"],
                "error_category": "E1_FORMULATION",
            },
            ensure_ascii=False,
        )
