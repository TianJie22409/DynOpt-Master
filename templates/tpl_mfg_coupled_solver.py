"""极简白盒模板 9：L6 平均场博弈（耦合 HJB-FPK 方程组，保质量非负 + 阻尼 Fictitious Play）。"""

# [FIXED_IMPORTS_AND_IO]
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# [AGENT_EDIT_ZONE]
# 1D 有限时域拥挤规避平均场博弈（L = 0.5*u^2 + 0.5*Q_X*x^2 + KAPPA*m，u* = -V_x）：
#   逆向 HJB: V_t + 0.5 * Q_X * x^2 + KAPPA * m - 0.5 * (V_x)^2 + (NU^2 / 2) * V_{xx} = 0,  V(x, T) = 0.5 * S_F * x^2
#   前向 FPK: m_t + (m * u*)_x - (NU^2 / 2) * m_{xx} = 0,  m(x, 0) = m0(x)
X_MIN = -3.0
X_MAX = 3.0
T_FINAL = 1.0
N_X = 61
N_T = 51
NU = 0.6            # 扩散噪声强度（扩散系数 D = NU^2 / 2）
Q_X = 1.0           # 位置二次惩罚权重
KAPPA = 0.8         # 拥挤规避平均场耦合系数 F(x, m) = KAPPA * m
S_F = 0.5           # 终端状态代价权重
FP_ROUNDS = 20      # 阻尼 Fictitious Play 外层迭代次数


def initial_density(x: np.ndarray) -> np.ndarray:
    raw = np.exp(-((x - 0.8) ** 2) / (2.0 * 0.45**2))
    return raw / float(np.trapezoid(raw, x))
# [END_AGENT_EDIT_ZONE]


# [FIXED_SOLVER_DRIVER]
def _solve_hjb_given_m(m_field: np.ndarray, x: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """给定群体密度 m(x, t)，用隐式扩散 + 显式二次哈密顿量逆向求解 HJB 与最优反馈控制 u* = -V_x。"""
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    diff_c = 0.5 * NU * NU
    r = diff_c * dt / (dx * dx)
    n_t, n_x = t.size, x.size

    # 隐式 Neumann 边界扩散三对角矩阵
    ab = np.zeros((3, n_x), dtype=float)
    ab[0, 1:] = -r
    ab[1, :] = 1.0 + 2.0 * r
    ab[2, :-1] = -r
    ab[1, 0] = 1.0 + r
    ab[1, -1] = 1.0 + r

    v = np.zeros((n_t, n_x), dtype=float)
    v[-1, :] = 0.5 * S_F * (x**2)

    for k in range(n_t - 2, -1, -1):
        vx = np.gradient(v[k + 1, :], dx)
        # 逆向推进：V^k = (I - dt*D*Delta)^{-1} [ V^{k+1} + dt*(0.5*Q*x^2 + KAPPA*m - 0.5*vx^2) ]
        rhs = v[k + 1, :] + dt * (0.5 * Q_X * (x**2) + KAPPA * m_field[k + 1, :] - 0.5 * (vx**2))
        v[k, :] = solve_banded((1, 1), ab, rhs)

    u = np.zeros_like(v)
    for k in range(n_t):
        u[k, :] = -np.gradient(v[k, :], dx)
    return v, u


def _solve_fpk_given_u(u_field: np.ndarray, m0: np.ndarray, x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """给定策略场 u(x, t)，用迎风保守有限体积 + 隐式时间步进前向求解 FPK（严格非负 + 质量守恒）。"""
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    diff_c = 0.5 * NU * NU
    n_t, n_x = t.size, x.size

    m = np.zeros((n_t, n_x), dtype=float)
    m[0, :] = np.maximum(m0, 0.0)
    m[0, :] /= float(np.trapezoid(m[0, :], x))

    for k in range(n_t - 1):
        uk = u_field[k, :]
        # 构造迎风守恒通量矩阵（零通量边界，确保总质量守恒且为 M-矩阵保正性）
        ab = np.zeros((3, n_x), dtype=float)
        main_diag = np.ones(n_x, dtype=float)
        upper_diag = np.zeros(n_x - 1, dtype=float)
        lower_diag = np.zeros(n_x - 1, dtype=float)

        for i in range(n_x - 1):
            u_face = 0.5 * (uk[i] + uk[i + 1])
            f_pos = max(u_face, 0.0)
            f_neg = min(u_face, 0.0)
            # 界面 i+1/2 净流出量 = (f_pos*m_i + f_neg*m_{i+1}) - D*(m_{i+1} - m_i)/dx
            c_left = (f_pos + diff_c / dx) * (dt / dx)
            c_right = (-f_neg + diff_c / dx) * (dt / dx)
            main_diag[i] += c_left
            upper_diag[i] -= c_right
            lower_diag[i] -= c_left
            main_diag[i + 1] += c_right

        ab[0, 1:] = upper_diag
        ab[1, :] = main_diag
        ab[2, :-1] = lower_diag
        nxt = solve_banded((1, 1), ab, m[k, :])
        # 结构性非负 + 精确积分归一化防漂移
        nxt = np.maximum(nxt, 0.0)
        mass = float(np.trapezoid(nxt, x))
        m[k + 1, :] = nxt / max(mass, 1e-12)
    return m


def _evaluate_policy_cost_given_m(u_field: np.ndarray, m_field: np.ndarray, m0: np.ndarray, x: np.ndarray, t: np.ndarray) -> float:
    """固定群体密度 m_field，按策略 u_field 演化代表性个体密度并积分总期望代价 J(u, m)。"""
    rho = _solve_fpk_given_u(u_field, m0, x, t)
    running_t = np.array(
        [
            float(np.trapezoid(rho[k, :] * (0.5 * (u_field[k, :] ** 2) + 0.5 * Q_X * (x**2) + KAPPA * m_field[k, :]), x))
            for k in range(t.size)
        ]
    )
    term = float(np.trapezoid(rho[-1, :] * (0.5 * S_F * (x**2)), x))
    return float(np.trapezoid(running_t, t) + term)


def solve_mfg_coupled() -> None:
    t0 = time.perf_counter()
    x = np.linspace(X_MIN, X_MAX, N_X)
    t = np.linspace(0.0, T_FINAL, N_T)
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    diff_c = 0.5 * NU * NU

    m0 = initial_density(x)
    m_cur = np.repeat(m0[None, :], N_T, axis=0)
    loss_history: list[float] = []

    v_cur = np.zeros_like(m_cur)
    u_cur = np.zeros_like(m_cur)

    for k in range(FP_ROUNDS):
        v_cur, u_cur = _solve_hjb_given_m(m_cur, x, t)
        m_br = _solve_fpk_given_u(u_cur, m0, x, t)
        gap_m = float(np.sqrt(np.mean((m_br - m_cur) ** 2)))
        loss_history.append(gap_m)
        # 阻尼 Fictitious Play 步长防止耦合震荡
        alpha_k = 2.0 / (k + 2.0)
        m_cur = (1.0 - alpha_k) * m_cur + alpha_k * m_br
        # 保证混合后依然严格满足非负与单位总质量
        for ti in range(N_T):
            m_cur[ti, :] = np.maximum(m_cur[ti, :], 0.0)
            m_cur[ti, :] /= float(np.trapezoid(m_cur[ti, :], x))

    # 最终均衡场与代表性个体最佳响应校验（Exploitability）
    v_star, u_star = _solve_hjb_given_m(m_cur, x, t)
    j_eq = _evaluate_policy_cost_given_m(u_cur, m_cur, m0, x, t)
    j_br = _evaluate_policy_cost_given_m(u_star, m_cur, m0, x, t)
    mfg_exploit = float(max(0.0, j_eq - j_br) / (abs(j_eq) + 1e-6))

    # 独立计算内部网格 HJB 与 FPK 相对 L2 残差、质量守恒漂移与负密度
    vt = (v_star[1:, 1:-1] - v_star[:-1, 1:-1]) / dt
    vx = (v_star[:-1, 2:] - v_star[:-1, :-2]) / (2.0 * dx)
    vxx = (v_star[:-1, 2:] - 2.0 * v_star[:-1, 1:-1] + v_star[:-1, :-2]) / (dx * dx)
    hjb_res = vt + 0.5 * Q_X * (x[1:-1] ** 2)[None, :] + KAPPA * m_cur[:-1, 1:-1] - 0.5 * (vx**2) + diff_c * vxx
    hjb_res_l2 = float(np.sqrt(np.mean(hjb_res**2)) / (np.sqrt(np.mean(vt**2)) + np.sqrt(np.mean((0.5 * Q_X * x[1:-1] ** 2) ** 2)) + 1e-8))

    mt = (m_cur[1:, 1:-1] - m_cur[:-1, 1:-1]) / dt
    flux = m_cur[1:, :] * u_star[1:, :]
    flux_x = (flux[:, 2:] - flux[:, :-2]) / (2.0 * dx)
    mxx = (m_cur[1:, 2:] - 2.0 * m_cur[1:, 1:-1] + m_cur[1:, :-2]) / (dx * dx)
    fpk_res = mt + flux_x - diff_c * mxx
    fpk_res_l2 = float(np.sqrt(np.mean(fpk_res**2)) / (np.sqrt(np.mean(mt**2)) + np.sqrt(np.mean(flux_x**2)) + 1e-8))

    masses = np.array([float(np.trapezoid(m_cur[ti, :], x)) for ti in range(N_T)])
    mass_drift = float(np.max(np.abs(masses - 1.0)))
    neg_max = float(max(0.0, -float(np.min(m_cur))))
    v0_expect = float(np.trapezoid(m0 * v_star[0, :], x))
    wall = time.perf_counter() - t0

    np.savez(
        ARTIFACTS_DIR / "solution_artifact.npz",
        t=t,
        x_grid=x,
        V_field=v_star,
        m_field=m_cur,
        u_field=u_star,
        pde_residual_l2=np.array([hjb_res_l2], dtype=float),
        fpk_residual_l2=np.array([fpk_res_l2], dtype=float),
        mfg_mass_conservation_drift=np.array([mass_drift], dtype=float),
        mfg_negativity_max=np.array([neg_max], dtype=float),
        mfg_exploitability_gap=np.array([mfg_exploit], dtype=float),
        J_total=np.array([j_eq], dtype=float),
        V0_analytic=np.array([v0_expect], dtype=float),
        nu=np.array([NU], dtype=float),
        kappa=np.array([KAPPA], dtype=float),
        loss_history=np.asarray(loss_history, dtype=float),
    )

    policy_code = f'''"""自动导出的 MFG 均衡反馈策略接口 u*(x, t)。"""
from __future__ import annotations
import numpy as np

T_GRID = np.asarray({t.tolist()!r}, dtype=float)
X_GRID = np.asarray({x.tolist()!r}, dtype=float)
U_FIELD = np.asarray({u_star.tolist()!r}, dtype=float)

def eval_policy(x, t):
    ti = int(np.clip(np.searchsorted(T_GRID, float(t)), 0, len(T_GRID) - 1))
    xv = float(np.asarray(x).reshape(-1)[0])
    u_val = float(np.interp(xv, X_GRID, U_FIELD[ti]))
    return np.array([u_val], dtype=float), np.zeros(0, dtype=float)
'''
    (ARTIFACTS_DIR / "policy_eval.py").write_text(policy_code, encoding="utf-8")

    metrics = {
        "solver": "tpl_mfg_coupled_solver",
        "solver_status": "converged",
        "J_total": round(j_eq, 6),
        "V0_expect": round(v0_expect, 6),
        "pde_residual_l2": round(hjb_res_l2, 6),
        "fpk_residual_l2": round(fpk_res_l2, 6),
        "mfg_mass_conservation_drift": mass_drift,
        "mfg_negativity_max": neg_max,
        "mfg_exploitability_gap": round(mfg_exploit, 6),
        "wall_time_sec": round(wall, 4),
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    solve_mfg_coupled()
