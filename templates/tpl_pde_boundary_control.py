"""极简白盒模板 7：L4 PDE 边界与分布最优控制（隐式 Crank-Nicolson 伴随梯度法）。"""

# [FIXED_IMPORTS_AND_IO]
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# [AGENT_EDIT_ZONE]
# 1D 热传导方程 Dirichlet 边界温控：y_t = ALPHA * y_{xx} on [0, 1] x [0, T_FINAL]
# 边界条件：y(0, t) = 0, y(1, t) = u(t)；代价：J = 0.5 * int Q_F*(y(T) - y_target)^2 dx + 0.5 * int R_U*u(t)^2 dt
ALPHA = 0.15
T_FINAL = 1.0
N_X = 41
N_T = 61
Q_F = 10.0
R_U = 0.05
U_BOUNDS = (-5.0, 5.0)


def initial_profile(xi: np.ndarray) -> np.ndarray:
    return np.sin(np.pi * xi)


def target_profile(xi: np.ndarray) -> np.ndarray:
    return 0.6 * xi + 0.25 * np.sin(np.pi * xi)
# [END_AGENT_EDIT_ZONE]


# [FIXED_SOLVER_DRIVER]
def _cn_step_matrices(n_int: int, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """构造隐式 Crank-Nicolson 三对角矩阵 (A_band 供 solve_banded, B_mat 为显式右端项)。"""
    ab = np.zeros((3, n_int), dtype=float)
    ab[0, 1:] = -0.5 * lam
    ab[1, :] = 1.0 + lam
    ab[2, :-1] = -0.5 * lam

    b_mat = np.diag(np.full(n_int, 1.0 - lam))
    if n_int > 1:
        b_mat += np.diag(np.full(n_int - 1, 0.5 * lam), 1)
        b_mat += np.diag(np.full(n_int - 1, 0.5 * lam), -1)
    return ab, b_mat


def forward_cn(u_vec: np.ndarray, xi: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    dx = float(xi[1] - xi[0])
    dt = float(t_grid[1] - t_grid[0])
    lam = ALPHA * dt / (dx * dx)
    n_t = t_grid.size
    n_x = xi.size
    n_int = n_x - 2
    ab, b_mat = _cn_step_matrices(n_int, lam)

    y = np.zeros((n_t, n_x), dtype=float)
    y[0, :] = initial_profile(xi)
    y[0, 0] = 0.0
    y[0, -1] = float(u_vec[0])

    for k in range(n_t - 1):
        rhs = b_mat @ y[k, 1:-1]
        rhs[-1] += 0.5 * lam * (float(u_vec[k]) + float(u_vec[k + 1]))
        y[k + 1, 1:-1] = solve_banded((1, 1), ab, rhs)
        y[k + 1, 0] = 0.0
        y[k + 1, -1] = float(u_vec[k + 1])
    return y


def backward_adjoint_cn(y_field: np.ndarray, y_tar: np.ndarray, xi: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    dx = float(xi[1] - xi[0])
    dt = float(t_grid[1] - t_grid[0])
    lam = ALPHA * dt / (dx * dx)
    n_t = t_grid.size
    n_x = xi.size
    n_int = n_x - 2
    ab, b_mat = _cn_step_matrices(n_int, lam)

    p = np.zeros((n_t, n_x), dtype=float)
    p[-1, 1:-1] = Q_F * (y_field[-1, 1:-1] - y_tar[1:-1])
    for k in range(n_t - 2, -1, -1):
        rhs = b_mat @ p[k + 1, 1:-1]
        p[k, 1:-1] = solve_banded((1, 1), ab, rhs)
    return p


def solve_pde_control() -> None:
    t0 = time.perf_counter()
    xi = np.linspace(0.0, 1.0, N_X)
    t_grid = np.linspace(0.0, T_FINAL, N_T)
    dx = float(xi[1] - xi[0])
    dt = float(t_grid[1] - t_grid[0])
    y_tar = target_profile(xi)

    loss_history: list[float] = []

    def obj_and_grad(u_vec: np.ndarray) -> tuple[float, np.ndarray]:
        y = forward_cn(u_vec, xi, t_grid)
        err_T = y[-1, :] - y_tar
        j_term = float(0.5 * Q_F * np.trapezoid(err_T**2, xi))
        j_ctrl = float(0.5 * R_U * np.trapezoid(u_vec**2, t_grid))
        j_val = j_term + j_ctrl
        loss_history.append(j_val)

        # 精确离散伴随梯度（通过线性算子转置与边界耦合项计算）
        n_int = N_X - 2
        lam = ALPHA * dt / (dx * dx)
        ab, b_mat = _cn_step_matrices(n_int, lam)
        w_x = np.full(N_X, dx)
        w_x[0] = 0.5 * dx
        w_x[-1] = 0.5 * dx
        w_t = np.full(N_T, dt)
        w_t[0] = 0.5 * dt
        w_t[-1] = 0.5 * dt

        adj = np.zeros((N_T, n_int), dtype=float)
        adj[-1, :] = Q_F * w_x[1:-1] * (y[-1, 1:-1] - y_tar[1:-1])
        grad = R_U * w_t * u_vec
        grad[-1] += Q_F * w_x[-1] * (y[-1, -1] - y_tar[-1])

        for k in range(N_T - 2, -1, -1):
            sol = solve_banded((1, 1), ab, adj[k + 1, :])
            grad[k] += 0.5 * lam * sol[-1]
            grad[k + 1] += 0.5 * lam * sol[-1]
            adj[k, :] = b_mat @ sol
        return j_val, grad

    u0 = np.zeros(N_T, dtype=float)
    bounds = [U_BOUNDS] * N_T
    res = minimize(obj_and_grad, u0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80, "ftol": 1e-12})
    u_opt = res.x
    y_opt = forward_cn(u_opt, xi, t_grid)
    p_opt = backward_adjoint_cn(y_opt, y_tar, xi, t_grid)

    # 计算状态 PDE 残差与边界条件误差
    y_t = (y_opt[1:, 1:-1] - y_opt[:-1, 1:-1]) / dt
    y_mid = 0.5 * (y_opt[1:, :] + y_opt[:-1, :])
    y_xx = (y_mid[:, 2:] - 2.0 * y_mid[:, 1:-1] + y_mid[:, :-2]) / (dx * dx)
    state_res = y_t - ALPHA * y_xx
    pde_res_l2 = float(np.sqrt(np.mean(state_res**2)) / (np.sqrt(np.mean(y_t**2)) + 1e-8))
    bc_err = float(max(np.max(np.abs(y_opt[:, 0])), np.max(np.abs(y_opt[:, -1] - u_opt))))

    # 计算连续 KKT 梯度残差（投影到可行域）
    _, g_opt = obj_and_grad(u_opt)
    proj_grad = np.clip(u_opt - g_opt, U_BOUNDS[0], U_BOUNDS[1]) - u_opt
    kkt_res = float(np.linalg.norm(proj_grad) / (np.linalg.norm(u_opt) + 1.0))

    wall = time.perf_counter() - t0
    np.savez(
        ARTIFACTS_DIR / "solution_artifact.npz",
        t=t_grid,
        xi=xi,
        y_field=y_opt,
        p_field=p_opt,
        y_target=y_tar,
        u=u_opt.reshape(-1, 1),
        x=y_opt[:, -1:],
        alpha=np.array([ALPHA], dtype=float),
        q_f=np.array([Q_F], dtype=float),
        r_u=np.array([R_U], dtype=float),
        pde_residual_l2=np.array([pde_res_l2], dtype=float),
        adjoint_kkt_residual=np.array([kkt_res], dtype=float),
        terminal_bc_error=np.array([bc_err], dtype=float),
        J_total=np.array([float(res.fun)], dtype=float),
        loss_history=np.asarray(loss_history, dtype=float),
    )

    policy_code = f'''"""自动导出的 PDE 边界控制策略接口。"""
from __future__ import annotations
import numpy as np

T_GRID = np.asarray({t_grid.tolist()!r}, dtype=float)
U_OPT = np.asarray({u_opt.tolist()!r}, dtype=float)

def eval_policy(x, t):
    u_val = float(np.interp(float(t), T_GRID, U_OPT))
    return np.array([u_val], dtype=float), np.zeros(0, dtype=float)
'''
    (ARTIFACTS_DIR / "policy_eval.py").write_text(policy_code, encoding="utf-8")

    metrics = {
        "solver": "tpl_pde_boundary_control",
        "solver_status": "converged" if res.success else "maxiter_reached",
        "J_total": float(res.fun),
        "pde_residual_l2": pde_res_l2,
        "adjoint_kkt_residual": kkt_res,
        "terminal_bc_error": bc_err,
        "n_x": N_X,
        "n_t": N_T,
        "alpha": ALPHA,
        "wall_time_sec": round(wall, 4),
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    solve_pde_control()
