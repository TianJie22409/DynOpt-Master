"""极简白盒模板 1：L1 无限/有限时域 LQR 与 LQ 零和微分博弈（ARE / DRE + 共轭点检测）。"""

# [FIXED_IMPORTS_AND_IO]
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# [AGENT_EDIT_ZONE]
# 标准二次型 LQR / LQ 零和微分博弈：J = 0.5*x(T)^T Sf x(T) + 0.5*int_0^T (x^T Q x + u^T R u - gamma^2 ||d||^2) dt
HORIZON_TYPE = "finite"  # "finite" 或 "infinite"
T_FINAL = 5.0
N_GRID = 201
X0 = np.array([1.0, 0.0], dtype=float)

A = np.array([[0.0, 1.0], [-1.0, -0.2]], dtype=float)
B1 = np.array([[0.0], [1.0]], dtype=float)  # 极小化控制输入矩阵
B2 = np.zeros((2, 0), dtype=float)          # 极大化干扰输入矩阵（单人控制设列数为 0）
Q = np.eye(2, dtype=float)
R = np.array([[1.0]], dtype=float)
S_F = np.eye(2, dtype=float)                # 有限时域终端权重矩阵 Sf
GAMMA = 2.5                                 # 零和博弈 H_inf 干扰衰减系数（仅 B2.shape[1] > 0 时生效）
# [END_AGENT_EDIT_ZONE]

# [FIXED_SOLVER_DRIVER]
def solve_riccati() -> None:
    t0 = time.perf_counter()
    n_x = A.shape[0]
    n_u = B1.shape[1]
    n_d = B2.shape[1]
    R_inv = np.linalg.inv(R)
    S_u = B1 @ R_inv @ B1.T
    S_d = (B2 @ B2.T) / (GAMMA**2) if n_d > 0 else np.zeros((n_x, n_x))
    conjugate_point_detected = False
    solver_status = "converged"
    t_grid = np.linspace(0.0, T_FINAL, N_GRID)

    if HORIZON_TYPE == "infinite":
        if n_d == 0:
            P_ss = solve_continuous_are(A, B1, Q, R)
            P_hist = np.repeat(P_ss[None, :, :], N_GRID, axis=0)
        else:
            # 对 LQ 零和博弈采用大时域 DRE 逆向积分收敛至稳态 GARE 解并监测共轭点
            def _dre_inf(_tau: float, p_flat: np.ndarray) -> np.ndarray:
                P = p_flat.reshape(n_x, n_x)
                dP = A.T @ P + P @ A + Q - P @ (S_u - S_d) @ P
                return dP.reshape(-1)

            sol_inf = solve_ivp(_dre_inf, (0.0, max(30.0, T_FINAL * 4.0)), S_F.reshape(-1), method="Radau", rtol=1e-8, atol=1e-10)
            if (not sol_inf.success) or np.max(np.abs(sol_inf.y)) > 1e6 or (not np.all(np.isfinite(sol_inf.y))):
                conjugate_point_detected = True
                solver_status = "conjugate_point_blowup"
                P_ss = np.full((n_x, n_x), np.nan)
            else:
                P_ss = 0.5 * (sol_inf.y[:, -1].reshape(n_x, n_x) + sol_inf.y[:, -1].reshape(n_x, n_x).T)
            P_hist = np.repeat(P_ss[None, :, :], N_GRID, axis=0)
    else:
        # 有限时域微分 Riccati 方程（以 tau = T - t 正向积分，对应 -dP/dt = A^T P + P A + Q - P(S_u - S_d)P）
        def _dre_rhs(_tau: float, p_flat: np.ndarray) -> np.ndarray:
            P = p_flat.reshape(n_x, n_x)
            dP = A.T @ P + P @ A + Q - P @ (S_u - S_d) @ P
            return dP.reshape(-1)

        def _blowup_event(_tau: float, p_flat: np.ndarray) -> float:
            return 1e5 - float(np.max(np.abs(p_flat)))

        _blowup_event.terminal = True
        sol_dre = solve_ivp(
            _dre_rhs, (0.0, T_FINAL), S_F.reshape(-1),
            t_eval=t_grid, method="Radau", events=_blowup_event, rtol=1e-8, atol=1e-10,
        )
        if (not sol_dre.success) or sol_dre.y.shape[1] != N_GRID or np.max(np.abs(sol_dre.y)) > 1e5:
            conjugate_point_detected = True
            solver_status = "conjugate_point_blowup"
            P_hist = np.full((N_GRID, n_x, n_x), np.nan)
        else:
            P_rev = sol_dre.y.T.reshape(N_GRID, n_x, n_x)[::-1]
            P_hist = 0.5 * (P_rev + np.swapaxes(P_rev, 1, 2))

    def _interp_P(t_val: float) -> np.ndarray:
        idx = np.clip(np.searchsorted(t_grid, t_val) - 1, 0, N_GRID - 2)
        alpha = np.clip((t_val - t_grid[idx]) / max(t_grid[idx + 1] - t_grid[idx], 1e-12), 0.0, 1.0)
        return (1.0 - alpha) * P_hist[idx] + alpha * P_hist[idx + 1]

    if not conjugate_point_detected:
        def _closed_loop(t_val: float, x_vec: np.ndarray) -> np.ndarray:
            P_t = _interp_P(t_val)
            u_t = -(R_inv @ B1.T @ P_t @ x_vec)
            d_t = (B2.T @ P_t @ x_vec) / (GAMMA**2) if n_d > 0 else np.zeros(0)
            dx = A @ x_vec + B1 @ u_t + (B2 @ d_t if n_d > 0 else 0.0)
            return dx

        sol_x = solve_ivp(_closed_loop, (0.0, T_FINAL), X0, t_eval=t_grid, method="DOP853", rtol=1e-9, atol=1e-11)
        x_traj = sol_x.y.T
        u_traj = np.array([-(R_inv @ B1.T @ P_hist[i] @ x_traj[i]) for i in range(N_GRID)])
        d_traj = np.array([(B2.T @ P_hist[i] @ x_traj[i]) / (GAMMA**2) for i in range(N_GRID)]) if n_d > 0 else np.zeros((N_GRID, 0))
        # 价值函数 V(x, t) = 0.5 * x^T P(t) x，协态 lam(t) = grad_x V = P(t) x
        lam_traj = np.array([P_hist[i] @ x_traj[i] for i in range(N_GRID)])
        running = np.array([
            0.5 * float(x_traj[i] @ Q @ x_traj[i] + u_traj[i] @ R @ u_traj[i] - (GAMMA**2 * float(d_traj[i] @ d_traj[i]) if n_d > 0 else 0.0))
            for i in range(N_GRID)
        ])
        terminal_val = 0.5 * float(x_traj[-1] @ S_F @ x_traj[-1]) if HORIZON_TYPE == "finite" else 0.0
        j_total = float(np.trapezoid(running, t_grid) + terminal_val)
        v0_analytic = 0.5 * float(X0 @ P_hist[0] @ X0)
    else:
        x_traj = np.full((N_GRID, n_x), np.nan)
        u_traj = np.full((N_GRID, n_u), np.nan)
        d_traj = np.full((N_GRID, n_d), np.nan)
        lam_traj = np.full((N_GRID, n_x), np.nan)
        j_total = float("nan")
        v0_analytic = float("nan")

    # 写出标准三件套产物：1) solution_artifact.npz  2) policy_eval.py  3) metrics.json
    np.savez(
        ARTIFACTS_DIR / "solution_artifact.npz",
        t=t_grid, x=x_traj, u=u_traj, d=d_traj, lam=lam_traj,
        J_total=np.array(j_total), V0=np.array(v0_analytic),
        P_hist=P_hist, R_inv=R_inv, B1=B1, B2=B2, gamma=np.array(GAMMA),
    )

    policy_code = '''"""自动导出的 Riccati 闭环反馈策略接口（无重依赖，供校验器独立调用）。"""
from pathlib import Path
import numpy as np

_DATA = np.load(Path(__file__).resolve().parent / "solution_artifact.npz")
_T_GRID = _DATA["t"]
_P_HIST = _DATA["P_hist"]
_R_INV = _DATA["R_inv"]
_B1 = _DATA["B1"]
_B2 = _DATA["B2"]
_GAMMA = float(_DATA["gamma"])


def eval_policy(x, t):
    x_vec = np.asarray(x, dtype=float).reshape(-1)
    idx = int(np.clip(np.searchsorted(_T_GRID, float(t)) - 1, 0, len(_T_GRID) - 2))
    dt = max(float(_T_GRID[idx + 1] - _T_GRID[idx]), 1e-12)
    alpha = float(np.clip((float(t) - float(_T_GRID[idx])) / dt, 0.0, 1.0))
    P_t = (1.0 - alpha) * _P_HIST[idx] + alpha * _P_HIST[idx + 1]
    u = -(_R_INV @ _B1.T @ P_t @ x_vec)
    d = (_B2.T @ P_t @ x_vec) / (_GAMMA**2) if _B2.shape[1] > 0 else np.zeros(0, dtype=float)
    return u.reshape(-1), d.reshape(-1)
'''
    (ARTIFACTS_DIR / "policy_eval.py").write_text(policy_code, encoding="utf-8")

    metrics = {
        "solver_name": "lqr_riccati",
        "horizon_type": HORIZON_TYPE,
        "device": "cpu",
        "wall_time_sec": round(time.perf_counter() - t0, 4),
        "J_total": j_total,
        "V0_analytic": v0_analytic,
        "conjugate_point_detected": conjugate_point_detected,
        "loss_history": [],
        "solver_status": solver_status,
        "hyperparams": {"T_FINAL": T_FINAL, "N_GRID": N_GRID, "GAMMA": GAMMA},
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[lqr_riccati] status={solver_status} | J_total={j_total:.6f} | V0={v0_analytic:.6f}")


if __name__ == "__main__":
    solve_riccati()
