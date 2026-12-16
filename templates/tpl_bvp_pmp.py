"""极简白盒模板 2：L1/L2 光滑非线性 PMP 两点边值求解（solve_bvp + 同伦延拓）。"""

# [FIXED_IMPORTS_AND_IO]
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# [AGENT_EDIT_ZONE]
# 默认标杆：Van der Pol 振子有限时域最优镇定
# x1' = x2,  x2' = mu * (1 - x1^2) * x2 - x1 + u
# L = 0.5 * (x1^2 + x2^2 + r * u^2),  Phi = 0.5 * (x1^2 + x2^2)
N_X = 2
N_U = 1
T_FINAL = 4.0
X0 = np.array([1.0, 0.0], dtype=float)
PARAMS = {"mu": 1.0, "r": 1.0}
HOMOTOPY_STEPS = 4  # 同伦延拓步数：alpha 从 0 渐增到 1，解决强非线性 BVP 初值发散


def optimal_u(x: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """最优控制律 u*(x, lam) = -lam_2 / r，输入 shape=(n, N)，输出 shape=(N_U, N)。"""
    return np.array([-lam[1] / PARAMS["r"]])


def augmented_ode(_t: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """PMP 增广动力学 [dx/dt; dlam/dt]，其中 alpha in [0, 1] 控制非线性项同伦强度。"""
    x1, x2 = y[0], y[1]
    l1, l2 = y[2], y[3]
    mu = PARAMS["mu"] * alpha
    u = optimal_u(y[:N_X], y[N_X:])[0]
    dx1 = x2
    dx2 = mu * (1.0 - x1**2) * x2 - x1 + u
    dl1 = -x1 + l2 * (2.0 * mu * x1 * x2 + 1.0)
    dl2 = -x2 - l1 - l2 * mu * (1.0 - x1**2)
    return np.vstack([dx1, dx2, dl1, dl2])


def boundary_residuals(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
    """初值条件 x(0) = X0 与终端横截条件 lam(T) = grad Phi(x(T)) = x(T)。"""
    x_T = yb[:N_X]
    lam_T = yb[N_X:]
    return np.concatenate([ya[:N_X] - X0, lam_T - x_T])


def running_and_terminal_cost(x_traj: np.ndarray, u_traj: np.ndarray) -> tuple[np.ndarray, float]:
    """返回每时刻运行代价 L(t) 与终端代价 Phi(x(T))。"""
    running = 0.5 * (x_traj[:, 0] ** 2 + x_traj[:, 1] ** 2 + PARAMS["r"] * (u_traj[:, 0] ** 2))
    terminal = 0.5 * float(x_traj[-1, 0] ** 2 + x_traj[-1, 1] ** 2)
    return running, terminal
# [END_AGENT_EDIT_ZONE]

# [FIXED_SOLVER_DRIVER]
def solve_pmp_bvp() -> None:
    t0 = time.perf_counter()
    t_mesh = np.linspace(0.0, T_FINAL, 121)
    y_guess = np.zeros((2 * N_X, t_mesh.size), dtype=float)
    y_guess[:N_X, :] = X0[:, None]

    alphas = np.linspace(0.0, 1.0, max(1, HOMOTOPY_STEPS))
    loss_history: list[float] = []
    sol = None

    for alpha in alphas:
        sol = solve_bvp(
            lambda t, y: augmented_ode(t, y, float(alpha)),
            boundary_residuals,
            t_mesh,
            y_guess,
            tol=1e-5,
            max_nodes=5000,
        )
        loss_history.append(float(np.max(np.abs(sol.rms_residuals))))
        if not sol.success:
            break
        t_mesh = sol.x
        y_guess = sol.y

    t_eval = np.linspace(0.0, T_FINAL, 201)
    y_eval = sol.sol(t_eval)
    x_traj = y_eval[:N_X].T
    lam_traj = y_eval[N_X:].T
    u_traj = optimal_u(y_eval[:N_X], y_eval[N_X:]).T
    d_traj = np.zeros((t_eval.size, 0), dtype=float)
    running, terminal = running_and_terminal_cost(x_traj, u_traj)
    j_total = float(np.trapezoid(running, t_eval) + terminal)
    status = "converged" if sol.success else f"failed:{sol.message}"

    np.savez(
        ARTIFACTS_DIR / "solution_artifact.npz",
        t=t_eval, x=x_traj, u=u_traj, d=d_traj, lam=lam_traj, J_total=np.array(j_total),
    )

    policy_code = '''"""自动导出的 PMP-BVP 开环/插值控制律接口（供校验器独立前向积分校验）。"""
from pathlib import Path
import numpy as np

_DATA = np.load(Path(__file__).resolve().parent / "solution_artifact.npz")
_T = _DATA["t"]
_U = _DATA["u"]


def eval_policy(x, t):
    t_clamped = float(np.clip(float(t), float(_T[0]), float(_T[-1])))
    u_val = np.array([np.interp(t_clamped, _T, _U[:, j]) for j in range(_U.shape[1])], dtype=float)
    return u_val, np.zeros(0, dtype=float)
'''
    (ARTIFACTS_DIR / "policy_eval.py").write_text(policy_code, encoding="utf-8")

    metrics = {
        "solver_name": "bvp_pmp",
        "device": "cpu",
        "wall_time_sec": round(time.perf_counter() - t0, 4),
        "J_total": j_total,
        "max_bvp_residual": float(np.max(np.abs(sol.rms_residuals))),
        "n_mesh_nodes": int(sol.x.size),
        "loss_history": loss_history,
        "solver_status": status,
        "hyperparams": {"T_FINAL": T_FINAL, "HOMOTOPY_STEPS": HOMOTOPY_STEPS, "PARAMS": PARAMS},
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bvp_pmp] status={status} | J_total={j_total:.6f} | max_res={metrics['max_bvp_residual']:.2e}")


if __name__ == "__main__":
    solve_pmp_bvp()
