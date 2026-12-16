"""极简白盒模板 3：L2 带控制饱和约束的梯形直接配点法（纯 SciPy 零编译依赖，BVP 失败首选降级）。"""

# [FIXED_IMPORTS_AND_IO]
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# [AGENT_EDIT_ZONE]
# 默认标杆：力矩饱和阻尼单摆稳定控制（|u| <= 1.5），零越界硬约束
N_X = 2
N_U = 1
N_STEPS = 40
T_FINAL = 4.0
X0 = np.array([1.2, 0.0], dtype=float)
U_LOWER = np.array([-1.5], dtype=float)
U_UPPER = np.array([1.5], dtype=float)
MAX_ITER = 180


def dynamics_batch(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """批量计算动力学 f(x, u)，输入 x:(N, N_X), u:(N, N_U)，输出 (N, N_X)。"""
    dx1 = x[:, 1]
    dx2 = -np.sin(x[:, 0]) - 0.15 * x[:, 1] + u[:, 0]
    return np.column_stack([dx1, dx2])


def running_cost_batch(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """每配点时刻的运行代价 L(x, u)。"""
    return 0.5 * (x[:, 0] ** 2 + 0.5 * x[:, 1] ** 2 + 0.2 * (u[:, 0] ** 2))


def terminal_cost(x_final: np.ndarray) -> float:
    """终端代价 Phi(x(T))。"""
    return 0.5 * float(2.0 * x_final[0] ** 2 + x_final[1] ** 2)
# [END_AGENT_EDIT_ZONE]

# [FIXED_SOLVER_DRIVER]
def solve_direct_collocation() -> None:
    t0 = time.perf_counter()
    n_nodes = N_STEPS + 1
    t_grid = np.linspace(0.0, T_FINAL, n_nodes)
    dt = T_FINAL / N_STEPS
    n_x_vars = n_nodes * N_X

    def _unpack(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = z[:n_x_vars].reshape(n_nodes, N_X)
        u = z[n_x_vars:].reshape(n_nodes, N_U)
        return x, u

    loss_history: list[float] = []

    def _objective(z: np.ndarray) -> float:
        x, u = _unpack(z)
        L = running_cost_batch(x, u)
        val = float(0.5 * dt * np.sum(L[:-1] + L[1:]) + terminal_cost(x[-1]))
        return val

    def _collocation_defects(z: np.ndarray) -> np.ndarray:
        """梯形配点动力学等式约束：x_{k+1} - x_k - 0.5*dt*(f_k + f_{k+1}) = 0，以及 x_0 = X0。"""
        x, u = _unpack(z)
        f = dynamics_batch(x, u)
        defects = x[1:] - x[:-1] - 0.5 * dt * (f[:-1] + f[1:])
        return np.concatenate([x[0] - X0, defects.reshape(-1)])

    def _callback(z: np.ndarray) -> None:
        loss_history.append(_objective(z))

    x_init = np.linspace(X0, np.zeros(N_X), n_nodes)
    u_init = np.zeros((n_nodes, N_U), dtype=float)
    z0 = np.concatenate([x_init.reshape(-1), u_init.reshape(-1)])

    # 状态无盒式硬限，控制严格施加 [U_LOWER, U_UPPER] 硬盒式约束
    bounds = [(None, None)] * n_x_vars + [
        (float(U_LOWER[j]), float(U_UPPER[j])) for _ in range(n_nodes) for j in range(N_U)
    ]

    res = minimize(
        _objective,
        z0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": _collocation_defects}],
        callback=_callback,
        options={"maxiter": MAX_ITER, "ftol": 1e-6, "disp": False},
    )

    x_opt, u_opt = _unpack(res.x)
    u_opt = np.clip(u_opt, U_LOWER, U_UPPER)
    d_opt = np.zeros((n_nodes, 0), dtype=float)
    j_total = float(res.fun)
    max_defect = float(np.max(np.abs(_collocation_defects(res.x))))
    status = "converged" if (res.success and max_defect < 1e-3) else f"partial:{res.message}"

    np.savez(
        ARTIFACTS_DIR / "solution_artifact.npz",
        t=t_grid, x=x_opt, u=u_opt, d=d_opt, J_total=np.array(j_total),
        u_lower=U_LOWER, u_upper=U_UPPER,
    )

    policy_code = '''"""自动导出的直接配点插值控制策略（带硬饱和截断，零越界）。"""
from pathlib import Path
import numpy as np

_DATA = np.load(Path(__file__).resolve().parent / "solution_artifact.npz")
_T = _DATA["t"]
_U = _DATA["u"]
_LO = _DATA["u_lower"]
_HI = _DATA["u_upper"]


def eval_policy(x, t):
    tc = float(np.clip(float(t), float(_T[0]), float(_T[-1])))
    u_val = np.array([np.interp(tc, _T, _U[:, j]) for j in range(_U.shape[1])], dtype=float)
    return np.clip(u_val, _LO, _HI), np.zeros(0, dtype=float)
'''
    (ARTIFACTS_DIR / "policy_eval.py").write_text(policy_code, encoding="utf-8")

    metrics = {
        "solver_name": "direct_collocation",
        "device": "cpu",
        "wall_time_sec": round(time.perf_counter() - t0, 4),
        "J_total": j_total,
        "max_collocation_defect": max_defect,
        "control_violation_max": float(max(0.0, np.max(u_opt - U_UPPER), np.max(U_LOWER - u_opt))),
        "nit": int(res.nit),
        "loss_history": loss_history[:: max(1, len(loss_history) // 30)] if loss_history else [],
        "solver_status": status,
        "hyperparams": {"N_STEPS": N_STEPS, "T_FINAL": T_FINAL, "MAX_ITER": MAX_ITER},
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[direct_collocation] status={status} | J_total={j_total:.6f} | defect={max_defect:.2e}")


if __name__ == "__main__":
    solve_direct_collocation()
