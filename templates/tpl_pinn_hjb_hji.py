"""极简白盒模板 4：L2/L3 纯 PyTorch GPU HJB/HJI PINN（硬边界 Ansatz + 因果加权 + RAD + 可选人工粘性）。"""

# [FIXED_IMPORTS_AND_IO]
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# [AGENT_EDIT_ZONE]
# 默认标杆：1D 有限时域 LQR HJB（dx/dt = -x + u, L = 0.5*(2*x^2 + u^2), Phi(x) = 0.5*x^2, T = 2.0）
# 最优控制律 u* = -V_x，HJB: V_t + x^2 - x*V_x - 0.5*V_x^2 = 0
N_X = 1
N_U = 1
T_FINAL = 2.0
X_LOW = np.array([-2.0], dtype=float)
X_HIGH = np.array([2.0], dtype=float)
X0 = np.array([1.5], dtype=float)

USE_HARD_BC = True            # 硬边界 Ansatz：V(x, t) = Phi(x) + (T - t) * N_theta(x, t)，根治零值塌缩
USE_CAUSAL_WEIGHT = True      # 有限时域逆向因果时间加权（t 越靠近 T 权重越高）
CAUSAL_EPS = 1.5
VISCOSITY_EPS = 0.0           # 可选人工粘性项 eps * Delta V（处理非光滑切换面时设 1e-3）
HIDDEN_DIM = 64
EPOCHS = 1000
N_COLLOC = 2048
RAD_EVERY = 250               # 自适应残差重采样间隔
LR = 3e-3


def terminal_cost_torch(x: torch.Tensor) -> torch.Tensor:
    """终端代价 Phi(x)，输入 (B, N_X)，输出 (B, 1)。"""
    return 0.5 * torch.sum(x**2, dim=1, keepdim=True)


def hjb_hamiltonian_star(x: torch.Tensor, grad_v: torch.Tensor) -> torch.Tensor:
    """H*(x, grad_V) = min_u [L(x, u) + grad_V^T f(x, u)]，输入 (B, N_X)，输出 (B, 1)。"""
    return x[:, 0:1] ** 2 - x[:, 0:1] * grad_v[:, 0:1] - 0.5 * grad_v[:, 0:1] ** 2


def drift_numpy(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """闭环前向仿真动力学 dx/dt = f(x, u)。"""
    return np.array([-x[0] + u[0]], dtype=float)


def running_cost_numpy(x: np.ndarray, u: np.ndarray) -> float:
    """单时刻运行代价 L(x, u)。"""
    return float(0.5 * (2.0 * x[0] ** 2 + u[0] ** 2))


def optimal_control_from_grad_v_numpy(grad_v: np.ndarray) -> np.ndarray:
    """由值函数梯度 grad_V 计算最优控制律 u*(grad_V)（用于闭环仿真与导出校验）。"""
    return np.array([-grad_v[0]], dtype=float)


# 供导出的无 PyTorch 依赖 policy_eval.py 使用的纯 NumPy 终端梯度与最优控制映射表达式
TERMINAL_GRAD_CODE = "x_vec"
CONTROL_FROM_GRAD_V_CODE = "np.array([-grad_v[0]], dtype=float)"
# [END_AGENT_EDIT_ZONE]

# [FIXED_SOLVER_DRIVER]
class HjbMlp(nn.Module):
    def __init__(self, in_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_norm = t / max(T_FINAL, 1e-6)
        raw = self.net(torch.cat([x, t_norm], dim=1))
        if USE_HARD_BC:
            return terminal_cost_torch(x) + (T_FINAL - t) * raw
        return raw


def _compute_pde_residual(model: HjbMlp, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.detach().requires_grad_(True)
    t = t.detach().requires_grad_(True)
    v = model(x, t)
    grad_v = torch.autograd.grad(v.sum(), x, create_graph=True)[0]
    dv_dt = torch.autograd.grad(v.sum(), t, create_graph=True)[0]
    res = dv_dt + hjb_hamiltonian_star(x, grad_v)
    if VISCOSITY_EPS > 0.0:
        lap = torch.zeros_like(v)
        for i in range(N_X):
            lap = lap + torch.autograd.grad(grad_v[:, i].sum(), x, create_graph=True)[0][:, i : i + 1]
        res = res + VISCOSITY_EPS * lap
    return res, v, grad_v, dv_dt


def _sample_points(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x_np = np.random.uniform(X_LOW, X_HIGH, size=(n, N_X))
    t_np = np.random.uniform(0.0, T_FINAL, size=(n, 1))
    return torch.tensor(x_np, dtype=torch.float32, device=DEVICE), torch.tensor(t_np, dtype=torch.float32, device=DEVICE)


def train_pinn_hjb() -> None:
    t0 = time.perf_counter()
    model = HjbMlp(N_X + 1, HIDDEN_DIM).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.05)

    x_col, t_col = _sample_points(N_COLLOC)
    loss_history: list[float] = []

    for epoch in range(1, EPOCHS + 1):
        # 周期性自适应残差重采样（RAD）：在高残差区加密配点
        if RAD_EVERY > 0 and epoch > 1 and epoch % RAD_EVERY == 0:
            x_cand, t_cand = _sample_points(N_COLLOC * 2)
            res_cand, _, _, _ = _compute_pde_residual(model, x_cand, t_cand)
            probs = (res_cand.detach().abs().squeeze(1) + 1e-4)
            probs = probs / probs.sum()
            keep_idx = torch.multinomial(probs, N_COLLOC // 2, replacement=False)
            x_uni, t_uni = _sample_points(N_COLLOC - N_COLLOC // 2)
            x_col = torch.cat([x_cand[keep_idx].detach(), x_uni], dim=0)
            t_col = torch.cat([t_cand[keep_idx].detach(), t_uni], dim=0)

        optimizer.zero_grad()
        res, _, _, _ = _compute_pde_residual(model, x_col, t_col)
        if USE_CAUSAL_WEIGHT:
            # 逆向时间因果加权：按时间片从 T 到 0 累积残差能量，先收敛终端再向 t=0 传播
            n_slices = 8
            slice_edges = torch.linspace(0.0, T_FINAL + 1e-6, n_slices + 1, device=DEVICE)
            slice_losses = []
            for k in range(n_slices):
                mask = (t_col[:, 0] >= slice_edges[k]) & (t_col[:, 0] < slice_edges[k + 1])
                slice_losses.append(torch.mean(res[mask] ** 2) if mask.any() else torch.tensor(0.0, device=DEVICE))
            cum = torch.tensor(0.0, device=DEVICE)
            loss = torch.tensor(0.0, device=DEVICE)
            for k in range(n_slices - 1, -1, -1):
                w = torch.exp(-CAUSAL_EPS * cum).detach()
                loss = loss + w * slice_losses[k]
                cum = cum + slice_losses[k].detach()
            loss = loss / n_slices
        else:
            loss = torch.mean(res**2)

        if not USE_HARD_BC:
            x_bc, _ = _sample_points(256)
            t_bc = torch.full((256, 1), T_FINAL, device=DEVICE)
            loss = loss + 10.0 * torch.mean((model(x_bc, t_bc) - terminal_cost_torch(x_bc)) ** 2)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if epoch == 1 or epoch % max(1, EPOCHS // 25) == 0 or epoch == EPOCHS:
            loss_history.append(float(loss.item()))

    # 独立测试集评估（2048 个全新随机点，严格独立于训练集）
    x_eval, t_eval = _sample_points(2048)
    res_eval, v_eval, gv_eval, vt_eval = _compute_pde_residual(model, x_eval, t_eval)
    pde_l2 = float(torch.sqrt(torch.mean(res_eval**2)).item())
    pde_linf = float(torch.max(torch.abs(res_eval)).item())

    # 导出纯 NumPy MLP 权重供 policy_eval.py 脱离 PyTorch 独立评估
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    weight_dict = {f"W{i}": l.weight.detach().cpu().numpy() for i, l in enumerate(linears)}
    weight_dict.update({f"b{i}": l.bias.detach().cpu().numpy() for i, l in enumerate(linears)})
    weight_dict["T_FINAL"] = np.array(T_FINAL)
    weight_dict["USE_HARD_BC"] = np.array(1 if USE_HARD_BC else 0)
    np.savez(ARTIFACTS_DIR / "pinn_weights.npz", **weight_dict)

    policy_code = f'''"""自动导出的纯 NumPy HJB PINN 闭环反馈策略（解析求导，零 PyTorch 依赖）。"""
from pathlib import Path
import numpy as np

_W = np.load(Path(__file__).resolve().parent / "pinn_weights.npz")
_T_FINAL = float(_W["T_FINAL"])
_USE_HARD_BC = bool(int(_W["USE_HARD_BC"]))
_LAYERS = [(_W[f"W{{i}}"], _W[f"b{{i}}"]) for i in range(4)]


def _net_and_grad_x(x_vec: np.ndarray, t_val: float) -> tuple[float, np.ndarray]:
    n_x = x_vec.size
    inp = np.concatenate([x_vec, [t_val / max(_T_FINAL, 1e-6)]])
    hs = [inp]
    for W, b in _LAYERS[:-1]:
        hs.append(np.tanh(W @ hs[-1] + b))
    W_last, b_last = _LAYERS[-1]
    out = float((W_last @ hs[-1] + b_last)[0])
    grad = W_last[0].copy()
    for idx in range(len(_LAYERS) - 2, -1, -1):
        W, _ = _LAYERS[idx]
        grad = (1.0 - hs[idx + 1] ** 2) * grad
        grad = W.T @ grad
    return out, grad[:n_x]


def eval_policy(x, t):
    x_vec = np.asarray(x, dtype=float).reshape(-1)
    t_val = float(t)
    _, grad_n = _net_and_grad_x(x_vec, t_val)
    if _USE_HARD_BC:
        grad_phi = np.asarray({TERMINAL_GRAD_CODE}, dtype=float).reshape(-1)
        grad_v = grad_phi + (_T_FINAL - t_val) * grad_n
    else:
        grad_v = grad_n
    u = {CONTROL_FROM_GRAD_V_CODE}
    return u.reshape(-1), np.zeros(0, dtype=float)
'''
    (ARTIFACTS_DIR / "policy_eval.py").write_text(policy_code, encoding="utf-8")

    # 闭环前向积分生成代表轨迹
    t_roll = np.linspace(0.0, T_FINAL, 101)
    def _eval_u_torch(x_vec: np.ndarray, t_val: float) -> np.ndarray:
        xt = torch.tensor(x_vec.reshape(1, -1), dtype=torch.float32, device=DEVICE, requires_grad=True)
        tt = torch.tensor([[t_val]], dtype=torch.float32, device=DEVICE)
        vt = model(xt, tt)
        gv = torch.autograd.grad(vt.sum(), xt)[0].detach().cpu().numpy().reshape(-1)
        return optimal_control_from_grad_v_numpy(gv)

    sol_cl = solve_ivp(lambda t, x: drift_numpy(x, _eval_u_torch(x, t)), (0.0, T_FINAL), X0, t_eval=t_roll, method="RK45")
    x_traj = sol_cl.y.T
    u_traj = np.array([_eval_u_torch(x_traj[i], float(t_roll[i])) for i in range(t_roll.size)])
    running_vals = np.array([running_cost_numpy(x_traj[i], u_traj[i]) for i in range(t_roll.size)])
    phi_end = float(terminal_cost_torch(torch.tensor(x_traj[-1:], dtype=torch.float32, device=DEVICE)).item())
    j_total = float(np.trapezoid(running_vals, t_roll) + phi_end)

    np.savez(
        ARTIFACTS_DIR / "solution_artifact.npz",
        t=t_roll, x=x_traj, u=u_traj, d=np.zeros((t_roll.size, 0)), J_total=np.array(j_total),
        eval_grid_x=x_eval.detach().cpu().numpy(),
        eval_grid_t=t_eval.detach().cpu().numpy(),
        V_pred=v_eval.detach().cpu().numpy(),
        grad_V_pred=gv_eval.detach().cpu().numpy(),
        dV_dt_pred=vt_eval.detach().cpu().numpy(),
    )

    metrics = {
        "solver_name": "pinn_hjb_hji",
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
        "wall_time_sec": round(time.perf_counter() - t0, 4),
        "final_pde_loss": loss_history[-1],
        "eval_pde_residual_l2": pde_l2,
        "eval_pde_residual_linf": pde_linf,
        "J_total": j_total,
        "loss_history": loss_history,
        "solver_status": "converged" if np.isfinite(pde_l2) and pde_l2 < 0.2 else "needs_tuning",
        "hyperparams": {
            "EPOCHS": EPOCHS, "N_COLLOC": N_COLLOC, "HIDDEN_DIM": HIDDEN_DIM,
            "USE_HARD_BC": USE_HARD_BC, "USE_CAUSAL_WEIGHT": USE_CAUSAL_WEIGHT,
        },
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[pinn_hjb_hji] device={DEVICE} | eval_L2={pde_l2:.4e} | J_total={j_total:.6f} | time={metrics['wall_time_sec']}s")


if __name__ == "__main__":
    train_pinn_hjb()
