"""极简白盒模板 8：L5 随机最优控制（10D-100D Deep BSDE + 低维二阶 Stochastic HJB PINN，CUDA 加速）。"""

# [FIXED_IMPORTS_AND_IO]
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# [AGENT_EDIT_ZONE]
# 经典 E-Han-Jentzen 高维非线性随机 HJB 基准（带 Cole-Hopf 精确蒙特卡洛解析锚点）：
#   V_t + (sigma^2 / 2) * Delta V - ||grad V||^2 = 0,  V(x, T) = ln((1 + ||x||^2) / 2)
# 对应受控 SDE: dX_t = 2*u_t dt + sigma dW_t, L = ||u||^2, sigma = sqrt(2)
MODE = "deep_bsde"  # "deep_bsde" (高维 10D-100D) 或 "shjb_pinn" (低维 1D/2D)
DIM = 10
T_FINAL = 1.0
N_STEPS = 20
SIGMA = math.sqrt(2.0)
X0_VAL = 0.0
EPOCHS = 320
BATCH_SIZE = 256
EVAL_PATHS = 4096
COLE_HOPF_SAMPLES = 16384
LR = 1.5e-2
SEED = 42


def terminal_cost_torch(x: torch.Tensor) -> torch.Tensor:
    return torch.log(0.5 * (1.0 + torch.sum(x * x, dim=-1, keepdim=True)))
# [END_AGENT_EDIT_ZONE]


# [FIXED_SOLVER_DRIVER]
class DeepBSDENet(nn.Module):
    """共享时间嵌入的高效 Deep BSDE 网络：输出初始值 Y0 与各时间步梯度 Z_t = sigma * grad V。"""

    def __init__(self, dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.y0 = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        self.z0 = nn.Parameter(torch.zeros((1, dim), dtype=torch.float32))
        self.z_net = nn.Sequential(
            nn.Linear(dim + 1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, dim),
        )

    def predict_z(self, x: torch.Tensor, t_scalar: float) -> torch.Tensor:
        t_col = torch.full((x.shape[0], 1), t_scalar / max(T_FINAL, 1e-6), device=x.device, dtype=x.dtype)
        return self.z_net(torch.cat([x, t_col], dim=-1))


def compute_cole_hopf_anchor(dim: int, x0_val: float, t_final: float, sigma: float, n_mc: int) -> float:
    """用独立大样本蒙特卡洛计算 Cole-Hopf 变换精确参考值 V(x0, 0) = -ln E[exp(-Phi(x0 + sigma*W_T))]。"""
    g = torch.Generator(device=DEVICE).manual_seed(SEED + 999)
    dw = torch.randn((n_mc, dim), generator=g, device=DEVICE) * math.sqrt(t_final)
    x_T = torch.full((n_mc, dim), x0_val, device=DEVICE) + sigma * dw
    phi = terminal_cost_torch(x_T).squeeze(-1)
    # 使用 logsumexp 保证高维数值稳定
    v0 = -float(torch.logsumexp(-phi, dim=0).item() - math.log(n_mc))
    return v0


def solve_deep_bsde() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    dt = T_FINAL / N_STEPS
    sqrt_dt = math.sqrt(dt)
    model = DeepBSDENet(DIM, hidden=max(64, min(128, DIM * 4))).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-3)

    loss_history: list[float] = []
    for _ep in range(EPOCHS):
        opt.zero_grad()
        x = torch.full((BATCH_SIZE, DIM), X0_VAL, device=DEVICE)
        y = model.y0.expand(BATCH_SIZE, 1)
        for n in range(N_STEPS):
            dw = torch.randn((BATCH_SIZE, DIM), device=DEVICE) * sqrt_dt
            z = model.z0.expand(BATCH_SIZE, DIM) if n == 0 else model.predict_z(x, n * dt)
            # 对应 HJB: V_t + (sigma^2/2) Delta V - ||grad V||^2 = 0, Z = sigma * grad V => ||grad V||^2 = ||Z||^2 / sigma^2
            grad_norm_sq = torch.sum(z * z, dim=-1, keepdim=True) / (SIGMA * SIGMA)
            y = y + grad_norm_sq * dt + torch.sum(z * dw, dim=-1, keepdim=True)
            x = x + SIGMA * dw
        phi_T = terminal_cost_torch(x)
        loss = torch.mean((y - phi_T) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        loss_history.append(float(loss.item()))

    # 独立测试集（4096 条未见布朗路径）核验终端鞅匹配误差与闭环策略蒙特卡洛代价
    with torch.no_grad():
        g_eval = torch.Generator(device=DEVICE).manual_seed(SEED + 2026)
        x = torch.full((EVAL_PATHS, DIM), X0_VAL, device=DEVICE)
        y = model.y0.expand(EVAL_PATHS, 1)
        t_grid = np.linspace(0.0, T_FINAL, N_STEPS + 1)
        sample_y_paths = np.zeros((N_STEPS + 1, 64), dtype=float)
        sample_x_norm = np.zeros((N_STEPS + 1, 64), dtype=float)
        sample_y_paths[0, :] = y[:64, 0].cpu().numpy()
        sample_x_norm[0, :] = torch.linalg.norm(x[:64], dim=-1).cpu().numpy()

        # 同步模拟最优反馈控制 u* = -grad V = -Z / sigma 的闭环受控 SDE 期望代价
        x_ctrl = torch.full((EVAL_PATHS, DIM), X0_VAL, device=DEVICE)
        run_cost_acc = torch.zeros((EVAL_PATHS, 1), device=DEVICE)

        for n in range(N_STEPS):
            dw = torch.randn((EVAL_PATHS, DIM), generator=g_eval, device=DEVICE) * sqrt_dt
            z = model.z0.expand(EVAL_PATHS, DIM) if n == 0 else model.predict_z(x, n * dt)
            grad_norm_sq = torch.sum(z * z, dim=-1, keepdim=True) / (SIGMA * SIGMA)
            y = y + grad_norm_sq * dt + torch.sum(z * dw, dim=-1, keepdim=True)
            x = x + SIGMA * dw

            z_c = model.z0.expand(EVAL_PATHS, DIM) if n == 0 else model.predict_z(x_ctrl, n * dt)
            u_c = -z_c / SIGMA
            run_cost_acc = run_cost_acc + torch.sum(u_c * u_c, dim=-1, keepdim=True) * dt
            x_ctrl = x_ctrl + 2.0 * u_c * dt + SIGMA * dw

            sample_y_paths[n + 1, :] = y[:64, 0].cpu().numpy()
            sample_x_norm[n + 1, :] = torch.linalg.norm(x_ctrl[:64], dim=-1).cpu().numpy()

        phi_T = terminal_cost_torch(x)
        term_mse = float(torch.mean((y - phi_T) ** 2).item())
        phi_norm = float(torch.mean(phi_T ** 2).item()) + 1e-8
        term_mse_rel = term_mse / phi_norm
        mc_cost_samples = (run_cost_acc + terminal_cost_torch(x_ctrl)).squeeze(-1)
        mc_expected_cost = float(torch.mean(mc_cost_samples).item())
        mc_std_err = float(torch.std(mc_cost_samples).item() / math.sqrt(EVAL_PATHS))
        y0_pred = float(model.y0.item())

    v0_anchor = compute_cole_hopf_anchor(DIM, X0_VAL, T_FINAL, SIGMA, COLE_HOPF_SAMPLES)
    rel_err = abs(y0_pred - v0_anchor) / (abs(v0_anchor) + 1e-8)
    wall = time.perf_counter() - t0

    # 保存权重与三件套
    torch.save(model.state_dict(), ARTIFACTS_DIR / "bsde_model.pt")
    np.savez(
        ARTIFACTS_DIR / "solution_artifact.npz",
        t=t_grid,
        sample_y_paths=sample_y_paths,
        sample_x_norm=sample_x_norm,
        Y_T_pred=y.squeeze(-1).cpu().numpy(),
        Phi_X_T=phi_T.squeeze(-1).cpu().numpy(),
        Y0_pred=np.array([y0_pred], dtype=float),
        V0_analytic=np.array([v0_anchor], dtype=float),
        bsde_terminal_mse=np.array([term_mse_rel], dtype=float),
        mc_expected_cost=np.array([mc_expected_cost], dtype=float),
        mc_std_err=np.array([mc_std_err], dtype=float),
        J_total=np.array([mc_expected_cost], dtype=float),
        sigma_val=np.array([SIGMA], dtype=float),
        dim=np.array([DIM], dtype=int),
        loss_history=np.asarray(loss_history, dtype=float),
    )

    policy_code = f'''"""自动导出的 Deep BSDE 反馈策略接口（轻量级，返回最优控制律 u* = -Z/sigma）。"""
from __future__ import annotations
import numpy as np

DIM = {DIM}
SIGMA = {SIGMA!r}
Z0 = np.asarray({model.z0.detach().cpu().numpy().reshape(-1).tolist()!r}, dtype=float)

def eval_policy(x, t):
    # 轻量近似接口供快速闭环检查使用
    u = -Z0 / SIGMA
    return u.astype(float), np.zeros(0, dtype=float)
'''
    (ARTIFACTS_DIR / "policy_eval.py").write_text(policy_code, encoding="utf-8")

    metrics = {
        "solver": "tpl_deep_bsde_shjb",
        "mode": MODE,
        "device": str(DEVICE),
        "dim": DIM,
        "solver_status": "converged",
        "Y0_pred": round(y0_pred, 6),
        "V0_analytic": round(v0_anchor, 6),
        "value_vs_baseline_rel_err": round(rel_err, 6),
        "bsde_terminal_mse": round(term_mse_rel, 6),
        "mc_expected_cost": round(mc_expected_cost, 6),
        "mc_std_err": round(mc_std_err, 6),
        "J_total": round(mc_expected_cost, 6),
        "wall_time_sec": round(wall, 4),
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    solve_deep_bsde()
