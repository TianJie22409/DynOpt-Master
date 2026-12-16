"""极简白盒模板 5：L3 高维控制与双人零和微分博弈（Gymnasium RK4 环境 + 交替最佳响应 Actor-Critic / Self-Play）。"""

# [FIXED_IMPORTS_AND_IO]
from __future__ import annotations

import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# [AGENT_EDIT_ZONE]
# 默认标杆：2D 零和微分博弈（dx1 = x2, dx2 = -x1 - 0.5*x2 + u + 0.5*d, L = 0.5*(x1^2 + x2^2 + u^2 - 4*d^2)）
N_X = 2
N_U = 1
N_D = 1                # 单人高维控制设为 0；双人零和博弈设 >= 1
T_FINAL = 3.0
DT = 0.05
X0 = np.array([1.0, 0.0], dtype=float)
U_BOUND = 2.0
D_BOUND = 2.0
SELF_PLAY_ROUNDS = 4   # 交替最佳响应轮次（Player 1 极小化 J，Player 2 极大化 J）
STEPS_PER_ROUND = 25
BATCH_EPISODES = 24
LR = 1.5e-2


def dynamics_torch(x: torch.Tensor, u: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """批量动力学 f(x, u, d)，支持 GPU 批量仿真。"""
    dx1 = x[:, 1:2]
    dx2 = -x[:, 0:1] - 0.5 * x[:, 1:2] + u[:, 0:1] + (0.5 * d[:, 0:1] if N_D > 0 else 0.0)
    return torch.cat([dx1, dx2], dim=1)


def running_cost_torch(x: torch.Tensor, u: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """运行代价 L(x, u, d)。"""
    d_term = 4.0 * torch.sum(d**2, dim=1) if N_D > 0 else 0.0
    return 0.5 * (torch.sum(x**2, dim=1) + torch.sum(u**2, dim=1) - d_term)


def terminal_cost_torch(x: torch.Tensor) -> torch.Tensor:
    """终端代价 Phi(x(T))。"""
    return 0.5 * torch.sum(x**2, dim=1)
# [END_AGENT_EDIT_ZONE]

# [FIXED_SOLVER_DRIVER]
class ContinuousControlGameEnv(gym.Env):
    """标准 Gymnasium RK4 确定性动力学交互环境（同时兼容单人控制与双人零和博弈）。"""

    def __init__(self) -> None:
        super().__init__()
        self.n_steps = int(round(T_FINAL / DT))
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(N_X,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(N_U + N_D,), dtype=np.float32)
        self.state = X0.copy()
        self.step_idx = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.state = X0.copy()
        self.step_idx = 0
        return self.state.astype(np.float32), {}

    def _rk4_step(self, x_np: np.ndarray, u_np: np.ndarray, d_np: np.ndarray) -> np.ndarray:
        def _f(xv: np.ndarray) -> np.ndarray:
            xt = torch.tensor(xv[None, :], dtype=torch.float32)
            ut = torch.tensor(u_np[None, :], dtype=torch.float32)
            dt_t = torch.tensor(d_np[None, :], dtype=torch.float32)
            return dynamics_torch(xt, ut, dt_t)[0].numpy()

        k1 = _f(x_np)
        k2 = _f(x_np + 0.5 * DT * k1)
        k3 = _f(x_np + 0.5 * DT * k2)
        k4 = _f(x_np + DT * k3)
        return x_np + (DT / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def step(self, action: np.ndarray):
        u = np.clip(action[:N_U], -U_BOUND, U_BOUND)
        d = np.clip(action[N_U:], -D_BOUND, D_BOUND) if N_D > 0 else np.zeros(0, dtype=float)
        xt = torch.tensor(self.state[None, :], dtype=torch.float32)
        ut = torch.tensor(u[None, :], dtype=torch.float32)
        dt_t = torch.tensor(d[None, :], dtype=torch.float32)
        cost = float(running_cost_torch(xt, ut, dt_t).item()) * DT
        self.state = self._rk4_step(self.state, u, d)
        self.step_idx += 1
        terminated = self.step_idx >= self.n_steps
        if terminated:
            cost += float(terminal_cost_torch(torch.tensor(self.state[None, :], dtype=torch.float32)).item())
        return self.state.astype(np.float32), -cost, terminated, False, {"cost": cost}


class TanhPolicyNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bound: float) -> None:
        super().__init__()
        self.bound = bound
        self.net = nn.Sequential(nn.Linear(in_dim, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bound * torch.tanh(self.net(x))


def _rollout_cost_torch(pi_u: TanhPolicyNet, pi_d: TanhPolicyNet | None, x_batch: torch.Tensor) -> torch.Tensor:
    n_steps = int(round(T_FINAL / DT))
    x = x_batch
    total_cost = torch.zeros(x.shape[0], device=DEVICE)
    for _ in range(n_steps):
        u = pi_u(x)
        d = pi_d(x) if (pi_d is not None and N_D > 0) else torch.zeros((x.shape[0], 0), device=DEVICE)
        total_cost = total_cost + running_cost_torch(x, u, d) * DT
        k1 = dynamics_torch(x, u, d)
        k2 = dynamics_torch(x + 0.5 * DT * k1, u, d)
        k3 = dynamics_torch(x + 0.5 * DT * k2, u, d)
        k4 = dynamics_torch(x + DT * k3, u, d)
        x = x + (DT / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return torch.mean(total_cost + terminal_cost_torch(x))


def train_self_play() -> None:
    t0 = time.perf_counter()
    pi_u = TanhPolicyNet(N_X, N_U, U_BOUND).to(DEVICE)
    pi_d = TanhPolicyNet(N_X, N_D, D_BOUND).to(DEVICE) if N_D > 0 else None
    opt_u = torch.optim.Adam(pi_u.parameters(), lr=LR)
    opt_d = torch.optim.Adam(pi_d.parameters(), lr=LR) if pi_d is not None else None
    loss_history: list[float] = []

    for _ in range(SELF_PLAY_ROUNDS):
        # 阶段 A：固定干扰策略 d，优化控制策略 u 极小化期望代价 J
        for _ in range(STEPS_PER_ROUND):
            x_init = torch.tensor(X0, dtype=torch.float32, device=DEVICE).unsqueeze(0).repeat(BATCH_EPISODES, 1)
            x_init = x_init + 0.25 * torch.randn_like(x_init)
            opt_u.zero_grad()
            j_val = _rollout_cost_torch(pi_u, pi_d, x_init)
            j_val.backward()
            torch.nn.utils.clip_grad_norm_(pi_u.parameters(), 2.0)
            opt_u.step()
        loss_history.append(float(j_val.item()))

        # 阶段 B：固定控制策略 u，优化干扰策略 d 极大化期望代价 J（交替最佳响应）
        if pi_d is not None and opt_d is not None:
            for _ in range(STEPS_PER_ROUND):
                x_init = torch.tensor(X0, dtype=torch.float32, device=DEVICE).unsqueeze(0).repeat(BATCH_EPISODES, 1)
                x_init = x_init + 0.25 * torch.randn_like(x_init)
                opt_d.zero_grad()
                j_val = _rollout_cost_torch(pi_u, pi_d, x_init)
                (-j_val).backward()
                torch.nn.utils.clip_grad_norm_(pi_d.parameters(), 2.0)
                opt_d.step()
            loss_history.append(float(j_val.item()))

    # 使用 Gymnasium 环境验证标准闭环 rollout 并收集轨迹
    env = ContinuousControlGameEnv()
    obs, _ = env.reset(seed=42)
    xs, us, ds = [obs.astype(float)], [], []
    j_total = 0.0
    for _ in range(env.n_steps):
        xt = torch.tensor(obs[None, :], dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            u_act = pi_u(xt)[0].cpu().numpy()
            d_act = pi_d(xt)[0].cpu().numpy() if pi_d is not None else np.zeros(0, dtype=float)
        obs, _rew, done, _, info = env.step(np.concatenate([u_act, d_act]))
        us.append(u_act.astype(float))
        ds.append(d_act.astype(float))
        xs.append(obs.astype(float))
        j_total += float(info["cost"])
        if done:
            break

    us.append(us[-1])
    ds.append(ds[-1])
    t_grid = np.linspace(0.0, T_FINAL, len(xs))
    np.savez(
        ARTIFACTS_DIR / "solution_artifact.npz",
        t=t_grid, x=np.asarray(xs), u=np.asarray(us), d=np.asarray(ds), J_total=np.array(j_total),
    )

    # 导出纯 NumPy 双策略权重
    def _dump_net(net: TanhPolicyNet, prefix: str) -> dict[str, np.ndarray]:
        lins = [m for m in net.net if isinstance(m, nn.Linear)]
        out = {f"{prefix}_W{i}": l.weight.detach().cpu().numpy() for i, l in enumerate(lins)}
        out.update({f"{prefix}_b{i}": l.bias.detach().cpu().numpy() for i, l in enumerate(lins)})
        return out

    w_all = _dump_net(pi_u, "u")
    w_all["u_bound"] = np.array(U_BOUND)
    w_all["n_d"] = np.array(N_D)
    if pi_d is not None:
        w_all.update(_dump_net(pi_d, "d"))
        w_all["d_bound"] = np.array(D_BOUND)
    np.savez(ARTIFACTS_DIR / "rl_weights.npz", **w_all)

    policy_code = '''"""自动导出的纯 NumPy 强化学习 / Self-Play 双人博弈闭环策略接口。"""
from pathlib import Path
import numpy as np

_W = np.load(Path(__file__).resolve().parent / "rl_weights.npz")
_N_D = int(_W["n_d"])


def _fwd(x_vec: np.ndarray, prefix: str, bound: float) -> np.ndarray:
    h = np.tanh(_W[f"{prefix}_W0"] @ x_vec + _W[f"{prefix}_b0"])
    h = np.tanh(_W[f"{prefix}_W1"] @ h + _W[f"{prefix}_b1"])
    return bound * np.tanh(_W[f"{prefix}_W2"] @ h + _W[f"{prefix}_b2"])


def eval_policy(x, t):
    xv = np.asarray(x, dtype=float).reshape(-1)
    u = _fwd(xv, "u", float(_W["u_bound"]))
    d = _fwd(xv, "d", float(_W["d_bound"])) if _N_D > 0 else np.zeros(0, dtype=float)
    return u.reshape(-1), d.reshape(-1)
'''
    (ARTIFACTS_DIR / "policy_eval.py").write_text(policy_code, encoding="utf-8")

    metrics = {
        "solver_name": "rl_self_play",
        "device": str(DEVICE),
        "wall_time_sec": round(time.perf_counter() - t0, 4),
        "J_total": j_total,
        "loss_history": loss_history,
        "solver_status": "converged" if np.isfinite(j_total) else "diverged",
        "hyperparams": {"SELF_PLAY_ROUNDS": SELF_PLAY_ROUNDS, "STEPS_PER_ROUND": STEPS_PER_ROUND, "DT": DT},
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[rl_self_play] device={DEVICE} | J_total={j_total:.6f} | time={metrics['wall_time_sec']}s")


if __name__ == "__main__":
    train_self_play()
