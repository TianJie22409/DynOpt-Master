"""极简白盒模板 10：L7 物理信息神经算子（PI-DeepONet 参数族控制 + PI-FNO 1D PDE 跨分辨率泛化，CUDA 加速）。"""

# [FIXED_IMPORTS_AND_IO]
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# [AGENT_EDIT_ZONE]
# 支持两种算子架构：
#   1. ARCH = "pi_deeponet" : 参数化 1D 最优控制值函数算子 (a, q, r) -> V(x, t)（纯物理 HJB 残差 + 硬边界 Ansatz）
#   2. ARCH = "pi_fno"      : 1D 频域傅里叶神经算子 SpectralConv（GRF 初值场 -> 终端受控场，粗网格 N=32 训练 -> 细网格 N=128 零样本跨分辨率迁移）
ARCH = "pi_deeponet"  # "pi_deeponet" 或 "pi_fno"
T_FINAL = 1.0
EPOCHS = 650
BATCH_PARAMS = 64
COLLOC_PER_PARAM = 32
N_UNSEEN_SCENARIOS = 24
N_COARSE = 32
N_FINE = 128
FNO_MODES = 10
LR = 2.5e-3
SEED = 42
# [END_AGENT_EDIT_ZONE]


# [FIXED_SOLVER_DRIVER]
class PIDeepONet(nn.Module):
    """Branch-Trunk 物理信息神经算子：天然内置终端硬边界 Ansatz V(x, T) = 0.5 * x^2。"""

    def __init__(self, branch_in: int = 3, trunk_in: int = 2, latent: int = 48) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(branch_in, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, latent),
        )
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, latent),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, params: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
        # params: (N, 3) -> [a, q, r]; xt: (N, 2) -> [x, t]
        b_out = self.branch(params)
        t_out = self.trunk(xt)
        raw = torch.sum(b_out * t_out, dim=-1, keepdim=True) + self.bias
        x = xt[:, 0:1]
        t = xt[:, 1:2]
        # 硬终端边界 V(x, T) = 0.5 * x^2，彻底杜绝零值塌缩
        return 0.5 * x * x + (T_FINAL - t) * raw


def _solve_1d_riccati_reference(a: float, q: float, r: float, x_eval: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
    """1D 有限时域 LQR 精确 Riccati DRE 基准：V(x, t) = 0.5 * P(t) * x^2，用于严格校验算子未见场景精度。"""
    # -dP/dt = 2*a*P + q - P^2 / r, P(T) = 1.0 => 令 tau = T - t: dP/dtau = 2*a*P + q - P^2 / r
    def dre(_tau: float, p: np.ndarray) -> np.ndarray:
        return 2.0 * a * p + q - (p * p) / r

    sol = solve_ivp(dre, (0.0, T_FINAL), [1.0], t_eval=np.linspace(0.0, T_FINAL, 101), rtol=1e-9, atol=1e-11)
    tau_grid = sol.t
    p_tau = sol.y[0]
    p_at_t = np.interp(T_FINAL - t_eval, tau_grid, p_tau)
    return 0.5 * p_at_t * (x_eval**2)


def run_pi_deeponet() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = PIDeepONet().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=2e-4)

    loss_history: list[float] = []
    # 参数族分布：a in [-1.5, -0.2], q in [0.5, 2.5], r in [0.5, 2.0]
    for _ep in range(EPOCHS):
        opt.zero_grad()
        n_tot = BATCH_PARAMS * COLLOC_PER_PARAM
        a_s = -1.5 + 1.3 * torch.rand((n_tot, 1), device=DEVICE)
        q_s = 0.5 + 2.0 * torch.rand((n_tot, 1), device=DEVICE)
        r_s = 0.5 + 1.5 * torch.rand((n_tot, 1), device=DEVICE)
        params = torch.cat([a_s, q_s, r_s], dim=-1)

        x_s = (-1.5 + 3.0 * torch.rand((n_tot, 1), device=DEVICE)).requires_grad_(True)
        t_s = (T_FINAL * torch.rand((n_tot, 1), device=DEVICE)).requires_grad_(True)
        xt = torch.cat([x_s, t_s], dim=-1)

        v = model(params, xt)
        grads = torch.autograd.grad(v.sum(), [x_s, t_s], create_graph=True)
        v_x, v_t = grads[0], grads[1]
        # HJB 残差：V_t + 0.5*q*x^2 + a*x*V_x - V_x^2 / (2*r) = 0
        res = v_t + 0.5 * q_s * (x_s**2) + a_s * x_s * v_x - (v_x**2) / (2.0 * r_s)
        loss = torch.mean(res**2)
        loss.backward()
        opt.step()
        sched.step()
        loss_history.append(float(loss.item()))

    # 在 24 组独立未见参数场景 + 分布外边缘场景上评估零样本相对 L2 误差与推理加速比
    rng = np.random.default_rng(SEED + 777)
    x_test = np.linspace(-1.4, 1.4, 25)
    t_test = np.linspace(0.0, T_FINAL, 21)
    xx, tt = np.meshgrid(x_test, t_test, indexing="ij")
    x_flat = xx.reshape(-1)
    t_flat = tt.reshape(-1)
    xt_tensor = torch.tensor(np.stack([x_flat, t_flat], axis=-1), dtype=torch.float32, device=DEVICE)

    in_dist_params = np.column_stack(
        [
            rng.uniform(-1.45, -0.25, N_UNSEEN_SCENARIOS),
            rng.uniform(0.55, 2.45, N_UNSEEN_SCENARIOS),
            rng.uniform(0.55, 1.95, N_UNSEEN_SCENARIOS),
        ]
    )
    ood_params = np.array(
        [
            [-1.6, 2.6, 0.45],
            [-0.15, 0.45, 2.1],
            [-1.55, 1.5, 2.05],
            [-0.18, 2.55, 0.5],
        ],
        dtype=float,
    )

    # 计时传统逐场景求解基准
    t_ref0 = time.perf_counter()
    ref_solutions = [_solve_1d_riccati_reference(float(a), float(q), float(r), x_flat, t_flat) for a, q, r in in_dist_params]
    ref_time = max(time.perf_counter() - t_ref0, 1e-6)

    # 计时神经算子批量零样本推理（先做 1 次 GPU 预热消除首次算子编译开销）
    with torch.no_grad():
        p_all = torch.tensor(in_dist_params, dtype=torch.float32, device=DEVICE)
        n_pts = xt_tensor.shape[0]
        p_batch = p_all.unsqueeze(1).expand(-1, n_pts, 3).reshape(-1, 3)
        xt_batch = xt_tensor.unsqueeze(0).expand(N_UNSEEN_SCENARIOS, -1, 2).reshape(-1, 2)
        _ = model(p_batch[:64], xt_batch[:64])
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        v_pred_all = model(p_batch, xt_batch).squeeze(-1).reshape(N_UNSEEN_SCENARIOS, n_pts).cpu().numpy()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        inf_time = max(time.perf_counter() - t_inf0, 1e-6)

        in_errs: list[float] = []
        sample_pred = None
        sample_true = None
        for idx in range(N_UNSEEN_SCENARIOS):
            v_pred = v_pred_all[idx]
            v_true = ref_solutions[idx]
            rel_l2 = float(np.linalg.norm(v_pred - v_true) / (np.linalg.norm(v_true) + 1e-8))
            in_errs.append(rel_l2)
            if idx == 0:
                sample_pred = v_pred.reshape(xx.shape)
                sample_true = v_true.reshape(xx.shape)

        ood_errs: list[float] = []
        for a, q, r in ood_params:
            p_ten = torch.tensor([[a, q, r]], dtype=torch.float32, device=DEVICE).expand(xt_tensor.shape[0], 3)
            v_pred = model(p_ten, xt_tensor).squeeze(-1).cpu().numpy()
            v_true = _solve_1d_riccati_reference(float(a), float(q), float(r), x_flat, t_flat)
            ood_errs.append(float(np.linalg.norm(v_pred - v_true) / (np.linalg.norm(v_true) + 1e-8)))

    mean_in = float(np.mean(in_errs))
    mean_ood = float(np.mean(ood_errs))
    speedup = float(ref_time / inf_time)
    wall = time.perf_counter() - t0

    torch.save(model.state_dict(), ARTIFACTS_DIR / "pi_deeponet.pt")
    np.savez(
        ARTIFACTS_DIR / "solution_artifact.npz",
        operator_arch=np.array(["pi_deeponet"]),
        test_errors_in_dist=np.asarray(in_errs, dtype=float),
        test_errors_ood=np.asarray(ood_errs, dtype=float),
        operator_in_dist_rel_l2=np.array([mean_in], dtype=float),
        operator_ood_rel_l2=np.array([mean_ood], dtype=float),
        operator_inference_speedup=np.array([speedup], dtype=float),
        u_pred_sample=sample_pred,
        u_true_sample=sample_true,
        x_eval=x_test,
        t_eval=t_test,
        pde_residual_l2=np.array([math.sqrt(loss_history[-1])], dtype=float),
        J_total=np.array([float(sample_pred[len(x_test) // 2 + 5, 0])], dtype=float),
        loss_history=np.asarray(loss_history, dtype=float),
    )

    _write_operator_policy_and_metrics(
        arch="pi_deeponet",
        mean_in=mean_in,
        mean_ood=mean_ood,
        speedup=speedup,
        pde_res=math.sqrt(loss_history[-1]),
        wall=wall,
    )


class SpectralConv1d(nn.Module):
    """1D 傅里叶频域卷积层（分辨率无关：可粗网格训练、细网格零样本推理）。"""

    def __init__(self, in_ch: int, out_ch: int, modes: int) -> None:
        super().__init__()
        self.modes = modes
        scale = 1.0 / (in_ch * out_ch)
        self.weights = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, N)
        b, _, n = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        m = min(self.modes, x_ft.shape[-1])
        out_ft = torch.zeros((b, self.weights.shape[1], x_ft.shape[-1]), dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :m] = torch.einsum("bix,iox->box", x_ft[:, :, :m], self.weights[:, :, :m])
        return torch.fft.irfft(out_ft, n=n, dim=-1)


class PIFNO1D(nn.Module):
    """极简 3 层 1D 傅里叶神经算子（映射初始温度场 y0(xi) -> 受控终端状态场 y(xi, T)）。"""

    def __init__(self, width: int = 32, modes: int = 10) -> None:
        super().__init__()
        self.lift = nn.Conv1d(2, width, 1)
        self.s1, self.w1 = SpectralConv1d(width, width, modes), nn.Conv1d(width, width, 1)
        self.s2, self.w2 = SpectralConv1d(width, width, modes), nn.Conv1d(width, width, 1)
        self.s3, self.w3 = SpectralConv1d(width, width, modes), nn.Conv1d(width, width, 1)
        self.proj = nn.Sequential(nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, 1, 1))

    def forward(self, y0: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        # y0: (B, N), xi: (B, N)
        h = self.lift(torch.stack([y0, xi], dim=1))
        h = torch.nn.functional.gelu(self.s1(h) + self.w1(h))
        h = torch.nn.functional.gelu(self.s2(h) + self.w2(h))
        h = torch.nn.functional.gelu(self.s3(h) + self.w3(h))
        return self.proj(h).squeeze(1)


def _sample_grf_profiles(n_samples: int, n_grid: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成周期性高斯随机场 (GRF) 初始温度轮廓族，并用谱方法算精确热扩散-衰减反馈解 y(xi, T)。"""
    rng = np.random.default_rng(seed)
    xi = np.linspace(0.0, 2.0 * math.pi, n_grid, endpoint=False)
    nu = 0.08
    k_gain = 0.35
    k_modes = np.arange(1, 7)
    coeffs_c = rng.normal(0.0, 1.0 / (k_modes**1.5), size=(n_samples, k_modes.size))
    coeffs_s = rng.normal(0.0, 1.0 / (k_modes**1.5), size=(n_samples, k_modes.size))

    y0 = np.zeros((n_samples, n_grid), dtype=float)
    yT = np.zeros((n_samples, n_grid), dtype=float)
    for j, km in enumerate(k_modes):
        decay = math.exp(-(nu * (km**2) + k_gain) * T_FINAL)
        basis_c = np.cos(km * xi)
        basis_s = np.sin(km * xi)
        mode_part = coeffs_c[:, j : j + 1] * basis_c[None, :] + coeffs_s[:, j : j + 1] * basis_s[None, :]
        y0 += mode_part
        yT += decay * mode_part
    return xi, y0, yT


def run_pi_fno() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # 在粗网格 N_COARSE=32 上生成训练集与分布内测试集，在细网格 N_FINE=128 上生成零样本跨分辨率测试集
    xi_c, y0_train, yT_train = _sample_grf_profiles(240, N_COARSE, SEED)
    _, y0_test_c, yT_test_c = _sample_grf_profiles(N_UNSEEN_SCENARIOS, N_COARSE, SEED + 101)
    xi_f, y0_test_f, yT_test_f = _sample_grf_profiles(N_UNSEEN_SCENARIOS, N_FINE, SEED + 202)

    model = PIFNO1D(width=32, modes=FNO_MODES).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-4)

    x_tr = torch.tensor(y0_train, dtype=torch.float32, device=DEVICE)
    y_tr = torch.tensor(yT_train, dtype=torch.float32, device=DEVICE)
    xi_c_ten = torch.tensor(xi_c, dtype=torch.float32, device=DEVICE).unsqueeze(0).expand(x_tr.shape[0], -1)

    loss_history: list[float] = []
    # 数据残差 + 频域物理衰减率一致性损失（PI-FNO）
    freqs = torch.fft.rfftfreq(N_COARSE, d=1.0 / N_COARSE, device=DEVICE)
    decay_exact = torch.exp(-(0.08 * (freqs**2) + 0.35) * T_FINAL)

    for _ep in range(EPOCHS):
        opt.zero_grad()
        pred = model(x_tr, xi_c_ten)
        loss_data = torch.mean((pred - y_tr) ** 2)
        phys_spec = torch.fft.rfft(pred, dim=-1) - decay_exact.unsqueeze(0) * torch.fft.rfft(x_tr, dim=-1)
        loss_phys = torch.mean(phys_spec.real**2 + phys_spec.imag**2) / N_COARSE
        loss = loss_data + 0.5 * loss_phys
        loss.backward()
        opt.step()
        sched.step()
        loss_history.append(float(loss.item()))

    # 计时传统精细网格时间步进基准（对比加速比）
    t_ref0 = time.perf_counter()
    dt_ref = 0.01
    dx_f = 2.0 * math.pi / N_FINE
    for s in range(N_UNSEEN_SCENARIOS):
        u_cur = y0_test_f[s].copy()
        for _ in range(int(T_FINAL / dt_ref)):
            lap = (np.roll(u_cur, -1) - 2.0 * u_cur + np.roll(u_cur, 1)) / (dx_f * dx_f)
            u_cur = u_cur + dt_ref * (0.08 * lap - 0.35 * u_cur)
    ref_time = max(time.perf_counter() - t_ref0, 1e-6)

    with torch.no_grad():
        x_tc = torch.tensor(y0_test_c, dtype=torch.float32, device=DEVICE)
        xi_tc = torch.tensor(xi_c, dtype=torch.float32, device=DEVICE).unsqueeze(0).expand(x_tc.shape[0], -1)
        pred_c = model(x_tc, xi_tc).cpu().numpy()
        in_errs = [
            float(np.linalg.norm(pred_c[i] - yT_test_c[i]) / (np.linalg.norm(yT_test_c[i]) + 1e-8))
            for i in range(N_UNSEEN_SCENARIOS)
        ]

        x_tf = torch.tensor(y0_test_f, dtype=torch.float32, device=DEVICE)
        xi_tf = torch.tensor(xi_f, dtype=torch.float32, device=DEVICE).unsqueeze(0).expand(x_tf.shape[0], -1)
        # 先预热 1 次 cuFFT 内核，避免首次 FFT 计划编译时间干扰稳态推理测速
        _ = model(x_tf[:2], xi_tf[:2])
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        pred_f_ten = model(x_tf, xi_tf)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        inf_time = max(time.perf_counter() - t_inf0, 1e-6)
        pred_f = pred_f_ten.cpu().numpy()
        ood_errs = [
            float(np.linalg.norm(pred_f[i] - yT_test_f[i]) / (np.linalg.norm(yT_test_f[i]) + 1e-8))
            for i in range(N_UNSEEN_SCENARIOS)
        ]

    mean_in = float(np.mean(in_errs))
    mean_ood = float(np.mean(ood_errs))
    speedup = float(ref_time / inf_time)
    wall = time.perf_counter() - t0

    torch.save(model.state_dict(), ARTIFACTS_DIR / "pi_fno_1d.pt")
    np.savez(
        ARTIFACTS_DIR / "solution_artifact.npz",
        operator_arch=np.array(["pi_fno"]),
        test_errors_in_dist=np.asarray(in_errs, dtype=float),
        test_errors_ood=np.asarray(ood_errs, dtype=float),
        operator_in_dist_rel_l2=np.array([mean_in], dtype=float),
        operator_ood_rel_l2=np.array([mean_ood], dtype=float),
        operator_inference_speedup=np.array([speedup], dtype=float),
        u_pred_sample=pred_f[0],
        u_true_sample=yT_test_f[0],
        xi_fine=xi_f,
        pde_residual_l2=np.array([mean_ood], dtype=float),
        J_total=np.array([float(np.mean(pred_f[0] ** 2))], dtype=float),
        loss_history=np.asarray(loss_history, dtype=float),
    )

    _write_operator_policy_and_metrics(
        arch="pi_fno",
        mean_in=mean_in,
        mean_ood=mean_ood,
        speedup=speedup,
        pde_res=mean_ood,
        wall=wall,
    )


def _write_operator_policy_and_metrics(
    *,
    arch: str,
    mean_in: float,
    mean_ood: float,
    speedup: float,
    pde_res: float,
    wall: float,
) -> None:
    policy_code = f'''"""自动导出的神经算子评估占位接口 ({arch})。"""
from __future__ import annotations
import numpy as np

def eval_policy(x, t):
    return np.zeros(1, dtype=float), np.zeros(0, dtype=float)
'''
    (ARTIFACTS_DIR / "policy_eval.py").write_text(policy_code, encoding="utf-8")

    metrics = {
        "solver": "tpl_neural_operator_piol",
        "arch": arch,
        "device": str(DEVICE),
        "solver_status": "converged",
        "n_unseen_scenarios": N_UNSEEN_SCENARIOS,
        "operator_in_dist_rel_l2": round(mean_in, 6),
        "operator_ood_rel_l2": round(mean_ood, 6),
        "operator_inference_speedup": round(speedup, 2),
        "pde_residual_l2": round(pde_res, 6),
        "wall_time_sec": round(wall, 4),
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    if ARCH == "pi_fno":
        run_pi_fno()
    else:
        run_pi_deeponet()
