"""极简白盒模板 6：通用出版级 Matplotlib 科研实验绘图模板（轨迹 / 相图 / 价值曲面 / 收敛曲线）。"""

# [FIXED_IMPORTS_AND_IO]
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# [AGENT_EDIT_ZONE]
PLOT_TITLE_PREFIX = "DynOpt-Master Optimal Control Experiment"
STATE_LABELS = ["x1", "x2", "x3", "x4"]
CONTROL_LABELS = ["u1", "u2"]
DPI = 180
# [END_AGENT_EDIT_ZONE]

# [FIXED_SOLVER_DRIVER]
def render_scientific_figures() -> None:
    t0 = time.perf_counter()
    npz_path = ARTIFACTS_DIR / "solution_artifact.npz"
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    if not npz_path.is_file():
        raise FileNotFoundError(f"未找到标准求解产物 {npz_path}，请先运行求解模板再出图。")

    data = np.load(npz_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    saved_figures: list[str] = []

    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]

    # 图 1：状态轨迹 + 控制/干扰曲线双联图
    if "t" in data and "x" in data and "u" in data:
        t = data["t"]
        x = np.atleast_2d(data["x"])
        if x.shape[0] != t.size:
            x = x.T
        u = np.atleast_2d(data["u"])
        if u.shape[0] != t.size:
            u = u.T

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=DPI)
        for j in range(x.shape[1]):
            lbl = STATE_LABELS[j] if j < len(STATE_LABELS) else f"x{j + 1}"
            axes[0].plot(t, x[:, j], lw=2.0, color=palette[j % len(palette)], label=lbl)
        axes[0].set_title(f"{PLOT_TITLE_PREFIX}: States")
        axes[0].set_xlabel("Time t")
        axes[0].set_ylabel("State")
        axes[0].legend(frameon=False)

        for j in range(u.shape[1]):
            lbl = CONTROL_LABELS[j] if j < len(CONTROL_LABELS) else f"u{j + 1}"
            axes[1].plot(t, u[:, j], lw=2.0, color=palette[(j + 2) % len(palette)], label=lbl)
        if "d" in data and data["d"].size > 0:
            d = np.atleast_2d(data["d"])
            if d.shape[0] != t.size:
                d = d.T
            for j in range(d.shape[1]):
                axes[1].plot(t, d[:, j], lw=1.8, ls="--", color="#8c564b", label=f"d{j + 1}")
        axes[1].set_title(f"{PLOT_TITLE_PREFIX}: Controls")
        axes[1].set_xlabel("Time t")
        axes[1].set_ylabel("Input")
        axes[1].legend(frameon=False)

        fig.tight_layout()
        out1 = ARTIFACTS_DIR / "trajectory_control.png"
        fig.savefig(out1, dpi=DPI)
        plt.close(fig)
        saved_figures.append(str(out1))

        # 图 1B：脉冲控制序列 + 累计脉冲消耗图（若产物含 impulse_times/tau 与 impulse_values/delta_u）
        imp_t_key = "impulse_times" if "impulse_times" in data else ("tau" if "tau" in data else None)
        imp_v_key = "impulse_values" if "impulse_values" in data else ("delta_u" if "delta_u" in data else None)
        if imp_t_key is not None and imp_v_key is not None and data[imp_t_key].size > 0:
            tau = np.asarray(data[imp_t_key], dtype=float).reshape(-1)
            dv = np.atleast_2d(np.asarray(data[imp_v_key], dtype=float))
            if dv.shape[0] != tau.size and dv.shape[1] == tau.size:
                dv = dv.T
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=DPI)
            axes[0].axhline(0.0, color="#333333", lw=0.9)
            for j in range(dv.shape[1]):
                col = palette[j % len(palette)]
                ml, sl, bl = axes[0].stem(tau, dv[:, j], label=f"Delta u{j + 1}", basefmt=" ")
                plt.setp(sl, color=col, linewidth=1.9)
                plt.setp(ml, color=col, markersize=5.5)
                if bl is not None:
                    plt.setp(bl, visible=False)
            axes[0].set_title(f"{PLOT_TITLE_PREFIX}: Impulsive Control Sequence")
            axes[0].set_xlabel("Impulse Time tau_k")
            axes[0].set_ylabel("Impulse Magnitude")
            axes[0].legend(frameon=False)

            order = np.argsort(tau)
            tau_s = tau[order]
            norms = np.linalg.norm(dv[order], axis=1)
            t0_i, t1_i = float(min(t[0], tau_s[0])), float(max(t[-1], tau_s[-1]))
            t_step = np.concatenate([[t0_i], tau_s, [t1_i]])
            c_vals = np.concatenate([[0.0], np.cumsum(norms), [float(np.sum(norms))]])
            axes[1].step(t_step, c_vals, where="post", lw=2.0, color="#1f77b4", label="Cumulative ||Delta u||_2")
            axes[1].set_title(f"{PLOT_TITLE_PREFIX}: Cumulative Impulse Effort")
            axes[1].set_xlabel("Time t")
            axes[1].set_ylabel("Cumulative Impulse")
            axes[1].legend(frameon=False)
            fig.tight_layout()
            out_imp = ARTIFACTS_DIR / "impulse_control.png"
            fig.savefig(out_imp, dpi=DPI)
            plt.close(fig)
            saved_figures.append(str(out_imp))

        # 图 2A：二维相图（若状态维数 >= 2）
        if x.shape[1] >= 2:
            fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=DPI)
            ax.plot(x[:, 0], x[:, 1], lw=2.2, color="#1f77b4", label="Optimal trajectory")
            ax.scatter([x[0, 0]], [x[0, 1]], color="#2ca02c", s=55, zorder=5, label="Start x(0)")
            ax.scatter([x[-1, 0]], [x[-1, 1]], color="#d62728", s=55, marker="x", zorder=5, label="End x(T)")
            ax.set_title(f"{PLOT_TITLE_PREFIX}: Phase Portrait")
            ax.set_xlabel(STATE_LABELS[0])
            ax.set_ylabel(STATE_LABELS[1])
            ax.legend(frameon=False)
            fig.tight_layout()
            out_phase = ARTIFACTS_DIR / "phase_portrait.png"
            fig.savefig(out_phase, dpi=DPI)
            plt.close(fig)
            saved_figures.append(str(out_phase))

    # 图 2B：值函数散点/热力分布（适用于 PINN HJB/HJI 产物）
    if "eval_grid_x" in data and "eval_grid_t" in data and "V_pred" in data:
        gx = data["eval_grid_x"]
        gt = data["eval_grid_t"].reshape(-1)
        vp = data["V_pred"].reshape(-1)
        fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=DPI)
        sc = ax.scatter(gt, gx[:, 0], c=vp, s=10, cmap="viridis")
        fig.colorbar(sc, ax=ax, label="V(x, t)")
        ax.set_title(f"{PLOT_TITLE_PREFIX}: Value Function V(x, t)")
        ax.set_xlabel("Time t")
        ax.set_ylabel(STATE_LABELS[0])
        fig.tight_layout()
        out_v = ARTIFACTS_DIR / "value_function.png"
        fig.savefig(out_v, dpi=DPI)
        plt.close(fig)
        saved_figures.append(str(out_v))

    # 图 3：收敛曲线（优先读 solution_artifact.npz 的 loss_history，回退读 metrics.json）
    loss_hist = data["loss_history"].tolist() if "loss_history" in data else metrics.get("loss_history", [])
    if isinstance(loss_hist, list) and len(loss_hist) >= 2:
        fig, ax = plt.subplots(figsize=(5.8, 3.8), dpi=DPI)
        ax.plot(np.arange(1, len(loss_hist) + 1), loss_hist, lw=2.0, color="#d62728", marker="o", ms=2.5)
        if all(v > 0 for v in loss_hist):
            ax.set_yscale("log")
        ax.set_title(f"{PLOT_TITLE_PREFIX}: Convergence Curve")
        ax.set_xlabel("Iteration / Epoch")
        ax.set_ylabel("Loss / Cost")
        fig.tight_layout()
        out_loss = ARTIFACTS_DIR / "convergence.png"
        fig.savefig(out_loss, dpi=DPI)
        plt.close(fig)
        saved_figures.append(str(out_loss))

    # 图 4：PDE 时空演化热力图 + 终端追踪对比（适用于 L4 PDE 控制模板）
    if "y_field" in data and "xi" in data and "t" in data:
        y_f = np.asarray(data["y_field"], dtype=float)
        xi = np.asarray(data["xi"], dtype=float).reshape(-1)
        t_g = np.asarray(data["t"], dtype=float).reshape(-1)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=DPI)
        im = axes[0].imshow(
            y_f.T,
            origin="lower",
            aspect="auto",
            extent=[float(t_g[0]), float(t_g[-1]), float(xi[0]), float(xi[-1])],
            cmap="inferno",
        )
        fig.colorbar(im, ax=axes[0], label="y(xi, t)")
        axes[0].set_title(f"{PLOT_TITLE_PREFIX}: PDE Spatiotemporal Field")
        axes[0].set_xlabel("Time t")
        axes[0].set_ylabel("Space xi")

        axes[1].plot(xi, y_f[0, :], lw=1.6, ls=":", color="#7f7f7f", label="Initial y(xi, 0)")
        axes[1].plot(xi, y_f[-1, :], lw=2.2, color="#1f77b4", label="Controlled y(xi, T)")
        if "y_target" in data:
            axes[1].plot(xi, np.asarray(data["y_target"], dtype=float), lw=2.0, ls="--", color="#d62728", label="Target y_d(xi)")
        axes[1].set_title(f"{PLOT_TITLE_PREFIX}: Terminal Profile Tracking")
        axes[1].set_xlabel("Space xi")
        axes[1].set_ylabel("State y")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        out_pde = ARTIFACTS_DIR / "pde_spatiotemporal.png"
        fig.savefig(out_pde, dpi=DPI)
        plt.close(fig)
        saved_figures.append(str(out_pde))

    # 图 5：随机控制 Deep BSDE 样本路径带 + 终端鞅匹配散点（适用于 L5 随机控制模板）
    if "sample_y_paths" in data and "t" in data:
        t_g = np.asarray(data["t"], dtype=float).reshape(-1)
        y_paths = np.asarray(data["sample_y_paths"], dtype=float)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=DPI)
        for i in range(min(12, y_paths.shape[0])):
            axes[0].plot(t_g, y_paths[i], lw=1.0, alpha=0.45, color="#1f77b4")
        mean_y = np.mean(y_paths, axis=0)
        std_y = np.std(y_paths, axis=0)
        axes[0].plot(t_g, mean_y, lw=2.3, color="#d62728", label="Mean Y_t")
        axes[0].fill_between(t_g, mean_y - std_y, mean_y + std_y, color="#d62728", alpha=0.18, label="+-1 Std")
        axes[0].set_title(f"{PLOT_TITLE_PREFIX}: Deep BSDE Paths")
        axes[0].set_xlabel("Time t")
        axes[0].set_ylabel("Value Process Y_t")
        axes[0].legend(frameon=False)

        if "Y_T_pred" in data and "Phi_X_T" in data:
            yt = np.asarray(data["Y_T_pred"], dtype=float).reshape(-1)
            pt = np.asarray(data["Phi_X_T"], dtype=float).reshape(-1)
            step = max(1, yt.size // 400)
            axes[1].scatter(pt[::step], yt[::step], s=10, alpha=0.55, color="#2ca02c", label="MC Samples")
            lo, hi = float(min(pt.min(), yt.min())), float(max(pt.max(), yt.max()))
            axes[1].plot([lo, hi], [lo, hi], ls="--", lw=1.6, color="#333333", label="Ideal Y_T = Phi(X_T)")
            axes[1].set_title(f"{PLOT_TITLE_PREFIX}: Terminal Martingale Match")
            axes[1].set_xlabel("Terminal Cost Phi(X_T)")
            axes[1].set_ylabel("Predicted Y_T")
            axes[1].legend(frameon=False)
        fig.tight_layout()
        out_bsde = ARTIFACTS_DIR / "bsde_mc_paths.png"
        fig.savefig(out_bsde, dpi=DPI)
        plt.close(fig)
        saved_figures.append(str(out_bsde))

    # 图 6：MFG 群体密度时空演化热力图 + 多时刻切片（适用于 L6 平均场博弈模板）
    if "m_field" in data and "x_grid" in data and "t" in data:
        m_f = np.asarray(data["m_field"], dtype=float)
        x_g = np.asarray(data["x_grid"], dtype=float).reshape(-1)
        t_g = np.asarray(data["t"], dtype=float).reshape(-1)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=DPI)
        im = axes[0].imshow(
            m_f.T,
            origin="lower",
            aspect="auto",
            extent=[float(t_g[0]), float(t_g[-1]), float(x_g[0]), float(x_g[-1])],
            cmap="magma",
        )
        fig.colorbar(im, ax=axes[0], label="Density m(x, t)")
        axes[0].set_title(f"{PLOT_TITLE_PREFIX}: MFG Density Evolution")
        axes[0].set_xlabel("Time t")
        axes[0].set_ylabel("State x")

        snap_ids = sorted(set([0, m_f.shape[0] // 3, (2 * m_f.shape[0]) // 3, m_f.shape[0] - 1]))
        for idx_k, ti in enumerate(snap_ids):
            axes[1].plot(x_g, m_f[ti], lw=2.0, color=palette[idx_k % len(palette)], label=f"t={t_g[ti]:.2f}")
        axes[1].set_title(f"{PLOT_TITLE_PREFIX}: Density Snapshots")
        axes[1].set_xlabel("State x")
        axes[1].set_ylabel("m(x, t)")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        out_mfg = ARTIFACTS_DIR / "mfg_density_evolution.png"
        fig.savefig(out_mfg, dpi=DPI)
        plt.close(fig)
        saved_figures.append(str(out_mfg))

    # 图 7：神经算子未见场景误差分布 + 样例预测对比（适用于 L7 PI-DeepONet / PI-FNO 模板）
    if "test_errors_in_dist" in data and "u_pred_sample" in data and "u_true_sample" in data:
        in_e = np.asarray(data["test_errors_in_dist"], dtype=float).reshape(-1)
        u_pred = np.asarray(data["u_pred_sample"], dtype=float)
        u_true = np.asarray(data["u_true_sample"], dtype=float)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=DPI)
        axes[0].hist(in_e * 100.0, bins=min(12, max(5, in_e.size // 2)), color="#1f77b4", alpha=0.8, label="In-Dist (%)")
        if "test_errors_ood" in data:
            ood_e = np.asarray(data["test_errors_ood"], dtype=float).reshape(-1)
            axes[0].hist(ood_e * 100.0, bins=min(10, max(4, ood_e.size // 2)), color="#ff7f0e", alpha=0.65, label="OOD / Cross-Res (%)")
        axes[0].set_title(f"{PLOT_TITLE_PREFIX}: Unseen Scenario Rel-L2 (%)")
        axes[0].set_xlabel("Relative L2 Error (%)")
        axes[0].set_ylabel("Scenario Count")
        axes[0].legend(frameon=False)

        if u_pred.ndim == 1:
            axis_x = np.asarray(data["xi_fine"], dtype=float) if "xi_fine" in data else np.arange(u_pred.size)
            axes[1].plot(axis_x, u_true, lw=2.2, color="#2ca02c", label="Ground Truth")
            axes[1].plot(axis_x, u_pred, lw=1.8, ls="--", color="#d62728", label="Neural Operator Pred")
            axes[1].set_xlabel("Fine Grid xi")
            axes[1].set_ylabel("Field Value")
        else:
            axes[1].plot(u_true[:, 0], lw=2.2, color="#2ca02c", label="Reference V(x, 0)")
            axes[1].plot(u_pred[:, 0], lw=1.8, ls="--", color="#d62728", label="Operator V(x, 0)")
            axes[1].set_xlabel("Spatial Index")
            axes[1].set_ylabel("Value Function")
        axes[1].set_title(f"{PLOT_TITLE_PREFIX}: Zero-Shot Sample Comparison")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        out_op = ARTIFACTS_DIR / "operator_generalization.png"
        fig.savefig(out_op, dpi=DPI)
        plt.close(fig)
        saved_figures.append(str(out_op))

    summary = {
        "plotter": "tpl_plot_report",
        "wall_time_sec": round(time.perf_counter() - t0, 4),
        "saved_figures": saved_figures,
    }
    (ARTIFACTS_DIR / "plot_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[tpl_plot_report] generated {len(saved_figures)} figure(s): {saved_figures}")


if __name__ == "__main__":
    render_scientific_figures()
