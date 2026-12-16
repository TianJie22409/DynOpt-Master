"""出版级动力系统与控制科研曲线绘图工具（状态轨迹图 / 脉冲控制图 / 控制轨迹图 / 综合多面板控制图）。

设计定位：
    - 面向 `Illustrator`（绘图专员）与 `Analyst`（实验分析专员），补齐控制理论、脉冲最优控制、
      航天轨道制导、微分博弈与混合动力系统论文中最核心的三类科学曲线图：
      1. `state_trajectory`（状态轨迹图）：支持多通道状态演化、脉冲跳变断点（空心圈 x(tau^-) -> 实心点 x(tau^+)）、
         参考轨迹、误差置信带、状态安全界阴影、局部放大子图与 2D 相图；
      2. `impulse_control`（脉冲控制图）：支持离散脉冲时刻 tau_k 的 Dirac-delta 垂线脉冲序列、多轴通道、
         零和/非合作博弈双玩家脉冲对照、幅值界限、脉冲值标注、累计脉冲燃料消耗阶梯图，以及与状态跳变共享时间轴的双联图；
      3. `control_trajectory`（控制轨迹图）：支持连续控制、零阶保持/MPC 阶梯控制、Bang-Bang 切换竖线标注、
         执行器饱和界限阴影带、对抗干扰 d(t) 虚线对照、多基线算法对比与累计控制能量积分图；
      4. `combined_control`（综合多面板控制出版图）：自动按 (a)(b)(c) 学术子图排版输出 300 DPI PNG + 矢量 PDF。
    - 多源零门槛读数：自动读取当前 `RunState` 的 `solution_artifact.npz`，也支持本机任意 `.npz` / `.csv` / `.json` / `.mat`
      仿真数据文件或内联 `data_json` 数据，且全自动导出 PNG + 矢量 PDF 供 `PaperWriter` 无损插入 LaTeX。
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Literal, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from agents import RunContextWrapper, function_tool
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

from dynopt.config import get_settings
from dynopt.tools.local_files import resolve_local_readable_path
from dynopt.tools.nature_figure import NATURE_FIGURE_DEFAULT_COLORS

ControlPlotType = Literal[
    "state_trajectory",
    "impulse_control",
    "control_trajectory",
    "combined_control",
]
JournalPlotStyle = Literal["ieee", "elsevier", "nature", "springer"]
ControlCurveMode = Literal["continuous", "step", "bang_bang"]
PanelLayoutMode = Literal["auto", "overlay", "stacked"]

CONTROL_PLOT_CATALOG: list[dict[str, Any]] = [
    {
        "plot_type": "state_trajectory",
        "zh_name": "状态轨迹图",
        "description": "多通道状态演化 x_i(t)，支持参考曲线、置信带、安全边界阴影、脉冲跳变空心/实心断点、局部放大子图与 2D 相图。",
        "expected_keys": ["t", "x", "x_ref (可选)", "x_std (可选)", "x_min/x_max (可选)", "impulse_times (可选)"],
    },
    {
        "plot_type": "impulse_control",
        "zh_name": "脉冲控制图",
        "description": "离散脉冲时刻 tau_k 的垂线脉冲幅值 Delta u_k，支持多通道/双玩家脉冲博弈对照、累计脉冲消耗与燃料预算线、以及上下对齐的状态跳变双联图。",
        "expected_keys": [
            "impulse_times / tau",
            "impulse_values / delta_u",
            "player2_impulse_times/values (可选)",
            "impulse_min/impulse_max (可选)",
            "budget_limit (可选)",
            "t & x (可选，自动绘制对齐状态跳变面板)",
        ],
    },
    {
        "plot_type": "control_trajectory",
        "zh_name": "控制轨迹图",
        "description": "连续控制、MPC/采样阶梯控制（ZOH）与 Bang-Bang 切换控制 u_i(t)，支持执行器饱和阴影带、切换时刻竖线、干扰输入 d(t) 与累计控制能量图。",
        "expected_keys": [
            "t",
            "u",
            "d (可选干扰)",
            "u_min/u_max (可选饱和界)",
            "switching_times (可选切换点)",
            "baselines (可选对比曲线)",
        ],
    },
    {
        "plot_type": "combined_control",
        "zh_name": "综合多面板控制出版图",
        "description": "按期刊 (a)(b)(c) 标准自动组合状态轨迹、控制轨迹、脉冲控制序列（或相图/累计控制代价），同步导出 300 DPI PNG 与矢量 PDF。",
        "expected_keys": ["t", "x", "u (可选)", "impulse_times & impulse_values (可选)", "d (可选)"],
    },
]

_JOURNAL_PRESETS: dict[str, dict[str, Any]] = {
    "ieee": {
        "palette": ["#004488", "#BB5566", "#228833", "#AA3377", "#EE7733", "#66CCEE"],
        "font_family": ["DejaVu Serif", "Times New Roman", "SimHei", "Microsoft YaHei", "DejaVu Sans"],
        "mathtext_fontset": "stix",
        "tick_direction": "in",
        "hide_top_right": False,
        "grid_alpha": 0.28,
        "grid_ls": "--",
        "dpi": 300,
    },
    "elsevier": {
        "palette": ["#1B4F72", "#C0392B", "#1E8449", "#7D3C98", "#D68910", "#148F77"],
        "font_family": ["DejaVu Sans", "Arial", "SimHei", "Microsoft YaHei"],
        "mathtext_fontset": "stixsans",
        "tick_direction": "in",
        "hide_top_right": False,
        "grid_alpha": 0.25,
        "grid_ls": ":",
        "dpi": 300,
    },
    "nature": {
        "palette": list(NATURE_FIGURE_DEFAULT_COLORS),
        "font_family": ["Arial", "Helvetica", "DejaVu Sans", "Microsoft YaHei"],
        "mathtext_fontset": "dejavusans",
        "tick_direction": "out",
        "hide_top_right": True,
        "grid_alpha": 0.16,
        "grid_ls": "-",
        "dpi": 300,
    },
    "springer": {
        "palette": ["#005B96", "#D9534F", "#2E8B57", "#8E44AD", "#E67E22", "#34495E"],
        "font_family": ["DejaVu Serif", "Times New Roman", "Microsoft YaHei", "DejaVu Sans"],
        "mathtext_fontset": "stix",
        "tick_direction": "in",
        "hide_top_right": False,
        "grid_alpha": 0.26,
        "grid_ls": "--",
        "dpi": 300,
    },
}

_ACTIVE_CONTROL_PLOTS_ROOT: Optional[Path] = None


def set_default_control_plots_root(path: Optional[Path | str]) -> None:
    """设置控制绘图输出根目录（供零 Token 单元测试隔离，避免污染真实 runs/ 或 data/）。"""
    global _ACTIVE_CONTROL_PLOTS_ROOT
    _ACTIVE_CONTROL_PLOTS_ROOT = Path(path).resolve() if path is not None else None


def _resolve_control_plot_dir(run_id: Optional[str]) -> Path:
    from dynopt.tools.workspace import get_external_workspace_root

    ext_ws = get_external_workspace_root()
    if _ACTIVE_CONTROL_PLOTS_ROOT is not None:
        out = _ACTIVE_CONTROL_PLOTS_ROOT / (Path(run_id).name if run_id else "standalone")
    elif ext_ws is not None:
        out = ext_ws / "figures"
    elif run_id:
        out = get_settings().resolved_runs_dir / Path(run_id).name / "diagrams"
    else:
        out = get_settings().resolved_data_dir / "diagrams"
    out.mkdir(parents=True, exist_ok=True)
    return out.resolve()


def _to_1d(arr: Any) -> Optional[np.ndarray]:
    if arr is None:
        return None
    try:
        a = np.asarray(arr, dtype=float)
    except Exception:
        return None
    if a.size == 0:
        return None
    return a.reshape(-1)


def _to_2d_aligned(arr: Any, n_rows: int) -> Optional[np.ndarray]:
    if arr is None:
        return None
    try:
        a = np.asarray(arr, dtype=float)
    except Exception:
        return None
    if a.size == 0:
        return None
    if a.ndim == 1:
        if n_rows > 0 and a.size == n_rows:
            return a.reshape(-1, 1)
        return a.reshape(-1, 1)
    if a.ndim == 2:
        if n_rows > 0 and a.shape[0] != n_rows and a.shape[1] == n_rows:
            return a.T
        return a
    return a.reshape(a.shape[0], -1)


def _normalize_bound(val: Any) -> Optional[list[float]]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return [float(val)]
    if isinstance(val, (list, tuple, np.ndarray)):
        out = [float(v) for v in np.asarray(val, dtype=float).reshape(-1)]
        return out if out else None
    return None


def _load_data_from_file(path: Path) -> dict[str, Any]:
    """从 `.npz` / `.json` / `.csv` / `.mat` 加载控制仿真轨迹与脉冲数据。"""
    suf = path.suffix.lower()
    if suf == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    if suf == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("JSON 数据顶层必须为字典对象。")
        return loaded
    if suf == ".mat":
        from scipy.io import loadmat

        raw = loadmat(str(path), squeeze_me=True)
        return {k: v for k, v in raw.items() if not k.startswith("__")}
    if suf == ".csv":
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if not rows or not reader.fieldnames:
            raise ValueError("CSV 文件为空或缺少表头。")
        cols: dict[str, list[float]] = {name.strip(): [] for name in reader.fieldnames if name}
        for r in rows:
            for k in list(cols.keys()):
                raw_v = (r.get(k) or "").strip()
                if raw_v == "":
                    cols[k].append(float("nan"))
                else:
                    try:
                        cols[k].append(float(raw_v))
                    except ValueError:
                        cols[k].append(float("nan"))
        out: dict[str, Any] = {}
        lower_map = {k.lower(): k for k in cols}
        # 自动识别时间列、状态列、控制列、干扰列与脉冲列
        t_key = next((lower_map[c] for c in ("t", "time", "time_s", "time_sec") if c in lower_map), None)
        if t_key:
            out["t"] = np.asarray(cols[t_key], dtype=float)
        tau_key = next(
            (lower_map[c] for c in ("tau", "impulse_time", "impulse_times", "t_imp", "t_k") if c in lower_map),
            None,
        )
        if tau_key:
            tau_arr = np.asarray(cols[tau_key], dtype=float)
            valid = ~np.isnan(tau_arr)
            out["impulse_times"] = tau_arr[valid]
        x_cols = sorted([k for k in cols if re.fullmatch(r"x\d*|state\d*", k.lower())])
        if x_cols:
            out["x"] = np.column_stack([np.asarray(cols[k], dtype=float) for k in x_cols])
            out["state_labels"] = [f"${k}$" if "_" not in k else k for k in x_cols]
        u_cols = sorted([k for k in cols if re.fullmatch(r"u\d*|ctrl\d*|control\d*", k.lower())])
        if u_cols:
            out["u"] = np.column_stack([np.asarray(cols[k], dtype=float) for k in u_cols])
            out["control_labels"] = [f"${k}$" if "_" not in k else k for k in u_cols]
        d_cols = sorted([k for k in cols if re.fullmatch(r"d\d*|dist\d*|disturbance\d*", k.lower())])
        if d_cols:
            out["d"] = np.column_stack([np.asarray(cols[k], dtype=float) for k in d_cols])
        imp_cols = sorted(
            [
                k
                for k in cols
                if re.fullmatch(r"(?:delta_?u|du|dv|delta_?v|impulse|imp|xi)\d*", k.lower())
            ]
        )
        if imp_cols:
            mat = np.column_stack([np.asarray(cols[k], dtype=float) for k in imp_cols])
            if tau_key:
                valid = ~np.isnan(np.asarray(cols[tau_key], dtype=float))
                mat = mat[valid]
            out["impulse_values"] = mat
            out["impulse_labels"] = imp_cols
        # 若 CSV 仅有自定义命名列且未命中前缀，将除第一列外的数值列作为状态轨迹
        if "x" not in out and "u" not in out and "impulse_values" not in out and len(cols) >= 2:
            keys_ordered = list(cols.keys())
            out.setdefault("t", np.asarray(cols[keys_ordered[0]], dtype=float))
            out["x"] = np.column_stack([np.asarray(cols[k], dtype=float) for k in keys_ordered[1:]])
            out["state_labels"] = keys_ordered[1:]
        return out
    raise ValueError(f"不支持的控制数据文件格式：{suf}（仅支持 .npz / .csv / .json / .mat）")


def _extract_canonical_series(raw: dict[str, Any]) -> dict[str, Any]:
    """将各种常见字段别名统一归一化为标准绘图字典。"""
    t = _to_1d(raw.get("t") if raw.get("t") is not None else raw.get("time"))
    x_raw = raw.get("x") if raw.get("x") is not None else raw.get("states")
    u_raw = raw.get("u") if raw.get("u") is not None else raw.get("controls")
    d_raw = raw.get("d") if raw.get("d") is not None else raw.get("disturbance")

    n_t = int(t.size) if t is not None else 0
    x = _to_2d_aligned(x_raw, n_t)
    u = _to_2d_aligned(u_raw, n_t)
    d = _to_2d_aligned(d_raw, n_t)
    x_ref = _to_2d_aligned(raw.get("x_ref") if raw.get("x_ref") is not None else raw.get("reference"), n_t)
    x_std = _to_2d_aligned(raw.get("x_std"), n_t)

    if t is None:
        if x is not None:
            t = np.arange(x.shape[0], dtype=float)
        elif u is not None:
            t = np.arange(u.shape[0], dtype=float)

    imp_t = _to_1d(
        raw.get("impulse_times")
        if raw.get("impulse_times") is not None
        else (raw.get("tau") if raw.get("tau") is not None else raw.get("t_imp"))
    )
    imp_v_raw = (
        raw.get("impulse_values")
        if raw.get("impulse_values") is not None
        else (
            raw.get("delta_u")
            if raw.get("delta_u") is not None
            else (raw.get("delta_v") if raw.get("delta_v") is not None else raw.get("impulses"))
        )
    )
    n_imp = int(imp_t.size) if imp_t is not None else 0
    imp_v = _to_2d_aligned(imp_v_raw, n_imp)
    if imp_t is None and imp_v is not None:
        imp_t = np.arange(1, imp_v.shape[0] + 1, dtype=float)

    p2_imp_t = _to_1d(
        raw.get("player2_impulse_times")
        if raw.get("player2_impulse_times") is not None
        else raw.get("eta_times")
    )
    p2_imp_v = _to_2d_aligned(
        raw.get("player2_impulse_values")
        if raw.get("player2_impulse_values") is not None
        else raw.get("eta_values"),
        int(p2_imp_t.size) if p2_imp_t is not None else 0,
    )

    sw_t = _to_1d(raw.get("switching_times"))

    return {
        "t": t,
        "x": x,
        "u": u,
        "d": d,
        "x_ref": x_ref,
        "x_std": x_std,
        "x_min": _normalize_bound(raw.get("x_min")),
        "x_max": _normalize_bound(raw.get("x_max")),
        "u_min": _normalize_bound(raw.get("u_min")),
        "u_max": _normalize_bound(raw.get("u_max")),
        "impulse_times": imp_t,
        "impulse_values": imp_v,
        "player2_impulse_times": p2_imp_t,
        "player2_impulse_values": p2_imp_v,
        "impulse_min": _normalize_bound(raw.get("impulse_min")),
        "impulse_max": _normalize_bound(raw.get("impulse_max")),
        "budget_limit": float(raw["budget_limit"]) if raw.get("budget_limit") is not None else None,
        "switching_times": sw_t,
        "baselines": raw.get("baselines") if isinstance(raw.get("baselines"), list) else [],
        "state_labels": raw.get("state_labels") if isinstance(raw.get("state_labels"), list) else None,
        "control_labels": raw.get("control_labels") if isinstance(raw.get("control_labels"), list) else None,
        "impulse_labels": raw.get("impulse_labels") if isinstance(raw.get("impulse_labels"), list) else None,
        "disturbance_labels": raw.get("disturbance_labels") if isinstance(raw.get("disturbance_labels"), list) else None,
    }


def _apply_journal_rcparams(style: str) -> dict[str, Any]:
    preset = _JOURNAL_PRESETS.get(style, _JOURNAL_PRESETS["nature"])
    is_nature = style == "nature" or style not in _JOURNAL_PRESETS
    plt.rcParams.update(
        {
            "font.family": "sans-serif" if style in ("nature", "elsevier") or style not in _JOURNAL_PRESETS else "serif",
            "font.sans-serif": preset["font_family"],
            "font.serif": preset["font_family"],
            "mathtext.fontset": preset["mathtext_fontset"],
            "axes.unicode_minus": False,
            # Nature-Figure 非协商性矢量可编辑文本铁律
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.5 if is_nature else 9.5,
            "axes.titlesize": 9.5 if is_nature else 10.5,
            "axes.labelsize": 8.5 if is_nature else 9.5,
            "legend.fontsize": 7.8 if is_nature else 8.2,
            "legend.frameon": not is_nature,
            "xtick.labelsize": 8.0 if is_nature else 8.5,
            "ytick.labelsize": 8.0 if is_nature else 8.5,
            "xtick.direction": preset["tick_direction"],
            "ytick.direction": preset["tick_direction"],
            "axes.linewidth": 0.8 if is_nature else 0.9,
            "axes.grid": True,
            "grid.alpha": preset["grid_alpha"],
            "grid.linestyle": preset["grid_ls"],
            "axes.spines.top": not preset["hide_top_right"],
            "axes.spines.right": not preset["hide_top_right"],
            "lines.linewidth": 1.75 if is_nature else 1.8,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )
    return preset


def _find_jump_indices(t: np.ndarray, y: np.ndarray, impulse_times: Optional[np.ndarray]) -> list[int]:
    """定位脉冲时刻 tau_k 对应的离散跳变索引 i（即 y[i] 为左极限 x(tau^-), y[i+1] 为右极限 x(tau^+)）。"""
    if impulse_times is None or impulse_times.size == 0 or t.size < 2:
        return []
    t_span = max(float(t[-1] - t[0]), 1e-9)
    y_span = max(float(np.nanmax(y) - np.nanmin(y)), 1e-9)
    jump_idx: list[int] = []
    for tau in impulse_times:
        if tau < float(t[0]) - 1e-9 or tau > float(t[-1]) + 1e-9:
            continue
        # 情况 1：数据显式包含重复时间戳 t[i] == t[i+1] == tau
        dup_matches = np.where((np.abs(t[:-1] - tau) <= 1e-6 * t_span) & (np.abs(t[1:] - t[:-1]) <= 1e-6 * t_span))[0]
        if dup_matches.size > 0:
            idx = int(dup_matches[0])
            if idx not in jump_idx:
                jump_idx.append(idx)
            continue
        # 情况 2：严格递增时间网格中紧邻 tau 且存在明显状态跃变
        pos = int(np.searchsorted(t, tau, side="left"))
        cand_range = range(max(0, pos - 1), min(t.size - 1, pos + 1))
        best_i = None
        best_diff = 0.0
        for ci in cand_range:
            diff = abs(float(y[ci + 1] - y[ci]))
            if diff > best_diff:
                best_diff = diff
                best_i = ci
        if best_i is not None and best_diff >= 0.015 * y_span and best_i not in jump_idx:
            jump_idx.append(best_i)
    return sorted(jump_idx)


def _plot_curve_with_jumps(
    ax: plt.Axes,
    t: np.ndarray,
    y: np.ndarray,
    *,
    color: str,
    label: str,
    impulse_times: Optional[np.ndarray] = None,
    ls: str = "-",
    lw: float = 1.85,
) -> None:
    """绘制支持脉冲跳变断点的状态曲线（不在跳变处画错误斜线，改为左极限空心圈 -> 虚线 -> 右极限实心点）。"""
    jumps = _find_jump_indices(t, y, impulse_times)
    if not jumps:
        ax.plot(t, y, color=color, ls=ls, lw=lw, label=label)
        return

    # 按跳变索引切分连续段并用 NaN 隔开，确保图例只出现一次
    t_seg: list[float] = []
    y_seg: list[float] = []
    jump_set = set(jumps)
    for i in range(t.size):
        t_seg.append(float(t[i]))
        y_seg.append(float(y[i]))
        if i in jump_set:
            t_seg.append(float("nan"))
            y_seg.append(float("nan"))
    ax.plot(t_seg, y_seg, color=color, ls=ls, lw=lw, label=label)

    for idx in jumps:
        t_pre, y_pre = float(t[idx]), float(y[idx])
        t_post, y_post = float(t[idx + 1]), float(y[idx + 1])
        t_mid = 0.5 * (t_pre + t_post)
        ax.plot([t_pre, t_post], [y_pre, y_post], color=color, ls=":", lw=1.25, alpha=0.85, zorder=3)
        ax.scatter(
            [t_pre],
            [y_pre],
            s=28,
            facecolors="white",
            edgecolors=color,
            linewidths=1.3,
            zorder=5,
        )
        ax.scatter(
            [t_post],
            [y_post],
            s=28,
            facecolors=color,
            edgecolors=color,
            linewidths=1.0,
            zorder=5,
        )
        ax.axvline(t_mid, color="#888888", ls="--", lw=0.75, alpha=0.35, zorder=1)


def _draw_bounds(
    ax: plt.Axes,
    ymin: Optional[float],
    ymax: Optional[float],
    *,
    lo_label: str,
    hi_label: str,
) -> None:
    if ymin is not None:
        ax.axhline(ymin, color="#C0392B", ls="--", lw=1.1, alpha=0.75, label=lo_label)
    if ymax is not None:
        ax.axhline(ymax, color="#C0392B", ls="--", lw=1.1, alpha=0.75, label=hi_label)
    if ymin is not None or ymax is not None:
        cur_lo, cur_hi = ax.get_ylim()
        pad = 0.08 * max(cur_hi - cur_lo, 1e-6)
        new_lo = min(cur_lo, (ymin - pad) if ymin is not None else cur_lo)
        new_hi = max(cur_hi, (ymax + pad) if ymax is not None else cur_hi)
        ax.set_ylim(new_lo, new_hi)
        if ymin is not None:
            ax.axhspan(new_lo, ymin, color="#C0392B", alpha=0.06, zorder=0)
        if ymax is not None:
            ax.axhspan(ymax, new_hi, color="#C0392B", alpha=0.06, zorder=0)


def _draw_state_panel(
    ax: plt.Axes,
    data: dict[str, Any],
    *,
    palette: list[str],
    state_labels: list[str],
    title: str,
    time_label: str,
    y_label: str,
    channel_idx: Optional[int] = None,
    zoom_window: Optional[list[float]] = None,
    show_xlabel: bool = True,
) -> None:
    t = data["t"]
    x = data["x"]
    imp_t = data.get("impulse_times")
    x_ref = data.get("x_ref")
    x_std = data.get("x_std")
    x_min = data.get("x_min")
    x_max = data.get("x_max")

    channels = [channel_idx] if channel_idx is not None else list(range(x.shape[1]))
    for j in channels:
        col = palette[j % len(palette)]
        lbl = state_labels[j] if j < len(state_labels) else f"$x_{j + 1}(t)$"
        _plot_curve_with_jumps(ax, t, x[:, j], color=col, label=lbl, impulse_times=imp_t)
        if x_std is not None and j < x_std.shape[1]:
            ax.fill_between(
                t,
                x[:, j] - x_std[:, j],
                x[:, j] + x_std[:, j],
                color=col,
                alpha=0.16,
                linewidth=0,
            )
        if x_ref is not None and j < x_ref.shape[1]:
            ref_lbl = f"{lbl} ref" if len(channels) > 1 else "Reference"
            ax.plot(t, x_ref[:, j], color=col, ls="--", lw=1.3, alpha=0.8, label=ref_lbl)

    # 叠加基线算法对比曲线
    for b_idx, base in enumerate(data.get("baselines") or []):
        if not isinstance(base, dict) or base.get("x") is None:
            continue
        bt = _to_1d(base.get("t")) if base.get("t") is not None else t
        if bt is None:
            continue
        bx = _to_2d_aligned(base.get("x"), int(bt.size))
        if bx is None:
            continue
        b_label = str(base.get("label") or f"Baseline {b_idx + 1}")
        b_ls = str(base.get("ls") or "--")
        for j in channels:
            if j < bx.shape[1]:
                col = palette[j % len(palette)] if len(channels) > 1 else palette[(b_idx + 1) % len(palette)]
                lbl = f"{b_label}" if len(channels) == 1 else f"{state_labels[j]} ({b_label})"
                ax.plot(bt, bx[:, j], color=col, ls=b_ls, lw=1.35, alpha=0.78, label=lbl)

    # 状态安全约束线
    lo_val = None
    hi_val = None
    if x_min is not None:
        lo_val = x_min[channel_idx] if (channel_idx is not None and channel_idx < len(x_min)) else x_min[0]
    if x_max is not None:
        hi_val = x_max[channel_idx] if (channel_idx is not None and channel_idx < len(x_max)) else x_max[0]
    _draw_bounds(ax, lo_val, hi_val, lo_label=r"$x_{\min}$", hi_label=r"$x_{\max}$")

    # 局部放大子图（可选）
    if zoom_window and len(zoom_window) == 2 and zoom_window[1] > zoom_window[0]:
        z0, z1 = float(zoom_window[0]), float(zoom_window[1])
        mask = (t >= z0) & (t <= z1)
        if np.count_nonzero(mask) >= 3:
            axins = inset_axes(ax, width="38%", height="38%", loc="upper right", borderpad=1.0)
            for j in channels:
                col = palette[j % len(palette)]
                _plot_curve_with_jumps(axins, t[mask], x[mask, j], color=col, label="", impulse_times=imp_t, lw=1.4)
            axins.set_xlim(z0, z1)
            axins.tick_params(labelsize=7)
            axins.grid(True, alpha=0.25, ls=":")
            try:
                mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="#666666", lw=0.75, ls="--")
            except Exception:
                pass

    if title:
        ax.set_title(title)
    if show_xlabel:
        ax.set_xlabel(time_label)
    ax.set_ylabel(y_label)
    legend_loc = "lower right" if (zoom_window and len(zoom_window) == 2) else "best"
    ax.legend(frameon=bool(plt.rcParams.get("legend.frameon", False)), facecolor="white", framealpha=0.88, edgecolor="#dddddd", loc=legend_loc)


def _draw_impulse_panel(
    ax: plt.Axes,
    data: dict[str, Any],
    *,
    palette: list[str],
    impulse_labels: list[str],
    title: str,
    time_label: str,
    y_label: str,
    annotate_impulses: bool = True,
    show_xlabel: bool = True,
) -> None:
    tau = data["impulse_times"]
    dv = data["impulse_values"]
    n_ch = dv.shape[1]

    # 时间跨度参考（用于给多通道脉冲轻微错位，避免视觉完全重叠）
    t_arr = data.get("t")
    if t_arr is not None and t_arr.size >= 2:
        t0, t1 = float(t_arr[0]), float(t_arr[-1])
    elif tau.size >= 2:
        span = max(float(tau.max() - tau.min()), 1.0)
        t0, t1 = float(tau.min()) - 0.08 * span, float(tau.max()) + 0.08 * span
    else:
        center = float(tau[0]) if tau.size == 1 else 0.0
        t0, t1 = max(0.0, center - 1.0), center + 1.0
    dt_offset = 0.014 * max(t1 - t0, 1e-6)

    ax.axhline(0.0, color="#333333", lw=0.95, zorder=2)

    for j in range(n_ch):
        col = palette[j % len(palette)]
        lbl = impulse_labels[j] if j < len(impulse_labels) else rf"$\Delta u_{j + 1}(\tau_k)$"
        offset = (j - 0.5 * (n_ch - 1)) * dt_offset if n_ch > 1 else 0.0
        t_pos = tau + offset
        vals = dv[:, j]
        markerline, stemlines, baseline = ax.stem(t_pos, vals, label=lbl, basefmt=" ")
        plt.setp(stemlines, color=col, linewidth=1.9, alpha=0.92)
        plt.setp(markerline, color=col, markersize=5.5, marker="o")
        if baseline is not None:
            plt.setp(baseline, visible=False)

        # 对每个脉冲时刻画淡灰竖线辅助对齐
        if j == 0:
            for tk in tau:
                ax.axvline(float(tk), color="#999999", ls=":", lw=0.75, alpha=0.4, zorder=1)

        if annotate_impulses and tau.size <= 14 and n_ch <= 2:
            for k_i, (tk, vk) in enumerate(zip(t_pos, vals)):
                if abs(float(vk)) < 1e-9:
                    continue
                same_sign_pair = n_ch == 2 and (dv[k_i, 0] * dv[k_i, 1] > 0)
                va = "bottom" if vk >= 0 else "top"
                dy = 5 if vk >= 0 else -6
                if same_sign_pair:
                    ha = "right" if j == 0 else "left"
                    dx = -3 if j == 0 else 3
                else:
                    ha = "center"
                    dx = 0
                ax.annotate(
                    f"{vk:+.2f}",
                    xy=(float(tk), float(vk)),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=7.3,
                    color=col,
                )

    # 双玩家脉冲微分博弈（Player 2 / 对抗方脉冲）
    p2_t = data.get("player2_impulse_times")
    p2_v = data.get("player2_impulse_values")
    if p2_t is not None and p2_v is not None and p2_t.size > 0:
        for j in range(p2_v.shape[1]):
            col2 = "#C0392B" if j == 0 else palette[(j + 3) % len(palette)]
            lbl2 = rf"Player 2 $\eta_{j + 1}$" if p2_v.shape[1] > 1 else r"Adversary impulse $\eta_k$"
            ml, sl, bl = ax.stem(p2_t, p2_v[:, j], label=lbl2, basefmt=" ")
            plt.setp(sl, color=col2, linewidth=1.75, linestyle="--")
            plt.setp(ml, color=col2, markersize=5.8, marker="D")
            if bl is not None:
                plt.setp(bl, visible=False)
            if annotate_impulses and p2_t.size <= 10 and j == 0:
                for tk2, vk2 in zip(p2_t, p2_v[:, j]):
                    if abs(float(vk2)) < 1e-9:
                        continue
                    ax.annotate(
                        f"{vk2:+.2f}",
                        xy=(float(tk2), float(vk2)),
                        xytext=(0, 5 if vk2 >= 0 else -6),
                        textcoords="offset points",
                        ha="center",
                        va="bottom" if vk2 >= 0 else "top",
                        fontsize=7.3,
                        color=col2,
                    )

    imp_min = data.get("impulse_min")
    imp_max = data.get("impulse_max")
    _draw_bounds(
        ax,
        imp_min[0] if imp_min else None,
        imp_max[0] if imp_max else None,
        lo_label=r"$\Delta u_{\min}$",
        hi_label=r"$\Delta u_{\max}$",
    )

    ax.set_xlim(t0, t1)
    if title:
        ax.set_title(title)
    if show_xlabel:
        ax.set_xlabel(time_label)
    ax.set_ylabel(y_label)
    ax.legend(frameon=bool(plt.rcParams.get("legend.frameon", False)), facecolor="white", framealpha=0.88, edgecolor="#dddddd", loc="best")


def _draw_cumulative_impulse_panel(
    ax: plt.Axes,
    data: dict[str, Any],
    *,
    palette: list[str],
    title: str,
    time_label: str,
) -> None:
    tau = data["impulse_times"]
    dv = data["impulse_values"]
    order = np.argsort(tau)
    tau_s = tau[order]
    norms = np.linalg.norm(dv[order], axis=1)

    t_arr = data.get("t")
    t0 = float(t_arr[0]) if (t_arr is not None and t_arr.size >= 1) else min(0.0, float(tau_s[0]))
    t1 = float(t_arr[-1]) if (t_arr is not None and t_arr.size >= 1) else float(tau_s[-1]) * 1.05

    t_step = np.concatenate([[t0], tau_s, [max(t1, float(tau_s[-1]))]])
    c_vals = np.concatenate([[0.0], np.cumsum(norms), [float(np.sum(norms))]])
    ax.step(t_step, c_vals, where="post", color=palette[0], lw=1.9, label=r"Cumulative $\sum_{\tau_k \leq t} \Vert\Delta u_k\Vert_2$")
    ax.fill_between(t_step, 0.0, c_vals, step="post", color=palette[0], alpha=0.10)

    budget = data.get("budget_limit")
    if budget is not None:
        ax.axhline(budget, color="#C0392B", ls="--", lw=1.2, label=rf"Budget limit ({budget:.2f})")

    ax.set_xlim(t0, max(t1, float(tau_s[-1])))
    ax.set_ylim(bottom=0.0)
    if title:
        ax.set_title(title)
    ax.set_xlabel(time_label)
    ax.set_ylabel(r"Cumulative $\Vert\Delta u\Vert_2$")
    ax.legend(frameon=bool(plt.rcParams.get("legend.frameon", False)), facecolor="white", framealpha=0.86, edgecolor="#dddddd", loc="best")


def _draw_control_panel(
    ax: plt.Axes,
    data: dict[str, Any],
    *,
    palette: list[str],
    control_labels: list[str],
    disturbance_labels: list[str],
    control_mode: ControlCurveMode,
    title: str,
    time_label: str,
    y_label: str,
    show_xlabel: bool = True,
) -> None:
    t = data["t"]
    u = data["u"]
    d = data.get("d")
    u_min = data.get("u_min")
    u_max = data.get("u_max")
    sw_t = data.get("switching_times")

    for j in range(u.shape[1]):
        col = palette[(j + 2) % len(palette)] if u.shape[1] <= 3 else palette[j % len(palette)]
        lbl = control_labels[j] if j < len(control_labels) else f"$u_{j + 1}(t)$"
        if control_mode in ("step", "bang_bang"):
            ax.step(t, u[:, j], where="post", color=col, lw=1.9, label=lbl)
        else:
            ax.plot(t, u[:, j], color=col, lw=1.9, label=lbl)

    # Bang-Bang 自动检测或显式标注切换时刻竖线
    detected_sw: list[float] = []
    if sw_t is not None and sw_t.size > 0:
        detected_sw = [float(v) for v in sw_t]
    elif control_mode == "bang_bang" and t.size >= 3:
        sig = np.sign(u[:, 0])
        changes = np.where(sig[1:] * sig[:-1] < 0)[0]
        for ci in changes[:10]:
            detected_sw.append(0.5 * float(t[ci] + t[ci + 1]))
    for idx_s, ts in enumerate(detected_sw):
        ax.axvline(
            ts,
            color="#7F8C8D",
            ls=":",
            lw=1.0,
            alpha=0.75,
            label=r"Switching $t_s$" if idx_s == 0 else None,
        )

    # 对抗干扰输入 d(t)（用于零和微分博弈 / H_inf）
    if d is not None and d.size > 0:
        for j in range(d.shape[1]):
            dlbl = disturbance_labels[j] if j < len(disturbance_labels) else f"$d_{j + 1}(t)$"
            ax.plot(t, d[:, j], color="#8C564B", ls="--", lw=1.55, label=dlbl)

    # 基线算法控制曲线对比
    for b_idx, base in enumerate(data.get("baselines") or []):
        if not isinstance(base, dict) or base.get("u") is None:
            continue
        bt = _to_1d(base.get("t")) if base.get("t") is not None else t
        if bt is None:
            continue
        bu = _to_2d_aligned(base.get("u"), int(bt.size))
        if bu is None:
            continue
        b_label = str(base.get("label") or f"Baseline {b_idx + 1}")
        b_ls = str(base.get("ls") or "--")
        col = palette[(b_idx + 4) % len(palette)]
        if control_mode in ("step", "bang_bang"):
            ax.step(bt, bu[:, 0], where="post", color=col, ls=b_ls, lw=1.35, alpha=0.8, label=b_label)
        else:
            ax.plot(bt, bu[:, 0], color=col, ls=b_ls, lw=1.35, alpha=0.8, label=b_label)

    _draw_bounds(
        ax,
        u_min[0] if u_min else None,
        u_max[0] if u_max else None,
        lo_label=r"$u_{\min}$",
        hi_label=r"$u_{\max}$",
    )

    if title:
        ax.set_title(title)
    if show_xlabel:
        ax.set_xlabel(time_label)
    ax.set_ylabel(y_label)
    ax.legend(frameon=bool(plt.rcParams.get("legend.frameon", False)), facecolor="white", framealpha=0.88, edgecolor="#dddddd", loc="best")


def _draw_phase_panel(
    ax: plt.Axes,
    data: dict[str, Any],
    *,
    palette: list[str],
    state_labels: list[str],
    title: str,
) -> None:
    x = data["x"]
    t = data["t"]
    imp_t = data.get("impulse_times")
    jumps = set(_find_jump_indices(t, x[:, 0], imp_t)) | set(_find_jump_indices(t, x[:, 1], imp_t))
    if jumps:
        px: list[float] = []
        py: list[float] = []
        for i in range(x.shape[0]):
            px.append(float(x[i, 0]))
            py.append(float(x[i, 1]))
            if i in jumps:
                px.append(float("nan"))
                py.append(float("nan"))
        ax.plot(px, py, color=palette[0], lw=1.9, label="Trajectory")
        for idx in sorted(jumps):
            ax.annotate(
                "",
                xy=(float(x[idx + 1, 0]), float(x[idx + 1, 1])),
                xytext=(float(x[idx, 0]), float(x[idx, 1])),
                arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2, ls="--"),
            )
    else:
        ax.plot(x[:, 0], x[:, 1], color=palette[0], lw=1.9, label="Trajectory")

    # 沿轨迹加方向箭头
    if x.shape[0] >= 8:
        arrow_ids = [int(k * (x.shape[0] - 2)) for k in (0.25, 0.55, 0.8)]
        for aid in arrow_ids:
            if aid in jumps:
                continue
            ax.annotate(
                "",
                xy=(float(x[aid + 1, 0]), float(x[aid + 1, 1])),
                xytext=(float(x[aid, 0]), float(x[aid, 1])),
                arrowprops=dict(arrowstyle="->", color=palette[0], lw=1.4),
            )

    ax.scatter([x[0, 0]], [x[0, 1]], color="#228833", s=48, zorder=6, label=r"$x(0)$")
    ax.scatter([x[-1, 0]], [x[-1, 1]], color="#C0392B", s=54, marker="X", zorder=6, label=r"$x(T)$")
    ax.set_title(title)
    ax.set_xlabel(state_labels[0] if len(state_labels) > 0 else r"$x_1$")
    ax.set_ylabel(state_labels[1] if len(state_labels) > 1 else r"$x_2$")
    ax.legend(frameon=bool(plt.rcParams.get("legend.frameon", False)), facecolor="white", framealpha=0.86, edgecolor="#dddddd", loc="best")


def _draw_control_energy_panel(
    ax: plt.Axes,
    data: dict[str, Any],
    *,
    palette: list[str],
    title: str,
    time_label: str,
) -> None:
    t = data["t"]
    u = data["u"]
    u_sq = np.sum(u**2, axis=1)
    dt = np.diff(t)
    trap = 0.5 * (u_sq[:-1] + u_sq[1:]) * dt
    cum_e = np.concatenate([[0.0], np.cumsum(trap)])
    ax.plot(t, cum_e, color=palette[3 % len(palette)], lw=1.9, label=r"$\int_0^t \Vert u(s)\Vert_2^2\,ds$")
    ax.fill_between(t, 0.0, cum_e, color=palette[3 % len(palette)], alpha=0.10)
    ax.set_title(title)
    ax.set_xlabel(time_label)
    ax.set_ylabel("Control Energy")
    ax.legend(frameon=bool(plt.rcParams.get("legend.frameon", False)), facecolor="white", framealpha=0.86, edgecolor="#dddddd", loc="best")


def _audit_saved_figure(png_path: Path, pdf_path: Path) -> dict[str, Any]:
    """确定性图像质量验收：确认 PNG 与矢量 PDF 非空、分辨率达标且画布非纯白空白。"""
    issues: list[str] = []
    if not png_path.is_file() or png_path.stat().st_size < 1024:
        issues.append("PNG 文件缺失或体积异常偏小")
    if not pdf_path.is_file() or pdf_path.stat().st_size < 1024:
        issues.append("矢量 PDF 文件缺失或体积异常偏小")

    width_px, height_px, std_val = 0, 0, 0.0
    if png_path.is_file():
        try:
            img = plt.imread(str(png_path))
            height_px, width_px = int(img.shape[0]), int(img.shape[1])
            std_val = float(np.std(img[..., :3]))
            if width_px < 400 or height_px < 250:
                issues.append(f"PNG 像素尺寸过低 ({width_px}x{height_px})")
            if std_val < 0.005:
                issues.append("检测到图像画布几乎空白，请检查数据范围或 NaN")
        except Exception as exc:
            issues.append(f"PNG 解码校验失败：{exc}")

    return {
        "audit_passed": len(issues) == 0,
        "issues": issues,
        "width_px": width_px,
        "height_px": height_px,
        "pixel_std": round(std_val, 5),
        "png_bytes": png_path.stat().st_size if png_path.is_file() else 0,
        "pdf_bytes": pdf_path.stat().st_size if pdf_path.is_file() else 0,
    }


def render_control_plot(
    plot_type: ControlPlotType,
    *,
    raw_data: dict[str, Any],
    out_dir: Path,
    out_name: str = "",
    title: str = "",
    journal_style: JournalPlotStyle = "nature",
    control_mode: ControlCurveMode = "continuous",
    layout: PanelLayoutMode = "auto",
    state_labels: Optional[list[str]] = None,
    control_labels: Optional[list[str]] = None,
    impulse_labels: Optional[list[str]] = None,
    time_label: str = r"Time $t$",
    include_phase: bool = False,
    show_cumulative: bool = True,
    show_energy: bool = False,
    annotate_impulses: bool = True,
    zoom_window: Optional[list[float]] = None,
    dpi: int = 300,
) -> dict[str, Any]:
    """确定性渲染出版级控制曲线图（同步导出高分 PNG 与矢量 PDF，并执行画布与文件审计）。"""
    data = _extract_canonical_series(raw_data)
    preset = _apply_journal_rcparams(journal_style)
    palette: list[str] = list(preset["palette"])
    safe_dpi = max(200, min(600, int(dpi)))

    s_labels = state_labels or data.get("state_labels") or []
    c_labels = control_labels or data.get("control_labels") or []
    i_labels = impulse_labels or data.get("impulse_labels") or []
    d_labels = data.get("disturbance_labels") or []

    t = data.get("t")
    x = data.get("x")
    u = data.get("u")
    imp_t = data.get("impulse_times")
    imp_v = data.get("impulse_values")

    if plot_type == "state_trajectory":
        if t is None or x is None:
            raise ValueError("绘制状态轨迹图 (state_trajectory) 必须提供 `t` 与 `x` 数据。")
        def _chan_span(col: np.ndarray) -> float:
            finite = col[np.isfinite(col)]
            return float(np.max(finite) - np.min(finite)) if finite.size > 0 else 0.0

        use_stacked = layout == "stacked" or (
            layout == "auto"
            and x.shape[1] >= 2
            and x.shape[1] <= 4
            and (
                max(_chan_span(x[:, j]) for j in range(x.shape[1]))
                / max(min(_chan_span(x[:, j]) for j in range(x.shape[1])), 1e-6)
                > 15.0
            )
        )
        show_phase = include_phase and x.shape[1] >= 2
        if use_stacked and not show_phase:
            n_ch = x.shape[1]
            fig, axes = plt.subplots(n_ch, 1, figsize=(6.8, 2.25 * n_ch + 0.6), sharex=True, dpi=safe_dpi)
            axes_list = [axes] if n_ch == 1 else list(axes)
            for j, ax in enumerate(axes_list):
                lbl = s_labels[j] if j < len(s_labels) else f"$x_{j + 1}(t)$"
                _draw_state_panel(
                    ax,
                    data,
                    palette=palette,
                    state_labels=s_labels,
                    title=f"({chr(97 + j)}) {lbl}",
                    time_label=time_label,
                    y_label=lbl,
                    channel_idx=j,
                    zoom_window=zoom_window if j == 0 else None,
                    show_xlabel=(j == n_ch - 1),
                )
            if title:
                fig.suptitle(title, y=1.01, fontsize=11, fontweight="semibold")
        elif show_phase:
            fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), dpi=safe_dpi)
            _draw_state_panel(
                axes[0],
                data,
                palette=palette,
                state_labels=s_labels,
                title="(a) State Trajectories",
                time_label=time_label,
                y_label="State",
                zoom_window=zoom_window,
            )
            _draw_phase_panel(axes[1], data, palette=palette, state_labels=s_labels, title="(b) Phase Portrait")
            if title:
                fig.suptitle(title, y=1.02, fontsize=11, fontweight="semibold")
        else:
            fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=safe_dpi)
            _draw_state_panel(
                ax,
                data,
                palette=palette,
                state_labels=s_labels,
                title=title or "State Trajectories",
                time_label=time_label,
                y_label="State",
                zoom_window=zoom_window,
            )

    elif plot_type == "impulse_control":
        if imp_t is None or imp_v is None:
            raise ValueError("绘制脉冲控制图 (impulse_control) 必须提供 `impulse_times` (或 `tau`) 与 `impulse_values` (或 `delta_u`)。")
        has_state = t is not None and x is not None
        panels: list[str] = []
        if has_state:
            panels.append("state")
        panels.append("impulse")
        if show_cumulative:
            panels.append("cumulative")
        n_p = len(panels)
        fig, axes = plt.subplots(n_p, 1, figsize=(6.9, 2.45 * n_p + 0.55), sharex=True, dpi=safe_dpi)
        axes_list = [axes] if n_p == 1 else list(axes)
        for idx_p, kind in enumerate(panels):
            ax = axes_list[idx_p]
            tag = f"({chr(97 + idx_p)}) " if n_p > 1 else ""
            is_last = idx_p == n_p - 1
            if kind == "state":
                _draw_state_panel(
                    ax,
                    data,
                    palette=palette,
                    state_labels=s_labels,
                    title=f"{tag}State Trajectory with Impulsive Jumps",
                    time_label=time_label,
                    y_label="State",
                    zoom_window=zoom_window,
                    show_xlabel=is_last,
                )
            elif kind == "impulse":
                _draw_impulse_panel(
                    ax,
                    data,
                    palette=palette,
                    impulse_labels=i_labels,
                    title=f"{tag}Impulsive Control Sequence",
                    time_label=time_label,
                    y_label=r"Impulse $\Delta u$",
                    annotate_impulses=annotate_impulses,
                    show_xlabel=is_last,
                )
            else:
                _draw_cumulative_impulse_panel(
                    ax,
                    data,
                    palette=palette,
                    title=f"{tag}Cumulative Impulse Effort",
                    time_label=time_label,
                )
        if title:
            fig.suptitle(title, y=1.01, fontsize=11, fontweight="semibold")

    elif plot_type == "control_trajectory":
        if t is None or u is None:
            raise ValueError("绘制控制轨迹图 (control_trajectory) 必须提供 `t` 与 `u` 数据。")
        if show_energy:
            fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.2), sharex=True, dpi=safe_dpi)
            _draw_control_panel(
                axes[0],
                data,
                palette=palette,
                control_labels=c_labels,
                disturbance_labels=d_labels,
                control_mode=control_mode,
                title="(a) Control Input Trajectory",
                time_label=time_label,
                y_label="Control Input",
                show_xlabel=False,
            )
            _draw_control_energy_panel(
                axes[1],
                data,
                palette=palette,
                title="(b) Cumulative Control Energy",
                time_label=time_label,
            )
            if title:
                fig.suptitle(title, y=1.01, fontsize=11, fontweight="semibold")
        else:
            fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=safe_dpi)
            _draw_control_panel(
                ax,
                data,
                palette=palette,
                control_labels=c_labels,
                disturbance_labels=d_labels,
                control_mode=control_mode,
                title=title or "Control Trajectory",
                time_label=time_label,
                y_label="Control Input",
            )

    elif plot_type == "combined_control":
        panels = []
        if t is not None and x is not None:
            panels.append("state")
        if t is not None and u is not None:
            panels.append("control")
        if imp_t is not None and imp_v is not None:
            panels.append("impulse")
            if show_cumulative:
                panels.append("cumulative")
        elif include_phase and x is not None and x.shape[1] >= 2:
            panels.append("phase")
        elif show_energy and t is not None and u is not None:
            panels.append("energy")

        if not panels:
            raise ValueError("综合控制图至少需要提供状态 `x`、控制 `u` 或脉冲 `impulse_times/impulse_values` 中的一组数据。")

        if len(panels) <= 3 and "phase" not in panels:
            fig, axes = plt.subplots(len(panels), 1, figsize=(7.0, 2.45 * len(panels) + 0.55), sharex=True, dpi=safe_dpi)
            axes_list = [axes] if len(panels) == 1 else list(axes)
        else:
            ncols = 2
            nrows = (len(panels) + 1) // 2
            fig, axes_grid = plt.subplots(nrows, ncols, figsize=(7.4, 3.05 * nrows + 0.4), dpi=safe_dpi)
            axes_list = list(np.asarray(axes_grid).reshape(-1))
            for extra_ax in axes_list[len(panels) :]:
                extra_ax.set_visible(False)

        for idx_p, kind in enumerate(panels):
            ax = axes_list[idx_p]
            tag = f"({chr(97 + idx_p)}) "
            is_last = idx_p == len(panels) - 1 or len(panels) > 3 or "phase" in panels
            if kind == "state":
                _draw_state_panel(
                    ax,
                    data,
                    palette=palette,
                    state_labels=s_labels,
                    title=f"{tag}State Trajectories",
                    time_label=time_label,
                    y_label="State",
                    zoom_window=zoom_window,
                    show_xlabel=is_last,
                )
            elif kind == "control":
                _draw_control_panel(
                    ax,
                    data,
                    palette=palette,
                    control_labels=c_labels,
                    disturbance_labels=d_labels,
                    control_mode=control_mode,
                    title=f"{tag}Control Trajectory",
                    time_label=time_label,
                    y_label="Control",
                    show_xlabel=is_last,
                )
            elif kind == "impulse":
                _draw_impulse_panel(
                    ax,
                    data,
                    palette=palette,
                    impulse_labels=i_labels,
                    title=f"{tag}Impulsive Controls",
                    time_label=time_label,
                    y_label=r"$\Delta u$",
                    annotate_impulses=annotate_impulses,
                    show_xlabel=is_last,
                )
            elif kind == "cumulative":
                _draw_cumulative_impulse_panel(
                    ax,
                    data,
                    palette=palette,
                    title=f"{tag}Cumulative Impulse",
                    time_label=time_label,
                )
            elif kind == "phase":
                _draw_phase_panel(
                    ax,
                    data,
                    palette=palette,
                    state_labels=s_labels,
                    title=f"{tag}Phase Portrait",
                )
            elif kind == "energy":
                _draw_control_energy_panel(
                    ax,
                    data,
                    palette=palette,
                    title=f"{tag}Control Energy",
                    time_label=time_label,
                )
        if title:
            fig.suptitle(title, y=1.01, fontsize=11, fontweight="semibold")
    else:
        raise ValueError(f"不支持的绘图类型：{plot_type}")

    if not zoom_window:
        fig.tight_layout()
    else:
        fig.subplots_adjust(wspace=0.28, hspace=0.32)
    safe_stem = re.sub(r"[^0-9A-Za-z_\-]", "_", (out_name or plot_type).strip()) or plot_type
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = (out_dir / f"{safe_stem}.png").resolve()
    pdf_path = (out_dir / f"{safe_stem}.pdf").resolve()
    svg_path = (out_dir / f"{safe_stem}.svg").resolve()
    fig.savefig(png_path, dpi=safe_dpi)
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    plt.close(fig)

    audit = _audit_saved_figure(png_path, pdf_path)
    audit["svg_bytes"] = svg_path.stat().st_size if svg_path.is_file() else 0

    stats: dict[str, Any] = {"journal_style": journal_style, "dpi": safe_dpi}
    if t is not None and t.size >= 2:
        stats["time_span"] = [round(float(t[0]), 6), round(float(t[-1]), 6)]
        stats["num_time_points"] = int(t.size)
    if x is not None:
        stats["state_dim"] = int(x.shape[1])
    if u is not None:
        stats["control_dim"] = int(u.shape[1])
        stats["max_abs_control"] = round(float(np.nanmax(np.abs(u))), 6)
    if imp_t is not None and imp_v is not None:
        stats["impulse_count"] = int(imp_t.size)
        stats["impulse_dim"] = int(imp_v.shape[1])
        stats["total_impulse_l2"] = round(float(np.sum(np.linalg.norm(imp_v, axis=1))), 6)
        stats["total_impulse_l1"] = round(float(np.sum(np.abs(imp_v))), 6)

    return {
        "status": "ok" if audit["audit_passed"] else "warning",
        "plot_type": plot_type,
        "png_path": str(png_path),
        "pdf_path": str(pdf_path),
        "svg_path": str(svg_path),
        "markdown_preview": (
            f"[{png_path.name}]({png_path.as_posix()}) / "
            f"[{pdf_path.name}]({pdf_path.as_posix()}) / "
            f"[{svg_path.name}]({svg_path.as_posix()})"
        ),
        "stats": stats,
        "audit": audit,
    }


@function_tool(strict_mode=False)
def list_control_plot_catalog() -> str:
    """列出绘图专员支持的出版级控制科研曲线图类型、期刊风格预设与数据格式规范（默认采用 Nature-Figure 风格）。"""
    return json.dumps(
        {
            "status": "ok",
            "default_journal_style": "nature",
            "plot_types": CONTROL_PLOT_CATALOG,
            "journal_styles": list(_JOURNAL_PRESETS.keys()),
            "control_modes": ["continuous", "step", "bang_bang"],
            "supported_file_formats": [".npz", ".csv", ".json", ".mat"],
            "note": "默认采用 Nature-Figure 风格，同步导出可编辑 SVG（svg.fonttype=none）、可编辑矢量 PDF（pdf.fonttype=42）与 300 DPI PNG。",
        },
        ensure_ascii=False,
        indent=2,
    )


@function_tool(strict_mode=False)
def plot_control_trajectories(
    ctx: RunContextWrapper[Any],
    plot_type: str = "combined_control",
    out_name: str = "",
    data_path: str = "",
    data_json: str = "",
    title: str = "",
    journal_style: str = "nature",
    control_mode: str = "continuous",
    layout: str = "auto",
    state_labels_json: str = "",
    control_labels_json: str = "",
    impulse_labels_json: str = "",
    time_label: str = r"Time $t$",
    include_phase: bool = False,
    show_cumulative: bool = True,
    show_energy: bool = False,
    annotate_impulses: bool = True,
    zoom_window_json: str = "",
    run_id: str = "",
) -> str:
    """生成顶刊出版级状态轨迹图、脉冲控制图、控制轨迹图或综合多面板控制图（同步输出 300 DPI PNG 与矢量 PDF）。

    数据来源按优先级自动解析：
        1. `data_json`：内联 JSON 字符串（含 `t`, `x`, `u`, `d`, `impulse_times`/`tau`, `impulse_values`/`delta_u`, `x_ref`, `u_min/u_max`, `x_min/x_max`, `budget_limit`, `baselines` 等）；
        2. `data_path`：工作区相对路径或本机绝对路径（支持 `.npz` / `.csv` / `.json` / `.mat`）；
        3. 两者均留空时，自动读取当前共享白板 `RunState.artifacts_dir/solution_artifact.npz`。

    Args:
        plot_type: 图表类型，可选 `state_trajectory`（状态轨迹图）、`impulse_control`（脉冲控制图）、`control_trajectory`（控制轨迹图）、`combined_control`（综合多面板控制图）。
        out_name: 输出文件名前缀（不含扩展名），默认按 plot_type 自动命名。
        data_path: 可选本地或工作区仿真数据文件路径（`.npz` / `.csv` / `.json` / `.mat`）。
        data_json: 可选内联 JSON 数据字符串。
        title: 可选图表总标题。
        journal_style: 期刊视觉预设，可选 `nature`（默认，遵循内置 Nature-Figure 规范）/ `ieee` / `elsevier` / `springer`。
        control_mode: 控制曲线形式，可选 `continuous`（连续）、`step`（零阶保持/MPC 阶梯）、`bang_bang`（切换控制自动标切换竖线）。
        layout: 状态轨迹布局，可选 `auto` / `overlay` / `stacked`。
        state_labels_json: 可选 JSON 字符串列表，如 `["$x_1(t)$", "$x_2(t)$"]`。
        control_labels_json: 可选 JSON 字符串列表，如 `["$u_1(t)$", "$u_2(t)$"]`。
        impulse_labels_json: 可选 JSON 字符串列表，如 `["$\\Delta v_x$", "$\\Delta v_y$"]`。
        time_label: 时间横轴标签（支持 LaTeX，默认 `Time $t$`）。
        include_phase: 是否附带 2D 相图面板（默认 False）。
        show_cumulative: 脉冲控制图是否附带累计脉冲消耗阶梯子图（默认 True）。
        show_energy: 控制轨迹图是否附带累计控制能量积分图（默认 False）。
        annotate_impulses: 脉冲控制图是否在脉冲顶点标注数值（默认 True）。
        zoom_window_json: 可选局部放大时间窗口 JSON，如 `[1.5, 2.0]`。
        run_id: 可选关联运行编号；留空时自动复用 `RunState.run_id`。
    """
    try:
        state = getattr(ctx, "context", None)
        merged_raw: dict[str, Any] = {}

        if data_path.strip():
            resolved_src = resolve_local_readable_path(data_path.strip())
            if not resolved_src.is_file():
                return json.dumps({"status": "error", "message": f"数据文件不存在：{resolved_src}"}, ensure_ascii=False)
            merged_raw.update(_load_data_from_file(resolved_src))
        elif not data_json.strip() and state is not None and getattr(state, "artifacts_dir", None):
            auto_npz = Path(state.artifacts_dir) / "solution_artifact.npz"
            if auto_npz.is_file():
                merged_raw.update(_load_data_from_file(auto_npz))

        if data_json.strip():
            inline_obj = json.loads(data_json)
            if not isinstance(inline_obj, dict):
                return json.dumps({"status": "error", "message": "`data_json` 必须为 JSON 对象。"}, ensure_ascii=False)
            merged_raw.update(inline_obj)

        if not merged_raw:
            return json.dumps(
                {
                    "status": "error",
                    "message": "未提供可用的轨迹/脉冲数据：请传入 `data_path`（.npz/.csv/.json/.mat）、`data_json`，或先运行求解器生成 `solution_artifact.npz`。",
                },
                ensure_ascii=False,
            )

        def _parse_str_list(raw_s: str) -> Optional[list[str]]:
            if not raw_s.strip():
                return None
            val = json.loads(raw_s)
            return [str(v) for v in val] if isinstance(val, list) else None

        zoom_win: Optional[list[float]] = None
        if zoom_window_json.strip():
            zw = json.loads(zoom_window_json)
            if isinstance(zw, list) and len(zw) == 2:
                zoom_win = [float(zw[0]), float(zw[1])]

        effective_run_id = run_id.strip() or (getattr(state, "run_id", None) if state is not None else None)
        out_dir = _resolve_control_plot_dir(effective_run_id)

        p_type = plot_type.strip().lower()
        if p_type not in ("state_trajectory", "impulse_control", "control_trajectory", "combined_control"):
            return json.dumps({"status": "error", "message": f"不支持的 plot_type：{plot_type}"}, ensure_ascii=False)
        j_style = journal_style.strip().lower()
        if j_style not in _JOURNAL_PRESETS:
            j_style = "nature"
        c_mode = control_mode.strip().lower()
        if c_mode not in ("continuous", "step", "bang_bang"):
            c_mode = "continuous"
        l_mode = layout.strip().lower()
        if l_mode not in ("auto", "overlay", "stacked"):
            l_mode = "auto"

        res = render_control_plot(
            p_type,  # type: ignore[arg-type]
            raw_data=merged_raw,
            out_dir=out_dir,
            out_name=out_name.strip() or p_type,
            title=title.strip(),
            journal_style=j_style,  # type: ignore[arg-type]
            control_mode=c_mode,  # type: ignore[arg-type]
            layout=l_mode,  # type: ignore[arg-type]
            state_labels=_parse_str_list(state_labels_json),
            control_labels=_parse_str_list(control_labels_json),
            impulse_labels=_parse_str_list(impulse_labels_json),
            time_label=time_label or r"Time $t$",
            include_phase=bool(include_phase),
            show_cumulative=bool(show_cumulative),
            show_energy=bool(show_energy),
            annotate_impulses=bool(annotate_impulses),
            zoom_window=zoom_win,
        )

        # 自动登记到 RunState，便于侧边栏展示与 PaperWriter 直接收集插图
        if state is not None and res.get("png_path"):
            for attr in ("figure_paths", "diagram_paths"):
                existing = list(getattr(state, attr, []) or [])
                if res["png_path"] not in existing:
                    existing.append(res["png_path"])
                    setattr(state, attr, existing)

        return json.dumps(res, ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps({"status": "error", "message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)
