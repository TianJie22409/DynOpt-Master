"""多模型 L1–L7 能力雷达图、4 组消融柱状图、E0–E6 错误归因图与《能力边界评测报告》生成器（第 15 关）。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval.error_attribution import ALL_ERROR_CATEGORIES


def _plot_radar_l1_l7(full_summaries: list[dict[str, Any]], out_png: Path) -> None:
    axes_levels = ["L1", "L2", "L3", "L4", "L5", "L6", "L7"]
    n_vars = len(axes_levels)
    angles = np.linspace(0.0, 2.0 * math.pi, n_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(6.4, 5.8), dpi=180)
    ax = fig.add_subplot(111, polar=True)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]

    for idx, s in enumerate(full_summaries):
        lv_map = s.get("level_pass_at_3", {})
        vals = [float(lv_map.get(lv, 0.0)) * 100.0 for lv in axes_levels]
        vals += vals[:1]
        c = colors[idx % len(colors)]
        ax.plot(angles, vals, lw=2.2, color=c, label=s["model_name"])
        ax.fill(angles, vals, color=c, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axes_levels, fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=8)
    ax.set_title("DynOpt-Bench v1 (L1-L7) Multi-Model Capability Radar", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _plot_ablation_bars(ablation_summary: dict[str, dict[str, float]], out_png: Path) -> None:
    if not ablation_summary:
        return
    labels = list(ablation_summary.keys())
    short_labels = [lbl.split(" ")[0] + "\n" + " ".join(lbl.split(" ")[1:]) for lbl in labels]
    p1_vals = [ablation_summary[k]["pass_at_1"] * 100.0 for k in labels]
    p3_vals = [ablation_summary[k]["pass_at_3"] * 100.0 for k in labels]
    x = np.arange(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=180)
    ax.bar(x - w / 2, p1_vals, width=w, color="#4c78a8", label="Pass@1 (No-Debug)")
    ax.bar(x + w / 2, p3_vals, width=w, color="#f58518", label="Pass@3 (With Physics-Debug)")
    for i, (v1, v3) in enumerate(zip(p1_vals, p3_vals)):
        ax.text(i - w / 2, v1 + 1.2, f"{v1:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, v3 + 1.2, f"{v3:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Pass Rate (%)")
    ax.set_title("4-Group Architecture Ablation Study (DynOpt-Bench v1)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _plot_error_attribution(full_summaries: list[dict[str, Any]], out_png: Path) -> None:
    if not full_summaries:
        return
    models = [s["model_name"] for s in full_summaries]
    short_cats = [c.split("_")[0] for c in ALL_ERROR_CATEGORIES]
    colors = ["#7f7f7f", "#8c564b", "#e377c2", "#ff7f0e", "#d62728", "#9467bd", "#17becf"]

    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=180)
    x = np.arange(len(models))
    bottom = np.zeros(len(models), dtype=float)
    for c_idx, cat in enumerate(ALL_ERROR_CATEGORIES):
        vals = np.array([float(s.get("error_counts", {}).get(cat, 0)) for s in full_summaries])
        ax.bar(x, vals, bottom=bottom, label=short_cats[c_idx], color=colors[c_idx % len(colors)], width=0.48)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Failed Tasks Count")
    ax.set_title("Structured Error Attribution (E0 - E6)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def generate_capability_report(payload: dict[str, Any], output_dir: Path | str) -> dict[str, str]:
    """根据评测结果 JSON 生成雷达图、消融图、归因图与中文《能力边界评测报告》。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summaries = payload.get("summaries", [])
    full_summaries = [s for s in summaries if "Full" in s.get("ablation_group", "")] or summaries
    ablation_summary = payload.get("ablation_summary", {})

    radar_png = out / "radar_l1_l7.png"
    ablation_png = out / "ablation_bars.png"
    err_png = out / "error_attribution_e0_e6.png"

    _plot_radar_l1_l7(full_summaries, radar_png)
    _plot_ablation_bars(ablation_summary, ablation_png)
    _plot_error_attribution(full_summaries, err_png)

    lines: list[str] = [
        "# DynOpt-Master 跨领域能力边界评测报告（DynOpt-Bench v1）",
        "",
        f"- 评测模式：{payload.get('mode', 'unknown')}",
        f"- 覆盖题量：{payload.get('task_count', 0)} 题",
        f"- 评测模型：{', '.join(payload.get('models', []))}",
        "",
        "## 一、多模型综合通过率与自修复增益（Pass@1 / Pass@3 / Delta-Pass）",
        "",
        "| 模型 | 评测组 | 题量 | Pass@1 | Pass@3 | 自修复增益 Delta-Pass | 中位 PDE L2 | L7 平均加速比 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in full_summaries:
        med_pde = f"{s['median_pde_l2']:.4f}" if s.get("median_pde_l2") is not None else "-"
        spd = f"{s['avg_operator_speedup']:.1f}x" if s.get("avg_operator_speedup") is not None else "-"
        lines.append(
            f"| {s['model_name']} | {s['ablation_group']} | {s['total_tasks']} | "
            f"{s['pass_at_1_rate']:.1%} | {s['pass_at_3_rate']:.1%} | +{s['delta_pass_gain']:.1%} | {med_pde} | {spd} |"
        )

    lines += [
        "",
        "## 二、七大领域（L1–L7 + OPEN）分项通过率",
        "",
        "| 模型 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | OPEN |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in full_summaries:
        lv = s.get("level_pass_at_3", {})
        row = " | ".join(f"{lv[k]:.0%}" if k in lv else "-" for k in ("L1", "L2", "L3", "L4", "L5", "L6", "L7", "OPEN"))
        lines.append(f"| {s['model_name']} | {row} |")

    if ablation_summary:
        lines += [
            "",
            "## 三、4 组架构组件消融对照",
            "",
            "| 消融配置 | 题量 | Pass@1 | Pass@3 | 自修复增益 |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for grp, stat in ablation_summary.items():
            lines.append(
                f"| {grp} | {int(stat['count'])} | {stat['pass_at_1']:.1%} | {stat['pass_at_3']:.1%} | +{stat['delta_pass']:.1%} |"
            )

    lines += [
        "",
        "## 四、结构化错误归因统计（E0–E6）",
        "",
        "| 模型 | E0 | E1 | E2 | E3 | E4 | E5 | E6 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in full_summaries:
        ec = s.get("error_counts", {})
        row = " | ".join(str(ec.get(k, 0)) for k in ALL_ERROR_CATEGORIES)
        lines.append(f"| {s['model_name']} | {row} |")

    lines += [
        "",
        "## 五、可视化图表产出",
        "",
        f"- L1–L7 能力雷达图：`{radar_png.name}`",
        f"- 4 组组件消融柱状图：`{ablation_png.name}`",
        f"- E0–E6 错误归因分布图：`{err_png.name}`",
        "",
    ]

    md_path = out / "capability_boundary_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "report_markdown": str(md_path),
        "radar_png": str(radar_png),
        "ablation_png": str(ablation_png),
        "error_png": str(err_png),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="根据评测 JSON 生成雷达图与能力边界评测报告")
    parser.add_argument("--input", type=str, required=True, help="eval/run_benchmark.py 输出的 JSON 文件路径")
    parser.add_argument("--output-dir", type=str, required=True, help="图表与 Markdown 报告输出目录")
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out = generate_capability_report(payload, Path(args.output_dir))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
