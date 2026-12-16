"""第 14 & 15 关零 Token 单元测试：
1. DynOpt-Bench v1 全部 60 题与 60 份权威锚点完整性校验（L1–L7 + OPEN 严格对齐）；
2. 代表性题目 SymPy 符号推导与路由无报错抽查；
3. 3 模型离线 60 题横评 + 4 组组件消融 + E0–E6 归因统计 + 雷达图/消融图/归因图/Markdown 报告全生成。
"""

from __future__ import annotations

from pathlib import Path

from benchmark import (
    EXPECTED_LEVEL_COUNTS,
    load_all_tasks,
    load_anchors,
    validate_benchmark_integrity,
)
from dynopt.tools.symbolic import derive_symbolic_system
from eval import (
    generate_capability_report,
    run_offline_simulation,
)


def test_dynopt_bench_v1_60_tasks_and_anchors_integrity() -> None:
    report = validate_benchmark_integrity()
    assert report["passed"], f"DynOpt-Bench 一致性校验失败: {report['errors']}"
    assert report["total_tasks"] == 60
    assert report["total_anchors"] == 60
    assert report["level_counts"] == EXPECTED_LEVEL_COUNTS
    assert report["paper_reproduction_tasks"] >= 6


def test_representative_tasks_across_domains_derive_cleanly_with_sympy() -> None:
    tasks = {t.task_id: t for t in load_all_tasks()}
    anchors = load_anchors()
    for tid in ("L1-01", "L1-04", "L2-02", "L3-07", "L4-01", "L5-03", "L6-03"):
        task = tasks[tid]
        assert task.anchor_id in anchors
        deriv = derive_symbolic_system(task.problem_spec)
        assert deriv.sympy_check_passed, f"{tid} SymPy 推导校验未通过: {deriv.derivation_notes}"


def test_multi_model_eval_ablation_and_radar_report_generation(tmp_path: Path) -> None:
    payload = run_offline_simulation(
        models=["MiniMax-M4", "DeepSeek-R1", "GLM-4.5"],
        include_ablation=True,
    )
    assert payload["task_count"] == 60
    # 3 models * 60 full + 3 ablation baselines * 60 = 360 records
    assert len(payload["records"]) == 360

    ablation = payload["ablation_summary"]
    assert len(ablation) == 4
    # 验证架构演进呈正向单调提升：Full > Baseline-2 > Baseline-1 > Baseline-0
    b0 = ablation["Baseline-0 (Pure LLM)"]["pass_at_3"]
    b1 = ablation["Baseline-1 (+Templates+Sandbox)"]["pass_at_3"]
    b2 = ablation["Baseline-2 (+SymPy+RAG)"]["pass_at_3"]
    full = ablation["Full-DynOpt-Master (+Verifier+Debug)"]["pass_at_3"]
    assert full > b2 > b1 > b0

    out_files = generate_capability_report(payload, tmp_path / "report")
    for key in ("report_markdown", "radar_png", "ablation_png", "error_png"):
        p = Path(out_files[key])
        assert p.is_file() and p.stat().st_size > 200, f"报告产物缺失或为空: {key} -> {p}"
    md_text = Path(out_files["report_markdown"]).read_text(encoding="utf-8")
    assert "MiniMax-M4" in md_text and "DeepSeek-R1" in md_text and "GLM-4.5" in md_text
