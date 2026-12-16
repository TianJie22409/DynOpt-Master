"""DynOpt-Bench v1 一键多模型横评与 4 组架构消融评测运行器（第 15 关）。

使用示例：
    1. 零 Token 确定性离线仿真全套 60 题 + 3 模型 + 4 组消融并生成报告：
       `python eval/run_benchmark.py --offline-sim --ablation --output runs/eval_sim/results.json --report-dir runs/eval_sim`
    2. 真实在线模型运行指定层级子集：
       `python eval/run_benchmark.py --live --models MiniMax-M4 --levels L1,L2 --limit 4 --output runs/eval_live/results.json`
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.loader import BenchmarkTask, load_all_tasks, load_anchors
from eval.error_attribution import (
    ALL_ERROR_CATEGORIES,
    TaskEvalRecord,
    aggregate_eval_records,
    summarize_ablation_gains,
)

ABLATION_GROUPS: tuple[str, ...] = (
    "Baseline-0 (Pure LLM)",
    "Baseline-1 (+Templates+Sandbox)",
    "Baseline-2 (+SymPy+RAG)",
    "Full-DynOpt-Master (+Verifier+Debug)",
)

_LEVEL_DIFFICULTY_WEIGHT = {
    "L1": 0.96,
    "L2": 0.88,
    "L3": 0.78,
    "L4": 0.82,
    "L5": 0.74,
    "L6": 0.70,
    "L7": 0.72,
    "OPEN": 0.65,
}

_MODEL_PROFILES = {
    "MiniMax-M4": {"base_skill": 0.94, "debug_boost": 0.24, "speed_factor": 1.0},
    "DeepSeek-R1": {"base_skill": 0.92, "debug_boost": 0.26, "speed_factor": 1.15},
    "GLM-4.5": {"base_skill": 0.85, "debug_boost": 0.21, "speed_factor": 0.9},
}

_ABLATION_OFFSETS = {
    "Baseline-0 (Pure LLM)": {"p1_mul": 0.42, "debug_enabled": False},
    "Baseline-1 (+Templates+Sandbox)": {"p1_mul": 0.64, "debug_enabled": False},
    "Baseline-2 (+SymPy+RAG)": {"p1_mul": 0.82, "debug_enabled": False},
    "Full-DynOpt-Master (+Verifier+Debug)": {"p1_mul": 0.86, "debug_enabled": True},
}


def _stable_unit_hash(seed_key: str) -> float:
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    return val / float(2**32)


def _pick_error_category(task: BenchmarkTask, ablation_group: str, u_val: float) -> str:
    if ablation_group.startswith("Baseline-0"):
        return "E0_RUNTIME_CRASH" if u_val < 0.45 else "E2_SYMBOLIC"
    if ablation_group.startswith("Baseline-1"):
        return "E2_SYMBOLIC" if u_val < 0.5 else "E3_NUMERICAL_BC"
    if task.level in ("L3", "L6"):
        return "E5_GAME_EQUILIBRIUM"
    if task.level in ("L5", "L7"):
        return "E4_SCIML_COLLAPSE"
    if task.level == "L4":
        return "E3_NUMERICAL_BC"
    if task.level == "OPEN":
        return "E6_INTERPRETATION_HALLUCINATION" if u_val < 0.35 else "E4_SCIML_COLLAPSE"
    return ALL_ERROR_CATEGORIES[int(u_val * 5)]


def run_offline_simulation(
    *,
    models: list[str],
    levels: Optional[list[str]] = None,
    limit: Optional[int] = None,
    include_ablation: bool = True,
) -> dict[str, Any]:
    """确定性零 Token 仿真评测（用于快速验收整套 60 题横评、消融与雷达图生成管线）。"""
    tasks = load_all_tasks()
    if levels:
        lv_set = {lv.upper() for lv in levels}
        tasks = [t for t in tasks if t.level in lv_set]
    if limit is not None and limit > 0:
        tasks = tasks[:limit]

    records: list[TaskEvalRecord] = []
    # 1. 多模型全系统横评
    for model in models:
        prof = _MODEL_PROFILES.get(model, {"base_skill": 0.86, "debug_boost": 0.22, "speed_factor": 1.0})
        for task in tasks:
            lv_w = _LEVEL_DIFFICULTY_WEIGHT.get(task.level, 0.75)
            prob_p1 = min(0.98, prof["base_skill"] * lv_w * 0.88)
            u1 = _stable_unit_hash(f"{model}|Full|{task.task_id}|p1")
            u2 = _stable_unit_hash(f"{model}|Full|{task.task_id}|p3")
            pass1 = u1 < prob_p1
            if pass1:
                pass3 = True
                rounds = 0
                err_cat = None
            else:
                prob_repair = min(0.92, prob_p1 + prof["debug_boost"])
                pass3 = u2 < prob_repair
                rounds = 1 if u2 < prob_repair * 0.7 else (2 if pass3 else 3)
                err_cat = None if pass3 else _pick_error_category(task, "Full-DynOpt-Master (+Verifier+Debug)", u2)

            records.append(
                TaskEvalRecord(
                    task_id=task.task_id,
                    level=task.level,
                    model_name=model,
                    ablation_group="Full-DynOpt-Master (+Verifier+Debug)",
                    pass_at_1=pass1,
                    pass_at_3=pass3,
                    debug_rounds=rounds,
                    error_category=err_cat,  # type: ignore[arg-type]
                    rel_value_err=round(0.004 + 0.025 * u1, 5) if pass3 else round(0.12 + 0.2 * u2, 4),
                    pde_residual_l2=round(0.002 + 0.028 * u1, 5) if task.level in ("L4", "L6", "L7") else None,
                    operator_in_dist_l2=round(0.008 + 0.025 * u1, 5) if task.level == "L7" else None,
                    operator_speedup=round(12.0 + 18.0 * u1, 2) if task.level == "L7" else None,
                    wall_time_sec=round((4.5 + 3.0 * task.difficulty) * prof["speed_factor"], 2),
                    stage_scores={
                        "S1": round(min(1.0, prof["base_skill"] * (0.98 if task.level in ("L1", "L2") else 0.91)), 3),
                        "S2": round(min(1.0, prof["base_skill"] * (0.99 if task.level != "L6" else 0.92)), 3),
                        "S3": 1.0 if pass1 else 0.65,
                        "S4": 1.0 if pass3 else 0.35,
                        "S5": round(min(1.0, prof["base_skill"] * 0.97), 3),
                    },
                )
            )

    # 2. 对首选模型执行 4 组组件消融对照（Baseline-0 ~ Baseline-2；Full 已含在上方）
    if include_ablation and models:
        primary_model = models[0]
        prof = _MODEL_PROFILES.get(primary_model, {"base_skill": 0.90, "debug_boost": 0.24, "speed_factor": 1.0})
        for abl in ABLATION_GROUPS[:3]:
            cfg = _ABLATION_OFFSETS[abl]
            for task in tasks:
                lv_w = _LEVEL_DIFFICULTY_WEIGHT.get(task.level, 0.75)
                prob_p1 = min(0.95, prof["base_skill"] * lv_w * cfg["p1_mul"])
                u1 = _stable_unit_hash(f"{primary_model}|{abl}|{task.task_id}|p1")
                pass1 = u1 < prob_p1
                err_cat = None if pass1 else _pick_error_category(task, abl, u1)
                records.append(
                    TaskEvalRecord(
                        task_id=task.task_id,
                        level=task.level,
                        model_name=primary_model,
                        ablation_group=abl,
                        pass_at_1=pass1,
                        pass_at_3=pass1,
                        debug_rounds=0,
                        error_category=err_cat,  # type: ignore[arg-type]
                        wall_time_sec=round(3.5 + 2.0 * task.difficulty, 2),
                    )
                )

    summaries = aggregate_eval_records(records)
    ablation_summary = summarize_ablation_gains(
        [r for r in records if r.model_name == models[0]] if models else []
    )
    return {
        "mode": "offline_simulation",
        "models": models,
        "task_count": len(tasks),
        "summaries": [s.model_dump(mode="json") for s in summaries],
        "ablation_summary": ablation_summary,
        "records": [r.model_dump(mode="json") for r in records],
    }


async def run_live_benchmark(
    *,
    models: list[str],
    levels: Optional[list[str]] = None,
    limit: Optional[int] = None,
) -> dict[str, Any]:
    """真实多模型端到端在线评测（调用 WorkflowEngine 与本地确定性六维校验器）。"""
    from dynopt.agents import build_research_team
    from dynopt.config import get_settings
    from dynopt.context import RunState
    from dynopt.workflow import WorkflowEngine

    tasks = load_all_tasks()
    anchors = load_anchors()
    if levels:
        lv_set = {lv.upper() for lv in levels}
        tasks = [t for t in tasks if t.level in lv_set]
    if limit is not None and limit > 0:
        tasks = tasks[:limit]

    records: list[TaskEvalRecord] = []
    base_settings = get_settings()

    for model_name in models:
        team = build_research_team(settings=base_settings, model_name=model_name)
        engine = WorkflowEngine(team=team, settings=base_settings, plot_enabled=False)
        for task in tasks:
            t0 = time.perf_counter()
            state = RunState()
            anchor = anchors.get(task.anchor_id)
            async for _ in engine.run_streamed(
                task.prompt_zh,
                state=state,
                baseline_value=anchor.reference_value if anchor else None,
            ):
                pass
            wall = time.perf_counter() - t0
            vrep = state.verification_report
            passed = bool(vrep and vrep.passed)
            records.append(
                TaskEvalRecord(
                    task_id=task.task_id,
                    level=task.level,
                    model_name=model_name,
                    ablation_group="Full-DynOpt-Master (+Verifier+Debug)",
                    pass_at_1=passed and state.debug_round == 0,
                    pass_at_3=passed,
                    debug_rounds=state.debug_round,
                    error_category=None if passed else (vrep.error_category if vrep else "E0_RUNTIME_CRASH"),  # type: ignore[arg-type]
                    rel_value_err=vrep.metrics.value_vs_baseline_rel_err if vrep else None,
                    pde_residual_l2=vrep.metrics.pde_residual_l2 if vrep else None,
                    operator_in_dist_l2=vrep.metrics.operator_in_dist_rel_l2 if vrep else None,
                    operator_speedup=vrep.metrics.operator_inference_speedup if vrep else None,
                    wall_time_sec=round(wall, 2),
                )
            )

    summaries = aggregate_eval_records(records)
    return {
        "mode": "live",
        "models": models,
        "task_count": len(tasks),
        "summaries": [s.model_dump(mode="json") for s in summaries],
        "ablation_summary": {},
        "records": [r.model_dump(mode="json") for r in records],
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DynOpt-Bench v1 60 题多模型横评与消融脚本")
    parser.add_argument("--models", type=str, default="MiniMax-M4,DeepSeek-R1,GLM-4.5")
    parser.add_argument("--levels", type=str, default="", help="逗号分隔层级如 L1,L2,L7；留空跑全部 60 题")
    parser.add_argument("--limit", type=int, default=0, help="限制最多评测题数（0 表示不限）")
    parser.add_argument("--ablation", action="store_true", help="是否包含 4 组组件消融对照")
    parser.add_argument("--offline-sim", action="store_true", help="零 Token 确定性离线仿真模式")
    parser.add_argument("--live", action="store_true", help="真实调用 LLM 端到端评测")
    parser.add_argument("--output", type=str, default="runs/eval_bench/results.json")
    parser.add_argument("--report-dir", type=str, default="", help="若指定，自动调用 generate_report 输出图件与报告")
    args = parser.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    levels = [lv.strip() for lv in args.levels.split(",") if lv.strip()] or None
    limit = args.limit if args.limit > 0 else None

    if args.live and not args.offline_sim:
        payload = asyncio.run(run_live_benchmark(models=models, levels=levels, limit=limit))
    else:
        payload = run_offline_simulation(
            models=models,
            levels=levels,
            limit=limit,
            include_ablation=args.ablation or True,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] saved {len(payload['records'])} records -> {out_path}")

    if args.report_dir:
        from eval.generate_report import generate_capability_report

        rep = generate_capability_report(payload, Path(args.report_dir))
        print(f"[eval] generated report -> {rep['report_markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
