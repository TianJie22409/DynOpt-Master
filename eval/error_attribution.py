"""结构化错误归因（E0 + E1–E6）、Pass@1/Pass@3 自修复增益与消融汇总统计（第 15 关）。"""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median
from typing import Literal, Optional

from pydantic import BaseModel, Field

ErrorCategory = Literal[
    "E0_RUNTIME_CRASH",
    "E1_FORMULATION",
    "E2_SYMBOLIC",
    "E3_NUMERICAL_BC",
    "E4_SCIML_COLLAPSE",
    "E5_GAME_EQUILIBRIUM",
    "E6_INTERPRETATION_HALLUCINATION",
]

ALL_ERROR_CATEGORIES: tuple[str, ...] = (
    "E0_RUNTIME_CRASH",
    "E1_FORMULATION",
    "E2_SYMBOLIC",
    "E3_NUMERICAL_BC",
    "E4_SCIML_COLLAPSE",
    "E5_GAME_EQUILIBRIUM",
    "E6_INTERPRETATION_HALLUCINATION",
)

ALL_LEVELS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5", "L6", "L7", "OPEN")


class TaskEvalRecord(BaseModel):
    """单道题目在某一模型与某一消融配置下的完整评测落盘记录。"""

    task_id: str
    level: str
    model_name: str
    ablation_group: str = "Full-DynOpt-Master"
    pass_at_1: bool
    pass_at_3: bool
    debug_rounds: int = 0
    error_category: Optional[ErrorCategory] = None
    rel_value_err: Optional[float] = None
    pde_residual_l2: Optional[float] = None
    operator_in_dist_l2: Optional[float] = None
    operator_speedup: Optional[float] = None
    wall_time_sec: float = 0.0
    stage_scores: dict[str, float] = Field(
        default_factory=lambda: {"S1": 1.0, "S2": 1.0, "S3": 1.0, "S4": 1.0, "S5": 1.0}
    )


class ModelEvalSummary(BaseModel):
    """单个（模型 + 消融组）在 60 题全集或子集上的汇总能力画像。"""

    model_name: str
    ablation_group: str
    total_tasks: int
    pass_at_1_rate: float
    pass_at_3_rate: float
    delta_pass_gain: float
    level_pass_at_3: dict[str, float]
    stage_avg_scores: dict[str, float]
    error_counts: dict[str, int]
    median_pde_l2: Optional[float] = None
    avg_operator_speedup: Optional[float] = None
    avg_wall_time_sec: float = 0.0


def aggregate_eval_records(records: list[TaskEvalRecord]) -> list[ModelEvalSummary]:
    """按 (model_name, ablation_group) 聚合 Pass@1、Pass@3、自修复增益、分领域得分与 E0–E6 错误分布。"""
    grouped: dict[tuple[str, str], list[TaskEvalRecord]] = defaultdict(list)
    for rec in records:
        grouped[(rec.model_name, rec.ablation_group)].append(rec)

    summaries: list[ModelEvalSummary] = []
    for (m_name, abl), items in grouped.items():
        n = len(items)
        p1 = sum(1 for r in items if r.pass_at_1) / n
        p3 = sum(1 for r in items if r.pass_at_3) / n

        lv_buckets: dict[str, list[bool]] = defaultdict(list)
        err_counter: Counter[str] = Counter()
        stage_sums: dict[str, list[float]] = defaultdict(list)
        pde_vals: list[float] = []
        speedups: list[float] = []

        for r in items:
            lv_buckets[r.level].append(r.pass_at_3)
            if r.error_category:
                err_counter[r.error_category] += 1
            for sk, sv in r.stage_scores.items():
                stage_sums[sk].append(float(sv))
            if r.pde_residual_l2 is not None:
                pde_vals.append(float(r.pde_residual_l2))
            if r.operator_speedup is not None:
                speedups.append(float(r.operator_speedup))

        lv_rates = {
            lv: round(sum(lv_buckets[lv]) / len(lv_buckets[lv]), 4)
            for lv in ALL_LEVELS
            if lv_buckets.get(lv)
        }
        stage_avgs = {
            sk: round(sum(vals) / len(vals), 4)
            for sk, vals in sorted(stage_sums.items())
            if vals
        }
        err_dict = {ec: int(err_counter.get(ec, 0)) for ec in ALL_ERROR_CATEGORIES}

        summaries.append(
            ModelEvalSummary(
                model_name=m_name,
                ablation_group=abl,
                total_tasks=n,
                pass_at_1_rate=round(p1, 4),
                pass_at_3_rate=round(p3, 4),
                delta_pass_gain=round(p3 - p1, 4),
                level_pass_at_3=lv_rates,
                stage_avg_scores=stage_avgs,
                error_counts=err_dict,
                median_pde_l2=round(float(median(pde_vals)), 6) if pde_vals else None,
                avg_operator_speedup=round(sum(speedups) / len(speedups), 2) if speedups else None,
                avg_wall_time_sec=round(sum(r.wall_time_sec for r in items) / n, 3),
            )
        )
    return summaries


def summarize_ablation_gains(records: list[TaskEvalRecord]) -> dict[str, dict[str, float]]:
    """按 4 组组件消融配置汇总 Pass@1 / Pass@3 / Delta-Pass 增益。"""
    order = (
        "Baseline-0 (Pure LLM)",
        "Baseline-1 (+Templates+Sandbox)",
        "Baseline-2 (+SymPy+RAG)",
        "Full-DynOpt-Master (+Verifier+Debug)",
    )
    by_group: dict[str, list[TaskEvalRecord]] = defaultdict(list)
    for r in records:
        by_group[r.ablation_group].append(r)

    out: dict[str, dict[str, float]] = {}
    for g in list(order) + [k for k in by_group if k not in order]:
        items = by_group.get(g)
        if not items:
            continue
        p1 = sum(1 for r in items if r.pass_at_1) / len(items)
        p3 = sum(1 for r in items if r.pass_at_3) / len(items)
        out[g] = {
            "count": float(len(items)),
            "pass_at_1": round(p1, 4),
            "pass_at_3": round(p3, 4),
            "delta_pass": round(p3 - p1, 4),
        }
    return out
