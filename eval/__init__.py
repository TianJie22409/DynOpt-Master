"""DynOpt-Master 多模型评测、错误归因与能力雷达报告包（第 15 关）。"""

from eval.error_attribution import (
    ALL_ERROR_CATEGORIES,
    ALL_LEVELS,
    ModelEvalSummary,
    TaskEvalRecord,
    aggregate_eval_records,
    summarize_ablation_gains,
)
from eval.generate_report import generate_capability_report
from eval.run_benchmark import run_offline_simulation

__all__ = [
    "ALL_ERROR_CATEGORIES",
    "ALL_LEVELS",
    "TaskEvalRecord",
    "ModelEvalSummary",
    "aggregate_eval_records",
    "summarize_ablation_gains",
    "run_offline_simulation",
    "generate_capability_report",
]
