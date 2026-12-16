"""DynOpt-Bench v1 题库加载器与一致性校验器（第 14 关：60 题 + 60 锚点）。

题库层级严格对齐 README 第七节矩阵（共 60 题 = 57 核心题 + 3 开放探索题）：
    - L1 (8 题)   : 基础线性与解析锚点（L1-01 ~ L1-08）
    - L2 (10 题)  : 非线性确定性最优控制（L2-01 ~ L2-10）
    - L3 (8 题)   : 双人零和微分博弈与经典论文复现（L3-01 ~ L3-08）
    - L4 (10 题)  : PDE 边界与分布控制（L4-01 ~ L4-10）
    - L5 (9 题)   : 随机最优控制 BSDE / Stochastic HJB（L5-01 ~ L5-09）
    - L6 (6 题)   : 平均场博弈 MFG（L6-01 ~ L6-06）
    - L7 (6 题)   : 物理信息神经算子 PIOL（PI-DeepONet / PI-FNO / PIOL-MFG / PIOL-DRL，L7-01 ~ L7-06）
    - OPEN (3 题) : 开放科研探索题（OPEN-01 ~ OPEN-03）
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from dynopt.schemas import ProblemSpec
from dynopt.workflow import route_problem

BenchLevel = Literal["L1", "L2", "L3", "L4", "L5", "L6", "L7", "OPEN"]

EXPECTED_LEVEL_COUNTS: dict[str, int] = {
    "L1": 8,
    "L2": 10,
    "L3": 8,
    "L4": 10,
    "L5": 9,
    "L6": 6,
    "L7": 6,
    "OPEN": 3,
}


class BenchmarkTask(BaseModel):
    """单道 DynOpt-Bench 标准化基准题契约。"""

    task_id: str = Field(description="题号，如 L1-01 或 OPEN-01")
    level: BenchLevel = Field(description="难度/领域层级（L1–L7 或 OPEN）")
    domain: str = Field(description="所属学科子域中文标签")
    difficulty: int = Field(ge=1, le=7, description="难度分级 1~7")
    prompt_zh: str = Field(description="面向 Agent 的中文自然语言科研任务描述")
    paper_excerpt_latex: Optional[str] = Field(
        default=None, description="论文复现题附带的经典论文 LaTeX 公式片段"
    )
    expected_paradigm: str = Field(description="建议主求解范式")
    anchor_id: str = Field(description="关联的权威锚点唯一 ID")
    problem_spec: ProblemSpec = Field(description="标准 Gold ProblemSpec 契约")
    tags: list[str] = Field(default_factory=list, description="物理与算法考点标签")


class AnchorRecord(BaseModel):
    """权威验证参考锚点（解析解 / DRE / Cole-Hopf MC / CN-Adjoint / LQ-MFG / 算子基准）。"""

    anchor_id: str
    task_id: str
    anchor_type: Literal[
        "analytic",
        "riccati_dre",
        "collocation_ref",
        "cole_hopf_mc",
        "cn_adjoint_ref",
        "mfg_fp_ref",
        "operator_ref",
        "open_discovery",
    ]
    reference_value: Optional[float] = None
    tolerance_rel: float = Field(default=0.05, gt=0.0)
    verification_dimensions: list[str] = Field(default_factory=list)
    notes: str = ""


def _default_bench_root() -> Path:
    return Path(__file__).resolve().parent


def load_all_tasks(tasks_dir: Optional[Path | str] = None) -> list[BenchmarkTask]:
    """加载 `benchmark/tasks/` 下全部 JSON 题目文件并按层级与题号稳定排序。"""
    t_dir = Path(tasks_dir) if tasks_dir is not None else (_default_bench_root() / "tasks")
    if not t_dir.is_dir():
        raise FileNotFoundError(f"未找到基准题库目录: {t_dir}")

    tasks: list[BenchmarkTask] = []
    for json_file in sorted(t_dir.glob("*.json")):
        raw = json.loads(json_file.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for item in raw:
                tasks.append(BenchmarkTask.model_validate(item))
        elif isinstance(raw, dict):
            if "tasks" in raw and isinstance(raw["tasks"], list):
                for item in raw["tasks"]:
                    tasks.append(BenchmarkTask.model_validate(item))
            else:
                tasks.append(BenchmarkTask.model_validate(raw))

    order_map = {lv: i for i, lv in enumerate(("L1", "L2", "L3", "L4", "L5", "L6", "L7", "OPEN"))}
    tasks.sort(key=lambda t: (order_map.get(t.level, 99), t.task_id))
    return tasks


def load_anchors(anchors_path: Optional[Path | str] = None) -> dict[str, AnchorRecord]:
    """加载 `benchmark/anchors/anchors_v1.json` 权威验证锚点字典（按 anchor_id 索引）。"""
    a_path = (
        Path(anchors_path)
        if anchors_path is not None
        else (_default_bench_root() / "anchors" / "anchors_v1.json")
    )
    if not a_path.is_file():
        raise FileNotFoundError(f"未找到参考锚点文件: {a_path}")

    raw = json.loads(a_path.read_text(encoding="utf-8"))
    records = raw.get("anchors", raw) if isinstance(raw, dict) else raw
    out: dict[str, AnchorRecord] = {}
    for rec in records:
        parsed = AnchorRecord.model_validate(rec)
        out[parsed.anchor_id] = parsed
    return out


def validate_benchmark_integrity(
    *,
    tasks_dir: Optional[Path | str] = None,
    anchors_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """对 DynOpt-Bench v1 全部 60 题与参考锚点执行一致性硬核验。"""
    tasks = load_all_tasks(tasks_dir=tasks_dir)
    anchors = load_anchors(anchors_path=anchors_path)
    errors: list[str] = []

    if len(tasks) != 60:
        errors.append(f"题库总题量应为 60，实际加载 {len(tasks)}。")

    seen_ids: set[str] = set()
    level_counts = Counter()
    paper_repro_count = 0

    for t in tasks:
        if t.task_id in seen_ids:
            errors.append(f"存在重复题号: {t.task_id}")
        seen_ids.add(t.task_id)
        level_counts[t.level] += 1
        if t.paper_excerpt_latex:
            paper_repro_count += 1
        if t.anchor_id not in anchors:
            errors.append(f"题目 {t.task_id} 引用的锚点 {t.anchor_id} 不存在。")
        elif anchors[t.anchor_id].task_id != t.task_id:
            errors.append(
                f"锚点 {t.anchor_id} 绑定的 task_id={anchors[t.anchor_id].task_id} 与题目 {t.task_id} 不一致。"
            )
        # 验证每题的 ProblemSpec 均可被确定性路由引擎路由
        plan = route_problem(t.problem_spec)
        if not plan.template_ids:
            errors.append(f"题目 {t.task_id} 路由未返回白盒模板。")

    for lv, exp_cnt in EXPECTED_LEVEL_COUNTS.items():
        if level_counts.get(lv, 0) != exp_cnt:
            errors.append(f"层级 {lv} 题量应为 {exp_cnt}，实际为 {level_counts.get(lv, 0)}。")

    if paper_repro_count < 6:
        errors.append(f"跨领域经典论文 LaTeX 片段复现题数量偏少（实际 {paper_repro_count}，应 >= 6）。")

    return {
        "passed": len(errors) == 0,
        "total_tasks": len(tasks),
        "total_anchors": len(anchors),
        "level_counts": dict(level_counts),
        "paper_reproduction_tasks": paper_repro_count,
        "errors": errors,
    }
