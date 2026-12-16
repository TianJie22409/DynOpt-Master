"""确定性校验引擎的 `@function_tool(strict_mode=False)` Agent 工具封装。

严格遵守 MiniMax 兼容铁律：
    - `strict_mode=False`，工具名为纯英文 ASCII（`verify_solution_artifacts`）；
    - 支持通过 `set_default_verifier_runs_dir()` 在单元测试中隔离指向临时目录。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from agents import function_tool

from dynopt.config import get_settings
from dynopt.schemas import ProblemSpec, SymbolicDerivation
from dynopt.verifiers.engine import DeterministicVerifier

_ACTIVE_RUNS_DIR: Optional[Path] = None


def set_default_verifier_runs_dir(runs_dir: Optional[Path | str]) -> None:
    """设置或重置校验工具读取沙盒产物时的根路径（用于单元测试隔离）。"""
    global _ACTIVE_RUNS_DIR
    _ACTIVE_RUNS_DIR = Path(runs_dir).resolve() if runs_dir is not None else None


def get_default_verifier_runs_dir() -> Path:
    if _ACTIVE_RUNS_DIR is not None:
        return _ACTIVE_RUNS_DIR
    return get_settings().resolved_runs_dir


@function_tool(strict_mode=False)
def verify_solution_artifacts(
    run_id: str,
    problem_spec_json: str,
    symbolic_derivation_json: Optional[str] = None,
    baseline_value: Optional[float] = None,
) -> str:
    """对沙盒运行目录 `runs/<run_id>/artifacts/` 的求解产物执行确定性多维物理与博弈硬校验。

    校验内容涵盖：符号与维度核验、独立 DOP853 闭环前向积分、控制边界检查、自治 Hamiltonian 守恒漂移、
    独立测试集 HJB/HJI PDE 残差与零值塌缩检测、以及双人零和博弈单边 Best-Response Nash 间隙。

    Args:
        run_id: 沙盒运行 ID（对应 `runs/<run_id>/artifacts/`）。
        problem_spec_json: 符合 ProblemSpec 契约的 JSON 字符串。
        symbolic_derivation_json: 可选，符合 SymbolicDerivation 契约的 JSON 字符串，用于同步做符号一致性校验。
        baseline_value: 可选，已知解析解或高精度经典基准的总代价参考值。

    Returns:
        符合 VerificationReport 契约的 JSON 字符串（包含 passed、failed_checks、metrics、error_category 与修复建议）。
    """
    try:
        clean_run_id = Path(run_id).name
        if clean_run_id != run_id or not clean_run_id:
            return json.dumps(
                {
                    "passed": False,
                    "failed_checks": ["invalid_run_id"],
                    "error_category": "E0_RUNTIME_CRASH",
                    "diagnostic_summary": f"非法 run_id: {run_id}",
                },
                ensure_ascii=False,
            )

        raw_spec = json.loads(problem_spec_json)
        if isinstance(raw_spec, dict):
            raw_spec.setdefault("problem_id", clean_run_id)
            raw_spec.setdefault("title", clean_run_id)
        spec = ProblemSpec.model_validate(raw_spec)
        derivation: Optional[SymbolicDerivation] = None
        if symbolic_derivation_json and symbolic_derivation_json.strip():
            raw_d = json.loads(symbolic_derivation_json)
            if isinstance(raw_d, dict):
                raw_d.setdefault("sympy_check_passed", False)
            derivation = SymbolicDerivation.model_validate(raw_d)

        artifacts_dir = get_default_verifier_runs_dir() / clean_run_id / "artifacts"
        from dynopt.tools.workspace import get_external_workspace_root

        ext_ws = get_external_workspace_root()
        if ext_ws is not None:
            ws_artifacts = ext_ws / ".dynopt_runs" / clean_run_id / "artifacts"
            if ws_artifacts.is_dir():
                artifacts_dir = ws_artifacts
        verifier = DeterministicVerifier()
        report = verifier.verify(
            spec,
            artifacts_dir,
            derivation=derivation,
            baseline_value=baseline_value,
        )
        report_json = json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
        if ext_ws is not None:
            try:
                res_dir = (ext_ws / "results").resolve()
                res_dir.mkdir(parents=True, exist_ok=True)
                (res_dir / f"verification_{clean_run_id}.json").write_text(report_json, encoding="utf-8")
            except OSError:
                pass
        return report_json
    except Exception as exc:
        return json.dumps(
            {
                "passed": False,
                "failed_checks": ["verifier_input_error"],
                "error_category": "E1_FORMULATION",
                "diagnostic_summary": f"校验工具输入参数或运行异常: {type(exc).__name__}: {exc}",
                "actionable_fix_hints": ["检查传入的 ProblemSpec JSON 与 run_id 是否有效。"],
            },
            ensure_ascii=False,
        )
