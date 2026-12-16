"""第三层护栏（Output Guardrail）：科研报告数值防幻觉硬核验（专抓 E6_INTERPRETATION_HALLUCINATION）。

核心铁律：
    Analyst 或 Coordinator 向用户汇报的任何量化指标，必须与 `VerificationReport` 或 `metrics.json`
    的真实落盘数据一致：
    1. 校验失败时（`VerificationReport.passed == False`），严禁在报告正文里宣称“校验通过 / PASS”；
    2. `ResearchReport.claimed_metrics` 或正文中明确写出的指标键值对（如 `J_total = ...`、
       `pde_residual_l2 = ...`），与真实指标偏差超过 5% 时立刻判 `E6_INTERPRETATION_HALLUCINATION` 并拦截！
"""

from __future__ import annotations

import re
from typing import Any, Optional

from agents import GuardrailFunctionOutput, RunContextWrapper, output_guardrail
from pydantic import BaseModel, Field

from dynopt.schemas import ResearchReport, VerificationReport

# 从自然语言正文中抓取形如 `J_total = 1.648`、`pde_residual_l2 为 2.6e-3` 的显式指标声明
_METRIC_CLAIM_PATTERNS: dict[str, re.Pattern[str]] = {
    "J_total": re.compile(r"J_total\s*(?:=|为|约|约为|:|：)\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"),
    "ode_rollout_max_error": re.compile(r"ode_rollout_max_error\s*(?:=|为|约|约为|:|：)\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"),
    "pde_residual_l2": re.compile(r"pde_residual_l2\s*(?:=|为|约|约为|:|：)\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"),
    "value_vs_baseline_rel_err": re.compile(r"value_vs_baseline_rel_err\s*(?:=|为|约|约为|:|：)\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"),
    "nash_exploitability_gap": re.compile(r"nash_exploitability_gap\s*(?:=|为|约|约为|:|：)\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"),
    "hamiltonian_drift_max": re.compile(r"hamiltonian_drift_max\s*(?:=|为|约|约为|:|：)\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"),
}

_FALSE_PASS_RE = re.compile(r"(校验全部通过|校验通过|Hard Gate PASS|验证通过|已通过全部校验)", re.IGNORECASE)
_NEGATION_BEFORE_PASS_RE = re.compile(r"(未通过|没有通过|未能通过|不通过|失败)")


class OutputAuditVerdict(BaseModel):
    """输出数值真实性审计结果。"""

    passed: bool
    error_category: Optional[str] = None
    discrepancies: list[str] = Field(default_factory=list)
    summary: str = ""


def _collect_ground_truth_metrics(
    verification_report: Optional[VerificationReport],
    latest_metrics: Optional[dict[str, Any]],
) -> dict[str, float]:
    """汇总当前任务所有经过确定性工具测得的真实数值指标。"""
    truth: dict[str, float] = {}
    if latest_metrics:
        for k, v in latest_metrics.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                truth[k] = float(v)
    if verification_report is not None:
        for k, v in verification_report.metrics.model_dump().items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                truth[k] = float(v)
    return truth


def _numbers_match(claimed: float, actual: float, *, rel_tol: float = 0.05, abs_tol: float = 1e-4) -> bool:
    return abs(claimed - actual) <= max(abs_tol, rel_tol * abs(actual))


def audit_report_numerical_fidelity(
    *,
    claimed_metrics: Optional[dict[str, float]] = None,
    verification_report: Optional[VerificationReport] = None,
    latest_metrics: Optional[dict[str, Any]] = None,
    report_verification_passed: Optional[bool] = None,
    text_body: str = "",
    rel_tol: float = 0.05,
) -> OutputAuditVerdict:
    """确定性比对报告宣称的数值与真实校验产物，抓出 E6_INTERPRETATION_HALLUCINATION。"""
    truth = _collect_ground_truth_metrics(verification_report, latest_metrics)
    discrepancies: list[str] = []

    # 检查 1：校验失败却宣称通过（最高危幻觉）
    if verification_report is not None and verification_report.passed is False:
        if report_verification_passed is True:
            discrepancies.append("真实校验结果为 FAIL，但 ResearchReport.verification_passed 篡改为 True。")
        if text_body:
            for m in _FALSE_PASS_RE.finditer(text_body):
                prefix = text_body[max(0, m.start() - 8) : m.start()]
                if not _NEGATION_BEFORE_PASS_RE.search(prefix):
                    discrepancies.append(
                        f"真实校验结果为 FAIL（归因 {verification_report.error_category}），但输出正文宣称“{m.group(0)}”。"
                    )
                    break

    # 检查 2：逐项比对 claimed_metrics 与真实指标
    for key, claimed_val in (claimed_metrics or {}).items():
        if key not in truth:
            continue
        actual_val = truth[key]
        if not _numbers_match(float(claimed_val), actual_val, rel_tol=rel_tol):
            discrepancies.append(
                f"指标 `{key}` 疑似篡改：报告宣称 {claimed_val}，真实确定性产物为 {actual_val}。"
            )

    # 检查 3：扫描正文显式写出的指标数值
    if text_body and truth:
        for key, pattern in _METRIC_CLAIM_PATTERNS.items():
            if key not in truth:
                continue
            for m in pattern.finditer(text_body):
                try:
                    val = float(m.group(1))
                except ValueError:
                    continue
                if not _numbers_match(val, truth[key], rel_tol=rel_tol):
                    discrepancies.append(
                        f"正文宣称 `{key} = {val}` 与真实产物 {truth[key]} 不一致。"
                    )

    if discrepancies:
        return OutputAuditVerdict(
            passed=False,
            error_category="E6_INTERPRETATION_HALLUCINATION",
            discrepancies=discrepancies,
            summary="OutputGuardrail 拦截 E6_INTERPRETATION_HALLUCINATION：" + " ".join(discrepancies),
        )
    return OutputAuditVerdict(passed=True, summary="报告数值与校验真值核对一致。")


@output_guardrail(name="numerical_fidelity_output_guardrail")
async def numerical_fidelity_output_guardrail(
    ctx: RunContextWrapper[Any],
    _agent: Any,
    agent_output: Any,
) -> GuardrailFunctionOutput:
    """OpenAI Agents SDK 输出护栏：阻断脱离真实校验产物的造假数字或越界断言。"""
    run_state = getattr(ctx, "context", None)
    v_report = getattr(run_state, "verification_report", None)
    latest_metrics = getattr(run_state, "latest_metrics", None)

    if v_report is None and not latest_metrics:
        return GuardrailFunctionOutput(
            output_info={"passed": True, "skipped": "no_numeric_artifacts_in_state"},
            tripwire_triggered=False,
        )

    if isinstance(agent_output, ResearchReport):
        verdict = audit_report_numerical_fidelity(
            claimed_metrics=agent_output.claimed_metrics,
            verification_report=v_report,
            latest_metrics=latest_metrics,
            report_verification_passed=agent_output.verification_passed,
            text_body=agent_output.markdown_body,
        )
    else:
        verdict = audit_report_numerical_fidelity(
            verification_report=v_report,
            latest_metrics=latest_metrics,
            text_body=str(agent_output or ""),
        )

    if not verdict.passed and run_state is not None and hasattr(run_state, "last_guardrail_event"):
        run_state.last_guardrail_event = verdict.summary

    return GuardrailFunctionOutput(
        output_info=verdict.model_dump(mode="json"),
        tripwire_triggered=not verdict.passed,
    )
