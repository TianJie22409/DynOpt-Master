"""第二层护栏（Tool Guardrail）：科学计算算力预算与安全边界拦截。

职责：
    在工具真正执行前检查大模型传入的超参和代码：
    1. 拦截超出硬算力上限的训练参数（例如 timeout > 300s、EPOCHS > 20000、N_COLLOC > 100000、SELF_PLAY_ROUNDS > 50）；
    2. 联动 AST 静态安检拦截高危代码；
    3. 触发拦截时返回清晰的中文拒执行消息（`ToolGuardrailFunctionOutput.reject_content`），
       让 Agent 当场缩小超参或修正代码，而不是直接拖死显卡或崩溃。
"""

from __future__ import annotations

import json
import re
from typing import Any

from agents import ToolGuardrailFunctionOutput, ToolInputGuardrailData, tool_input_guardrail
from pydantic import BaseModel, Field

from dynopt.sandbox.ast_guard import audit_python_code

_EPOCHS_RE = re.compile(r"\bEPOCHS\s*=\s*(\d+)")
_COLLOC_RE = re.compile(r"\bN_COLLOC\s*=\s*(\d+)")
_SELF_PLAY_RE = re.compile(r"\bSELF_PLAY_ROUNDS\s*=\s*(\d+)")


class ToolBudgetLimits(BaseModel):
    """单次沙盒求解允许的算力硬上限。"""

    max_timeout_seconds: float = 300.0
    max_epochs: int = 20000
    max_collocation_points: int = 100000
    max_self_play_rounds: int = 50


class ToolBudgetVerdict(BaseModel):
    """工具算力与安全护栏判定结果。"""

    allowed: bool
    violations: list[str] = Field(default_factory=list)
    reason: str = ""


def check_sandbox_tool_budget(
    tool_name: str,
    raw_arguments: str | dict[str, Any],
    *,
    limits: ToolBudgetLimits | None = None,
) -> ToolBudgetVerdict:
    """确定性检查沙盒工具入参是否超出算力硬边界或违反 AST 安全策略。"""
    lim = limits or ToolBudgetLimits()
    if tool_name != "run_in_cuda_sandbox":
        return ToolBudgetVerdict(allowed=True)

    if isinstance(raw_arguments, str):
        try:
            args = json.loads(raw_arguments) if raw_arguments.strip() else {}
        except Exception:
            args = {}
    else:
        args = raw_arguments or {}

    violations: list[str] = []

    timeout = args.get("timeout_seconds")
    if isinstance(timeout, (int, float)):
        if timeout <= 0 or timeout > lim.max_timeout_seconds:
            violations.append(
                f"timeout_seconds={timeout} 超出允许范围 (0, {lim.max_timeout_seconds}] 秒。"
            )

    code = str(args.get("code", ""))
    if code.strip():
        m_ep = _EPOCHS_RE.search(code)
        if m_ep and int(m_ep.group(1)) > lim.max_epochs:
            violations.append(
                f"训练轮次 EPOCHS={m_ep.group(1)} 超过算力护栏硬上限 ({lim.max_epochs})，请调低后重试。"
            )
        m_col = _COLLOC_RE.search(code)
        if m_col and int(m_col.group(1)) > lim.max_collocation_points:
            violations.append(
                f"配点数量 N_COLLOC={m_col.group(1)} 超过算力护栏硬上限 ({lim.max_collocation_points})，请缩小采样规模。"
            )
        m_sp = _SELF_PLAY_RE.search(code)
        if m_sp and int(m_sp.group(1)) > lim.max_self_play_rounds:
            violations.append(
                f"RL 交替轮次 SELF_PLAY_ROUNDS={m_sp.group(1)} 超过硬上限 ({lim.max_self_play_rounds})。"
            )

        ast_res = audit_python_code(code)
        if not ast_res.safe:
            violations.extend(ast_res.violations)

    if violations:
        return ToolBudgetVerdict(
            allowed=False,
            violations=violations,
            reason="ToolGuardrail 拒绝执行：" + " ".join(violations),
        )
    return ToolBudgetVerdict(allowed=True)


@tool_input_guardrail(name="compute_budget_tool_guardrail")
def compute_budget_tool_guardrail(data: ToolInputGuardrailData) -> ToolGuardrailFunctionOutput:
    """OpenAI Agents SDK 工具输入护栏：拦截超限算力超参与不安全代码。"""
    tctx = data.context
    verdict = check_sandbox_tool_budget(tctx.tool_name, tctx.tool_arguments)
    if not verdict.allowed:
        if getattr(tctx, "context", None) is not None and hasattr(tctx.context, "last_guardrail_event"):
            tctx.context.last_guardrail_event = verdict.reason
        return ToolGuardrailFunctionOutput.reject_content(
            json.dumps(
                {
                    "status": "rejected_by_tool_guardrail",
                    "violations": verdict.violations,
                    "message": verdict.reason,
                },
                ensure_ascii=False,
            ),
            output_info=verdict.model_dump(mode="json"),
        )
    return ToolGuardrailFunctionOutput.allow(output_info=verdict.model_dump(mode="json"))
