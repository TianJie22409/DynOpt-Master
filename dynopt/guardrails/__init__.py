"""DynOpt-Master 科学护栏统一出口（Tool 算力/写保护护栏 + Output E6 防幻觉护栏）。

说明：
    原基于正则匹配的 InputGuardrail（欠定问题强行拦截）因对自由探索、上下文续聊
    及多模态读图场景防御过强已移除，相关“非阻断式温和澄清”方案已移入 README 待做清单。
"""

from dynopt.guardrails.output_guard import (
    OutputAuditVerdict,
    audit_report_numerical_fidelity,
    numerical_fidelity_output_guardrail,
)
from dynopt.guardrails.tool_guard import (
    ToolBudgetLimits,
    ToolBudgetVerdict,
    check_sandbox_tool_budget,
    compute_budget_tool_guardrail,
)

__all__ = [
    "ToolBudgetLimits",
    "ToolBudgetVerdict",
    "check_sandbox_tool_budget",
    "compute_budget_tool_guardrail",
    "OutputAuditVerdict",
    "audit_report_numerical_fidelity",
    "numerical_fidelity_output_guardrail",
]
