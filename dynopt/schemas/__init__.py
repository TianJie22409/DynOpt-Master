"""DynOpt-Master 全部 11 个核心 Pydantic 数据契约统一出口。"""

from dynopt.schemas.diagram import DiagramAuditReport, DiagramPlan
from dynopt.schemas.paper import ManuscriptAuditReport, ManuscriptPlan
from dynopt.schemas.problem import (
    BoxConstraint,
    ProblemSpec,
    RoutingPlan,
    SymbolicDerivation,
)
from dynopt.schemas.verification import (
    ResearchReport,
    VerificationMetrics,
    VerificationReport,
)

__all__ = [
    # 1-4: 建模、推导与路由
    "BoxConstraint",
    "ProblemSpec",
    "SymbolicDerivation",
    "RoutingPlan",
    # 5-7: 六维校验与科研报告
    "VerificationMetrics",
    "VerificationReport",
    "ResearchReport",
    # 8-9: 学术框架图
    "DiagramPlan",
    "DiagramAuditReport",
    # 10-11: 科研论文成稿与审计
    "ManuscriptPlan",
    "ManuscriptAuditReport",
]
