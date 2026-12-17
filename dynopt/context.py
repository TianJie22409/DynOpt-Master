"""多智能体共享实验白板（RunState 与 RunContextWrapper 辅助层）。

设计原则（大数组不进 LLM 上下文）：
    科研流水线各阶段产出的强类型契约（ProblemSpec / SymbolicDerivation / RoutingPlan /
    VerificationReport / ResearchReport）与沙盒落盘文件指针（run_id / artifacts_dir / figure_paths）
    全部保存在 `RunState` 中，通过 OpenAI Agents SDK 的 `RunContextWrapper[RunState]`
    在 5 位专家与工具之间安全共享，绝不把大数组或冗长历史靠自然语言来回转抄。
"""

from __future__ import annotations

import contextvars
import uuid
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

from dynopt.schemas import (
    DiagramAuditReport,
    DiagramPlan,
    ProblemSpec,
    ResearchReport,
    RoutingPlan,
    SymbolicDerivation,
    VerificationReport,
)


class ResearchRunState(BaseModel):
    """单次科研任务的多智能体共享状态板。"""

    session_id: str = Field(default_factory=lambda: f"sess_{uuid.uuid4().hex[:8]}")
    run_id: Optional[str] = Field(default=None, description="当前最新沙盒运行目录 ID")
    user_prompt: str = Field(default="", description="用户原始科研问题描述")

    # 各阶段强类型数据契约
    problem_spec: Optional[ProblemSpec] = None
    symbolic_derivation: Optional[SymbolicDerivation] = None
    routing_plan: Optional[RoutingPlan] = None
    verification_report: Optional[VerificationReport] = None
    research_report: Optional[ResearchReport] = None

    # 仅存磁盘文件指针与紧凑摘要，大数组永远留在 .npz 磁盘文件中
    artifacts_dir: Optional[str] = None
    latest_metrics: Optional[dict[str, Any]] = None
    latest_code: Optional[str] = None
    latest_stderr: str = ""
    figure_paths: list[str] = Field(default_factory=list)
    diagram_plan: Optional[DiagramPlan] = None
    diagram_paths: list[str] = Field(default_factory=list)
    latest_diagram_audit: Optional[DiagramAuditReport] = None
    loaded_framework_specs: list[str] = Field(default_factory=list)
    loaded_nature_figure_refs: list[str] = Field(
        default_factory=list,
        description="Illustrator 已按需读取的 Nature-Figure 技能包正文/参考文档清单（防重复加载省 Token）",
    )
    active_writing_norm: Optional[str] = Field(default=None, description="PaperWriter 当前锁定的主写作规范 Skill ID")
    secondary_writing_norm: Optional[str] = Field(default=None, description="混合型论文可选叠加的副写作规范 Skill ID")
    loaded_writing_sections: list[str] = Field(default_factory=list, description="PaperWriter 已按需读取的章节参考细则清单")
    active_review_mode: Optional[str] = Field(default=None, description="Reviewer 当前锁定的审查模式（self_audit / peer_review）")
    loaded_review_rules: list[str] = Field(default_factory=list, description="Reviewer 已按需读取的审查规则模块清单")
    review_report_paths: list[str] = Field(default_factory=list, description="Reviewer 独立落盘的审稿报告路径列表")
    active_agent_name: Optional[str] = Field(default=None, description="当前会话最近活跃专家名（用于多轮续跑保持 handoff 上下文）")
    literature_citations: list[str] = Field(default_factory=list)

    # 排障预算控制（硬上限 3 轮，防止无限死循环烧 Token）
    debug_round: int = 0
    max_debug_rounds: int = 3

    # 状态机进度追踪与实时任务清单（供前端与 CLI 渲染）
    current_stage: str = "idle"
    stage_history: list[str] = Field(default_factory=list)
    last_guardrail_event: Optional[str] = None
    task_steps: list[dict[str, str]] = Field(default_factory=list)
    task_steps_manual: bool = False

    # 可选外部检索源与运行模式控制（由工作台 + 菜单按需开关）
    enabled_mcps: list[str] = Field(
        default_factory=list,
        description="本次显式开启的外部科研 MCP 检索源（如 arxiv_research / lacuna_research）；空列表表示仅用本地文献库",
    )
    retrieval_scope_controlled: bool = Field(
        default=False,
        description="是否启用严格检索源隔离（开启后未勾选外部 MCP 时仅允许检索本地科研文献库）",
    )
    execution_mode: Literal["standard", "plan", "goal"] = Field(
        default="standard",
        description="执行模式：standard（标准）/ plan（计划模式）/ goal（目标模式）",
    )
    target_agent: str = Field(
        default="auto",
        description="用户可选指定的起始执行专员（auto 表示由 Coordinator 自主调度）",
    )
    budget_summary: Optional[dict[str, Any]] = Field(
        default=None,
        description="最近一次运行的软/硬资源预算快照（步数、主控与子专家合并 Token、耗时与剪枝统计）",
    )

    def set_task_steps(
        self,
        steps: list[dict[str, Any]],
        *,
        manual: bool = False,
    ) -> list[dict[str, str]]:
        """规范化并更新当前实时运行任务清单（滑动窗口保留最近 12 条，绝不截断丢弃最新活跃步骤）。"""
        allowed = {"pending", "in_progress", "done", "failed", "cancelled"}
        cleaned: list[dict[str, str]] = []
        for item in steps:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            raw_status = str(item.get("status") or "pending").strip().lower()
            status = raw_status if raw_status in allowed else "pending"
            cleaned.append({"title": title[:80], "status": status})
        if len(cleaned) > 12:
            cleaned = cleaned[-12:]
        self.task_steps = cleaned
        if manual:
            self.task_steps_manual = True
        return list(self.task_steps)

    def record_stage(self, stage_name: str) -> None:
        """记录当前进入的状态机阶段。"""
        self.current_stage = stage_name
        self.stage_history.append(stage_name)

    def reset_for_new_problem(self, user_prompt: str) -> None:
        """开始一道全新科研题前清空上一题的求解状态，保留同一 session_id。"""
        self.run_id = None
        self.user_prompt = user_prompt
        self.problem_spec = None
        self.symbolic_derivation = None
        self.routing_plan = None
        self.verification_report = None
        self.research_report = None
        self.artifacts_dir = None
        self.latest_metrics = None
        self.latest_code = None
        self.latest_stderr = ""
        self.figure_paths = []
        self.diagram_plan = None
        self.diagram_paths = []
        self.latest_diagram_audit = None
        self.loaded_framework_specs = []
        self.loaded_nature_figure_refs = []
        self.active_writing_norm = None
        self.secondary_writing_norm = None
        self.loaded_writing_sections = []
        self.active_review_mode = None
        self.loaded_review_rules = []
        self.review_report_paths = []
        self.active_agent_name = None
        self.literature_citations = []
        self.debug_round = 0
        self.current_stage = "idle"
        self.stage_history = []
        self.last_guardrail_event = None
        self.task_steps = []
        self.task_steps_manual = False
        self.budget_summary = None

    def restore_from_summary(self, summary: Optional[dict[str, Any]]) -> None:
        """从跨轮次持久化的 compact_summary 安全恢复轻量指针状态（绝不恢复大数组）。"""
        if not isinstance(summary, dict):
            return
        if summary.get("run_id"):
            self.run_id = str(summary["run_id"])
        if summary.get("artifacts_dir"):
            self.artifacts_dir = str(summary["artifacts_dir"])
        if isinstance(summary.get("latest_metrics"), dict):
            self.latest_metrics = dict(summary["latest_metrics"])
        if isinstance(summary.get("figure_paths"), list):
            self.figure_paths = [str(p) for p in summary["figure_paths"] if p]
        if isinstance(summary.get("diagram_paths"), list):
            self.diagram_paths = [str(p) for p in summary["diagram_paths"] if p]
        if summary.get("active_writing_norm"):
            self.active_writing_norm = str(summary["active_writing_norm"])
        if summary.get("secondary_writing_norm"):
            self.secondary_writing_norm = str(summary["secondary_writing_norm"])
        if isinstance(summary.get("loaded_writing_sections"), list):
            self.loaded_writing_sections = [str(s) for s in summary["loaded_writing_sections"] if s]
        if isinstance(summary.get("loaded_nature_figure_refs"), list):
            self.loaded_nature_figure_refs = [str(s) for s in summary["loaded_nature_figure_refs"] if s]
        if summary.get("active_review_mode"):
            self.active_review_mode = str(summary["active_review_mode"])
        if isinstance(summary.get("loaded_review_rules"), list):
            self.loaded_review_rules = [str(s) for s in summary["loaded_review_rules"] if s]
        if isinstance(summary.get("review_report_paths"), list):
            self.review_report_paths = [str(p) for p in summary["review_report_paths"] if p]
        if summary.get("active_agent_name"):
            self.active_agent_name = str(summary["active_agent_name"])
        if isinstance(summary.get("enabled_mcps"), list):
            self.enabled_mcps = [str(m) for m in summary["enabled_mcps"] if m]
        if summary.get("execution_mode") in ("standard", "plan", "goal"):
            self.execution_mode = summary["execution_mode"]
        if summary.get("target_agent"):
            self.target_agent = str(summary["target_agent"])
        if isinstance(summary.get("budget_summary"), dict):
            self.budget_summary = dict(summary["budget_summary"])

    def compact_summary(self) -> dict[str, Any]:
        """生成适合喂给 LLM 或 CLI `/state` 查看的精简摘要（零大数组）。"""
        return {
            "session_id": self.session_id,
            "current_stage": self.current_stage,
            "active_agent_name": self.active_agent_name,
            "run_id": self.run_id,
            "artifacts_dir": self.artifacts_dir,
            "has_problem_spec": self.problem_spec is not None,
            "problem_title": self.problem_spec.title if self.problem_spec else None,
            "has_symbolic_derivation": self.symbolic_derivation is not None,
            "primary_paradigm": self.routing_plan.primary_paradigm if self.routing_plan else None,
            "debug_round": f"{self.debug_round}/{self.max_debug_rounds}",
            "verification_passed": (
                self.verification_report.passed if self.verification_report is not None else None
            ),
            "error_category": (
                self.verification_report.error_category if self.verification_report is not None else None
            ),
            "figure_count": len(self.figure_paths),
            "figure_paths": self.figure_paths,
            "diagram_paths": self.diagram_paths,
            "diagram_audit_passed": (
                self.latest_diagram_audit.xml_audit_passed
                if self.latest_diagram_audit is not None
                else None
            ),
            "latest_metrics": self.latest_metrics,
            "active_writing_norm": self.active_writing_norm,
            "secondary_writing_norm": self.secondary_writing_norm,
            "loaded_writing_sections": list(self.loaded_writing_sections),
            "loaded_nature_figure_refs": list(self.loaded_nature_figure_refs),
            "active_review_mode": self.active_review_mode,
            "loaded_review_rules": list(self.loaded_review_rules),
            "review_report_paths": list(self.review_report_paths),
            "citation_count": len(self.literature_citations),
            "stage_history": self.stage_history,
            "task_steps": list(self.task_steps),
            "enabled_mcps": list(self.enabled_mcps),
            "execution_mode": self.execution_mode,
            "target_agent": self.target_agent,
            "budget_summary": dict(self.budget_summary) if isinstance(self.budget_summary, dict) else None,
        }


# 对齐 README 命名习惯：RunContextWrapper[RunState]
RunState = ResearchRunState

# 轻量协程上下文事件槽：用于将 as_tool 嵌套子专家的实时工具调用/思考透传回外层 StreamEvent，不污染 Pydantic 序列化
_LIVE_EVENT_SINK: contextvars.ContextVar[Optional[Callable[[dict[str, Any]], None]]] = contextvars.ContextVar(
    "_LIVE_EVENT_SINK", default=None
)


def set_live_event_sink(sink: Optional[Callable[[dict[str, Any]], None]]) -> contextvars.Token[Any]:
    return _LIVE_EVENT_SINK.set(sink)


def reset_live_event_sink(token: contextvars.Token[Any]) -> None:
    _LIVE_EVENT_SINK.reset(token)


def emit_live_subagent_event(payload: dict[str, Any]) -> None:
    sink = _LIVE_EVENT_SINK.get()
    if sink is not None:
        try:
            sink(payload)
        except Exception:
            pass
