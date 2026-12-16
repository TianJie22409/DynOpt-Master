"""会话级分层资源预算与主控/子专家共享记账引擎（借鉴 DeepSeek Harness `dsh-agent-budget`）。

核心设计原则（纯 Python 内核，零 Web 依赖）：
    1. 将 `max_turns` 从主控制手段降级为最后一道兜底保险丝，按 `plan / standard / goal` 三档
       统一管理「步数 + 真实 Token（输入/输出/思考）+ 运行时长」三维资源预算；
    2. 软硬双阈值收敛：
       - 软预算（默认 80%）：首次触达任意维度时，不粗暴中断，而是下调输出长度与思考强度，
         并向模型注入收敛提示，引导其停止发散检索、体面总结交付；
       - 硬预算（100%）：触达 Token、时长或步数硬上限时平滑切入无工具收尾总结，零历史丢失；
    3. 主控与子专家共享同一本并发安全账本（ContextVar + RLock）：
       `as_tool` 调用 Formulator / Solver / Analyst 产生的真实 Token 与请求数自动回记入主账本。
"""

from __future__ import annotations

import contextvars
import os
import threading
import time
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

BudgetMode = Literal["plan", "standard", "goal"]
BudgetDimension = Literal["turns", "tokens", "time"]

# 分层默认预算档位（均可通过环境变量或显式传参覆盖）
TIER_BUDGET_DEFAULTS: dict[BudgetMode, dict[str, Any]] = {
    "plan": {
        "max_turns": 24,
        "segment_max_turns": 12,
        "max_total_tokens": 200_000,
        "max_wall_seconds": 300.0,
        "soft_ratio": 0.80,
    },
    "standard": {
        "max_turns": 120,
        "segment_max_turns": 30,
        "max_total_tokens": 800_000,
        "max_wall_seconds": 900.0,
        "soft_ratio": 0.80,
    },
    "goal": {
        "max_turns": 320,
        "segment_max_turns": 40,
        "max_total_tokens": 2_400_000,
        "max_wall_seconds": 2400.0,
        "soft_ratio": 0.80,
    },
}

DEFAULT_STANDARD_MAX_TURNS: int = TIER_BUDGET_DEFAULTS["standard"]["max_turns"]
DEFAULT_STANDARD_SEGMENT_TURNS: int = TIER_BUDGET_DEFAULTS["standard"]["segment_max_turns"]
MIN_CONFIGURABLE_MAX_TURNS: int = 10
MAX_CONFIGURABLE_MAX_TURNS: int = 500
MIN_CONFIGURABLE_SEGMENT_TURNS: int = 5
MAX_CONFIGURABLE_SEGMENT_TURNS: int = 100


class BudgetConfig(BaseModel):
    """单轮科研任务的软/硬资源预算配置。"""

    mode: BudgetMode = "standard"
    max_turns: int = Field(default=DEFAULT_STANDARD_MAX_TURNS, ge=1)
    segment_max_turns: int = Field(default=DEFAULT_STANDARD_SEGMENT_TURNS, ge=1)
    max_total_tokens: int = Field(
        default=800_000,
        ge=0,
        description="总 Token 硬上限（输入+输出+思考，主控与子专家合并记账；0 表示不限）",
    )
    max_wall_seconds: float = Field(
        default=900.0,
        ge=0.0,
        description="单次对话最长运行墙钟时长（秒；0 表示不限）",
    )
    soft_ratio: float = Field(
        default=0.80,
        ge=0.50,
        le=0.98,
        description="软预算收敛比例（任一维度超过该比例时触发一次温和收敛提醒并压低单步输出）",
    )


def _normalize_budget_mode(raw: Any) -> BudgetMode:
    val = str(raw or "standard").strip().lower()
    if val in ("plan", "planning"):
        return "plan"
    if val in ("goal", "autonomous"):
        return "goal"
    return "standard"


def resolve_budget_config(
    *,
    execution_mode: str = "standard",
    explicit_max_turns: Optional[int] = None,
    explicit_segment_max_turns: Optional[int] = None,
    explicit_max_total_tokens: Optional[int] = None,
    explicit_max_wall_seconds: Optional[float] = None,
    explicit_soft_ratio: Optional[float] = None,
) -> BudgetConfig:
    """按执行模式与环境变量解析最终预算配置（显式参数 > 环境变量 > 分层默认值）。"""
    mode = _normalize_budget_mode(execution_mode)
    base = TIER_BUDGET_DEFAULTS[mode]

    # 1. max_turns
    if explicit_max_turns is not None:
        max_turns = max(1, int(explicit_max_turns))
    else:
        raw_mt = (os.environ.get("DYNOPT_MAX_TURNS") or "").strip()
        if raw_mt:
            try:
                max_turns = max(MIN_CONFIGURABLE_MAX_TURNS, min(MAX_CONFIGURABLE_MAX_TURNS, int(raw_mt)))
            except ValueError:
                max_turns = int(base["max_turns"])
        else:
            max_turns = int(base["max_turns"])

    # 2. segment_max_turns
    if explicit_segment_max_turns is not None:
        seg_turns = max(1, int(explicit_segment_max_turns))
    else:
        raw_st = (os.environ.get("DYNOPT_SEGMENT_MAX_TURNS") or "").strip()
        if raw_st:
            try:
                seg_turns = max(
                    MIN_CONFIGURABLE_SEGMENT_TURNS,
                    min(MAX_CONFIGURABLE_SEGMENT_TURNS, int(raw_st)),
                )
            except ValueError:
                seg_turns = int(base["segment_max_turns"])
        else:
            seg_turns = int(base["segment_max_turns"])

    # 3. max_total_tokens
    if explicit_max_total_tokens is not None:
        max_tokens = max(0, int(explicit_max_total_tokens))
    else:
        raw_tok = (os.environ.get("DYNOPT_MAX_TOKENS_BUDGET") or "").strip()
        if raw_tok:
            try:
                parsed_tok = int(raw_tok)
                max_tokens = 0 if parsed_tok <= 0 else max(1000, min(50_000_000, parsed_tok))
            except ValueError:
                max_tokens = int(base["max_total_tokens"])
        else:
            max_tokens = int(base["max_total_tokens"])

    # 4. max_wall_seconds
    if explicit_max_wall_seconds is not None:
        max_wall = max(0.0, float(explicit_max_wall_seconds))
    else:
        raw_wall = (os.environ.get("DYNOPT_MAX_WALL_SECONDS") or "").strip()
        if raw_wall:
            try:
                parsed_wall = float(raw_wall)
                max_wall = 0.0 if parsed_wall <= 0 else max(10.0, min(86_400.0, parsed_wall))
            except ValueError:
                max_wall = float(base["max_wall_seconds"])
        else:
            max_wall = float(base["max_wall_seconds"])

    # 5. soft_ratio
    if explicit_soft_ratio is not None:
        soft_ratio = max(0.50, min(0.98, float(explicit_soft_ratio)))
    else:
        raw_sr = (os.environ.get("DYNOPT_SOFT_BUDGET_RATIO") or "").strip()
        if raw_sr:
            try:
                soft_ratio = max(0.50, min(0.98, float(raw_sr)))
            except ValueError:
                soft_ratio = float(base["soft_ratio"])
        else:
            soft_ratio = float(base["soft_ratio"])

    return BudgetConfig(
        mode=mode,
        max_turns=max_turns,
        segment_max_turns=seg_turns,
        max_total_tokens=max_tokens,
        max_wall_seconds=max_wall,
        soft_ratio=soft_ratio,
    )


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def extract_usage_counts(usage_obj: Any) -> tuple[int, int, int, int]:
    """从 Responses API / Chat Completions 的 usage 对象或字典中兼容提取 (input, output, reasoning, total)。"""
    if usage_obj is None:
        return 0, 0, 0, 0
    in_tok = int(_get_field(usage_obj, "input_tokens", None) or _get_field(usage_obj, "prompt_tokens", 0) or 0)
    out_tok = int(
        _get_field(usage_obj, "output_tokens", None) or _get_field(usage_obj, "completion_tokens", 0) or 0
    )
    tot_tok = int(_get_field(usage_obj, "total_tokens", 0) or 0)
    if tot_tok <= 0 and (in_tok > 0 or out_tok > 0):
        tot_tok = in_tok + out_tok

    out_details = _get_field(usage_obj, "output_tokens_details", None) or _get_field(
        usage_obj, "completion_tokens_details", None
    )
    reasoning_tok = int(_get_field(out_details, "reasoning_tokens", 0) or 0)
    return max(0, in_tok), max(0, out_tok), max(0, reasoning_tok), max(0, tot_tok)


class BudgetLedger:
    """并发安全的会话资源账本，跨主控与全部 `as_tool` 子专家实时共享。"""

    def __init__(self, config: Optional[BudgetConfig] = None) -> None:
        self.config: BudgetConfig = config or resolve_budget_config()
        self._lock = threading.RLock()
        self._started_monotonic: float = time.monotonic()

        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.reasoning_tokens: int = 0
        self.total_tokens: int = 0

        self.parent_tokens: int = 0
        self.subagent_tokens: int = 0
        self.parent_requests: int = 0
        self.subagent_requests: int = 0
        self.subagent_breakdown: dict[str, int] = {}

        self.turns_used: int = 0
        self.pruned_tool_outputs: int = 0
        self.pruned_chars_saved: int = 0

        self.soft_nudge_emitted: bool = False
        self.soft_trigger_dimension: Optional[BudgetDimension] = None
        self.hard_stop_dimension: Optional[BudgetDimension] = None

    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._started_monotonic)

    def set_turns_used(self, turns_used: int) -> None:
        with self._lock:
            self.turns_used = max(0, int(turns_used))

    def record_pruning(self, pruned_outputs: int, chars_saved: int) -> None:
        with self._lock:
            self.pruned_tool_outputs += max(0, int(pruned_outputs))
            self.pruned_chars_saved += max(0, int(chars_saved))

    def record_usage(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        reasoning_tokens: int = 0,
        total_tokens: int = 0,
        is_subagent: bool = False,
        agent_name: str = "",
    ) -> int:
        """记入单次 LLM 响应的真实 Token 消耗，返回本次计入的 total_tokens。"""
        in_t = max(0, int(input_tokens or 0))
        out_t = max(0, int(output_tokens or 0))
        r_t = max(0, int(reasoning_tokens or 0))
        tot_t = max(0, int(total_tokens or 0))
        if tot_t <= 0 and (in_t > 0 or out_t > 0):
            tot_t = in_t + out_t
        if tot_t <= 0 and r_t > 0:
            tot_t = r_t

        with self._lock:
            self.input_tokens += in_t
            self.output_tokens += out_t
            self.reasoning_tokens += r_t
            self.total_tokens += tot_t
            if is_subagent:
                self.subagent_requests += 1
                self.subagent_tokens += tot_t
                key = (agent_name or "SubAgent").strip() or "SubAgent"
                self.subagent_breakdown[key] = self.subagent_breakdown.get(key, 0) + tot_t
            else:
                self.parent_requests += 1
                self.parent_tokens += tot_t
        return tot_t

    def record_usage_from_response(
        self,
        resp_obj: Any,
        *,
        is_subagent: bool = False,
        agent_name: str = "",
    ) -> int:
        """直接从 SDK `response.completed` / `response.incomplete` 响应对象提取并入账 usage。"""
        usage = _get_field(resp_obj, "usage", None)
        if usage is None:
            return 0
        in_t, out_t, r_t, tot_t = extract_usage_counts(usage)
        if tot_t <= 0 and in_t <= 0 and out_t <= 0:
            return 0
        return self.record_usage(
            input_tokens=in_t,
            output_tokens=out_t,
            reasoning_tokens=r_t,
            total_tokens=tot_t,
            is_subagent=is_subagent,
            agent_name=agent_name,
        )

    def utilization(self) -> dict[str, float]:
        with self._lock:
            turns_r = (
                self.turns_used / float(self.config.max_turns)
                if self.config.max_turns > 0
                else 0.0
            )
            tokens_r = (
                self.total_tokens / float(self.config.max_total_tokens)
                if self.config.max_total_tokens > 0
                else 0.0
            )
            time_r = (
                self.elapsed_seconds() / float(self.config.max_wall_seconds)
                if self.config.max_wall_seconds > 0
                else 0.0
            )
        return {
            "turns_ratio": round(turns_r, 4),
            "tokens_ratio": round(tokens_r, 4),
            "time_ratio": round(time_r, 4),
            "max_ratio": round(max(turns_r, tokens_r, time_r), 4),
        }

    def check_hard_limit(self, *, turns_used: Optional[int] = None) -> Optional[tuple[BudgetDimension, str]]:
        """检测是否已触达任一硬预算上限（优先校验 Token 与墙钟时长，再校验步数保险丝）。"""
        with self._lock:
            if turns_used is not None:
                self.turns_used = max(0, int(turns_used))
            elapsed = self.elapsed_seconds()
            if self.config.max_total_tokens > 0 and self.total_tokens >= self.config.max_total_tokens:
                self.hard_stop_dimension = "tokens"
                return (
                    "tokens",
                    f"已达到本轮 Token 硬预算上限（{self.total_tokens:,} / {self.config.max_total_tokens:,} tokens，其中子专家消耗 {self.subagent_tokens:,}）",
                )
            if self.config.max_wall_seconds > 0 and elapsed >= self.config.max_wall_seconds:
                self.hard_stop_dimension = "time"
                return (
                    "time",
                    f"已达到本轮运行时长硬上限（{int(elapsed)}s / {int(self.config.max_wall_seconds)}s）",
                )
            if self.config.max_turns > 0 and self.turns_used >= self.config.max_turns:
                self.hard_stop_dimension = "turns"
                return (
                    "turns",
                    f"已达到单轮最大工具调用步数上限（{self.turns_used} / {self.config.max_turns} 步）",
                )
        return None

    def check_soft_threshold(self, *, turns_used: Optional[int] = None) -> Optional[tuple[BudgetDimension, str]]:
        """检测是否首次越过软预算阈值（默认 80%）；每轮最多触发一次，返回 (触发维度, 简明中文说明)。"""
        with self._lock:
            if turns_used is not None:
                self.turns_used = max(0, int(turns_used))
            if self.soft_nudge_emitted:
                return None

            ratio = self.config.soft_ratio
            elapsed = self.elapsed_seconds()

            if self.config.max_total_tokens > 0:
                t_ratio = self.total_tokens / float(self.config.max_total_tokens)
                if ratio <= t_ratio < 1.0:
                    self.soft_nudge_emitted = True
                    self.soft_trigger_dimension = "tokens"
                    pct = int(round(t_ratio * 100))
                    rem = max(0, self.config.max_total_tokens - self.total_tokens)
                    return (
                        "tokens",
                        f"Token 消耗已达 {pct}%（{self.total_tokens:,} / {self.config.max_total_tokens:,}，剩余约 {rem:,}）",
                    )

            if self.config.max_wall_seconds > 0:
                w_ratio = elapsed / float(self.config.max_wall_seconds)
                if ratio <= w_ratio < 1.0:
                    self.soft_nudge_emitted = True
                    self.soft_trigger_dimension = "time"
                    pct = int(round(w_ratio * 100))
                    rem_s = max(1, int(self.config.max_wall_seconds - elapsed))
                    return (
                        "time",
                        f"运行耗时已达 {pct}%（{int(elapsed)}s / {int(self.config.max_wall_seconds)}s，剩余约 {rem_s}s）",
                    )

            if self.config.max_turns > 0:
                s_ratio = self.turns_used / float(self.config.max_turns)
                if ratio <= s_ratio < 1.0:
                    self.soft_nudge_emitted = True
                    self.soft_trigger_dimension = "turns"
                    pct = int(round(s_ratio * 100))
                    rem_steps = max(1, self.config.max_turns - self.turns_used)
                    return (
                        "turns",
                        f"执行步数已达 {pct}%（{self.turns_used} / {self.config.max_turns} 步，剩余 {rem_steps} 步）",
                    )
        return None

    def recommended_output_max_tokens(self, current_max_tokens: Optional[int]) -> int:
        """软预算收敛期自适应压低单步输出上限（对齐 dsh-agent-budget output convergence）。"""
        base = int(current_max_tokens) if current_max_tokens else 16384
        capped = min(base, 8192)
        with self._lock:
            if self.config.max_total_tokens > 0:
                remaining = max(1024, self.config.max_total_tokens - self.total_tokens)
                capped = min(capped, max(2048, remaining // 2))
        return max(2048, capped)

    def build_soft_convergence_prompt(self, reason: str) -> str:
        return (
            f"【系统软预算收敛提示】当前任务资源接近上限（{reason}）。\n"
            "请立即切换至收尾交付模式：\n"
            "1. 停止扩散性的资料翻查、重复读取或非必要额外实验；\n"
            "2. 仅完成最关键的最后 1 到 2 步核验或文件落盘（若任务已基本就绪可直接作答）；\n"
            "3. 优先基于现有真实结果、数值指标与文件路径，清晰完整地向用户交付结论并列出后续可继续项。"
        )

    def snapshot(self) -> dict[str, Any]:
        """导出紧凑、可 JSON 序列化的预算审计快照（供 RunState、SSE 与前端状态徽章使用）。"""
        util = self.utilization()
        with self._lock:
            return {
                "mode": self.config.mode,
                "turns_used": self.turns_used,
                "max_turns": self.config.max_turns,
                "segment_max_turns": self.config.segment_max_turns,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_tokens": self.total_tokens,
                "max_total_tokens": self.config.max_total_tokens,
                "parent_tokens": self.parent_tokens,
                "subagent_tokens": self.subagent_tokens,
                "parent_requests": self.parent_requests,
                "subagent_requests": self.subagent_requests,
                "subagent_breakdown": dict(self.subagent_breakdown),
                "elapsed_seconds": round(self.elapsed_seconds(), 2),
                "max_wall_seconds": self.config.max_wall_seconds,
                "soft_ratio": self.config.soft_ratio,
                "soft_nudge_emitted": self.soft_nudge_emitted,
                "soft_trigger_dimension": self.soft_trigger_dimension,
                "hard_stop_dimension": self.hard_stop_dimension,
                "pruned_tool_outputs": self.pruned_tool_outputs,
                "pruned_chars_saved": self.pruned_chars_saved,
                "utilization": util,
            }


_ACTIVE_BUDGET_LEDGER: contextvars.ContextVar[Optional[BudgetLedger]] = contextvars.ContextVar(
    "_ACTIVE_BUDGET_LEDGER", default=None
)


def set_active_budget_ledger(ledger: Optional[BudgetLedger]) -> contextvars.Token[Optional[BudgetLedger]]:
    return _ACTIVE_BUDGET_LEDGER.set(ledger)


def reset_active_budget_ledger(token: contextvars.Token[Optional[BudgetLedger]]) -> None:
    _ACTIVE_BUDGET_LEDGER.reset(token)


def get_active_budget_ledger() -> Optional[BudgetLedger]:
    return _ACTIVE_BUDGET_LEDGER.get()


__all__ = [
    "BudgetConfig",
    "BudgetDimension",
    "BudgetLedger",
    "BudgetMode",
    "DEFAULT_STANDARD_MAX_TURNS",
    "DEFAULT_STANDARD_SEGMENT_TURNS",
    "MAX_CONFIGURABLE_MAX_TURNS",
    "MAX_CONFIGURABLE_SEGMENT_TURNS",
    "MIN_CONFIGURABLE_MAX_TURNS",
    "MIN_CONFIGURABLE_SEGMENT_TURNS",
    "TIER_BUDGET_DEFAULTS",
    "extract_usage_counts",
    "get_active_budget_ledger",
    "reset_active_budget_ledger",
    "resolve_budget_config",
    "set_active_budget_ledger",
]
