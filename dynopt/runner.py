"""统一流式事件协议（StreamEvent）与多智能体运行层（DynOptRunner）。

架构价值（核心与外壳严格解耦）：
    - CLI（`main.py`）消费 `StreamEvent` 在终端做逐字流式去 AI 味打印与交互审批；
    - 未来阶段三的 FastAPI Web 工作台直接把同一套 `StreamEvent` 序列化为 SSE 推给浏览器，
      内核 `dynopt/` 无需任何修改。
    - 内置 SDK 原生中断审批恢复循环（`result.to_state().get_interruptions()` -> `approve/reject` -> 续跑）
      以及 Input / Output 护栏异常的优雅转译。
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import os
import sys
import time
from collections import deque
from typing import Any, AsyncIterator, Callable, Literal, Optional

from agents import (
    Agent,
    AgentUpdatedStreamEvent,
    InputGuardrailTripwireTriggered,
    ModelSettings,
    OutputGuardrailTripwireTriggered,
    RawResponsesStreamEvent,
    RunConfig,
    RunItemStreamEvent,
    Runner,
)
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError
from agents.items import ToolCallItem, ToolCallOutputItem
from agents.run_error_handlers import RunErrorHandlerInput, RunErrorHandlerResult
from openai.types.responses import ResponseTextDeltaEvent
from openai.types.shared import Reasoning
from pydantic import BaseModel, Field

from dynopt.budget import (
    DEFAULT_STANDARD_MAX_TURNS,
    DEFAULT_STANDARD_SEGMENT_TURNS,
    MAX_CONFIGURABLE_MAX_TURNS,
    MAX_CONFIGURABLE_SEGMENT_TURNS,
    MIN_CONFIGURABLE_MAX_TURNS,
    MIN_CONFIGURABLE_SEGMENT_TURNS,
    BudgetConfig,
    BudgetLedger,
    reset_active_budget_ledger,
    resolve_budget_config,
    set_active_budget_ledger,
)
from dynopt.context import RunState, reset_live_event_sink, set_live_event_sink
from dynopt.context_compact import (
    CompactionConfig,
    compact_history_async,
    estimate_history_chars,
    prune_oversized_tool_results,
)
from dynopt.hitl import (
    ApprovalRequest,
    HitlPolicy,
    evaluate_hitl_approval,
    reset_active_permission_mode,
    set_active_permission_mode,
)
from dynopt.streaming import (
    HumanStyleStreamFilter,
    clean_human_style_text,
    has_leaked_tool_markup,
    strip_leaked_tool_markup,
)
from dynopt.tracing import get_active_tracing_processor

StreamEventType = Literal[
    "thinking",
    "stage_change",
    "task_list",
    "agent_handoff",
    "tool_call",
    "tool_result",
    "guardrail",
    "approval_required",
    "user_options_required",
    "user_options_resolved",
    "user_injected",
    "text_delta",
    "cancelled",
    "error",
    "done",
]

# 工具名到自然中文运行任务标题的映射（供未手动调用 update_task_checklist 时自动生成实时任务列表）
_TOOL_STEP_LABELS: dict[str, str] = {
    "call_formulator": "理论建模与 SymPy 符号推导",
    "derive_optimal_control_system": "SymPy 确定性推导控制方程",
    "verify_symbolic_equations": "SymPy 符号一致性核验",
    "search_research_literature": "检索本地科研文献库",
    "list_indexed_literature": "查看本地文献索引目录",
    "call_solver": "白盒模板适配与 CUDA 沙盒求解",
    "run_in_cuda_sandbox": "执行 CUDA 科学计算沙盒",
    "read_solver_template": "读取白盒数值求解模板",
    "verify_solution_artifacts": "执行确定性物理与博弈硬校验",
    "call_analyst": "生成实验曲线与科研分析",
    "save_research_memory": "保存跨会话长期科研记忆",
    "search_research_memory": "检索长期科研记忆",
    "load_local_skill": "加载本地专业技能规范",
    "delegate_to_external_agent": "委派外接 Agent 插件执行",
    "read_run_state": "读取共享实验白板状态",
    "web_search": "实时联网搜索资料",
    "fetch_webpage": "读取网页正文内容",
    "list_workspace_files": "浏览项目工作区目录",
    "inspect_file_outline": "解析文档与代码结构大纲",
    "read_workspace_file": "读取项目工作区代码",
    "search_workspace_code": "检索项目工作区源码",
    "edit_workspace_file": "修改项目工作区文件",
    "run_workspace_command": "执行项目工作区终端命令",
    "start_background_job": "启动后台训练与长耗时脚本",
    "get_background_job_status": "查询后台任务进度与日志",
    "cancel_background_job": "终止后台任务并释放显存",
    "verify_citation_doi": "核验学术文献 DOI 与 BibTeX",
    "search_academic_papers": "联网检索近期与目标期刊学术论文",
    "audit_citation_portfolio": "核验引文数量、BibTeX 与目标期刊配额",
    "download_and_ingest_arxiv": "下载 arXiv 论文并入库 RAG",
    "search_elsevier_literature": "检索 Elsevier ScienceDirect 论文库",
    "fetch_and_ingest_elsevier_article": "拉取 Elsevier 全文 XML 并入库 RAG",
    "run_python_analysis": "执行轻量 Python 科学计算与分析",
    "read_document_file": "解析本地 PDF/Word/Excel 文档",
    "read_local_file": "跨目录读取本机本地文件",
    "list_local_directory": "浏览本机本地目录",
    "list_control_plot_catalog": "查看出版级控制科研曲线图规范目录",
    "plot_control_trajectories": "按 Nature-Figure 风格绘制状态/脉冲/控制轨迹图",
    "list_nature_figure_resources": "查看内置 Nature-Figure 技能包参考与脚本清单",
    "load_nature_figure_guide": "按需读取 Nature-Figure 绘图正文与参考规范",
    "audit_nature_figure": "执行 Nature-Figure 源码、5pt 字号与碰撞确定性 QA",
    "ask_user_options": "等待用户确认偏好选项",
    "list_latex_venues": "查看支持的国际出版商与预印本体裁",
    "list_writing_norms": "查看内置领域论文写作规范目录",
    "select_writing_norm": "锁定本次论文写作规范并加载总体架构",
    "load_writing_norm_section": "按需读取当前章节详细写作细则",
    "audit_writing_norm_compliance": "执行写作规范确定性脚本体检",
    "load_writing_norm": "加载领域论文写作规范细则",
    "init_latex_project": "初始化出版社 LaTeX 投稿工程",
    "write_tex_section": "撰写模块化 LaTeX 论文章节",
    "compile_latex_pdf": "调用 TeX Live 2026 编译论文 PDF",
    "audit_manuscript_pdf": "执行四重论文排版与页限审计",
    "append_verified_bibtex": "追加核验后的可信 BibTeX 引用",
    "package_arxiv_submission": "打包 arXiv.org 官方源码上传包",
    "list_code_recipes": "检索本地私有科研代码库与算法模板",
    "inspect_code_recipe": "查看代码配方改参指南与目录树",
    "read_code_recipe_file": "精读代码库目标源码片段",
    "clone_code_recipe_to_workspace": "从私有代码库克隆基线骨架到工作区",
    "register_local_code_recipe": "沉淀已验证课题代码至本地私有代码库",
    "transfer_to_coder": "移交科研编程专员 Coder",
    "transfer_to_reviewer": "移交学术审查员 Reviewer",
}


def _describe_tool_step(tool_name: str) -> str:
    clean = (tool_name or "").strip()
    if clean in _TOOL_STEP_LABELS:
        return _TOOL_STEP_LABELS[clean]
    if clean.startswith("arxiv") or "paper" in clean.lower():
        return f"外部科研检索 ({clean})"
    return f"执行工具 {clean}"


def _auto_mark_in_progress_done(steps: list[dict[str, str]]) -> None:
    for item in steps:
        if item.get("status") == "in_progress":
            item["status"] = "done"


def _auto_mark_in_progress_cancelled(steps: list[dict[str, str]]) -> None:
    for item in steps:
        if item.get("status") == "in_progress":
            item["status"] = "cancelled"


def _push_auto_task_step(
    steps: list[dict[str, str]],
    title: str,
    *,
    status: str = "in_progress",
    max_items: int = 12,
) -> None:
    """以滑动窗口方式追加或更新自动任务步骤（最多保留最近 12 条，绝不截断丢弃最新活跃项）。"""
    _auto_mark_in_progress_done(steps)
    if not steps or steps[-1].get("title") != title:
        steps.append({"title": title[:80], "status": status})
    else:
        steps[-1]["status"] = status
    if len(steps) > max_items:
        del steps[:-max_items]


# 单轮工具调用默认总步数预算（分层保险丝：Plan 24 步 / Standard 120 步 / Goal 320 步，可通过 DYNOPT_MAX_TURNS 覆盖）
DEFAULT_MAX_TURNS: int = DEFAULT_STANDARD_MAX_TURNS
_MIN_CONFIGURABLE_MAX_TURNS: int = MIN_CONFIGURABLE_MAX_TURNS
_MAX_CONFIGURABLE_MAX_TURNS: int = MAX_CONFIGURABLE_MAX_TURNS

# 分段无感自动续跑检查点步长（Plan 12 步 / Standard 30 步 / Goal 40 步）：每段执行前先剪枝旧工具输出再按需压缩
DEFAULT_SEGMENT_MAX_TURNS: int = DEFAULT_STANDARD_SEGMENT_TURNS
_MIN_SEGMENT_MAX_TURNS: int = MIN_CONFIGURABLE_SEGMENT_TURNS
_MAX_SEGMENT_MAX_TURNS: int = MAX_CONFIGURABLE_SEGMENT_TURNS

# 静默等待（长 TTFT 首字延迟或长耗时工具执行）期间的保活心跳推送间隔（秒）
DEFAULT_HEARTBEAT_INTERVAL_SECONDS: float = 15.0

# 单轮纯思考防失控阈值（兼容高速思考模型如 DeepSeek Flash / MiniMax M4 复杂规划，目标模式放宽 2 倍；0 表示禁用）
DEFAULT_MAX_TURN_REASONING_CHARS: int = 48_000
DEFAULT_MAX_TURN_REASONING_SECONDS: float = 150.0

# 死循环与连续报错熔断阈值
_MAX_IDENTICAL_TOOL_REPEATS: int = 3
_MAX_WINDOW_TOOL_REPEATS: int = 4
_TOOL_REPEAT_WINDOW_SIZE: int = 8
_MAX_CONSECUTIVE_TOOL_ERRORS: int = 5
_MAX_LOOP_BREAKER_NUDGES: int = 1
_DEFAULT_MAX_SAME_SEARCH_CALLS: int = 5
_DEFAULT_MAX_EXPLORATION_STREAK: int = 16

# 纯检索与只读探索工具清单（用于检测普通对话反复翻查不收敛的发散空转）
_SEARCH_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "search_research_literature",
        "list_indexed_literature",
        "web_search",
        "search_academic_papers",
        "search_elsevier_literature",
    }
)
_EXPLORATION_READONLY_TOOLS: frozenset[str] = _SEARCH_TOOL_NAMES | frozenset(
    {
        "read_workspace_file",
        "read_local_file",
        "read_document_file",
        "list_workspace_files",
        "list_local_directory",
        "inspect_file_outline",
        "search_workspace_code",
        "fetch_webpage",
        "run_python_analysis",
    }
)


def resolve_max_turn_reasoning_chars(
    explicit: Optional[int] = None,
    *,
    execution_mode: str = "standard",
) -> int:
    """解析单轮内部思考字符数熔断上限（可通过 DYNOPT_MAX_TURN_REASONING_CHARS 覆盖，0 表示关闭）。"""
    if explicit is not None:
        return max(0, int(explicit))
    raw_env = (os.environ.get("DYNOPT_MAX_TURN_REASONING_CHARS") or "").strip()
    if raw_env:
        try:
            return max(0, int(raw_env))
        except ValueError:
            pass
    return DEFAULT_MAX_TURN_REASONING_CHARS * 2 if execution_mode == "goal" else DEFAULT_MAX_TURN_REASONING_CHARS


def resolve_max_turn_reasoning_seconds(
    explicit: Optional[float] = None,
    *,
    execution_mode: str = "standard",
) -> float:
    """解析单轮纯思考时长熔断上限秒数（可通过 DYNOPT_MAX_TURN_REASONING_SECONDS 覆盖，0 表示关闭）。"""
    if explicit is not None:
        return max(0.0, float(explicit))
    raw_env = (os.environ.get("DYNOPT_MAX_TURN_REASONING_SECONDS") or "").strip()
    if raw_env:
        try:
            return max(0.0, float(raw_env))
        except ValueError:
            pass
    return DEFAULT_MAX_TURN_REASONING_SECONDS * 2.0 if execution_mode == "goal" else DEFAULT_MAX_TURN_REASONING_SECONDS


def resolve_default_max_turns(explicit: Optional[int] = None) -> int:
    """解析单轮最大工具调用总步数：显式传参优先，其次读取环境变量 DYNOPT_MAX_TURNS（安全限幅 10-500），默认 200。"""
    if explicit is not None:
        return max(1, int(explicit))
    raw_env = (os.environ.get("DYNOPT_MAX_TURNS") or "").strip()
    if raw_env:
        try:
            parsed = int(raw_env)
            return max(_MIN_CONFIGURABLE_MAX_TURNS, min(_MAX_CONFIGURABLE_MAX_TURNS, parsed))
        except ValueError:
            pass
    return DEFAULT_MAX_TURNS


def resolve_segment_max_turns(explicit: Optional[int] = None) -> int:
    """解析单段检查点步数上限：显式传参优先，其次读取 DYNOPT_SEGMENT_MAX_TURNS（安全限幅 5-100），默认 40。"""
    if explicit is not None:
        return max(1, int(explicit))
    raw_env = (os.environ.get("DYNOPT_SEGMENT_MAX_TURNS") or "").strip()
    if raw_env:
        try:
            parsed = int(raw_env)
            return max(_MIN_SEGMENT_MAX_TURNS, min(_MAX_SEGMENT_MAX_TURNS, parsed))
        except ValueError:
            pass
    return DEFAULT_SEGMENT_MAX_TURNS


def _canonicalize_tool_arguments(raw_args: str) -> str:
    """将工具参数规范化为稳定签名，避免仅因 JSON 键顺序或空格不同漏检死循环。"""
    cleaned = (raw_args or "").strip()
    if not cleaned:
        return "{}"
    try:
        parsed = json.loads(cleaned)
        return json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        return " ".join(cleaned.split())


def _is_tool_error_output(output: Any) -> bool:
    """高精度判定工具返回是否属于失败/报错，尽量杜绝正常科研输出误报。"""
    if output is None:
        return False
    text = str(output).strip()
    if not text:
        return False
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                st = str(obj.get("status") or "").strip().lower()
                if st in ("error", "failed", "subagent_failed", "blocked", "denied", "timeout"):
                    return True
                if obj.get("ok") is False or obj.get("success") is False:
                    return True
                rc = obj.get("returncode")
                if isinstance(rc, int) and rc != 0:
                    return True
                if obj.get("compiled") is False:
                    return True
                err_val = obj.get("error")
                if isinstance(err_val, str) and err_val.strip() and st not in (
                    "ok",
                    "completed",
                    "completed_via_run_state",
                ):
                    return True
                return False
        except Exception:
            pass
    low = text.lower()
    if low.startswith("error:") or low.startswith("[error]"):
        return True
    return any(
        marker in low
        for marker in (
            "traceback (most recent call last):",
            "an error occurred while running the tool",
            "tool not found",
            "not found in tools",
            "permission denied",
        )
    )


class _ToolLoopGuard:
    """死循环、连续报错与过度发散检索熔断器：对正常推进的长科研任务零干扰，仅在明显卡死空转或过度只读发散时介入。"""

    def __init__(
        self,
        *,
        max_identical_repeats: int = _MAX_IDENTICAL_TOOL_REPEATS,
        max_window_repeats: int = _MAX_WINDOW_TOOL_REPEATS,
        window_size: int = _TOOL_REPEAT_WINDOW_SIZE,
        max_consecutive_errors: int = _MAX_CONSECUTIVE_TOOL_ERRORS,
        max_same_search_calls: int = _DEFAULT_MAX_SAME_SEARCH_CALLS,
        max_exploration_streak: int = _DEFAULT_MAX_EXPLORATION_STREAK,
    ) -> None:
        self.max_identical_repeats = max(2, int(max_identical_repeats))
        self.max_window_repeats = max(3, int(max_window_repeats))
        self.window_size = max(self.max_window_repeats, int(window_size))
        self.max_consecutive_errors = max(2, int(max_consecutive_errors))
        self.max_same_search_calls = max(0, int(max_same_search_calls))
        self.max_exploration_streak = max(0, int(max_exploration_streak))
        self._last_sig: Optional[tuple[str, str]] = None
        self._identical_streak: int = 0
        self._recent_sigs: deque[tuple[str, str]] = deque(maxlen=self.window_size)
        self._consecutive_errors: int = 0
        self._search_tool_counts: dict[str, int] = {}
        self._exploration_streak: int = 0

    def reset(self) -> None:
        self._last_sig = None
        self._identical_streak = 0
        self._recent_sigs.clear()
        self._consecutive_errors = 0
        self._search_tool_counts.clear()
        self._exploration_streak = 0

    def observe(self, tool_name: str, raw_arguments: str, output: Any) -> Optional[str]:
        """在工具返回结果后更新熔断状态；若触发熔断返回简明中文原因，否则返回 None。"""
        clean_name = (tool_name or "").strip()
        if _is_tool_error_output(output):
            self._consecutive_errors += 1
        else:
            self._consecutive_errors = 0

        # 缺失工具身份（unknown_tool）绝不能当作“相同参数重复调用”依据，避免 HITL 恢复等场景误熔断
        if not clean_name or clean_name == "unknown_tool":
            self._last_sig = None
            self._identical_streak = 0
            if self._consecutive_errors >= self.max_consecutive_errors:
                return f"连续 {self._consecutive_errors} 次工具调用均返回失败或报错"
            return None

        sig = (clean_name, _canonicalize_tool_arguments(raw_arguments))
        if sig == self._last_sig:
            self._identical_streak += 1
        else:
            self._last_sig = sig
            self._identical_streak = 1
        self._recent_sigs.append(sig)

        if clean_name in _SEARCH_TOOL_NAMES:
            self._search_tool_counts[clean_name] = self._search_tool_counts.get(clean_name, 0) + 1
        if clean_name in _EXPLORATION_READONLY_TOOLS:
            self._exploration_streak += 1
        else:
            self._exploration_streak = 0

        if self._identical_streak >= self.max_identical_repeats:
            return f"连续 {self._identical_streak} 次以完全相同的参数重复调用工具 {sig[0]}"
        window_hits = sum(1 for item in self._recent_sigs if item == sig)
        if window_hits >= self.max_window_repeats:
            return f"最近 {len(self._recent_sigs)} 次工具调用中已重复执行相同参数的 {sig[0]} 达 {window_hits} 次（疑似往复死循环）"
        if self._consecutive_errors >= self.max_consecutive_errors:
            return f"连续 {self._consecutive_errors} 次工具调用均返回失败或报错（最后一次为 {sig[0]}）"
        if (
            self.max_same_search_calls > 0
            and clean_name in _SEARCH_TOOL_NAMES
            and self._search_tool_counts.get(clean_name, 0) >= self.max_same_search_calls
        ):
            return (
                f"本轮已累计调用检索工具 {clean_name} 达 {self._search_tool_counts[clean_name]} 次"
                "（持续发散检索未收敛回答）"
            )
        if (
            self.max_exploration_streak > 0
            and self._exploration_streak >= self.max_exploration_streak
        ):
            return (
                f"本轮已连续执行 {self._exploration_streak} 次只读排查/检索工具仍未输出回答"
                "（疑似过度调研未收敛）"
            )
        return None


def _get_history_field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def _strip_orphan_tool_calls(items: list[Any]) -> list[Any]:
    """清理历史列表中缺少配对的孤立 function_call / function_call_output，防止后续轮次触发接口 400 报错。"""
    if not items:
        return []
    seen_called: set[str] = set()
    matched_ids: set[str] = set()
    for item in items:
        itype = _get_history_field(item, "type")
        cid = str(_get_history_field(item, "call_id", "") or "")
        if itype in ("function_call", "tool_call") and cid:
            seen_called.add(cid)
        elif itype in ("function_call_output", "tool_call_output") and cid and cid in seen_called:
            matched_ids.add(cid)

    cleaned: list[Any] = []
    for item in items:
        itype = _get_history_field(item, "type")
        if itype in ("function_call", "tool_call", "function_call_output", "tool_call_output"):
            cid = str(_get_history_field(item, "call_id", "") or "")
            if cid and cid in matched_ids:
                cleaned.append(item)
        else:
            cleaned.append(item)
    return cleaned


def _build_wrapup_instructions(base_instructions: Any, wrapup_suffix: str) -> Any:
    """在保留原 Agent 指令（支持字符串或动态回调）的前提下追加步数上限无工具收尾指引。"""
    if base_instructions is None:
        return wrapup_suffix
    if isinstance(base_instructions, str):
        return f"{base_instructions}\n\n{wrapup_suffix}"
    if callable(base_instructions):
        async def _wrapped(ctx: Any, agent: Any) -> str:
            res = base_instructions(ctx, agent)
            if inspect.isawaitable(res):
                res = await res
            base_text = str(res or "")
            return f"{base_text}\n\n{wrapup_suffix}" if base_text else wrapup_suffix

        return _wrapped
    return wrapup_suffix


_MAX_EMPTY_RESPONSE_RETRIES: int = 2
_MAX_TRUNCATION_CONTINUATIONS: int = 2
_MAX_DSML_RECOVERY_RETRIES: int = 2


def _extract_item_text(item: Any) -> str:
    content = _get_history_field(item, "content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                txt = part.get("text") or part.get("content") or ""
                if txt:
                    parts.append(str(txt))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return ""


def _strip_trailing_leaked_tool_assistant(items: list[Any]) -> list[Any]:
    """剥离历史末尾包含泄露 DSML/XML 伪工具调用的 assistant 消息，避免模型在续跑时沿袭错误格式。"""
    cleaned = list(items)
    while cleaned:
        last = cleaned[-1]
        itype = _get_history_field(last, "type")
        role = _get_history_field(last, "role")
        if itype == "reasoning":
            cleaned.pop()
            continue
        if role == "assistant" and itype not in ("function_call", "tool_call"):
            raw_txt = _extract_item_text(last)
            if has_leaked_tool_markup(raw_txt):
                clean_txt, _ = strip_leaked_tool_markup(raw_txt)
                cleaned.pop()
                if clean_txt.strip():
                    cleaned.append({"role": "assistant", "content": clean_txt.strip()})
                continue
        break
    return cleaned


def _flatten_history_for_no_tool_summary(
    items: list[Any],
    *,
    max_total_chars: int = 36_000,
) -> list[dict[str, str]]:
    """将含原始 function_call / function_call_output 的对话历史展平为纯文本 user/assistant 对话，供无工具收尾总结专用。

    根治 DeepSeek 等模型在 `tools=[]` 时因历史仍含原始 tool_calls 而关闭 DSML 解析器、
    进而向正文泄露 `<｜｜DSML｜｜ calls>` 的核心问题。
    """
    call_meta: dict[str, tuple[str, str]] = {}
    flat: list[dict[str, str]] = []
    pending_tool_notes: list[str] = []

    def _flush_tool_notes() -> None:
        if not pending_tool_notes:
            return
        note_block = "【已执行的工具记录摘要】\n" + "\n".join(pending_tool_notes)
        pending_tool_notes.clear()
        if flat and flat[-1]["role"] == "assistant":
            flat[-1]["content"] = (flat[-1]["content"] + "\n\n" + note_block).strip()
        else:
            flat.append({"role": "assistant", "content": note_block})

    for item in items:
        itype = str(_get_history_field(item, "type") or "")
        role = str(_get_history_field(item, "role") or "")
        if itype == "reasoning":
            continue
        if itype in ("function_call", "tool_call"):
            cid = str(_get_history_field(item, "call_id", "") or "")
            name = str(_get_history_field(item, "name", "") or "tool")
            args = str(_get_history_field(item, "arguments", "") or "").strip()
            args_brief = args[:180] + ("..." if len(args) > 180 else "")
            if cid:
                call_meta[cid] = (name, args_brief)
            else:
                pending_tool_notes.append(f"- 调用 {name}({args_brief})")
            continue
        if itype in ("function_call_output", "tool_call_output"):
            cid = str(_get_history_field(item, "call_id", "") or "")
            out_str = str(_get_history_field(item, "output", "") or "").strip()
            out_brief = out_str[:320] + ("..." if len(out_str) > 320 else "")
            name, args_brief = call_meta.get(cid, ("tool", ""))
            pending_tool_notes.append(f"- {name}({args_brief}) => {out_brief}")
            continue
        if role in ("user", "assistant"):
            _flush_tool_notes()
            txt = _extract_item_text(item).strip()
            if role == "assistant":
                txt, _ = strip_leaked_tool_markup(txt)
                txt = txt.strip()
            if not txt:
                continue
            if len(txt) > 4000:
                txt = txt[:3200] + "\n...[中间内容已省略]...\n" + txt[-600:]
            if flat and flat[-1]["role"] == role:
                flat[-1]["content"] = (flat[-1]["content"] + "\n\n" + txt).strip()
            else:
                flat.append({"role": role, "content": txt})

    _flush_tool_notes()

    # 若展平后的总字符数超过预算，优先保留首条用户目标与末尾最近进展
    total_chars = sum(len(m["content"]) for m in flat)
    if total_chars > max_total_chars and len(flat) > 4:
        head = flat[:1]
        tail_kept: list[dict[str, str]] = []
        budget = max(4000, max_total_chars - len(head[0]["content"]) - 400)
        used = 0
        for msg in reversed(flat[1:]):
            c = msg["content"]
            if used + len(c) > budget and tail_kept:
                break
            tail_kept.append(msg)
            used += len(c)
        tail_kept.reverse()
        flat = head + [{"role": "assistant", "content": "（更早期的中间执行记录已省略，下方为最新进展。）"}] + tail_kept

    return flat


def _strip_trailing_orphan_reasoning(items: list[Any]) -> list[Any]:
    """清理历史末尾悬空的纯 reasoning 项或空 assistant 文本项，防止续跑时模型沿袭空输出或触发接口校验错误。"""
    cleaned = list(items)
    while cleaned:
        last = cleaned[-1]
        itype = _get_history_field(last, "type")
        role = _get_history_field(last, "role")
        if itype == "reasoning":
            cleaned.pop()
            continue
        if role == "assistant" and itype not in ("function_call", "tool_call"):
            content = _get_history_field(last, "content")
            if content is None:
                cleaned.pop()
                continue
            if isinstance(content, str) and not content.strip():
                cleaned.pop()
                continue
            if isinstance(content, list):
                has_non_empty = any(
                    isinstance(c, dict) and str(c.get("text") or c.get("content") or "").strip()
                    for c in content
                )
                if not has_non_empty:
                    cleaned.pop()
                    continue
        break
    return cleaned


def _extract_agent_model_binding(agent: Any) -> tuple[Any, Optional[str], Literal["chat_completions", "responses"]]:
    """提取 Agent 当前绑定的底层客户端、真实模型名与通信协议，供上下文压缩与降档续跑复用。"""
    model_obj = getattr(agent, "model", None)
    if model_obj is None:
        return None, None, "chat_completions"
    if isinstance(model_obj, str):
        return None, model_obj.strip() or None, "chat_completions"
    model_name = str(getattr(model_obj, "model", "") or "").strip() or None
    client = getattr(model_obj, "_client", None)
    cls_name = type(model_obj).__name__.lower()
    protocol: Literal["chat_completions", "responses"] = (
        "responses" if "responses" in cls_name else "chat_completions"
    )
    return client, model_name, protocol


def _model_disallows_medium_effort(model_name: Optional[str]) -> bool:
    """判断模型官方规格是否不含 medium 思考档位（如 DeepSeek V4/Flash、智谱 GLM-5.3/5.4/5.5）。"""
    m = (model_name or "").strip().lower()
    if not m:
        return False
    if "deepseek" in m and ("v4" in m or "flash" in m):
        return True
    if any(tag in m for tag in ("glm-5.3", "glm-5.4", "glm-5.5")):
        return True
    return False


def _step_down_model_settings(
    ms: Optional[ModelSettings],
    *,
    aggressive: bool = False,
    min_max_tokens: int = 16384,
    model_name: Optional[str] = None,
) -> ModelSettings:
    """降档思考强度并确保充足 max_tokens，根治高思考档位耗尽输出预算导致空回复或截断。

    注意：
        - 绝不自动改成 `none`，因为 MiniMax M4/M3.1、Gemini 4、GLM-5.3 等常开思考模型禁止传 `none`；
        - 对官方不含 `medium` 档位的模型（DeepSeek V4/Flash、GLM-5.3/5.4/5.5），
          从 `max`/`xhigh` 降档时使用 `high`（非激进）或 `low`（激进），避免下发 `medium` 触发 HTTP 400。
    """
    if ms is None:
        return ModelSettings(max_tokens=min_max_tokens)

    reasoning = getattr(ms, "reasoning", None)
    new_reasoning = reasoning
    if reasoning is not None:
        cur_eff = str(getattr(reasoning, "effort", "") or "").strip().lower()
        if cur_eff in ("max", "xhigh"):
            if aggressive:
                next_eff = "low"
            else:
                next_eff = "high" if _model_disallows_medium_effort(model_name) else "medium"
            new_reasoning = Reasoning(effort=next_eff)  # type: ignore[arg-type]
        elif cur_eff in ("high", "medium"):
            new_reasoning = Reasoning(effort="low")

    cur_max = getattr(ms, "max_tokens", None)
    if cur_max is None:
        new_max = min_max_tokens if (reasoning is not None or aggressive) else None
    elif int(cur_max) < min_max_tokens:
        new_max = min_max_tokens
    else:
        new_max = int(cur_max)

    try:
        return dataclasses.replace(ms, reasoning=new_reasoning, max_tokens=new_max)
    except Exception:
        return ModelSettings(
            reasoning=new_reasoning,
            max_tokens=new_max,
            extra_body=getattr(ms, "extra_body", None),
        )


def _is_recoverable_model_truncation_error(exc: Exception) -> bool:
    """判断是否为可自动降档续跑的模型长度耗尽或流式提前结束错误。"""
    if not isinstance(exc, ModelBehaviorError):
        return False
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "finish_reason='length'",
            'finish_reason="length"',
            "before receiving a finish_reason",
            "produced no assistant text",
        )
    )


def _build_empty_response_fallback_text(
    active_agent_name: str,
    run_state: RunState,
    *,
    had_reasoning: bool,
    had_length_error: bool,
) -> str:
    """连续自动降档续跑后模型仍返回空正文时的透明兜底说明，杜绝静默落空消息。"""
    reason = (
        "底层模型在思考阶段连续耗尽单次输出长度上限（finish_reason=length）"
        if had_length_error
        else (
            "底层模型连续仅返回内部思考过程、未生成正式回复正文"
            if had_reasoning
            else "底层模型连续返回了空响应"
        )
    )
    lines = [
        f"本轮由 {active_agent_name} 执行时，{reason}；系统已自动降低思考强度并续跑重试，仍未获得有效正文输出。",
        "前面已完成的所有对话历史、工具检索结果与共享白板进度均已完整保留，未丢失任何进展。",
    ]
    summary = run_state.compact_summary()
    highlights: list[str] = []
    if summary.get("run_id"):
        highlights.append(f"运行编号 {summary['run_id']}")
    if summary.get("active_writing_norm"):
        highlights.append(f"已锁定写作规范 {summary['active_writing_norm']}")
    if summary.get("has_symbolic_derivation"):
        highlights.append("已完成符号推导")
    if highlights:
        lines.append("当前已保留状态：" + "；".join(highlights) + "。")
    lines.append("建议将思考强度切至 medium 或 low，然后直接回复「继续」或给出更聚焦的下一步指令即可无缝接续。")
    return "\n\n".join(lines)


def _build_fallback_wrapup_text(
    resolved_max_turns: int,
    run_state: RunState,
    *,
    loop_breaker_reason: Optional[str] = None,
    executed_tools: Optional[list[str]] = None,
) -> str:
    """收尾总结模型偶发不可用或仅输出泄露标记时的确定性兜底说明，确保用户收到清晰进度并可直接续跑。"""
    opening = (
        f"本轮任务因触发死循环/连续报错熔断保护（{loop_breaker_reason}）已在此平稳暂停，避免无效空转。"
        if loop_breaker_reason
        else f"本轮任务已执行满单轮最大步数上限（{resolved_max_turns} 步），为避免继续循环已在此平稳暂停。"
    )
    lines = [
        opening,
        "前面所有工具检索结果、中间分析与会话上下文均已完整保留，未丢失任何进展。",
    ]
    if executed_tools:
        uniq_recent = list(dict.fromkeys(executed_tools[-12:]))
        tool_labels = [_describe_tool_step(t) for t in uniq_recent]
        lines.append(f"本轮累计已执行 {len(executed_tools)} 次工具操作，最近涉及：" + "、".join(tool_labels) + "。")
    summary = run_state.compact_summary()
    highlights: list[str] = []
    if summary.get("run_id"):
        highlights.append(f"运行编号 {summary['run_id']}")
    if summary.get("artifacts_dir"):
        highlights.append(f"产物目录 {summary['artifacts_dir']}")
    if summary.get("has_symbolic_derivation"):
        highlights.append("已完成符号推导并写入共享白板")
    if summary.get("verification_passed") is True:
        highlights.append("确定性物理校验已通过")
    if highlights:
        lines.append("当前已落盘进展：" + "；".join(highlights) + "。")
    lines.append(
        "请补充新的限定条件或修正思路后继续指示，我将从当前断点无缝接续。"
        if loop_breaker_reason
        else "请直接回复「继续」，我将从当前断点无缝接续剩余步骤。"
    )
    return "\n\n".join(lines)


# 人工审批回调签名：接收 ApprovalRequest，返回 True(批准) 或 False(拒绝)（支持同步或异步函数）
ApprovalHandler = Callable[[ApprovalRequest], Any]


class StreamEvent(BaseModel):
    """CLI 与未来 Web SSE 共用的标准化流式事件。"""

    event_type: StreamEventType
    agent_name: str = ""
    stage: str = ""
    content: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


async def _ask_approval(handler: Optional[ApprovalHandler], req: ApprovalRequest) -> bool:
    """调用同步或异步审批处理器；未提供处理器时默认保守拒绝高危操作。"""
    if handler is None:
        return False
    res = handler(req)
    if inspect.isawaitable(res):
        return bool(await res)
    return bool(res)


def _extract_injected_display(raw_item: Any) -> tuple[str, list[str]]:
    """提取运行中追加问题的展示文本与图片 URL 列表（内核零 Web 依赖）。"""
    if isinstance(raw_item, dict):
        text = str(raw_item.get("content") or raw_item.get("text") or "").strip()
        raw_imgs = raw_item.get("images")
        imgs = [str(u) for u in raw_imgs] if isinstance(raw_imgs, list) else []
        if not text and imgs:
            text = "请阅读我上传的图片内容并进行分析。"
        return text, imgs
    return str(raw_item or "").strip(), []


def _extract_injected_files(raw_item: Any) -> list[dict[str, Any]]:
    if isinstance(raw_item, dict):
        raw_files = raw_item.get("files")
        if isinstance(raw_files, list):
            return [dict(f) for f in raw_files if isinstance(f, dict)]
    return []


def _build_coexecution_input_items(
    batch: list[Any],
    *,
    original_in_progress: bool,
) -> list[dict[str, Any]]:
    """将运行中追加的新问题包装为“绝不覆盖原问题、新老一并完成”的续跑输入消息列表。"""
    if original_in_progress:
        header = (
            "【运行中顺带追加的新问题（严禁打断、覆盖或放弃原问题）】\n"
            "用户在你处理上一个问题的过程中补充了以下新问题。请不要放弃、覆盖或遗漏原问题，"
            "务必把原问题与下面追加的新问题一并完整执行，并在最终回答中清晰分点分别给出完整结果：\n\n"
        )
    else:
        header = (
            "【紧接上文追加的新问题（保留原有成果并继续执行）】\n"
            "请基于上方已经完成的原问题上下文与成果（若原问题仍有未收口处也请一并补齐），"
            "完整执行并清晰回答用户刚刚追加的以下新问题：\n\n"
        )

    items: list[dict[str, Any]] = []
    for idx, raw_item in enumerate(batch):
        prefix = header if idx == 0 else "【同轮继续追加的新问题（与前述任务一并完整完成）】\n\n"
        if isinstance(raw_item, dict):
            prebuilt = raw_item.get("input_item")
            model_text = str(
                raw_item.get("model_content") or raw_item.get("content") or raw_item.get("text") or ""
            ).strip()
            if isinstance(prebuilt, dict):
                cloned = dict(prebuilt)
                c = cloned.get("content")
                if isinstance(c, list):
                    new_parts: list[Any] = []
                    injected_prefix = False
                    for part in c:
                        if (
                            not injected_prefix
                            and isinstance(part, dict)
                            and part.get("type") in ("input_text", "text")
                        ):
                            p_copy = dict(part)
                            p_copy["text"] = f"{prefix}{p_copy.get('text') or model_text}"
                            new_parts.append(p_copy)
                            injected_prefix = True
                        else:
                            new_parts.append(part)
                    if not injected_prefix:
                        new_parts.insert(0, {"type": "input_text", "text": f"{prefix}{model_text}"})
                    cloned["content"] = new_parts
                elif isinstance(c, str):
                    cloned["content"] = f"{prefix}{c}"
                items.append(cloned)
                continue
            if model_text:
                items.append({"role": "user", "content": f"{prefix}{model_text}"})
        else:
            txt = str(raw_item or "").strip()
            if txt:
                items.append({"role": "user", "content": f"{prefix}{txt}"})
    return items


async def stream_agent_turn(
    starting_agent: Agent[RunState],
    run_input: str | list[Any],
    *,
    run_state: RunState,
    max_turns: Optional[int] = None,
    segment_max_turns: Optional[int] = None,
    hitl_policy: Optional[HitlPolicy] = None,
    approval_handler: Optional[ApprovalHandler] = None,
    apply_human_style: bool = True,
    auto_compact: bool = True,
    compaction_config: Optional[CompactionConfig] = None,
    compaction_mode: Literal["llm", "rule"] = "llm",
    cancel_event: Optional[asyncio.Event] = None,
    injected_messages: Optional[asyncio.Queue[Any]] = None,
    reset_task_steps: bool = True,
    enable_loop_breaker: bool = True,
    heartbeat_interval_seconds: Optional[float] = None,
    max_turn_reasoning_chars: Optional[int] = None,
    max_turn_reasoning_seconds: Optional[float] = None,
    budget_config: Optional[BudgetConfig] = None,
) -> AsyncIterator[StreamEvent]:
    """流式执行一轮多智能体对话（支持 DeepSeek Harness 分层软硬预算、工具输出前置剪枝、主控与子专家共享记账、运行中无损追加、分段无感续跑、死循环熔断与 HITL 审批续跑）。"""
    exec_mode = str(getattr(run_state, "execution_mode", "standard") or "standard").strip().lower()
    active_budget_cfg = budget_config or resolve_budget_config(
        execution_mode=exec_mode,
        explicit_max_turns=max_turns,
        explicit_segment_max_turns=segment_max_turns,
    )
    resolved_max_turns = active_budget_cfg.max_turns
    if exec_mode == "goal":
        run_state.max_debug_rounds = max(int(getattr(run_state, "max_debug_rounds", 3) or 3), 5)
    resolved_segment_turns = active_budget_cfg.segment_max_turns
    budget_ledger = BudgetLedger(active_budget_cfg)
    resolved_max_reasoning_chars = resolve_max_turn_reasoning_chars(
        max_turn_reasoning_chars, execution_mode=exec_mode
    )
    resolved_max_reasoning_seconds = resolve_max_turn_reasoning_seconds(
        max_turn_reasoning_seconds, execution_mode=exec_mode
    )
    hb_interval = (
        DEFAULT_HEARTBEAT_INTERVAL_SECONDS
        if heartbeat_interval_seconds is None
        else max(0.0, float(heartbeat_interval_seconds))
    )
    active_agent: Agent[RunState] = starting_agent
    run_state.active_agent_name = active_agent.name
    current_input: Any = run_input
    pol = hitl_policy or HitlPolicy()
    final_input_list: list[Any] = []
    full_clean_parts: list[str] = []
    segment_clean_parts: list[str] = []
    max_turns_hit = False
    budget_hard_triggered = False
    budget_hard_dimension: Optional[str] = None
    budget_hard_reason: Optional[str] = None
    mid_run_prune_count = 0
    turns_used = 0
    segment_accumulated_turns = 0
    auto_continuation_segments = 0
    mid_run_compaction_count = 0
    loop_guard = _ToolLoopGuard(
        max_same_search_calls=12 if exec_mode == "goal" else _DEFAULT_MAX_SAME_SEARCH_CALLS,
        max_exploration_streak=48 if exec_mode == "goal" else _DEFAULT_MAX_EXPLORATION_STREAK,
    )
    pending_tool_calls: dict[str, tuple[str, str]] = {}
    pending_tool_order: deque[tuple[str, str]] = deque()
    loop_nudge_count = 0
    reasoning_runaway_count = 0
    loop_breaker_triggered = False
    loop_breaker_final_reason: Optional[str] = None
    captured_history: list[Any] = []
    captured_last_agent: Agent[RunState] = starting_agent
    empty_recovery_attempts = 0
    truncation_continuations = 0
    dsml_recovery_attempts = 0
    executed_tool_names: list[str] = []
    pending_injections: list[dict[str, Any]] = []
    injected_messages_count = 0
    had_any_reasoning = False
    had_any_length_error = False
    had_terminal_error = False
    last_known_history: list[Any] = (
        _strip_orphan_tool_calls(list(run_input))
        if isinstance(run_input, list)
        else [{"role": "user", "content": str(run_input)}]
    )
    if reset_task_steps:
        run_state.task_steps = []
        run_state.task_steps_manual = False
    auto_final_step_added = False
    last_emitted_steps_json = ""

    def _make_task_event(agent_label: str) -> Optional[StreamEvent]:
        nonlocal last_emitted_steps_json
        if not run_state.task_steps:
            return None
        snap = repr(run_state.task_steps)
        if snap == last_emitted_steps_json:
            return None
        last_emitted_steps_json = snap
        return StreamEvent(
            event_type="task_list",
            agent_name=agent_label,
            stage=run_state.current_stage,
            content="",
            metadata={"steps": [dict(s) for s in run_state.task_steps]},
        )

    def _snapshot_partial_input_list(cur_streamed: Any = None) -> list[Any]:
        """打断或异常中断时提取并清洗当前已完成的对话/工具历史，绝不残留悬空 tool_call 或孤立推理块。"""
        raw_items: list[Any] = []
        if cur_streamed is not None:
            try:
                raw_items = list(cur_streamed.to_input_list())
            except Exception:
                raw_items = []
        if not raw_items:
            raw_items = list(last_known_history)
        cleaned = _strip_trailing_orphan_reasoning(_strip_orphan_tool_calls(raw_items))
        return list(cleaned)

    def _ensure_continuable_history(hist: list[Any], nudge_text: str) -> list[Any]:
        """若历史末尾为普通 assistant 文本消息，补一条轻量续接消息，避免部分接口拒绝以 assistant 结尾的请求。"""
        out = list(hist)
        if not out:
            return [{"role": "user", "content": nudge_text}]
        last_item = out[-1]
        last_type = _get_history_field(last_item, "type")
        last_role = _get_history_field(last_item, "role")
        if last_role == "assistant" and last_type not in (
            "function_call",
            "tool_call",
            "function_call_output",
            "tool_call_output",
        ):
            out.append({"role": "user", "content": nudge_text})
        return out

    def _apply_soft_budget_convergence(agent_obj: Agent[RunState]) -> Agent[RunState]:
        """软预算收敛期自适应降低单步输出上限并温和降档思考强度，引导模型体面收尾。"""
        _, m_name, _ = _extract_agent_model_binding(agent_obj)
        stepped = _step_down_model_settings(
            agent_obj.model_settings,
            aggressive=False,
            min_max_tokens=4096,
            model_name=m_name,
        )
        cur_max = getattr(stepped, "max_tokens", None)
        rec_max = budget_ledger.recommended_output_max_tokens(cur_max)
        try:
            stepped = dataclasses.replace(stepped, max_tokens=rec_max)
        except Exception:
            stepped = ModelSettings(
                reasoning=getattr(stepped, "reasoning", None),
                max_tokens=rec_max,
                extra_body=getattr(stepped, "extra_body", None),
            )
        return agent_obj.clone(model_settings=stepped)

    # 两级上下文瘦身（借鉴 DeepSeek Harness）：第一级零 Token 剪枝超长旧工具输出 -> 若仍超限再触发第二级轮次语义压缩
    if auto_compact and isinstance(current_input, list):
        c_cfg = compaction_config or CompactionConfig()
        pre_chars = estimate_history_chars(current_input)
        if c_cfg.enable_tool_result_pruner and pre_chars > int(c_cfg.max_chars * c_cfg.prune_trigger_ratio):
            pruned_list, p_report = prune_oversized_tool_results(
                current_input,
                keep_recent_tool_outputs=c_cfg.prune_keep_recent_outputs,
                max_tool_output_chars=c_cfg.prune_tool_output_max_chars,
            )
            if p_report.pruned:
                current_input = pruned_list
                last_known_history = list(pruned_list)
                mid_run_prune_count += 1
                budget_ledger.record_pruning(p_report.pruned_outputs, p_report.chars_saved)
                tracer = get_active_tracing_processor()
                if tracer is not None:
                    tracer.log_custom_event("context_tool_results_pruned", p_report.model_dump(mode="json"))
                yield StreamEvent(
                    event_type="stage_change",
                    agent_name="ContextCompactor",
                    stage="工具输出前置剪枝",
                    content=(
                        f"已零成本折叠 {p_report.pruned_outputs} 条旧工具输出"
                        f"（{p_report.original_chars} -> {p_report.pruned_chars} 字符，"
                        f"节省 {p_report.chars_saved} 字符，完整保留最近 {p_report.kept_recent_outputs} 条原始输出）。"
                    ),
                    metadata=p_report.model_dump(mode="json"),
                )
        if estimate_history_chars(current_input) > c_cfg.max_chars:
            compact_client, compact_model_name, compact_protocol = _extract_agent_model_binding(active_agent)
            compacted_list, c_report = await compact_history_async(
                current_input,
                config=c_cfg,
                mode=compaction_mode,
                client=compact_client,
                model_name=compact_model_name,
                protocol=compact_protocol,
            )
            if c_report.compacted:
                current_input = compacted_list
                last_known_history = list(compacted_list)
                tracer = get_active_tracing_processor()
                if tracer is not None:
                    tracer.log_custom_event("context_auto_compacted", c_report.model_dump(mode="json"))
                yield StreamEvent(
                    event_type="stage_change",
                    agent_name="ContextCompactor",
                    stage="上下文安全压缩",
                    content=(
                        f"对话历史超过预算阈值，已自动安全压缩前 {c_report.summarized_turns} 轮"
                        f"（{c_report.original_chars} -> {c_report.compacted_chars} 字符，"
                        f"完整保留最近 {c_report.kept_turns} 轮工具调用对，模式={c_report.mode}）。"
                    ),
                    metadata=c_report.model_dump(mode="json"),
                )

    while True:
        if cancel_event is not None and cancel_event.is_set():
            _auto_mark_in_progress_cancelled(run_state.task_steps)
            t_ev = _make_task_event(active_agent.name)
            if t_ev is not None:
                yield t_ev
            yield StreamEvent(
                event_type="cancelled",
                agent_name=active_agent.name,
                stage="已取消",
                content="任务已由用户打断取消。",
                metadata={
                    "partial_content": "".join(full_clean_parts).strip(),
                    "run_state_summary": run_state.compact_summary(),
                    "input_list": _snapshot_partial_input_list(None),
                },
            )
            return

        hard_pre = budget_ledger.check_hard_limit(turns_used=turns_used)
        if hard_pre is not None:
            if hard_pre[0] == "turns":
                max_turns_hit = True
            else:
                budget_hard_triggered = True
                budget_hard_dimension, budget_hard_reason = hard_pre
            if not captured_history:
                captured_history = list(last_known_history)
            break
        remaining_turns = resolved_max_turns - turns_used
        if remaining_turns <= 0:
            max_turns_hit = True
            if not captured_history:
                captured_history = list(last_known_history)
            break
        current_segment_budget = min(resolved_segment_turns, remaining_turns + segment_accumulated_turns)

        text_filter = HumanStyleStreamFilter() if apply_human_style else None
        cancel_watcher: Optional[asyncio.Task[None]] = None
        inject_watcher: Optional[asyncio.Task[None]] = None
        merged_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        iter_had_text_since_last_tool = False
        iter_had_tool_or_handoff = False
        iter_had_reasoning = False
        iter_truncated_by_length = False
        segment_max_turns_hit = False
        need_segment_handoff = False
        segment_llm_turns = 0
        segment_loop_trip_reason: Optional[str] = None
        segment_reasoning_runaway_reason: Optional[str] = None
        segment_budget_hard_dim: Optional[str] = None
        segment_budget_hard_reason: Optional[str] = None
        segment_soft_budget_dim: Optional[str] = None
        segment_soft_budget_reason: Optional[str] = None
        turn_reasoning_chars = 0
        captured_history = []
        captured_last_agent = active_agent
        after_turn_inject_requested = False

        def _sink(payload: dict[str, Any]) -> None:
            merged_queue.put_nowait(("sub", payload))

        sink_token = set_live_event_sink(_sink)
        budget_token = set_active_budget_ledger(budget_ledger)
        perm_token = (
            set_active_permission_mode(pol.permission_mode)
            if pol.permission_mode is not None
            else None
        )
        pump_task: Optional[asyncio.Task[None]] = None
        streamed: Any = None

        def _on_max_turns(err_input: RunErrorHandlerInput[RunState]) -> Optional[RunErrorHandlerResult]:
            nonlocal segment_max_turns_hit, captured_history, captured_last_agent
            segment_max_turns_hit = True
            try:
                captured_history = list(err_input.run_data.history)
            except Exception:
                captured_history = []
            if err_input.run_data.last_agent is not None:
                captured_last_agent = err_input.run_data.last_agent
            # 对纯文本输出 Agent 返回静默结束结果，让当前分段正常收敛后再决定自动续跑或无工具收尾
            if getattr(captured_last_agent, "output_type", None) in (None, str):
                return RunErrorHandlerResult(final_output="", include_in_history=False)
            return None

        try:
            streamed = Runner.run_streamed(
                active_agent,
                current_input,
                context=run_state,
                max_turns=current_segment_budget,
                run_config=RunConfig(tool_not_found_behavior="return_error_to_model"),
                error_handlers={"max_turns": _on_max_turns},
            )

            if cancel_event is not None:
                async def _watch_cancel(target_stream: Any, flag: asyncio.Event) -> None:
                    await flag.wait()
                    try:
                        target_stream.cancel(mode="immediate")
                    except Exception:
                        pass

                cancel_watcher = asyncio.create_task(_watch_cancel(streamed, cancel_event))

            if pending_injections and not (cancel_event is not None and cancel_event.is_set()):
                # 若上一轮因 HITL 审批暂停时已有待并入的追加问题，等待本次审批工具完成后于安全轮次边界合流
                after_turn_inject_requested = True
                try:
                    streamed.cancel(mode="after_turn")
                except Exception:
                    pass

            if injected_messages is not None:
                async def _watch_injections(
                    target_stream: Any,
                    inj_q: asyncio.Queue[Any],
                    c_ev: Optional[asyncio.Event],
                ) -> None:
                    nonlocal after_turn_inject_requested
                    while True:
                        raw_item = await inj_q.get()
                        if c_ev is not None and c_ev.is_set():
                            return
                        batch_raw = [raw_item]
                        while True:
                            try:
                                batch_raw.append(inj_q.get_nowait())
                            except asyncio.QueueEmpty:
                                break
                        for it in batch_raw:
                            record = {"raw": it, "emitted": False}
                            pending_injections.append(record)
                            await merged_queue.put(("inject", record))
                        after_turn_inject_requested = True
                        try:
                            target_stream.cancel(mode="after_turn")
                        except Exception:
                            pass

                inject_watcher = asyncio.create_task(
                    _watch_injections(streamed, injected_messages, cancel_event)
                )

            async def _pump_main() -> None:
                try:
                    async for ev in streamed.stream_events():
                        await merged_queue.put(("main", ev))
                except BaseException as exc:
                    await merged_queue.put(("err", exc))
                finally:
                    await merged_queue.put(("eof", None))

            pump_task = asyncio.create_task(_pump_main())

            wait_started_ts = time.perf_counter()
            last_heartbeat_ts = wait_started_ts
            reasoning_started_ts: Optional[float] = None
            hb_poll_slice = min(1.0, max(0.02, hb_interval / 3.0)) if hb_interval > 0 else 1.0

            def _current_running_tool_name() -> Optional[str]:
                if pending_tool_calls:
                    return next(reversed(pending_tool_calls.values()))[0]
                if pending_tool_order:
                    return pending_tool_order[-1][0]
                return None

            while True:
                try:
                    kind, payload = await asyncio.wait_for(merged_queue.get(), timeout=hb_poll_slice)
                except asyncio.TimeoutError:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    now = time.perf_counter()
                    if (
                        enable_loop_breaker
                        and resolved_max_reasoning_seconds > 0
                        and reasoning_started_ts is not None
                        and not iter_had_text_since_last_tool
                        and not _current_running_tool_name()
                        and (now - reasoning_started_ts) >= resolved_max_reasoning_seconds
                    ):
                        elapsed_r = max(1, int(now - reasoning_started_ts))
                        segment_reasoning_runaway_reason = (
                            f"单轮内部思考持续 {elapsed_r}s（已累积 {turn_reasoning_chars} 字符）仍未输出正式回答或工具调用"
                        )
                        try:
                            streamed.cancel(mode="immediate")
                        except Exception:
                            pass
                        break
                    if hb_interval > 0:
                        if (now - last_heartbeat_ts) >= hb_interval:
                            running_tool = _current_running_tool_name()
                            last_heartbeat_ts = now
                            if running_tool == "ask_user_options":
                                continue
                            elapsed = max(1, int(now - wait_started_ts))
                            if running_tool:
                                tool_label = _describe_tool_step(running_tool)
                                hb_content = f"{active_agent.name} 正在{tool_label}（已耗时 {elapsed}s）..."
                                hb_phase = "tool_execution"
                            else:
                                hb_content = f"{active_agent.name} 正在等待模型推理响应（已耗时 {elapsed}s）..."
                                hb_phase = "llm_wait"
                            yield StreamEvent(
                                event_type="stage_change",
                                agent_name=active_agent.name,
                                stage="进行中",
                                content=hb_content,
                                metadata={
                                    "heartbeat": True,
                                    "phase": hb_phase,
                                    "elapsed_seconds": elapsed,
                                },
                            )
                    continue
                if kind == "eof":
                    break
                if kind == "err":
                    raise payload
                if cancel_event is not None and cancel_event.is_set():
                    break
                if kind == "inject":
                    rec = payload
                    if not rec.get("emitted"):
                        rec["emitted"] = True
                        disp_text, disp_imgs = _extract_injected_display(rec["raw"])
                        if text_filter is not None:
                            flushed = text_filter.flush()
                            if flushed:
                                full_clean_parts.append(flushed)
                                segment_clean_parts.append(flushed)
                                yield StreamEvent(
                                    event_type="text_delta",
                                    agent_name=active_agent.name,
                                    stage=run_state.current_stage,
                                    content=flushed,
                                )
                        yield StreamEvent(
                            event_type="user_injected",
                            agent_name="User",
                            stage="顺带追加",
                            content=disp_text,
                            metadata={
                                "images": disp_imgs,
                                "files": _extract_injected_files(rec["raw"]),
                                "injected": True,
                            },
                        )
                        yield StreamEvent(
                            event_type="stage_change",
                            agent_name=active_agent.name,
                            stage="顺带并入新问题",
                            content="已无损收到追加问题，不打断、不覆盖原问题；当前步骤完成后将一并执行新老问题。",
                            metadata={"injected": True, "non_destructive": True},
                        )
                    continue
                if kind == "sub":
                    wait_started_ts = time.perf_counter()
                    last_heartbeat_ts = wait_started_ts
                    sub_ev = StreamEvent(
                        event_type=payload["event_type"],
                        agent_name=payload.get("agent_name", "SubAgent"),
                        stage=payload.get("stage", "子专家执行"),
                        content=payload.get("content", ""),
                        metadata=payload.get("metadata", {}),
                    )
                    yield sub_ev
                    if (
                        sub_ev.event_type == "tool_call"
                        and reset_task_steps
                        and not run_state.task_steps_manual
                    ):
                        label = _describe_tool_step(sub_ev.content)
                        _push_auto_task_step(run_state.task_steps, label, status="in_progress")
                        t_ev = _make_task_event(sub_ev.agent_name)
                        if t_ev is not None:
                            yield t_ev
                    continue

                event = payload
                if isinstance(event, AgentUpdatedStreamEvent):
                    reasoning_started_ts = None
                    turn_reasoning_chars = 0
                    wait_started_ts = time.perf_counter()
                    last_heartbeat_ts = wait_started_ts
                    new_name = getattr(event.new_agent, "name", "Agent")
                    if new_name != active_agent.name:
                        iter_had_tool_or_handoff = True
                        iter_had_text_since_last_tool = False
                        yield StreamEvent(
                            event_type="agent_handoff",
                            agent_name=new_name,
                            stage=run_state.current_stage,
                            content=f"已由 {active_agent.name} 移交至 {new_name}",
                            metadata={"from": active_agent.name, "to": new_name},
                        )
                        if reset_task_steps and not run_state.task_steps_manual:
                            _push_auto_task_step(
                                run_state.task_steps,
                                f"移交 {new_name} 处理专项任务",
                                status="in_progress",
                            )
                            t_ev = _make_task_event(new_name)
                            if t_ev is not None:
                                yield t_ev
                    active_agent = event.new_agent
                    run_state.active_agent_name = active_agent.name

                elif isinstance(event, RawResponsesStreamEvent) and isinstance(
                    event.data, ResponseTextDeltaEvent
                ):
                    reasoning_started_ts = None
                    turn_reasoning_chars = 0
                    wait_started_ts = time.perf_counter()
                    last_heartbeat_ts = wait_started_ts
                    delta = event.data.delta or ""
                    if not delta:
                        continue
                    if (
                        reset_task_steps
                        and not run_state.task_steps_manual
                        and run_state.task_steps
                        and not auto_final_step_added
                    ):
                        _push_auto_task_step(
                            run_state.task_steps,
                            "整理科研结论与公式排版",
                            status="in_progress",
                        )
                        auto_final_step_added = True
                        t_ev = _make_task_event(active_agent.name)
                        if t_ev is not None:
                            yield t_ev
                    piece = text_filter.feed(delta) if text_filter is not None else delta
                    if piece:
                        if piece.strip():
                            if (
                                not iter_had_text_since_last_tool
                                and segment_clean_parts
                                and not segment_clean_parts[-1].endswith("\n")
                                and not piece.startswith("\n")
                            ):
                                full_clean_parts.append("\n\n")
                                segment_clean_parts.append("\n\n")
                                yield StreamEvent(
                                    event_type="text_delta",
                                    agent_name=active_agent.name,
                                    stage=run_state.current_stage,
                                    content="\n\n",
                                )
                            iter_had_text_since_last_tool = True
                        full_clean_parts.append(piece)
                        segment_clean_parts.append(piece)
                        yield StreamEvent(
                            event_type="text_delta",
                            agent_name=active_agent.name,
                            stage=run_state.current_stage,
                            content=piece,
                        )

                elif isinstance(event, RawResponsesStreamEvent):
                    ev_cls = type(event.data).__name__
                    ev_type = str(getattr(event.data, "type", "") or "")
                    if ev_type in ("response.completed", "response.incomplete"):
                        segment_llm_turns += 1
                        reasoning_started_ts = None
                        turn_reasoning_chars = 0
                        wait_started_ts = time.perf_counter()
                        last_heartbeat_ts = wait_started_ts
                        resp_obj = getattr(event.data, "response", None)
                        if resp_obj is not None:
                            budget_ledger.record_usage_from_response(
                                resp_obj,
                                is_subagent=False,
                                agent_name=active_agent.name,
                            )
                            resp_status = getattr(resp_obj, "status", None)
                            inc_details = getattr(resp_obj, "incomplete_details", None)
                            inc_reason = getattr(inc_details, "reason", None) if inc_details is not None else None
                            iter_truncated_by_length = bool(
                                resp_status == "incomplete" or inc_reason == "max_output_tokens"
                            )
                        hard_live = budget_ledger.check_hard_limit(turns_used=turns_used + segment_llm_turns)
                        if hard_live is not None and hard_live[0] in ("tokens", "time"):
                            segment_budget_hard_dim, segment_budget_hard_reason = hard_live
                            try:
                                streamed.cancel(mode="after_turn")
                            except Exception:
                                pass
                        elif not segment_soft_budget_reason:
                            soft_live = budget_ledger.check_soft_threshold(turns_used=turns_used + segment_llm_turns)
                            if soft_live is not None and soft_live[0] in ("tokens", "time"):
                                segment_soft_budget_dim, segment_soft_budget_reason = soft_live
                                try:
                                    streamed.cancel(mode="after_turn")
                                except Exception:
                                    pass
                    if "Reasoning" in ev_cls or "FunctionCallArgumentsDelta" in ev_cls:
                        now = time.perf_counter()
                        if "Reasoning" in ev_cls:
                            iter_had_reasoning = True
                            had_any_reasoning = True
                            if reasoning_started_ts is None:
                                reasoning_started_ts = now
                        r_delta = getattr(event.data, "delta", None) if "Reasoning" in ev_cls else None
                        if isinstance(r_delta, str) and r_delta:
                            turn_reasoning_chars += len(r_delta)
                            wait_started_ts = now
                            last_heartbeat_ts = now
                            yield StreamEvent(
                                event_type="thinking",
                                agent_name=active_agent.name,
                                stage="思考过程",
                                content=r_delta,
                            )
                            if enable_loop_breaker and not iter_had_text_since_last_tool:
                                elapsed_r = (now - reasoning_started_ts) if reasoning_started_ts is not None else 0.0
                                chars_exceeded = (
                                    resolved_max_reasoning_chars > 0
                                    and turn_reasoning_chars >= resolved_max_reasoning_chars
                                )
                                secs_exceeded = (
                                    resolved_max_reasoning_seconds > 0
                                    and elapsed_r >= resolved_max_reasoning_seconds
                                )
                                if chars_exceeded or secs_exceeded:
                                    segment_reasoning_runaway_reason = (
                                        f"单轮内部思考过长（已累积 {turn_reasoning_chars} 字符 / {max(1, int(elapsed_r))}s 仍未输出正式回答或工具调用）"
                                    )
                                    try:
                                        streamed.cancel(mode="immediate")
                                    except Exception:
                                        pass
                                    break
                            continue
                        if reasoning_started_ts is None:
                            reasoning_started_ts = now
                        elif hb_interval > 0 and (now - last_heartbeat_ts) >= hb_interval:
                            elapsed = max(1, int(now - reasoning_started_ts))
                            last_heartbeat_ts = now
                            phase = "生成工具参数" if "FunctionCall" in ev_cls else "深度推理规划"
                            yield StreamEvent(
                                event_type="stage_change",
                                agent_name=active_agent.name,
                                stage="进行中",
                                content=f"{active_agent.name} 正在{phase}（已耗时 {elapsed}s）...",
                                metadata={
                                    "heartbeat": True,
                                    "phase": "tool_args" if "FunctionCall" in ev_cls else "reasoning",
                                    "elapsed_seconds": elapsed,
                                },
                            )

                elif isinstance(event, RunItemStreamEvent):
                    reasoning_started_ts = None
                    turn_reasoning_chars = 0
                    wait_started_ts = time.perf_counter()
                    last_heartbeat_ts = wait_started_ts
                    if event.name == "tool_called" and isinstance(event.item, ToolCallItem):
                        if text_filter is not None:
                            flushed = text_filter.flush()
                            if flushed:
                                full_clean_parts.append(flushed)
                                segment_clean_parts.append(flushed)
                                yield StreamEvent(
                                    event_type="text_delta",
                                    agent_name=active_agent.name,
                                    stage=run_state.current_stage,
                                    content=flushed,
                                )
                        iter_had_tool_or_handoff = True
                        iter_had_text_since_last_tool = False
                        raw = event.item.raw_item
                        t_name = str(
                            getattr(raw, "name", None)
                            or getattr(event.item, "_resolved_tool_name", "unknown_tool")
                        )
                        t_args = str(getattr(raw, "arguments", ""))
                        t_call_id = str(getattr(raw, "call_id", "") or getattr(raw, "id", "") or "")
                        if t_name and t_name != "unknown_tool":
                            executed_tool_names.append(t_name)
                        if t_call_id:
                            pending_tool_calls[t_call_id] = (t_name, t_args)
                        else:
                            pending_tool_order.append((t_name, t_args))
                        yield StreamEvent(
                            event_type="tool_call",
                            agent_name=active_agent.name,
                            stage=run_state.current_stage,
                            content=t_name,
                            metadata={"arguments": t_args[:240]},
                        )
                        if (
                            reset_task_steps
                            and not run_state.task_steps_manual
                            and t_name != "update_task_checklist"
                        ):
                            label = _describe_tool_step(t_name)
                            _push_auto_task_step(run_state.task_steps, label, status="in_progress")
                            t_ev = _make_task_event(active_agent.name)
                            if t_ev is not None:
                                yield t_ev
                    elif event.name == "tool_output" and isinstance(event.item, ToolCallOutputItem):
                        iter_had_tool_or_handoff = True
                        iter_had_text_since_last_tool = False
                        out_raw_item = event.item.raw_item
                        out_call_id = (
                            str(out_raw_item.get("call_id", "") or "")
                            if isinstance(out_raw_item, dict)
                            else str(getattr(out_raw_item, "call_id", "") or "")
                        )
                        if out_call_id and out_call_id in pending_tool_calls:
                            called_name, called_args = pending_tool_calls.pop(out_call_id)
                        elif pending_tool_order:
                            called_name, called_args = pending_tool_order.popleft()
                        elif pending_tool_calls:
                            first_cid = next(iter(pending_tool_calls))
                            called_name, called_args = pending_tool_calls.pop(first_cid)
                        else:
                            # 兜底：从当前流式上下文历史按 call_id 反查真实工具名与参数，防止误判 unknown_tool
                            called_name, called_args = "unknown_tool", ""
                            if out_call_id and streamed is not None:
                                try:
                                    for h_item in reversed(streamed.to_input_list()):
                                        if _get_history_field(h_item, "type") in ("function_call", "tool_call"):
                                            h_cid = str(_get_history_field(h_item, "call_id", "") or "")
                                            if h_cid == out_call_id:
                                                called_name = str(_get_history_field(h_item, "name", "") or "unknown_tool")
                                                called_args = str(_get_history_field(h_item, "arguments", "") or "")
                                                break
                                except Exception:
                                    pass
                        out_preview = str(event.item.output)[:240]
                        yield StreamEvent(
                            event_type="tool_result",
                            agent_name=active_agent.name,
                            stage=run_state.current_stage,
                            content=out_preview,
                        )
                        if enable_loop_breaker:
                            trip_reason = loop_guard.observe(called_name, called_args, event.item.output)
                            if trip_reason and not segment_loop_trip_reason:
                                segment_loop_trip_reason = trip_reason
                            if segment_loop_trip_reason and not pending_tool_calls and not pending_tool_order:
                                try:
                                    streamed.cancel(mode="immediate")
                                except Exception:
                                    pass
                        if run_state.task_steps_manual:
                            t_ev = _make_task_event(active_agent.name)
                            if t_ev is not None:
                                yield t_ev
                        elif reset_task_steps and run_state.task_steps:
                            _auto_mark_in_progress_done(run_state.task_steps)
                            t_ev = _make_task_event(active_agent.name)
                            if t_ev is not None:
                                yield t_ev

            if text_filter is not None:
                tail = text_filter.flush()
                if tail:
                    if tail.strip():
                        iter_had_text_since_last_tool = True
                    full_clean_parts.append(tail)
                    segment_clean_parts.append(tail)
                    yield StreamEvent(
                        event_type="text_delta",
                        agent_name=active_agent.name,
                        stage=run_state.current_stage,
                        content=tail,
                    )

            if cancel_event is not None and cancel_event.is_set():
                _auto_mark_in_progress_cancelled(run_state.task_steps)
                t_ev = _make_task_event(active_agent.name)
                if t_ev is not None:
                    yield t_ev
                yield StreamEvent(
                    event_type="cancelled",
                    agent_name=active_agent.name,
                    stage="已取消",
                    content="任务已由用户打断取消。",
                    metadata={
                        "partial_content": "".join(full_clean_parts).strip(),
                        "run_state_summary": run_state.compact_summary(),
                        "input_list": _snapshot_partial_input_list(streamed),
                    },
                )
                return

            # 单轮纯思考过长失控熔断：立即打断冗长内部独白、降档思考强度，基于已收集证据直接收束回答
            if segment_reasoning_runaway_reason:
                turns_used += max(1, segment_llm_turns)
                segment_accumulated_turns = 0
                raw_r_hist: list[Any] = []
                if streamed is not None:
                    try:
                        raw_r_hist = list(streamed.to_input_list())
                    except Exception:
                        raw_r_hist = []
                base_hist = (
                    _strip_trailing_orphan_reasoning(_strip_orphan_tool_calls(raw_r_hist))
                    or list(last_known_history)
                )
                last_known_history = list(base_hist)
                _, active_m_name, _ = _extract_agent_model_binding(active_agent)
                next_ms = _step_down_model_settings(
                    active_agent.model_settings,
                    aggressive=True,
                    min_max_tokens=16384,
                    model_name=active_m_name,
                )
                active_agent = active_agent.clone(model_settings=next_ms)
                reasoning_runaway_count += 1
                pending_tool_calls.clear()
                pending_tool_order.clear()
                tracer = get_active_tracing_processor()
                if tracer is not None:
                    tracer.log_custom_event(
                        "reasoning_runaway_breaker",
                        {
                            "agent_name": active_agent.name,
                            "reason": segment_reasoning_runaway_reason,
                            "turns_used": turns_used,
                            "attempt": reasoning_runaway_count,
                            "had_tool_evidence": bool(iter_had_tool_or_handoff or turns_used > 1),
                        },
                    )
                if not iter_had_tool_or_handoff and reasoning_runaway_count == 1 and turns_used <= 1:
                    yield StreamEvent(
                        event_type="stage_change",
                        agent_name=active_agent.name,
                        stage="思考过长自动收敛",
                        content=(
                            f"检测到 {active_agent.name} {segment_reasoning_runaway_reason}，"
                            "已自动降低思考强度并催促直接作答..."
                        ),
                        metadata={
                            "reasoning_runaway": True,
                            "action": "nudge",
                            "reason": segment_reasoning_runaway_reason,
                        },
                    )
                    current_input = _ensure_continuable_history(
                        base_hist,
                        "你上一轮内部思考过长且尚未输出正式回答。请大幅精简思考，直接给出清晰、可执行的回答（必要时仅调用最核心的 1-2 个工具）。",
                    )
                    continue
                loop_breaker_triggered = True
                loop_breaker_final_reason = segment_reasoning_runaway_reason
                captured_history = list(base_hist)
                captured_last_agent = active_agent
                break

            # 死循环 / 连续报错 / 过度发散检索熔断处理：首次介入降档纠偏收敛，二次仍不收敛则关闭工具直接总结交付
            if segment_loop_trip_reason:
                turns_used += max(1, segment_llm_turns)
                segment_accumulated_turns = 0
                raw_loop_hist: list[Any] = []
                if streamed is not None:
                    try:
                        raw_loop_hist = list(streamed.to_input_list())
                    except Exception:
                        raw_loop_hist = []
                base_hist = (
                    _strip_trailing_orphan_reasoning(_strip_orphan_tool_calls(raw_loop_hist))
                    or list(last_known_history)
                )
                last_known_history = list(base_hist)
                tracer = get_active_tracing_processor()
                if loop_nudge_count < _MAX_LOOP_BREAKER_NUDGES and turns_used < resolved_max_turns:
                    loop_nudge_count += 1
                    loop_guard.reset()
                    pending_tool_calls.clear()
                    pending_tool_order.clear()
                    _, active_m_name, _ = _extract_agent_model_binding(active_agent)
                    next_ms = _step_down_model_settings(
                        active_agent.model_settings,
                        aggressive=False,
                        min_max_tokens=16384,
                        model_name=active_m_name,
                    )
                    active_agent = active_agent.clone(model_settings=next_ms)
                    if tracer is not None:
                        tracer.log_custom_event(
                            "loop_breaker_nudge",
                            {
                                "agent_name": active_agent.name,
                                "attempt": loop_nudge_count,
                                "reason": segment_loop_trip_reason,
                                "turns_used": turns_used,
                            },
                        )
                    yield StreamEvent(
                        event_type="stage_change",
                        agent_name=active_agent.name,
                        stage="死循环熔断纠偏",
                        content=(
                            f"检测到执行疑似陷入重复或过度发散排查（{segment_loop_trip_reason}），"
                            "已自动降档思考强度并收敛至基于现有证据直接作答..."
                        ),
                        metadata={
                            "loop_breaker": True,
                            "action": "nudge",
                            "reason": segment_loop_trip_reason,
                            "nudge_attempt": loop_nudge_count,
                        },
                    )
                    nudge_msg = (
                        f"【系统死循环熔断纠偏】检测到当前执行已出现重复停滞或过度发散检索（{segment_loop_trip_reason}）。"
                        "请立刻停止继续重复检索或零碎排查：如果你已经掌握足够支撑核心结论的证据，请直接、完整、结构化地回答用户问题并给出明确的第一步建议；"
                        "若确实因报错受阻，请切换完全不同的思路或向用户说明具体卡点。"
                    )
                    current_input = list(base_hist) + [{"role": "user", "content": nudge_msg}]
                    continue
                loop_breaker_triggered = True
                loop_breaker_final_reason = segment_loop_trip_reason
                captured_history = list(base_hist)
                captured_last_agent = active_agent
                if tracer is not None:
                    tracer.log_custom_event(
                        "loop_breaker_hard_stop",
                        {
                            "agent_name": active_agent.name,
                            "reason": segment_loop_trip_reason,
                            "turns_used": turns_used,
                        },
                    )
                break

            # Token 或墙钟时长硬预算止损：若模型已在当前步输出完整最终回答则直接正常结束；否则切入无工具收尾总结
            if segment_budget_hard_reason:
                turns_used += max(1, segment_llm_turns)
                segment_accumulated_turns = 0
                raw_b_hist: list[Any] = []
                if streamed is not None:
                    try:
                        raw_b_hist = list(streamed.to_input_list())
                    except Exception:
                        raw_b_hist = []
                base_hist = (
                    _strip_trailing_orphan_reasoning(_strip_orphan_tool_calls(raw_b_hist))
                    or list(last_known_history)
                )
                last_known_history = list(base_hist)
                last_b_type = _get_history_field(base_hist[-1], "type") if base_hist else None
                already_answered = (
                    iter_had_text_since_last_tool
                    and not segment_max_turns_hit
                    and last_b_type not in ("function_call_output", "tool_call_output")
                )
                if already_answered:
                    final_input_list = list(base_hist)
                    break
                budget_hard_triggered = True
                budget_hard_dimension = segment_budget_hard_dim
                budget_hard_reason = segment_budget_hard_reason
                captured_history = list(base_hist)
                captured_last_agent = active_agent
                tracer = get_active_tracing_processor()
                if tracer is not None:
                    tracer.log_custom_event(
                        "budget_hard_stop",
                        {
                            "agent_name": active_agent.name,
                            "dimension": budget_hard_dimension,
                            "reason": budget_hard_reason,
                            "budget": budget_ledger.snapshot(),
                        },
                    )
                break

            # 软预算收敛（Token / 时长在段内首次超过 80%）：仅当模型尚未完成最终作答时注入收敛提示并降档输出继续收尾
            if segment_soft_budget_reason and not segment_max_turns_hit:
                raw_s_hist: list[Any] = []
                if streamed is not None:
                    try:
                        raw_s_hist = list(streamed.to_input_list())
                    except Exception:
                        raw_s_hist = []
                base_hist = (
                    _strip_trailing_orphan_reasoning(_strip_orphan_tool_calls(raw_s_hist))
                    or list(last_known_history)
                )
                last_hist_type = _get_history_field(base_hist[-1], "type") if base_hist else None
                still_needs_wrap = (
                    not iter_had_text_since_last_tool
                    or last_hist_type in ("function_call_output", "tool_call_output")
                )
                if still_needs_wrap:
                    turns_used += max(1, segment_llm_turns)
                    segment_accumulated_turns = 0
                    last_known_history = list(base_hist)
                    active_agent = _apply_soft_budget_convergence(active_agent)
                    budget_ledger.set_turns_used(turns_used)
                    tracer = get_active_tracing_processor()
                    if tracer is not None:
                        tracer.log_custom_event(
                            "budget_soft_convergence_nudge",
                            {
                                "agent_name": active_agent.name,
                                "dimension": segment_soft_budget_dim,
                                "reason": segment_soft_budget_reason,
                                "budget": budget_ledger.snapshot(),
                            },
                        )
                    yield StreamEvent(
                        event_type="stage_change",
                        agent_name=active_agent.name,
                        stage="软预算收敛提示",
                        content=(
                            f"资源预算进入软收敛区（{segment_soft_budget_reason}），"
                            "已自动压低单步输出上限并引导智能体停止发散、优先收尾交付..."
                        ),
                        metadata={
                            "soft_budget_nudge": True,
                            "dimension": segment_soft_budget_dim,
                            "reason": segment_soft_budget_reason,
                            "budget_summary": budget_ledger.snapshot(),
                        },
                    )
                    current_input = list(base_hist) + [
                        {
                            "role": "user",
                            "content": budget_ledger.build_soft_convergence_prompt(segment_soft_budget_reason),
                        }
                    ]
                    pending_tool_calls.clear()
                    pending_tool_order.clear()
                    continue

            if segment_max_turns_hit:
                if not captured_history and streamed is not None:
                    try:
                        captured_history = list(streamed.to_input_list())
                    except Exception:
                        captured_history = []
                need_segment_handoff = True
            else:
                # 检查是否触发了 SDK 原生 HITL 人工审批中断
                sdk_state = streamed.to_state()
                interruptions = sdk_state.get_interruptions()
                if interruptions:
                    tracer = get_active_tracing_processor()
                    for intr in interruptions:
                        raw_item = getattr(intr, "raw_item", intr)
                        t_name = str(getattr(intr, "name", None) or getattr(raw_item, "name", "unknown_tool"))
                        t_args = getattr(intr, "arguments", None)
                        if t_args is None:
                            t_args = getattr(raw_item, "arguments", "{}")
                        t_args_str = (
                            json.dumps(t_args, ensure_ascii=False)
                            if isinstance(t_args, (dict, list))
                            else str(t_args if t_args is not None else "{}")
                        )
                        call_id = str(getattr(raw_item, "call_id", "") or getattr(intr, "call_id", ""))
                        req = evaluate_hitl_approval(t_name, t_args, policy=pol, call_id=call_id)
                        if req is None:
                            # SDK 0.25 在模型省略可选默认参数或 int->float 类型转换时可能保守触发 prepared.unchanged 中断；
                            # 若经 HitlPolicy 确定性判定属于放行调用，静默放行并保留该 call_id 的真实工具名/参数供续跑后熔断器精确核对。
                            if call_id:
                                pending_tool_calls[call_id] = (t_name, t_args_str)
                            else:
                                pending_tool_order.append((t_name, t_args_str))
                            sdk_state.approve(intr)
                            continue
                        yield StreamEvent(
                            event_type="approval_required",
                            agent_name=active_agent.name,
                            stage=run_state.current_stage,
                            content=req.reason,
                            metadata=req.model_dump(mode="json"),
                        )
                        approved = await _ask_approval(approval_handler, req)
                        if tracer is not None:
                            tracer.log_custom_event(
                                "hitl_decision",
                                {"tool_name": req.tool_name, "approved": approved, "risk_level": req.risk_level},
                            )
                        if approved:
                            if call_id:
                                pending_tool_calls[call_id] = (t_name, t_args_str)
                            else:
                                pending_tool_order.append((t_name, t_args_str))
                            sdk_state.approve(intr)
                        else:
                            if call_id:
                                pending_tool_calls.pop(call_id, None)
                            sdk_state.reject(intr)
                    # 保留本轮已消耗的 LLM 轮次计数，带着审批决定无缝恢复中断的 SDK 状态继续流式运行
                    turns_used += segment_llm_turns
                    segment_accumulated_turns += segment_llm_turns
                    current_input = sdk_state
                    continue

                turns_used += max(1, segment_llm_turns)
                segment_accumulated_turns = 0
                final_input_list = _strip_orphan_tool_calls(streamed.to_input_list())
                last_known_history = list(final_input_list)
                raw_final_out = str(getattr(streamed, "final_output", "") or "").strip()
                sanitized_final_out, final_out_had_leaked = strip_leaked_tool_markup(raw_final_out)
                iter_saw_leaked_tool = bool(
                    (text_filter is not None and text_filter.saw_leaked_tool_markup)
                    or final_out_had_leaked
                )
                if not iter_had_text_since_last_tool and sanitized_final_out:
                    fallback = (
                        clean_human_style_text(sanitized_final_out)
                        if apply_human_style
                        else sanitized_final_out
                    )
                    if fallback:
                        if segment_clean_parts and not segment_clean_parts[-1].endswith("\n"):
                            full_clean_parts.append("\n\n")
                            segment_clean_parts.append("\n\n")
                            yield StreamEvent(
                                event_type="text_delta",
                                agent_name=active_agent.name,
                                stage=run_state.current_stage,
                                content="\n\n",
                            )
                        full_clean_parts.append(fallback)
                        segment_clean_parts.append(fallback)
                        iter_had_text_since_last_tool = True
                        yield StreamEvent(
                            event_type="text_delta",
                            agent_name=active_agent.name,
                            stage=run_state.current_stage,
                            content=fallback,
                        )

                # 在结束本轮前再排空一次实时追加队列，杜绝极短时间窗漏收
                if injected_messages is not None:
                    while True:
                        try:
                            late_item = injected_messages.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        pending_injections.append({"raw": late_item, "emitted": False})

                # 无损并入运行中追加的新问题：保留原问题全部历史与当前专员，不打断不覆盖，新老一并完成
                if pending_injections:
                    if getattr(streamed, "current_agent", None) is not None:
                        active_agent = streamed.current_agent
                        run_state.active_agent_name = active_agent.name
                    batch_records = list(pending_injections)
                    pending_injections.clear()
                    for rec in batch_records:
                        if not rec.get("emitted"):
                            rec["emitted"] = True
                            disp_text, disp_imgs = _extract_injected_display(rec["raw"])
                            yield StreamEvent(
                                event_type="user_injected",
                                agent_name="User",
                                stage="顺带追加",
                                content=disp_text,
                                metadata={
                                    "images": disp_imgs,
                                    "files": _extract_injected_files(rec["raw"]),
                                    "injected": True,
                                },
                            )
                    base_hist = (
                        _strip_trailing_orphan_reasoning(final_input_list)
                        or list(last_known_history)
                    )
                    last_hist_type = (
                        _get_history_field(base_hist[-1], "type") if base_hist else None
                    )
                    original_still_running = bool(
                        after_turn_inject_requested
                        and (
                            not iter_had_text_since_last_tool
                            or last_hist_type in ("function_call_output", "tool_call_output")
                        )
                    )
                    coexec_items = _build_coexecution_input_items(
                        [rec["raw"] for rec in batch_records],
                        original_in_progress=original_still_running,
                    )
                    next_hist = list(base_hist) + coexec_items
                    injected_messages_count += len(batch_records)
                    tracer = get_active_tracing_processor()
                    if tracer is not None:
                        tracer.log_custom_event(
                            "mid_run_user_messages_merged",
                            {
                                "agent_name": active_agent.name,
                                "count": len(batch_records),
                                "original_in_progress": original_still_running,
                                "turns_used": turns_used,
                            },
                        )
                    if reset_task_steps and not run_state.task_steps_manual:
                        _push_auto_task_step(
                            run_state.task_steps,
                            f"一并执行原问题与追加新问题（+{len(batch_records)}）",
                            status="in_progress",
                        )
                        t_ev = _make_task_event(active_agent.name)
                        if t_ev is not None:
                            yield t_ev
                    yield StreamEvent(
                        event_type="stage_change",
                        agent_name=active_agent.name,
                        stage="新老问题一并执行",
                        content=(
                            f"已将 {len(batch_records)} 条追加新问题无损并入上下文，继续完整执行原问题与新问题。"
                        ),
                        metadata={
                            "injected_merged": True,
                            "merged_count": len(batch_records),
                            "original_in_progress": original_still_running,
                        },
                    )
                    current_input = next_hist
                    last_known_history = list(next_hist)
                    segment_clean_parts.clear()
                    empty_recovery_attempts = 0
                    truncation_continuations = 0
                    loop_guard.reset()
                    pending_tool_calls.clear()
                    pending_tool_order.clear()
                    continue

                # 自愈路径 1：模型将工具调用以 DSML / XML 纯文本形式泄露到正文（导致未真正触发工具、任务半路结束）-> 清理泄露标记并自动纠偏续跑
                if (
                    iter_saw_leaked_tool
                    and dsml_recovery_attempts < _MAX_DSML_RECOVERY_RETRIES
                    and turns_used < resolved_max_turns
                ):
                    dsml_recovery_attempts += 1
                    base_hist = (
                        _strip_trailing_leaked_tool_assistant(
                            _strip_trailing_orphan_reasoning(final_input_list)
                        )
                        or list(last_known_history)
                    )
                    last_known_history = list(base_hist)
                    tracer = get_active_tracing_processor()
                    if tracer is not None:
                        tracer.log_custom_event(
                            "leaked_tool_markup_auto_recovery",
                            {
                                "agent_name": active_agent.name,
                                "attempt": dsml_recovery_attempts,
                                "had_clean_text": iter_had_text_since_last_tool,
                                "preview": (
                                    text_filter.leaked_tool_preview[:200]
                                    if text_filter is not None and text_filter.leaked_tool_preview
                                    else raw_final_out[:200]
                                ),
                            },
                        )
                    yield StreamEvent(
                        event_type="stage_change",
                        agent_name=active_agent.name,
                        stage="工具调用格式自动恢复",
                        content=(
                            f"检测到 {active_agent.name} 将工具调用误以 DSML/XML 文本形式输出，"
                            f"系统已拦截原始标记并自动要求模型通过标准工具接口继续执行（第 {dsml_recovery_attempts}/{_MAX_DSML_RECOVERY_RETRIES} 次）..."
                        ),
                        metadata={
                            "dsml_recovery_attempt": dsml_recovery_attempts,
                            "reason": "leaked_tool_markup",
                        },
                    )
                    if full_clean_parts and not full_clean_parts[-1].endswith("\n"):
                        full_clean_parts.append("\n\n")
                        yield StreamEvent(
                            event_type="text_delta",
                            agent_name=active_agent.name,
                            stage=run_state.current_stage,
                            content="\n\n",
                        )
                    dsml_nudge = (
                        "【系统工具调用格式纠偏】你上一条输出把工具调用以 DSML 或 XML 原始文本标记"
                        "（例如 <｜DSML｜ calls>、<tool_call>）直接写进了正文中，系统无法据此执行工具，任务尚未完成。"
                        "严禁手写任何 DSML/XML 工具标签：若仍需执行工具，请严格通过标准 Function Calling 结构化工具接口发起调用；"
                        "若所有步骤已全部完成，请直接用自然清晰的中文向用户总结结果与文件路径。"
                    )
                    current_input = list(base_hist) + [{"role": "user", "content": dsml_nudge}]
                    pending_tool_calls.clear()
                    pending_tool_order.clear()
                    continue

                # 自愈路径 2：模型仅输出内部思考（reasoning-only）或工具/交接后静默返回空正文 -> 自动降档思考强度无损续跑
                if not iter_had_text_since_last_tool and not sanitized_final_out:
                    if empty_recovery_attempts < _MAX_EMPTY_RESPONSE_RETRIES:
                        empty_recovery_attempts += 1
                        base_hist = _strip_trailing_orphan_reasoning(final_input_list) or list(last_known_history)
                        _, active_m_name, _ = _extract_agent_model_binding(active_agent)
                        next_ms = _step_down_model_settings(
                            active_agent.model_settings,
                            aggressive=(empty_recovery_attempts >= 2 or iter_had_reasoning),
                            min_max_tokens=16384,
                            model_name=active_m_name,
                        )
                        active_agent = active_agent.clone(model_settings=next_ms)
                        tracer = get_active_tracing_processor()
                        if tracer is not None:
                            tracer.log_custom_event(
                                "empty_response_auto_recovery",
                                {
                                    "agent_name": active_agent.name,
                                    "attempt": empty_recovery_attempts,
                                    "had_reasoning": iter_had_reasoning,
                                    "had_tool_or_handoff": iter_had_tool_or_handoff,
                                },
                            )
                        yield StreamEvent(
                            event_type="stage_change",
                            agent_name=active_agent.name,
                            stage="自动续跑恢复",
                            content=(
                                f"检测到 {active_agent.name} 上一轮仅完成内部思考、尚未输出正式回复，"
                                f"正在自动降低思考强度并续跑（第 {empty_recovery_attempts}/{_MAX_EMPTY_RESPONSE_RETRIES} 次）..."
                            ),
                            metadata={
                                "recovery_attempt": empty_recovery_attempts,
                                "reason": "reasoning_only_or_empty",
                            },
                        )
                        if full_clean_parts and not full_clean_parts[-1].endswith("\n"):
                            full_clean_parts.append("\n\n")
                            yield StreamEvent(
                                event_type="text_delta",
                                agent_name=active_agent.name,
                                stage=run_state.current_stage,
                                content="\n\n",
                            )
                        nudge = (
                            "你刚刚执行完工具调用或专员交接后仅进行了内部思考，尚未向用户输出最终回答。"
                            "请直接基于已获取的真实结果，完整、清晰地回答用户问题，或继续调用所需工具推进，切勿空回复。"
                            if iter_had_tool_or_handoff
                            else "上一轮仅进行了内部思考，未向用户输出正式回答或工具调用。"
                            "请立即收束思路，直接给出完整清晰的回答或调用所需工具推进任务，切勿空回复。"
                        )
                        current_input = list(base_hist) + [{"role": "user", "content": nudge}]
                        pending_tool_calls.clear()
                        pending_tool_order.clear()
                        continue

                # 自愈路径 2：回答中途因 finish_reason='length'（max_output_tokens）被截断 -> 自动无缝续写剩余部分
                if (
                    iter_truncated_by_length
                    and iter_had_text_since_last_tool
                    and truncation_continuations < _MAX_TRUNCATION_CONTINUATIONS
                ):
                    truncation_continuations += 1
                    base_hist = _strip_trailing_orphan_reasoning(final_input_list) or list(last_known_history)
                    _, active_m_name, _ = _extract_agent_model_binding(active_agent)
                    next_ms = _step_down_model_settings(
                        active_agent.model_settings,
                        aggressive=True,
                        min_max_tokens=16384,
                        model_name=active_m_name,
                    )
                    active_agent = active_agent.clone(model_settings=next_ms)
                    tracer = get_active_tracing_processor()
                    if tracer is not None:
                        tracer.log_custom_event(
                            "length_truncation_auto_continuation",
                            {
                                "agent_name": active_agent.name,
                                "attempt": truncation_continuations,
                            },
                        )
                    yield StreamEvent(
                        event_type="stage_change",
                        agent_name=active_agent.name,
                        stage="自动续写完整回答",
                        content=(
                            f"检测到本轮回答触及单次输出长度上限，"
                            f"正在自动无缝续写剩余内容（第 {truncation_continuations}/{_MAX_TRUNCATION_CONTINUATIONS} 次）..."
                        ),
                        metadata={
                            "continuation_attempt": truncation_continuations,
                            "reason": "max_output_tokens",
                        },
                    )
                    cont_nudge = (
                        "你上一条回答因达到单次输出长度上限被中途截断。"
                        "请紧接上一条回答的最后一个字无缝续写尚未讲完的内容，不要重复前面已经写过的段落，直到把整个问题完整答完。"
                    )
                    current_input = list(base_hist) + [{"role": "user", "content": cont_nudge}]
                    pending_tool_calls.clear()
                    pending_tool_order.clear()
                    continue

                break

        except MaxTurnsExceeded:
            segment_max_turns_hit = True
            need_segment_handoff = True
            if not captured_history and streamed is not None:
                try:
                    captured_history = list(streamed.to_input_list())
                except Exception:
                    captured_history = []

        except ModelBehaviorError as exc:
            if _is_recoverable_model_truncation_error(exc) and empty_recovery_attempts < _MAX_EMPTY_RESPONSE_RETRIES:
                empty_recovery_attempts += 1
                had_any_length_error = True
                recovered_hist: list[Any] = []
                if streamed is not None:
                    try:
                        recovered_hist = _strip_orphan_tool_calls(streamed.to_input_list())
                    except Exception:
                        recovered_hist = []
                base_hist = _strip_trailing_orphan_reasoning(recovered_hist) or list(last_known_history)
                _, active_m_name, _ = _extract_agent_model_binding(active_agent)
                next_ms = _step_down_model_settings(
                    active_agent.model_settings,
                    aggressive=True,
                    min_max_tokens=16384,
                    model_name=active_m_name,
                )
                active_agent = active_agent.clone(model_settings=next_ms)
                tracer = get_active_tracing_processor()
                if tracer is not None:
                    tracer.log_custom_event(
                        "length_exhaustion_auto_recovery",
                        {
                            "agent_name": active_agent.name,
                            "attempt": empty_recovery_attempts,
                            "error": str(exc)[:200],
                        },
                    )
                yield StreamEvent(
                    event_type="stage_change",
                    agent_name=active_agent.name,
                    stage="自动续跑恢复",
                    content=(
                        f"检测到 {active_agent.name} 思考耗尽单次输出上限或连接提前结束，"
                        f"已自动降低思考强度并从当前进度无损续跑（第 {empty_recovery_attempts}/{_MAX_EMPTY_RESPONSE_RETRIES} 次）..."
                    ),
                    metadata={
                        "recovery_attempt": empty_recovery_attempts,
                        "reason": "finish_reason_length_empty",
                    },
                )
                if full_clean_parts and not full_clean_parts[-1].endswith("\n"):
                    full_clean_parts.append("\n\n")
                    yield StreamEvent(
                        event_type="text_delta",
                        agent_name=active_agent.name,
                        stage=run_state.current_stage,
                        content="\n\n",
                    )
                current_input = list(base_hist) + [
                    {
                        "role": "user",
                        "content": "上一轮因思考耗尽单次输出长度上限而被截断。请简短思考，直接基于已有进度输出完整回答或调用所需工具。",
                    }
                ]
                pending_tool_calls.clear()
                pending_tool_order.clear()
                segment_accumulated_turns = 0
                continue
            had_terminal_error = True
            yield StreamEvent(
                event_type="error",
                agent_name=active_agent.name,
                stage=run_state.current_stage,
                content=f"{type(exc).__name__}: {exc}",
            )
            break

        except InputGuardrailTripwireTriggered as exc:
            info = getattr(exc.guardrail_result.output, "output_info", {}) or {}
            msg = str(info.get("reason") or "输入护栏拦截：当前求解问题缺少关键动力学或代价条件，请补充后重试。")
            tracer = get_active_tracing_processor()
            if tracer is not None:
                tracer.log_custom_event("input_guardrail_triggered", {"info": info})
            yield StreamEvent(
                event_type="guardrail",
                agent_name=active_agent.name,
                stage="input_guardrail",
                content=msg,
                metadata={"layer": "input", "info": info},
            )
            full_clean_parts.append(msg)
            segment_clean_parts.append(msg)
            break

        except OutputGuardrailTripwireTriggered as exc:
            info = getattr(exc.guardrail_result.output, "output_info", {}) or {}
            msg = str(
                info.get("summary")
                or "输出护栏拦截 E6_INTERPRETATION_HALLUCINATION：检测到报告宣称的数值与真实校验产物不符。"
            )
            tracer = get_active_tracing_processor()
            if tracer is not None:
                tracer.log_custom_event("output_guardrail_triggered", {"info": info})
            yield StreamEvent(
                event_type="guardrail",
                agent_name=active_agent.name,
                stage="output_guardrail",
                content=msg,
                metadata={"layer": "output", "error_category": "E6_INTERPRETATION_HALLUCINATION", "info": info},
            )
            full_clean_parts.append(msg)
            segment_clean_parts.append(msg)
            break

        except asyncio.CancelledError:
            _auto_mark_in_progress_cancelled(run_state.task_steps)
            raise

        except Exception as exc:
            had_terminal_error = True
            yield StreamEvent(
                event_type="error",
                agent_name=active_agent.name,
                stage=run_state.current_stage,
                content=f"{type(exc).__name__}: {exc}",
                metadata={"input_list": _snapshot_partial_input_list(streamed)},
            )
            break
        finally:
            reset_active_budget_ledger(budget_token)
            reset_live_event_sink(sink_token)
            if perm_token is not None:
                reset_active_permission_mode(perm_token)
            if pump_task is not None and not pump_task.done():
                pump_task.cancel()
                await asyncio.gather(pump_task, return_exceptions=True)
            if cancel_watcher is not None and not cancel_watcher.done():
                cancel_watcher.cancel()
            if inject_watcher is not None and not inject_watcher.done():
                inject_watcher.cancel()
                await asyncio.gather(inject_watcher, return_exceptions=True)

        # 分段检查点无感自动续跑 + 段间自动安全上下文压缩
        if need_segment_handoff and not (cancel_event is not None and cancel_event.is_set()):
            remaining_seg_floor = max(0, current_segment_budget - segment_accumulated_turns)
            turns_used += max(segment_llm_turns, remaining_seg_floor)
            segment_accumulated_turns = 0
            seg_hist = (
                _strip_trailing_orphan_reasoning(_strip_orphan_tool_calls(captured_history))
                or list(last_known_history)
            )
            active_agent = captured_last_agent
            run_state.active_agent_name = active_agent.name
            last_known_history = list(seg_hist)

            if injected_messages is not None:
                while True:
                    try:
                        late_seg_item = injected_messages.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    pending_injections.append({"raw": late_seg_item, "emitted": False})

            if pending_injections:
                seg_batch = list(pending_injections)
                pending_injections.clear()
                for rec in seg_batch:
                    if not rec.get("emitted"):
                        rec["emitted"] = True
                        disp_text, disp_imgs = _extract_injected_display(rec["raw"])
                        yield StreamEvent(
                            event_type="user_injected",
                            agent_name="User",
                            stage="顺带追加",
                            content=disp_text,
                            metadata={
                                "images": disp_imgs,
                                "files": _extract_injected_files(rec["raw"]),
                                "injected": True,
                            },
                        )
                seg_hist = list(seg_hist) + _build_coexecution_input_items(
                    [rec["raw"] for rec in seg_batch],
                    original_in_progress=True,
                )
                injected_messages_count += len(seg_batch)
                last_known_history = list(seg_hist)
                segment_clean_parts.clear()

            hard_seg = budget_ledger.check_hard_limit(turns_used=turns_used)
            if hard_seg is not None:
                if hard_seg[0] == "turns":
                    max_turns_hit = True
                else:
                    budget_hard_triggered = True
                    budget_hard_dimension, budget_hard_reason = hard_seg
                captured_history = list(seg_hist)
                break

            if turns_used < resolved_max_turns:
                auto_continuation_segments += 1
                if auto_compact and seg_hist:
                    c_cfg = compaction_config or CompactionConfig()
                    seg_chars = estimate_history_chars(seg_hist)
                    # 第一级：零 Token 剪枝超长旧工具输出（保留最近完整输出与 call_id 配对）
                    if c_cfg.enable_tool_result_pruner and seg_chars > int(c_cfg.max_chars * c_cfg.prune_trigger_ratio):
                        pruned_seg, p_report = prune_oversized_tool_results(
                            seg_hist,
                            keep_recent_tool_outputs=c_cfg.prune_keep_recent_outputs,
                            max_tool_output_chars=c_cfg.prune_tool_output_max_chars,
                        )
                        if p_report.pruned:
                            seg_hist = pruned_seg
                            last_known_history = list(seg_hist)
                            mid_run_prune_count += 1
                            budget_ledger.record_pruning(p_report.pruned_outputs, p_report.chars_saved)
                            tracer = get_active_tracing_processor()
                            if tracer is not None:
                                tracer.log_custom_event(
                                    "mid_run_tool_results_pruned",
                                    {
                                        **p_report.model_dump(mode="json"),
                                        "segment_index": auto_continuation_segments,
                                        "turns_used": turns_used,
                                    },
                                )
                            yield StreamEvent(
                                event_type="stage_change",
                                agent_name="ContextCompactor",
                                stage="工具输出前置剪枝",
                                content=(
                                    f"分段检查点（第 {auto_continuation_segments} 段，累计 {turns_used}/{resolved_max_turns} 步）"
                                    f"已零成本剪枝 {p_report.pruned_outputs} 条旧工具输出"
                                    f"（{p_report.original_chars} -> {p_report.pruned_chars} 字符，节省 {p_report.chars_saved} 字符）。"
                                ),
                                metadata={
                                    **p_report.model_dump(mode="json"),
                                    "mid_run": True,
                                    "segment_index": auto_continuation_segments,
                                },
                            )
                    # 第二级：仅在剪枝后仍超出硬字符阈值时执行完整轮次/波次安全摘要压缩
                    if estimate_history_chars(seg_hist) > c_cfg.max_chars:
                        c_client, c_model_name, c_protocol = _extract_agent_model_binding(active_agent)
                        compacted_seg, c_report = await compact_history_async(
                            seg_hist,
                            config=c_cfg,
                            mode=compaction_mode,
                            client=c_client,
                            model_name=c_model_name,
                            protocol=c_protocol,
                        )
                        if c_report.compacted:
                            seg_hist = compacted_seg
                            last_known_history = list(seg_hist)
                            mid_run_compaction_count += 1
                            tracer = get_active_tracing_processor()
                            if tracer is not None:
                                tracer.log_custom_event(
                                    "mid_run_context_auto_compacted",
                                    {
                                        **c_report.model_dump(mode="json"),
                                        "segment_index": auto_continuation_segments,
                                        "turns_used": turns_used,
                                    },
                                )
                            yield StreamEvent(
                                event_type="stage_change",
                                agent_name="ContextCompactor",
                                stage="上下文安全压缩",
                                content=(
                                    f"长任务分段检查点（第 {auto_continuation_segments} 段，累计 {turns_used}/{resolved_max_turns} 步）"
                                    f"检测到上下文超阈值，已自动安全压缩前 {c_report.summarized_turns} 轮"
                                    f"（{c_report.original_chars} -> {c_report.compacted_chars} 字符，模式={c_report.mode}）。"
                                ),
                                metadata={
                                    **c_report.model_dump(mode="json"),
                                    "mid_run": True,
                                    "segment_index": auto_continuation_segments,
                                },
                            )

                # 检查软预算收敛阈值（步数 / Token / 时长任一首次达 80% 时引导模型优雅收敛）
                soft_seg = budget_ledger.check_soft_threshold(turns_used=turns_used)
                seg_continue_prompt = "请紧接上一阶段已获取的结果与进度，继续推进剩余未完成步骤直至完整交付。"
                if soft_seg is not None:
                    soft_dim, soft_reason = soft_seg
                    active_agent = _apply_soft_budget_convergence(active_agent)
                    seg_continue_prompt = budget_ledger.build_soft_convergence_prompt(soft_reason)
                    tracer = get_active_tracing_processor()
                    if tracer is not None:
                        tracer.log_custom_event(
                            "budget_soft_convergence_nudge",
                            {
                                "agent_name": active_agent.name,
                                "segment_index": auto_continuation_segments,
                                "dimension": soft_dim,
                                "reason": soft_reason,
                                "budget": budget_ledger.snapshot(),
                            },
                        )
                    yield StreamEvent(
                        event_type="stage_change",
                        agent_name=active_agent.name,
                        stage="软预算收敛提示",
                        content=(
                            f"资源预算进入软收敛区（{soft_reason}），"
                            "已自动压低单步输出上限并引导智能体优先收尾交付..."
                        ),
                        metadata={
                            "soft_budget_nudge": True,
                            "segment_index": auto_continuation_segments,
                            "dimension": soft_dim,
                            "reason": soft_reason,
                            "budget_summary": budget_ledger.snapshot(),
                        },
                    )
                else:
                    tracer = get_active_tracing_processor()
                    if tracer is not None:
                        tracer.log_custom_event(
                            "segment_auto_continuation",
                            {
                                "agent_name": active_agent.name,
                                "segment_index": auto_continuation_segments,
                                "turns_used": turns_used,
                                "total_budget": resolved_max_turns,
                            },
                        )
                    yield StreamEvent(
                        event_type="stage_change",
                        agent_name=active_agent.name,
                        stage="分段续跑",
                        content=(
                            f"已完成第 {auto_continuation_segments} 段执行（累计 {turns_used}/{resolved_max_turns} 步），"
                            "上下文状态良好，正在无感续跑剩余步骤..."
                        ),
                        metadata={
                            "segment_continuation": True,
                            "segment_index": auto_continuation_segments,
                            "turns_used": turns_used,
                            "total_budget": resolved_max_turns,
                            "budget_summary": budget_ledger.snapshot(),
                        },
                    )
                if soft_seg is not None:
                    current_input = list(seg_hist) + [{"role": "user", "content": seg_continue_prompt}]
                else:
                    current_input = _ensure_continuable_history(
                        seg_hist,
                        seg_continue_prompt,
                    )
                pending_tool_calls.clear()
                pending_tool_order.clear()
                continue

            max_turns_hit = True
            captured_history = list(seg_hist)
            break

    # 触及总步数上限、Token/时长硬预算或死循环熔断时的无损自动收尾：关闭全部工具做一次总结，完整保留已收集的上下文
    if (max_turns_hit or loop_breaker_triggered or budget_hard_triggered) and not (
        cancel_event is not None and cancel_event.is_set()
    ):
        active_agent = captured_last_agent
        if loop_breaker_triggered:
            wrap_stage_label = "死循环熔断收尾"
            wrap_task_title = "死循环熔断收尾与进度总结"
        elif budget_hard_triggered:
            wrap_stage_label = "预算上限收尾"
            wrap_task_title = "预算上限收尾与阶段性总结"
        else:
            wrap_stage_label = "步数上限收尾"
            wrap_task_title = "步数上限收尾与阶段性总结"
        if reset_task_steps and not run_state.task_steps_manual:
            _push_auto_task_step(run_state.task_steps, wrap_task_title, status="in_progress")
            t_ev = _make_task_event(active_agent.name)
            if t_ev is not None:
                yield t_ev

        tracer = get_active_tracing_processor()
        if tracer is not None:
            tracer.log_custom_event(
                "loop_breaker_graceful_wrapup"
                if loop_breaker_triggered
                else ("budget_hard_graceful_wrapup" if budget_hard_triggered else "max_turns_graceful_wrapup"),
                {
                    "agent_name": active_agent.name,
                    "max_turns": resolved_max_turns,
                    "turns_used": turns_used,
                    "loop_breaker": loop_breaker_triggered,
                    "budget_hard": budget_hard_triggered,
                    "budget_dimension": budget_hard_dimension,
                    "reason": loop_breaker_final_reason or budget_hard_reason,
                    "budget": budget_ledger.snapshot(),
                },
            )

        yield StreamEvent(
            event_type="stage_change",
            agent_name=active_agent.name,
            stage=wrap_stage_label,
            content=(
                f"当前任务触发死循环/连续报错熔断保护（{loop_breaker_final_reason}），"
                "已停止无效重试，正在基于已收集的全部真实结果为你汇总进展与卡点。"
                if loop_breaker_triggered
                else (
                    f"当前任务触达硬资源预算（{budget_hard_reason}），"
                    "正在基于已收集的全部真实结果为你汇总阶段性结论。"
                    if budget_hard_triggered
                    else f"当前任务已达到单轮最大工具调用步数上限（{resolved_max_turns} 步），"
                    "正在基于已收集的全部检索与执行结果为你汇总阶段性结论。"
                )
            ),
            metadata={
                "max_turns": resolved_max_turns,
                "turns_used": turns_used,
                "graceful_wrapup": True,
                "loop_breaker": loop_breaker_triggered,
                "budget_hard": budget_hard_triggered,
                "budget_dimension": budget_hard_dimension,
                "reason": loop_breaker_final_reason or budget_hard_reason,
                "budget_summary": budget_ledger.snapshot(),
            },
        )

        clean_history = _strip_orphan_tool_calls(captured_history)
        if not clean_history:
            if isinstance(run_input, list):
                clean_history = _strip_orphan_tool_calls(list(run_input))
            else:
                clean_history = [{"role": "user", "content": str(run_input)}]

        if loop_breaker_triggered:
            is_convergence_wrap = any(
                tag in str(loop_breaker_final_reason or "")
                for tag in ("内部思考过长", "内部思考持续", "发散检索", "过度调研")
            )
            if is_convergence_wrap:
                wrapup_instruction = (
                    f"【系统自动收敛交付要求】系统检测到当前调研或内部思考耗时过长（{loop_breaker_final_reason}），"
                    "已关闭额外工具调用并自动收敛到直接交付阶段。请绝对不要尝试调用工具，也不要花篇幅道歉，直接基于上方已经获取的全部真实文件、文献与分析结果，向用户输出完整、清晰、结构化的正式回答：\n"
                    "1. 紧扣用户的核心问题与标准，分条列出有据可查的具体结论、建议或方案；\n"
                    "2. 明确给出接下来真正应该执行的第一步行动；\n"
                    "3. 如仍有少量非关键细节尚未逐一核查，在末尾用一两句话客观标注即可，用户确认后可随时继续深入。"
                )
            else:
                wrapup_instruction = (
                    f"【系统死循环熔断收尾要求】系统检测到连续重复或报错停滞（{loop_breaker_final_reason}），"
                    "全部工具已在本步临时关闭。请绝对不要尝试调用工具，直接基于上方已经获得的真实结果向用户清晰总结：\n"
                    "1. 归纳已经完成的核心进展、真实结果或已落盘的文件路径；\n"
                    "2. 明确指出卡住的具体报错或瓶颈原因，说明需要用户补充哪些参数、文件或权限；\n"
                    "3. 告知用户前面所有上下文与中间产物均已完整保留，给出调整指令后即可无缝继续。"
                )
        elif budget_hard_triggered:
            wrapup_instruction = (
                f"【系统预算上限收尾要求】当前任务已触达硬资源预算上限（{budget_hard_reason}），"
                "全部工具已在本步临时关闭。请绝对不要尝试调用工具，直接基于上方已经获得的真实结果、数值指标与文件路径，"
                "向用户输出清晰、扎实的阶段性交付总结：\n"
                "1. 归纳已经完成的核心进展、关键结论与落盘文件路径；\n"
                "2. 列出尚未执行完的剩余步骤；\n"
                "3. 告知用户前面上下文与中间产物均已完整保留，直接回复“继续”即可从断点无缝推进。"
            )
        else:
            wrapup_instruction = (
                f"【系统步数上限收尾要求】当前任务已执行满单轮最大工具调用步数上限（{resolved_max_turns} 步），"
                "全部工具已在本步临时关闭。请绝对不要尝试调用工具，直接基于上方已经获得的工具结果、文献线索、公式或文件产物，"
                "向用户输出清晰、扎实、忠实于真实数据的阶段性总结：\n"
                "1. 归纳已经完成的核心进展、关键结论或已生成的文件路径；\n"
                "2. 列出尚未执行完的剩余步骤；\n"
                "3. 在结尾明确告知用户：前面所有上下文与中间产物均已完整保留，直接回复“继续”即可从当前断点无缝接着做。"
            )

        # 关键根治：把含原始 function_call/function_call_output 的历史展平为纯文本对话，并显式追加末尾 user 总结指令。
        # 这样在 tools=[] 环境下，DeepSeek 等模型的聊天模板中不再残留工具调用上下文，绝不会再吐出 <｜｜DSML｜｜ calls> 垃圾文本。
        flattened_summary_history = _flatten_history_for_no_tool_summary(clean_history)
        synth_user_prompt = (
            "【系统指令：当前阶段所有工具已暂时关闭，严禁输出任何工具调用或 <｜DSML｜...>/<tool_call> 等 XML 标记】\n"
            "请直接用自然、清晰、平实的中文向用户汇报当前真实进展：\n"
            "1. 列出已经实际完成的操作、落盘文件路径与关键数据结果；\n"
            "2. 说明尚未完成的剩余步骤（以及遇到的卡点，如有）；\n"
            "3. 告知用户前面上下文与产物均已完整保留，直接回复「继续」即可接着完成。"
        )
        synth_input: list[Any] = flattened_summary_history + [
            {"role": "user", "content": synth_user_prompt}
        ]

        _, active_m_name, _ = _extract_agent_model_binding(active_agent)
        synth_model_settings = _step_down_model_settings(
            active_agent.model_settings,
            aggressive=True,
            min_max_tokens=8192,
            model_name=active_m_name,
        )
        if getattr(synth_model_settings, "tool_choice", None) is not None:
            try:
                synth_model_settings = dataclasses.replace(synth_model_settings, tool_choice=None)
            except Exception:
                synth_model_settings = ModelSettings(max_tokens=8192)

        synth_agent = active_agent.clone(
            instructions=_build_wrapup_instructions(active_agent.instructions, wrapup_instruction),
            tools=[],
            handoffs=[],
            mcp_servers=[],
            model_settings=synth_model_settings,
        )

        if full_clean_parts:
            sep = "\n\n"
            full_clean_parts.append(sep)
            yield StreamEvent(
                event_type="text_delta",
                agent_name=active_agent.name,
                stage=wrap_stage_label,
                content=sep,
            )

        synth_parts: list[str] = []
        # 即使关闭去 AI 味，也始终开启流式 DSML 拦截过滤，杜绝向用户界面泄露原始工具标签
        synth_filter = HumanStyleStreamFilter()
        synth_cancel_watcher: Optional[asyncio.Task[None]] = None
        try:
            synth_streamed = Runner.run_streamed(
                synth_agent,
                synth_input,
                context=run_state,
                max_turns=2,
            )
            if cancel_event is not None:
                async def _watch_synth_cancel(target_stream: Any, flag: asyncio.Event) -> None:
                    await flag.wait()
                    try:
                        target_stream.cancel(mode="immediate")
                    except Exception:
                        pass

                synth_cancel_watcher = asyncio.create_task(_watch_synth_cancel(synth_streamed, cancel_event))

            async for s_ev in synth_streamed.stream_events():
                if cancel_event is not None and cancel_event.is_set():
                    break
                if isinstance(s_ev, RawResponsesStreamEvent) and isinstance(s_ev.data, ResponseTextDeltaEvent):
                    delta = s_ev.data.delta or ""
                    if not delta:
                        continue
                    piece = synth_filter.feed(delta)
                    if piece:
                        synth_parts.append(piece)
                        full_clean_parts.append(piece)
                        yield StreamEvent(
                            event_type="text_delta",
                            agent_name=active_agent.name,
                            stage=wrap_stage_label,
                            content=piece,
                        )

            tail = synth_filter.flush()
            if tail:
                synth_parts.append(tail)
                full_clean_parts.append(tail)
                yield StreamEvent(
                    event_type="text_delta",
                    agent_name=active_agent.name,
                    stage=wrap_stage_label,
                    content=tail,
                )

            if cancel_event is not None and cancel_event.is_set():
                _auto_mark_in_progress_cancelled(run_state.task_steps)
                t_ev = _make_task_event(active_agent.name)
                if t_ev is not None:
                    yield t_ev
                yield StreamEvent(
                    event_type="cancelled",
                    agent_name=active_agent.name,
                    stage="已取消",
                    content="任务已由用户打断取消。",
                    metadata={
                        "partial_content": "".join(full_clean_parts).strip(),
                        "run_state_summary": run_state.compact_summary(),
                        "input_list": _snapshot_partial_input_list(synth_streamed),
                    },
                )
                return

            if not synth_parts and synth_streamed.final_output:
                s_clean_raw, _ = strip_leaked_tool_markup(str(synth_streamed.final_output))
                s_fallback = (
                    clean_human_style_text(s_clean_raw)
                    if apply_human_style
                    else s_clean_raw
                )
                if s_fallback:
                    synth_parts.append(s_fallback)
                    full_clean_parts.append(s_fallback)
                    yield StreamEvent(
                        event_type="text_delta",
                        agent_name=active_agent.name,
                        stage=wrap_stage_label,
                        content=s_fallback,
                    )

            synth_text, _ = strip_leaked_tool_markup("".join(synth_parts))
            synth_text = synth_text.strip()
            if not synth_text:
                synth_text = _build_fallback_wrapup_text(
                    resolved_max_turns,
                    run_state,
                    loop_breaker_reason=(
                        loop_breaker_final_reason
                        if loop_breaker_triggered
                        else (budget_hard_reason if budget_hard_triggered else None)
                    ),
                    executed_tools=executed_tool_names,
                )
                full_clean_parts.append(synth_text)
                yield StreamEvent(
                    event_type="text_delta",
                    agent_name=active_agent.name,
                    stage=wrap_stage_label,
                    content=synth_text,
                )
            final_input_list = list(clean_history) + [{"role": "assistant", "content": synth_text}]

        except asyncio.CancelledError:
            _auto_mark_in_progress_cancelled(run_state.task_steps)
            raise
        except Exception:
            fallback_msg = _build_fallback_wrapup_text(
                resolved_max_turns,
                run_state,
                loop_breaker_reason=(
                    loop_breaker_final_reason
                    if loop_breaker_triggered
                    else (budget_hard_reason if budget_hard_triggered else None)
                ),
                executed_tools=executed_tool_names,
            )
            full_clean_parts.append(fallback_msg)
            yield StreamEvent(
                event_type="text_delta",
                agent_name=active_agent.name,
                stage=wrap_stage_label,
                content=fallback_msg,
            )
            final_input_list = list(clean_history) + [{"role": "assistant", "content": fallback_msg}]
        finally:
            if synth_cancel_watcher is not None and not synth_cancel_watcher.done():
                synth_cancel_watcher.cancel()

    # 最终非空兜底防线：绝不静默产出空正文（排除已发 error 或已处理收尾的分支）
    if (
        not max_turns_hit
        and not loop_breaker_triggered
        and not budget_hard_triggered
        and not had_terminal_error
        and not "".join(segment_clean_parts).strip()
    ):
        empty_fallback = _build_empty_response_fallback_text(
            active_agent.name,
            run_state,
            had_reasoning=had_any_reasoning,
            had_length_error=had_any_length_error,
        )
        full_clean_parts.append(empty_fallback)
        segment_clean_parts.append(empty_fallback)
        yield StreamEvent(
            event_type="text_delta",
            agent_name=active_agent.name,
            stage="自动续跑兜底",
            content=empty_fallback,
        )
        if not final_input_list:
            final_input_list = _strip_trailing_orphan_reasoning(last_known_history)

    run_state.active_agent_name = active_agent.name
    budget_ledger.set_turns_used(turns_used)
    budget_snap = budget_ledger.snapshot()
    run_state.budget_summary = budget_snap

    if reset_task_steps and run_state.task_steps:
        _auto_mark_in_progress_done(run_state.task_steps)
        t_ev = _make_task_event(active_agent.name)
        if t_ev is not None:
            yield t_ev

    done_metadata: dict[str, Any] = {
        "input_list": final_input_list,
        "active_agent": active_agent,
        "max_turns_reached": max_turns_hit,
        "total_turns_budget": resolved_max_turns,
        "turns_used": turns_used,
        "auto_segments": auto_continuation_segments,
        "mid_run_compactions": mid_run_compaction_count,
        "mid_run_prunes": mid_run_prune_count,
        "budget_summary": budget_snap,
        "soft_budget_nudge_emitted": budget_ledger.soft_nudge_emitted,
        "budget_hard_triggered": budget_hard_triggered,
        "budget_hard_dimension": budget_hard_dimension,
        "loop_breaker_triggered": loop_breaker_triggered,
        "loop_breaker_nudges": loop_nudge_count,
        "empty_recovery_attempts": empty_recovery_attempts,
        "truncation_continuations": truncation_continuations,
        "dsml_recovery_attempts": dsml_recovery_attempts,
        "injected_messages_count": injected_messages_count,
        "had_error": had_terminal_error,
    }
    if max_turns_hit:
        done_metadata["max_turns"] = resolved_max_turns
    if budget_hard_triggered and budget_hard_reason:
        done_metadata["budget_hard_reason"] = budget_hard_reason
    if loop_breaker_triggered and loop_breaker_final_reason:
        done_metadata["loop_breaker_reason"] = loop_breaker_final_reason

    yield StreamEvent(
        event_type="done",
        agent_name=active_agent.name,
        stage=run_state.current_stage,
        content="".join(full_clean_parts).strip(),
        metadata=done_metadata,
    )


def render_event_to_console(event: StreamEvent, *, state_bag: dict[str, Any]) -> None:
    """将统一 StreamEvent 渲染为清爽、去 AI 味的终端实时流式输出。"""
    et = event.event_type
    if et == "thinking":
        if state_bag.get("show_thinking"):
            sys.stdout.write(event.content)
            sys.stdout.flush()
    elif et == "stage_change":
        if state_bag.get("inline_text"):
            sys.stdout.write("\n")
            state_bag["inline_text"] = False
        sys.stdout.write(f"\n[阶段 {event.stage}] {event.content}\n")
        sys.stdout.flush()
    elif et == "agent_handoff":
        if state_bag.get("inline_text"):
            sys.stdout.write("\n")
            state_bag["inline_text"] = False
        sys.stdout.write(f"[专员交接] {event.content}\n")
        sys.stdout.flush()
    elif et == "tool_call":
        if state_bag.get("inline_text"):
            sys.stdout.write("\n")
            state_bag["inline_text"] = False
        sys.stdout.write(f"[调用工具 {event.agent_name} -> {event.content}]\n")
        sys.stdout.flush()
    elif et == "guardrail":
        if state_bag.get("inline_text"):
            sys.stdout.write("\n")
            state_bag["inline_text"] = False
        sys.stdout.write(f"[护栏提示] {event.content}\n")
        sys.stdout.flush()
    elif et == "approval_required":
        if state_bag.get("inline_text"):
            sys.stdout.write("\n")
            state_bag["inline_text"] = False
        sys.stdout.write(f"\n[需要人工审批] {event.content}\n")
        sys.stdout.flush()
    elif et == "user_injected":
        if state_bag.get("inline_text"):
            sys.stdout.write("\n")
            state_bag["inline_text"] = False
        sys.stdout.write(f"\n[运行中追加问题] {event.content}\n")
        sys.stdout.flush()
    elif et == "text_delta":
        if not state_bag.get("inline_text"):
            label = event.agent_name or "DynOpt"
            sys.stdout.write(f"\n{label}: ")
            state_bag["inline_text"] = True
        sys.stdout.write(event.content)
        sys.stdout.flush()
    elif et == "error":
        if state_bag.get("inline_text"):
            sys.stdout.write("\n")
            state_bag["inline_text"] = False
        sys.stdout.write(f"[运行出错] {event.content}\n")
        sys.stdout.flush()
    elif et == "done":
        if state_bag.get("inline_text"):
            sys.stdout.write("\n")
            state_bag["inline_text"] = False
        sys.stdout.flush()
