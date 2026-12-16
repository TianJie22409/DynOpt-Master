"""厂商中立的轮次级安全上下文压缩器（第 7 关核心组件之二）。

核心工程铁律：
    1. **轮次级原子分组（绝不拆散工具调用对）**：
       将 OpenAI Agents SDK 的 `input_list` 按用户轮次与 `call_id` 闭包划分为不可拆分的原子组，
       确保每个 `function_call` 与其对应的 `function_call_output` 永远同留或同压，彻底杜绝 400 接口报错；
    2. **严格角色交替（兼容全部国产 OpenAI 接口）**：
       压缩摘要封装为标准 `user -> assistant` 应答对置于保留轮次之前，避免连续两条 `user` 消息引发兼容问题；
    3. **厂商中立双模式**：
       不依赖 OpenAI 专有压缩端点，默认可用当前配置的大模型（MiniMax-M4 等）提炼科研进展摘要，
       同时内置纯确定性零 Token 规则摘要作为单测与断网兜底（异常时无缝回退，绝不中断对话）。
"""

from __future__ import annotations

import inspect
import json
import re
from typing import Any, Awaitable, Callable, Literal, Optional

from pydantic import BaseModel, Field

from dynopt.config import Settings, get_settings
from dynopt.llm import build_openai_client
from dynopt.streaming import clean_human_style_text

COMPACTION_HEADER = "[历史科研对话安全压缩摘要]"
PRUNED_TOOL_OUTPUT_MARKER = "[旧工具输出已前置剪枝省 Token]"

# 剪枝时优先提取的 JSON 状态摘要键（保留核心状态与路径指针，裁掉冗长正文）
_PRUNE_KEEP_JSON_KEYS: tuple[str, ...] = (
    "status",
    "ok",
    "success",
    "returncode",
    "exit_code",
    "compiled",
    "passed",
    "job_id",
    "run_id",
    "path",
    "rel_path",
    "file_path",
    "log_path",
    "artifacts_dir",
    "total",
    "count",
    "error",
)

# 剪枝时从匹配 function_call 参数中提取的目标提示键
_PRUNE_ARG_HINT_KEYS: tuple[str, ...] = (
    "rel_path",
    "file_path",
    "path",
    "query",
    "command",
    "job_id",
    "cite_key",
    "section",
    "template_id",
)

# 确定性规则压缩时优先抢救的科研关键事实模式（run_id、核心指标、产物路径、引用）
_KEY_FACT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"run_[0-9A-Za-z_\-]+"),
    re.compile(r"J_total\s*[:=为约]\s*[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"),
    re.compile(r"V0_analytic\s*[:=为约]\s*[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"),
    re.compile(r"ode_rollout_max_error\s*[:=为约]\s*[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"),
    re.compile(r"pde_residual_l2\s*[:=为约]\s*[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"),
    re.compile(r"Hard Gate\s*(?:PASS|FAIL)", re.IGNORECASE),
    re.compile(r"runs[\\/][^\s\"'`,;，。；]+"),
    re.compile(r"\[[^\[\]|]{2,60}\|[^\[\]]{2,80}\]"),
]

SummarizerFn = Callable[[str], Any]


class CompactionConfig(BaseModel):
    """上下文安全压缩触发与保留策略。"""

    max_chars: int = Field(
        default=36000,
        ge=400,
        description="历史总字符数超过该阈值时自动触发压缩（约对应 1.2w-1.8w Tokens）",
    )
    target_keep_turns: int = Field(
        default=3,
        ge=1,
        description="压缩后原样保留的最近完整对话轮次数（至少保留最新 1 轮）",
    )
    min_turns_to_compact: int = Field(
        default=4,
        ge=2,
        description="至少累积到多少个原子轮次才允许压缩",
    )
    summary_max_chars: int = Field(
        default=1800,
        ge=300,
        description="压缩后摘要正文最大字符预算",
    )
    enable_tool_result_pruner: bool = Field(
        default=True,
        description="是否在整段摘要前先启用零 Token 旧工具输出剪枝（借鉴 DeepSeek Harness compaction-tool-result-pruner）",
    )
    prune_trigger_ratio: float = Field(
        default=0.65,
        ge=0.2,
        le=1.0,
        description="历史字符数达到 max_chars 的该比例时先触发第一级工具输出剪枝",
    )
    prune_keep_recent_outputs: int = Field(
        default=3,
        ge=1,
        description="工具输出剪枝时原样保留的最近完整工具返回条数",
    )
    prune_tool_output_max_chars: int = Field(
        default=2400,
        ge=400,
        description="早于保留窗口且单条超过该字符数的旧工具返回将被折叠为元数据占位",
    )


class ToolPruneReport(BaseModel):
    """第一级零 Token 工具输出前置剪枝回执（不丢 call_id、不调 LLM）。"""

    pruned: bool = False
    pruned_outputs: int = 0
    total_tool_outputs: int = 0
    kept_recent_outputs: int = 0
    original_chars: int = 0
    pruned_chars: int = 0
    chars_saved: int = 0
    pairing_valid: bool = True
    pruned_tools: list[str] = Field(default_factory=list)


class CompactionReport(BaseModel):
    """一次上下文压缩操作的确定性审计回执。"""

    compacted: bool
    original_items: int
    compacted_items: int
    original_chars: int
    compacted_chars: int
    summarized_turns: int = 0
    kept_turns: int = 0
    mode: Literal["skipped", "rule", "llm", "rule_fallback"] = "skipped"
    pairing_valid: bool = True
    summary_preview: str = ""


def _get_item_field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def _is_function_call(item: Any) -> bool:
    return _get_item_field(item, "type") in ("function_call", "tool_call")


def _is_function_call_output(item: Any) -> bool:
    return _get_item_field(item, "type") in ("function_call_output", "tool_call_output")


def _is_prunable_tool_output(item: Any) -> bool:
    return _is_function_call_output(item) or _get_item_field(item, "role") == "tool"


def _extract_tool_output_text(item: Any) -> tuple[str, str]:
    """提取工具输出文本及对应字段名（兼容 Responses function_call_output 与 Chat role=tool）。"""
    if isinstance(item, dict):
        if "output" in item:
            val = item.get("output")
            return (val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, default=str)), "output"
        if "content" in item:
            val = item.get("content")
            return (val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, default=str)), "content"
    raw = _get_item_field(item, "output", None)
    if raw is not None:
        return (raw if isinstance(raw, str) else str(raw)), "output"
    raw_c = _get_item_field(item, "content", "")
    return (raw_c if isinstance(raw_c, str) else str(raw_c)), "content"


def _summarize_single_tool_output(
    raw_text: str,
    *,
    tool_name: str = "",
    arg_hint: str = "",
    head_chars: int = 550,
    tail_chars: int = 350,
) -> str:
    """将单条冗长的历史工具输出折叠为保真元数据占位（保留状态键、科研关键数值与首尾关键行）。"""
    cleaned = raw_text.strip()
    orig_len = len(raw_text)
    line_count = raw_text.count("\n") + 1
    header_parts = [PRUNED_TOOL_OUTPUT_MARKER]
    if tool_name:
        header_parts.append(f"tool={tool_name}")
    if arg_hint:
        header_parts.append(f"target={arg_hint}")
    header_parts.append(f"原始长度={orig_len}字符/{line_count}行")

    meta_bits: list[str] = []
    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                for key in _PRUNE_KEEP_JSON_KEYS:
                    if key in parsed and parsed[key] not in (None, "", [], {}):
                        val_s = str(parsed[key])
                        if len(val_s) > 120:
                            val_s = val_s[:117] + "..."
                        meta_bits.append(f"{key}={val_s}")
        except Exception:
            pass

    facts: list[str] = []
    for pat in _KEY_FACT_PATTERNS:
        for m in pat.finditer(raw_text):
            val = m.group(0).strip()
            if val not in facts:
                facts.append(val)
            if len(facts) >= 8:
                break
        if len(facts) >= 8:
            break

    lines = [" | ".join(header_parts)]
    if meta_bits:
        lines.append("核心状态: " + "; ".join(meta_bits[:8]))
    if facts:
        lines.append("关键指标/路径线索: " + "; ".join(facts[:8]))

    head_seg = cleaned[:head_chars].rstrip()
    tail_seg = cleaned[-tail_chars:].lstrip() if len(cleaned) > head_chars + tail_chars + 40 else ""
    lines.append("首部摘录:\n" + head_seg)
    if tail_seg:
        lines.append("末尾摘录:\n" + tail_seg)
    lines.append("(完整原文已从旧上下文折叠；如需核对细节可重新读取对应文件或日志)")
    return "\n".join(lines)


def prune_oversized_tool_results(
    items: list[Any],
    *,
    keep_recent_tool_outputs: int = 3,
    max_tool_output_chars: int = 2400,
    head_chars: int = 550,
    tail_chars: int = 350,
) -> tuple[list[Any], ToolPruneReport]:
    """第一级零 Token 工具输出前置剪枝（借鉴 DeepSeek Harness compaction-tool-result-pruner）。

    规则：
        1. 始终原样保留最近 `keep_recent_tool_outputs` 条工具输出，保证当前推理步骤零信息损失；
        2. 对更早且超过 `max_tool_output_chars` 的大体积工具输出，原地替换为带工具名、目标参数、
           核心 JSON 状态、关键数值与首尾摘录的精简占位，严格保持 call_id 成对完整；
        3. 绝不修改调用方原列表对象，重复调用具备幂等性。
    """
    orig_chars = estimate_history_chars(items)
    if not items:
        return [], ToolPruneReport(original_chars=0, pruned_chars=0, pairing_valid=True)

    # 先建立 call_id -> (tool_name, target_hint) 索引，帮助剪枝占位保留来源线索
    call_meta: dict[str, tuple[str, str]] = {}
    tool_out_indices: list[int] = []
    for idx, item in enumerate(items):
        if _is_function_call(item):
            cid = str(_get_item_field(item, "call_id", "") or "")
            t_name = str(_get_item_field(item, "name", "") or "")
            raw_args = _get_item_field(item, "arguments", "")
            hint = ""
            if isinstance(raw_args, str) and raw_args.strip().startswith("{"):
                try:
                    ad = json.loads(raw_args)
                    if isinstance(ad, dict):
                        for k in _PRUNE_ARG_HINT_KEYS:
                            if ad.get(k):
                                hint = f"{k}={str(ad[k])[:80]}"
                                break
                except Exception:
                    pass
            if cid:
                call_meta[cid] = (t_name, hint)
        elif _is_prunable_tool_output(item):
            tool_out_indices.append(idx)

    total_outputs = len(tool_out_indices)
    keep_n = max(1, int(keep_recent_tool_outputs))
    if total_outputs <= keep_n:
        valid, _ = validate_tool_call_pairing(items)
        return list(items), ToolPruneReport(
            pruned=False,
            pruned_outputs=0,
            total_tool_outputs=total_outputs,
            kept_recent_outputs=total_outputs,
            original_chars=orig_chars,
            pruned_chars=orig_chars,
            chars_saved=0,
            pairing_valid=valid,
        )

    prune_candidates = set(tool_out_indices[:-keep_n])
    result_items = list(items)
    pruned_count = 0
    pruned_tools: list[str] = []

    for idx in sorted(prune_candidates):
        item = result_items[idx]
        if not isinstance(item, dict):
            continue
        raw_text, field_key = _extract_tool_output_text(item)
        if len(raw_text) <= max_tool_output_chars or PRUNED_TOOL_OUTPUT_MARKER in raw_text:
            continue
        cid = str(item.get("call_id") or item.get("tool_call_id") or "")
        t_name, arg_hint = call_meta.get(cid, ("", ""))
        compact_text = _summarize_single_tool_output(
            raw_text,
            tool_name=t_name,
            arg_hint=arg_hint,
            head_chars=head_chars,
            tail_chars=tail_chars,
        )
        # 仅当剪枝确实显著缩减体积时才替换
        if len(compact_text) + 120 < len(raw_text):
            cloned = dict(item)
            cloned[field_key] = compact_text
            result_items[idx] = cloned
            pruned_count += 1
            if t_name and t_name not in pruned_tools:
                pruned_tools.append(t_name)

    if pruned_count == 0:
        valid, _ = validate_tool_call_pairing(items)
        return list(items), ToolPruneReport(
            pruned=False,
            pruned_outputs=0,
            total_tool_outputs=total_outputs,
            kept_recent_outputs=keep_n,
            original_chars=orig_chars,
            pruned_chars=orig_chars,
            chars_saved=0,
            pairing_valid=valid,
        )

    valid, issues = validate_tool_call_pairing(result_items)
    if not valid:
        raise RuntimeError(f"工具输出前置剪枝后检测到调用配对异常（已中止替换）: {issues}")
    new_chars = estimate_history_chars(result_items)
    return result_items, ToolPruneReport(
        pruned=True,
        pruned_outputs=pruned_count,
        total_tool_outputs=total_outputs,
        kept_recent_outputs=keep_n,
        original_chars=orig_chars,
        pruned_chars=new_chars,
        chars_saved=max(0, orig_chars - new_chars),
        pairing_valid=True,
        pruned_tools=pruned_tools,
    )


def _is_user_message(item: Any) -> bool:
    if _is_function_call(item) or _is_function_call_output(item):
        return False
    return _get_item_field(item, "role") == "user"


def _extract_item_text(item: Any) -> str:
    """将各种 SDK input_list 条目安全展开为紧凑可读文本用于统计与摘要。"""
    if _is_function_call(item):
        name = _get_item_field(item, "name", "unknown_tool")
        args = str(_get_item_field(item, "arguments", ""))
        return f"[调用工具 {name}] {args[:300]}"
    if _is_function_call_output(item):
        out = str(_get_item_field(item, "output", ""))
        return f"[工具返回] {out[:360]}"

    content = _get_item_field(item, "content", "")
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
    try:
        return json.dumps(item, ensure_ascii=False, default=str)
    except Exception:
        return str(item)


def estimate_history_chars(items: list[Any]) -> int:
    """估算对话历史总字符数（厂商中立，不依赖特定 Tokenizer）。"""
    total = 0
    for item in items:
        if isinstance(item, dict):
            try:
                total += len(json.dumps(item, ensure_ascii=False, default=str))
            except Exception:
                total += len(str(item))
        else:
            total += len(str(item))
    return total


def validate_tool_call_pairing(items: list[Any]) -> tuple[bool, list[str]]:
    """确定性检查历史列表中所有工具调用与返回值是否成对完整，杜绝孤儿 call_id 导致 400 错。"""
    called_ids: set[str] = set()
    output_ids: set[str] = set()
    issues: list[str] = []

    for idx, item in enumerate(items):
        if _is_function_call(item):
            cid = str(_get_item_field(item, "call_id", "") or "")
            if cid:
                called_ids.add(cid)
            else:
                issues.append(f"第 {idx} 项 function_call 缺少 call_id")
        elif _is_function_call_output(item):
            cid = str(_get_item_field(item, "call_id", "") or "")
            if not cid:
                issues.append(f"第 {idx} 项 function_call_output 缺少 call_id")
            else:
                if cid not in called_ids:
                    issues.append(f"检测到先于调用出现或孤立的 function_call_output (call_id={cid})")
                output_ids.add(cid)

    for orphan in sorted(called_ids - output_ids):
        issues.append(f"检测到缺少返回值的孤立 function_call (call_id={orphan})")
    return len(issues) == 0, issues


def group_history_into_atomic_turns(items: list[Any]) -> list[list[Any]]:
    """将 input_list 切分为轮次级不可拆分原子组（保证 call_id 闭包完整）。

    规则：
        - 只有当当前组内不存在尚未收到返回值的 `open_call_ids` 时，遇到新的 `role == "user"` 消息才开新组；
        - 任何未配对完成的工具调用链都会被牢牢锁在同一个原子组内，切分与丢弃旧组时永不拆散工具调用对。
    """
    if not items:
        return []

    turns: list[list[Any]] = []
    current: list[Any] = []
    open_call_ids: set[str] = set()

    for item in items:
        if _is_user_message(item) and current and not open_call_ids:
            turns.append(current)
            current = []

        current.append(item)
        if _is_function_call(item):
            cid = str(_get_item_field(item, "call_id", "") or "")
            if cid:
                open_call_ids.add(cid)
        elif _is_function_call_output(item):
            cid = str(_get_item_field(item, "call_id", "") or "")
            if cid:
                open_call_ids.discard(cid)

    if current:
        turns.append(current)
    return turns


def _render_turns_transcript(turns: list[list[Any]], *, max_chars: int = 8000) -> str:
    """将待压缩的旧轮次整理为紧凑纯文本记录，供规则或 LLM 提炼摘要。"""
    lines: list[str] = []
    used = 0
    for idx, turn in enumerate(turns, start=1):
        lines.append(f"第 {idx} 轮：")
        for item in turn:
            role = _get_item_field(item, "role", "")
            if _is_function_call(item):
                prefix = "  工具调用: "
            elif _is_function_call_output(item):
                prefix = "  工具输出: "
            elif role == "user":
                prefix = "  用户: "
            elif role == "assistant":
                prefix = "  助手: "
            else:
                prefix = "  记录: "
            snippet = _extract_item_text(item).replace("\r", " ").strip()
            if len(snippet) > 420:
                snippet = snippet[:420] + "...(已截断)"
            line = prefix + snippet
            if used + len(line) + 1 > max_chars:
                lines.append("  ...(更早细节已省略)")
                return "\n".join(lines)
            lines.append(line)
            used += len(line) + 1
    return "\n".join(lines)


def _rule_based_summarize_turns(turns: list[list[Any]], *, max_chars: int = 1800) -> str:
    """纯确定性零 Token 科研摘要器：保真保留用户目标、工具记录、真实数值与产物路径。"""
    user_goals: list[str] = []
    assistant_points: list[str] = []
    tools_used: list[str] = []
    rescued_facts: list[str] = []

    for turn in turns:
        for item in turn:
            text = _extract_item_text(item).strip()
            if not text:
                continue
            for pat in _KEY_FACT_PATTERNS:
                for m in pat.finditer(text):
                    val = m.group(0).strip()
                    if val not in rescued_facts:
                        rescued_facts.append(val)

            if _is_function_call(item):
                tname = str(_get_item_field(item, "name", ""))
                if tname and tname not in tools_used:
                    tools_used.append(tname)
            elif _is_user_message(item):
                cleaned = text.replace(COMPACTION_HEADER, "").strip()
                if cleaned:
                    user_goals.append(cleaned[:140])
            elif _get_item_field(item, "role") == "assistant":
                if "已完整记录上述前序科研进展" not in text:
                    assistant_points.append(text[:180])

    sections: list[str] = [f"前序 {len(turns)} 轮科研对话已做安全压缩，关键上下文如下："]
    if user_goals:
        sections.append("用户历史目标与问题：" + "；".join(user_goals[-4:]))
    if tools_used:
        sections.append("已调用工具：" + "、".join(tools_used[:12]))
    if rescued_facts:
        sections.append("保留的真实指标与文件线索：" + "；".join(rescued_facts[:16]))
    if assistant_points:
        sections.append("阶段性结论要点：" + "；".join(assistant_points[-3:]))

    summary = clean_human_style_text("\n".join(sections))
    if len(summary) > max_chars:
        summary = summary[: max_chars - 12].rstrip() + "...(摘要截断)"
    return summary


async def _llm_summarize_turns(
    turns: list[list[Any]],
    *,
    max_chars: int,
    settings: Optional[Settings] = None,
    summarizer_fn: Optional[SummarizerFn] = None,
    client: Any = None,
    model_name: Optional[str] = None,
    protocol: Literal["chat_completions", "responses"] = "chat_completions",
) -> str:
    """调用当前对话实际绑定的模型（或注入的 summarizer_fn）提炼简洁、无幻觉的科研压缩摘要。"""
    transcript = _render_turns_transcript(turns, max_chars=8000)
    if summarizer_fn is not None:
        raw = summarizer_fn(transcript)
        if inspect.isawaitable(raw):
            raw = await raw
        cleaned = clean_human_style_text(str(raw or "").strip())
        return cleaned[:max_chars]

    cfg = settings or get_settings()
    active_client = client if client is not None else build_openai_client(cfg)
    active_model = (model_name or cfg.llm_model).strip()
    sys_msg = "你是严谨的科研实验记录整理员，只提炼真实事实，绝不编造数据。"
    prompt = (
        "请将以下前序科研多轮对话压缩为一段紧凑、平实、像实验记录本一样的中文摘要（不超过 "
        f"{min(max_chars, 1200)} 字）。\n"
        "必须严格保留：1) 用户核心研究问题与参数约定；2) 所有出现过的真实数值、run_id、文件路径、校验结论与文献 cite_key；"
        "3) 尚未解决的待办项。绝对禁止篡改或编造任何数字，禁止使用 Markdown 粗体符号或破折号。\n\n"
        f"{transcript}"
    )
    if protocol == "responses":
        resp = await active_client.responses.create(
            model=active_model,
            instructions=sys_msg,
            input=prompt,
            max_output_tokens=2048,
        )
        content = str(getattr(resp, "output_text", "") or "").strip()
    else:
        leaf = active_model.lower().rsplit("/", 1)[-1]
        is_fixed_temp_model = any(leaf.startswith(pfx) for pfx in ("o1", "o3", "o4", "gpt-5"))
        create_kwargs: dict[str, Any] = {
            "model": active_model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
        }
        if not is_fixed_temp_model:
            create_kwargs["temperature"] = 0.1
        resp = await active_client.chat.completions.create(**create_kwargs)
        content = (resp.choices[0].message.content or "").strip() if resp.choices else ""
    cleaned = clean_human_style_text(content)
    return cleaned[:max_chars]


def _split_turn_into_tool_waves(turn_items: list[Any]) -> tuple[list[Any], list[list[Any]]]:
    """将单个长工具链轮次按已闭合的 (function_call, function_call_output) 波次安全切分，绝不拆散 call_id 对。"""
    head_user_items: list[Any] = []
    idx = 0
    while idx < len(turn_items) and _is_user_message(turn_items[idx]):
        head_user_items.append(turn_items[idx])
        idx += 1

    waves: list[list[Any]] = []
    current_wave: list[Any] = []
    open_call_ids: set[str] = set()
    saw_output = False

    for item in turn_items[idx:]:
        current_wave.append(item)
        if _is_function_call(item):
            cid = str(_get_item_field(item, "call_id", "") or "")
            if cid:
                open_call_ids.add(cid)
        elif _is_function_call_output(item):
            cid = str(_get_item_field(item, "call_id", "") or "")
            if cid:
                open_call_ids.discard(cid)
            saw_output = True
            if not open_call_ids:
                waves.append(current_wave)
                current_wave = []
                saw_output = False

    if current_wave:
        if open_call_ids and waves:
            waves[-1].extend(current_wave)
        else:
            waves.append(current_wave)
    return head_user_items, waves


def _extract_primary_user_goal_items(prefix_turns: list[list[Any]], head_user_items: list[Any]) -> list[Any]:
    """提取最早的一条非压缩摘要真实用户目标消息，避免轮内多次滚动压缩丢失原始任务要求。"""
    for turn in prefix_turns:
        for item in turn:
            if _is_user_message(item):
                txt = _extract_item_text(item)
                if COMPACTION_HEADER not in txt and "已确认上述前序阶段进展" not in txt:
                    return [item]
    for item in head_user_items:
        txt = _extract_item_text(item)
        if COMPACTION_HEADER not in txt and "已确认上述前序阶段进展" not in txt:
            return [item]
    return list(head_user_items[:1])


def _assemble_intra_turn_compacted_items(
    anchor_user_items: list[Any],
    summary_text: str,
    kept_waves: list[list[Any]],
) -> list[Any]:
    """组装轮内工具波次压缩结果，严格保持 user -> assistant -> user -> assistant(tool_call) -> tool 交替序列。"""
    tail = [item for wave in kept_waves for item in wave]
    if anchor_user_items:
        prefix: list[Any] = [
            *anchor_user_items,
            {"role": "assistant", "content": f"{COMPACTION_HEADER}\n{summary_text}"},
            {"role": "user", "content": "已确认上述前序阶段进展，请基于最近工具结果继续完成当前任务。"},
        ]
        return prefix + tail
    return [
        {"role": "user", "content": f"{COMPACTION_HEADER}\n{summary_text}"},
        {"role": "assistant", "content": "明白，我已完整记录上述前序阶段进展，继续推进。"},
        {"role": "user", "content": "请基于最近工具结果继续完成当前任务。"},
    ] + tail


def _assemble_compacted_items(summary_text: str, kept_turns: list[list[Any]]) -> list[Any]:
    """用标准 user -> assistant 应答对包裹摘要并拼接保留的完整原子轮次。"""
    prefix: list[dict[str, Any]] = [
        {"role": "user", "content": f"{COMPACTION_HEADER}\n{summary_text}"},
        {"role": "assistant", "content": "明白，我已完整记录上述前序科研进展、关键指标与产物路径，请继续。"},
    ]
    tail = [item for turn in kept_turns for item in turn]
    return prefix + tail


def compact_history(
    items: list[Any],
    *,
    config: Optional[CompactionConfig] = None,
    force: bool = False,
) -> tuple[list[Any], CompactionReport]:
    """同步零 Token 轮次级安全压缩入口（支持多轮压缩，以及单轮超长多波次工具链的轮内安全压缩）。"""
    cfg = config or CompactionConfig()
    orig_chars = estimate_history_chars(items)
    turns = group_history_into_atomic_turns(items)

    can_multi_turn = (
        len(turns) > cfg.target_keep_turns
        and (force or (orig_chars > cfg.max_chars and len(turns) >= cfg.min_turns_to_compact))
    )
    if can_multi_turn:
        old_turns = turns[: -cfg.target_keep_turns]
        kept_turns = turns[-cfg.target_keep_turns :]
        summary = _rule_based_summarize_turns(old_turns, max_chars=cfg.summary_max_chars)
        new_items = _assemble_compacted_items(summary, kept_turns)
        valid, issues = validate_tool_call_pairing(new_items)
        if not valid:
            raise RuntimeError(f"压缩后检测到工具调用配对异常（已中止替换）: {issues}")
        return new_items, CompactionReport(
            compacted=True,
            original_items=len(items),
            compacted_items=len(new_items),
            original_chars=orig_chars,
            compacted_chars=estimate_history_chars(new_items),
            summarized_turns=len(old_turns),
            kept_turns=len(kept_turns),
            mode="rule",
            pairing_valid=True,
            summary_preview=summary[:240],
        )

    # 单轮长链路兜底：同一用户指令下连续执行多波工具调用超过阈值时，按已闭合波次做轮内安全压缩
    if turns and (force or orig_chars > cfg.max_chars):
        prefix_turns = turns[:-1]
        head_user_items, tool_waves = _split_turn_into_tool_waves(turns[-1])
        if len(tool_waves) >= 2:
            keep_waves = max(1, min(cfg.target_keep_turns, len(tool_waves) - 1))
            old_waves = tool_waves[:-keep_waves]
            kept_waves = tool_waves[-keep_waves:]
            summarize_groups = list(prefix_turns) + ([head_user_items] if head_user_items else []) + old_waves
            summary = _rule_based_summarize_turns(summarize_groups, max_chars=cfg.summary_max_chars)
            anchor_user = _extract_primary_user_goal_items(prefix_turns, head_user_items)
            new_items = _assemble_intra_turn_compacted_items(anchor_user, summary, kept_waves)
            valid, issues = validate_tool_call_pairing(new_items)
            if not valid:
                raise RuntimeError(f"轮内波次压缩后检测到工具调用配对异常（已中止替换）: {issues}")
            return new_items, CompactionReport(
                compacted=True,
                original_items=len(items),
                compacted_items=len(new_items),
                original_chars=orig_chars,
                compacted_chars=estimate_history_chars(new_items),
                summarized_turns=len(old_waves) + len(prefix_turns),
                kept_turns=len(kept_waves),
                mode="rule",
                pairing_valid=True,
                summary_preview=summary[:240],
            )

    valid, _ = validate_tool_call_pairing(items)
    return list(items), CompactionReport(
        compacted=False,
        original_items=len(items),
        compacted_items=len(items),
        original_chars=orig_chars,
        compacted_chars=orig_chars,
        summarized_turns=0,
        kept_turns=len(turns),
        mode="skipped",
        pairing_valid=valid,
    )


async def compact_history_async(
    items: list[Any],
    *,
    config: Optional[CompactionConfig] = None,
    force: bool = False,
    mode: Literal["llm", "rule"] = "llm",
    settings: Optional[Settings] = None,
    summarizer_fn: Optional[SummarizerFn] = None,
    client: Any = None,
    model_name: Optional[str] = None,
    protocol: Literal["chat_completions", "responses"] = "chat_completions",
) -> tuple[list[Any], CompactionReport]:
    """异步厂商中立轮次级安全压缩入口（支持多轮压缩、单轮超长工具链波次压缩，以及 LLM 失败无缝降级规则摘要）。"""
    cfg = config or CompactionConfig()
    orig_chars = estimate_history_chars(items)
    turns = group_history_into_atomic_turns(items)

    can_multi_turn = (
        len(turns) > cfg.target_keep_turns
        and (force or (orig_chars > cfg.max_chars and len(turns) >= cfg.min_turns_to_compact))
    )

    intra_turn_mode = False
    anchor_user: list[Any] = []
    if can_multi_turn:
        old_groups = turns[: -cfg.target_keep_turns]
        kept_groups = turns[-cfg.target_keep_turns :]
        summarized_count = len(old_groups)
        kept_count = len(kept_groups)
    elif turns and (force or orig_chars > cfg.max_chars):
        prefix_turns = turns[:-1]
        head_user_items, tool_waves = _split_turn_into_tool_waves(turns[-1])
        if len(tool_waves) >= 2:
            intra_turn_mode = True
            keep_waves = max(1, min(cfg.target_keep_turns, len(tool_waves) - 1))
            old_waves = tool_waves[:-keep_waves]
            kept_groups = tool_waves[-keep_waves:]
            old_groups = list(prefix_turns) + ([head_user_items] if head_user_items else []) + old_waves
            anchor_user = _extract_primary_user_goal_items(prefix_turns, head_user_items)
            summarized_count = len(old_waves) + len(prefix_turns)
            kept_count = len(kept_groups)
        else:
            valid, _ = validate_tool_call_pairing(items)
            return list(items), CompactionReport(
                compacted=False,
                original_items=len(items),
                compacted_items=len(items),
                original_chars=orig_chars,
                compacted_chars=orig_chars,
                summarized_turns=0,
                kept_turns=len(turns),
                mode="skipped",
                pairing_valid=valid,
            )
    else:
        valid, _ = validate_tool_call_pairing(items)
        return list(items), CompactionReport(
            compacted=False,
            original_items=len(items),
            compacted_items=len(items),
            original_chars=orig_chars,
            compacted_chars=orig_chars,
            summarized_turns=0,
            kept_turns=len(turns),
            mode="skipped",
            pairing_valid=valid,
        )

    used_mode: Literal["rule", "llm", "rule_fallback"] = "rule"
    summary = ""
    if mode == "llm":
        try:
            summary = await _llm_summarize_turns(
                old_groups,
                max_chars=cfg.summary_max_chars,
                settings=settings,
                summarizer_fn=summarizer_fn,
                client=client,
                model_name=model_name,
                protocol=protocol,
            )
            if summary:
                used_mode = "llm"
        except Exception:
            summary = ""

    if not summary:
        summary = _rule_based_summarize_turns(old_groups, max_chars=cfg.summary_max_chars)
        used_mode = "rule_fallback" if mode == "llm" else "rule"

    new_items = (
        _assemble_intra_turn_compacted_items(anchor_user, summary, kept_groups)
        if intra_turn_mode
        else _assemble_compacted_items(summary, kept_groups)
    )
    valid, issues = validate_tool_call_pairing(new_items)
    if not valid:
        raise RuntimeError(f"压缩后检测到工具调用配对异常（已中止替换）: {issues}")

    return new_items, CompactionReport(
        compacted=True,
        original_items=len(items),
        compacted_items=len(new_items),
        original_chars=orig_chars,
        compacted_chars=estimate_history_chars(new_items),
        summarized_turns=summarized_count,
        kept_turns=kept_count,
        mode=used_mode,
        pairing_valid=True,
        summary_preview=summary[:240],
    )
