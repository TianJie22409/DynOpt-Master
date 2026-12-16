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
