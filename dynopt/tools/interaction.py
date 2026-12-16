"""结构化用户可选项与推荐标注交互工具（核心内核与 Web 外壳零耦合）。

设计原理：
    - 智能体在需要用户做方案决策、补充欠定物理条件、选择数值求解器、目标期刊模板
      或框架图布局时，调用 `ask_user_options` 发出带「推荐」标注的交互选项卡片；
    - 通过 `contextvars.ContextVar` 注入外部交互回调（Web 工作台挂载 SSE + Future 挂起恢复，
      CLI / Cherry Studio 无回调时优雅退化为在正文里展示带（推荐）标注的编号选项，绝不阻塞）；
    - 自动清洗模型可能传入的多种写法（结构化对象或带 `(推荐)` / `(Recommended)` 前后缀的纯字符串），
      统一输出规范 JSON 给前端渲染交互式选项卡。
"""

from __future__ import annotations

import contextvars
import json
import re
from typing import Any, Awaitable, Callable, Optional

from agents import function_tool
from pydantic import BaseModel, Field, model_validator

UserOptionsHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]

_USER_OPTIONS_HANDLER: contextvars.ContextVar[Optional[UserOptionsHandler]] = contextvars.ContextVar(
    "dynopt_user_options_handler",
    default=None,
)

_LEADING_NUM_RE = re.compile(r"^\s*(?:\d+[\.\)、]\s*|[A-Za-z][\.\)、]\s*)")
_REC_TAG_RE = re.compile(
    r"(?:^\s*[\(（\[【]?\s*(?:推荐|Recommended)\s*[\)）\]】]?[:：\s\-]*|"
    r"[\s]*[\(（\[【]\s*(?:推荐|Recommended)\s*[\)）\]】]\s*$)",
    re.IGNORECASE,
)


def set_user_options_handler(
    handler: Optional[UserOptionsHandler],
) -> contextvars.Token[Optional[UserOptionsHandler]]:
    """为当前异步请求上下文绑定交互式选项处理器（例如 Web SSE 挂起等待用户点击）。"""
    return _USER_OPTIONS_HANDLER.set(handler)


def reset_user_options_handler(token: contextvars.Token[Optional[UserOptionsHandler]]) -> None:
    """恢复上一层上下文的选项处理器。"""
    _USER_OPTIONS_HANDLER.reset(token)


def get_user_options_handler() -> Optional[UserOptionsHandler]:
    """读取当前上下文绑定的选项处理器；未绑定时返回 None。"""
    return _USER_OPTIONS_HANDLER.get()


class UserOptionInput(BaseModel):
    """单个可选项定义（同时兼容字典结构与简写字符串）。"""

    label: str = Field(min_length=1, description="简洁清晰的选项名称（无需手写序号）")
    description: str = Field(default="", description="可选：一句话说明该选项的适用场景或推荐理由")
    recommended: bool = Field(default=False, description="是否为推荐选项（建议每题把最佳选项放第一位并标 true）")

    @model_validator(mode="before")
    @classmethod
    def _coerce_option(cls, value: Any) -> Any:
        if isinstance(value, str):
            raw = value.strip()
            no_num = _LEADING_NUM_RE.sub("", raw).strip()
            is_rec = bool(_REC_TAG_RE.search(no_num))
            cleaned = _REC_TAG_RE.sub("", no_num).strip()
            # 支持 "方案名 - 简短说明" 自动拆分
            desc = ""
            if " - " in cleaned:
                left, right = cleaned.split(" - ", 1)
                if len(left.strip()) >= 2 and len(right.strip()) >= 2:
                    cleaned, desc = left.strip(), right.strip()
            return {"label": cleaned or raw, "description": desc, "recommended": is_rec}
        if isinstance(value, dict):
            data = dict(value)
            raw_label = str(data.get("label") or data.get("title") or data.get("text") or "").strip()
            no_num = _LEADING_NUM_RE.sub("", raw_label).strip()
            has_tag = bool(_REC_TAG_RE.search(no_num))
            clean_label = _REC_TAG_RE.sub("", no_num).strip()
            data["label"] = clean_label or raw_label
            data["description"] = str(data.get("description") or data.get("desc") or data.get("reason") or "").strip()
            data["recommended"] = bool(data.get("recommended", False) or has_tag)
            return data
        return value


class UserQuestionInput(BaseModel):
    """单道交互选择题定义。"""

    question: str = Field(min_length=1, description="需要用户确认的问题描述")
    options: list[UserOptionInput] = Field(min_length=2, max_length=8, description="2~6 个候选项，推荐项放第一位并设 recommended=true")
    multi_select: bool = Field(default=False, description="是否允许多选，默认单选")
    allow_custom: bool = Field(default=True, description="是否自带「其他 / 自定义输入」选项，默认开启")

    @model_validator(mode="before")
    @classmethod
    def _coerce_question(cls, value: Any) -> Any:
        if isinstance(value, dict):
            data = dict(value)
            if "is_multi_select" in data and "multi_select" not in data:
                data["multi_select"] = bool(data["is_multi_select"])
            return data
        return value


def normalize_user_options_payload(
    questions: Any,
    *,
    title: str = "请确认你的选择",
) -> dict[str, Any]:
    """将模型传入的多形态选项参数规整为前后端统一协议。"""
    raw_q = questions
    if isinstance(raw_q, str):
        try:
            raw_q = json.loads(raw_q)
        except Exception:
            raw_q = []
    if isinstance(raw_q, dict):
        raw_q = [raw_q]
    if not isinstance(raw_q, list) or not raw_q:
        raise ValueError("questions 必须是非空问题列表。")

    normalized_questions: list[dict[str, Any]] = []
    for idx, q_raw in enumerate(raw_q[:6]):
        q_model = UserQuestionInput.model_validate(q_raw)
        opts = [opt.model_dump() for opt in q_model.options]
        # 若某题有推荐项，将推荐项优先置前，保持视觉一致（多个推荐保持相对顺序）
        rec_opts = [o for o in opts if o["recommended"]]
        other_opts = [o for o in opts if not o["recommended"]]
        ordered_opts = rec_opts + other_opts if rec_opts else opts
        normalized_questions.append(
            {
                "id": f"q_{idx + 1}",
                "question": q_model.question.strip(),
                "multi_select": bool(q_model.multi_select),
                "allow_custom": bool(q_model.allow_custom),
                "options": [
                    {
                        "index": oi + 1,
                        "label": o["label"],
                        "description": o["description"],
                        "recommended": bool(o["recommended"]),
                    }
                    for oi, o in enumerate(ordered_opts)
                ],
            }
        )

    return {
        "title": (title or "请确认你的选择").strip(),
        "questions": normalized_questions,
    }


def format_options_as_plain_text(payload: dict[str, Any]) -> str:
    """无交互外壳（如 CLI / OpenAI 兼容客户端）时，将选项整理为自然编号文本。"""
    lines: list[str] = []
    for qi, q in enumerate(payload.get("questions", []), start=1):
        prefix = f"{qi}. " if len(payload.get("questions", [])) > 1 else ""
        multi_hint = "（可多选）" if q.get("multi_select") else ""
        lines.append(f"{prefix}{q['question']}{multi_hint}")
        for opt in q.get("options", []):
            rec = "（推荐）" if opt.get("recommended") else ""
            desc = f"：{opt['description']}" if opt.get("description") else ""
            lines.append(f"   {opt['index']}) {opt['label']}{rec}{desc}")
        if q.get("allow_custom"):
            lines.append("   其他：也可以直接回复你的自定义要求")
    return "\n".join(lines)


@function_tool(strict_mode=False)
async def ask_user_options(
    questions: list[UserQuestionInput],
    title: str = "请确认你的偏好选项",
) -> str:
    """向用户弹出带「推荐」标注的交互式可选项卡片并等待其选择（单选/多选/自定义输入）。

    适用场景：
        - 求解方法、模型配方、目标期刊模板、图表风格或代码改造存在多条合理路线需要用户拍板；
        - 科研问题缺少关键物理边界或参数，用温和选项向用户确认（推荐默认标准算例放在首位）；
        - 切勿用于已有明确答案的简单问答。

    Args:
        questions: 1~4 道结构化问题；每题提供 2~6 个选项，把最稳妥的推荐项放第一位并标 `recommended=True`，附一句话 `description` 说明推荐理由。
        title: 交互选项卡片顶部标题（简洁 4~12 字）。
    """
    try:
        payload = normalize_user_options_payload(questions, title=title)
    except Exception as exc:
        return json.dumps({"status": "error", "message": f"选项参数格式无效：{exc}"}, ensure_ascii=False)

    handler = get_user_options_handler()
    if handler is None:
        return json.dumps(
            {
                "status": "present_in_text",
                "message": "当前客户端不支持弹窗式选项卡，请直接在回答文本中列出以下带（推荐）标注的选项请用户回复确认。",
                "payload": payload,
                "formatted_text": format_options_as_plain_text(payload),
            },
            ensure_ascii=False,
            indent=2,
        )

    result = await handler(payload)
    return json.dumps(result, ensure_ascii=False, indent=2)
