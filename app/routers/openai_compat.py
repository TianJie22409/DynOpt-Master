"""OpenAI 兼容接口网关（专为 Cherry Studio / Open WebUI / LobeChat 等开源高颜值 GUI 打造）。

暴露端点：
    - `GET  /v1/models`             列出 DynOpt-Master 4 个虚拟智能体模式（dynopt-master / dynopt-solve / dynopt-fast / dynopt-deep）
    - `POST /v1/chat/completions`   完全兼容 OpenAI Chat Completions 协议（流式 SSE + 非流式 JSON + 多模态读图 + `reasoning_content` 思考与工具折叠流）
    - `GET  /v1/artifacts`          受严格 Path-Jail 与安全扩展名白名单保护的只读科研图件/PDF 预览入口，供 Cherry Studio 直接渲染实验曲线图

安全与解耦约定：
    - 与核心内核 `dynopt/` 严格单向解耦；
    - 若环境变量设置了 `DYNOPT_API_KEY`，则校验 `Authorization: Bearer <key>`；留空时默认放行本地客户端，在 Cherry Studio 里任意填一个本地占位 Key（如 `sk-dynopt-local`）即可零阻碍连通。
"""

from __future__ import annotations

import json
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Literal, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.model_catalog import build_effective_model_settings, get_model_capabilities
from app.routers.chats import CustomRunnerFn, _expand_skill_prefix
from dynopt.config import get_settings
from dynopt.context import RunState
from dynopt.hitl import ApprovalRequest
from dynopt.runner import StreamEvent, stream_agent_turn
from dynopt.workflow import WorkflowEngine

router = APIRouter(prefix="/v1", tags=["openai-compat"])

ALLOWED_ARTIFACT_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".svg", ".pdf", ".pptx", ".tex", ".json"}

VIRTUAL_AGENT_MODELS: list[dict[str, Any]] = [
    {
        "id": "dynopt-master",
        "object": "model",
        "created": 1735689600,
        "owned_by": "dynopt-master",
        "description": "7 人科研智能体总控团队（文献 RAG / SymPy 推导 / CUDA 沙盒 / 六维校验 / 框架图 / LaTeX 论文 / 本地技能 / 外接插件）",
    },
    {
        "id": "dynopt-solve",
        "object": "model",
        "created": 1735689600,
        "owned_by": "dynopt-master",
        "description": "确定性五阶段科研求解闭环（Formulator -> Router -> Solver -> Hard Gate + 3 轮 Debugger -> Analyst 出图）",
    },
    {
        "id": "dynopt-fast",
        "object": "model",
        "created": 1735689600,
        "owned_by": "dynopt-master",
        "description": "7 人科研团队轻量快答模式（低思考强度，适合概念问答与文献速查）",
    },
    {
        "id": "dynopt-deep",
        "object": "model",
        "created": 1735689600,
        "owned_by": "dynopt-master",
        "description": "7 人科研团队满血深度推理模式（Max 思考强度，适合复杂公式推演、PDE/BSDE/MFG 与论文撰写）",
    },
]


class ChatCompletionsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(default="dynopt-master")
    messages: list[dict[str, Any]] = Field(default_factory=list)
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    reasoning_effort: Optional[str] = None
    stream_options: Optional[dict[str, Any]] = None


def verify_bridge_api_key(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> None:
    """校验 Cherry Studio / 外部 OpenAI 客户端的 Bearer Key（未配置 DYNOPT_API_KEY 时本地免密放行）。"""
    expected = (request.app.state.web_settings.openai_bridge_api_key or "").strip()
    if not expected:
        return
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key for DynOpt-Master OpenAI bridge.",
        )


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("text", "input_text"):
                txt = str(item.get("text") or "")
                if txt:
                    parts.append(txt)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


def _convert_openai_messages_to_sdk_input(
    messages: list[dict[str, Any]],
) -> tuple[list[Any], str, bool]:
    """将 Cherry Studio 发来的标准 OpenAI messages 转为 OpenAI Agents SDK 输入列表。

    兼容：
        - 多轮 user / assistant 历史；
        - Cherry Studio 粘贴/上传的多模态 `image_url`（data URL）自动转为 `input_image`；
        - Cherry Studio 助手自定义 `system` 提示词作为补充约束柔和附在最后一条 user 消息前，不覆盖科研团队系统指令。
    """
    system_notes: list[str] = []
    sdk_items: list[Any] = []
    latest_user_text = ""
    has_images = False

    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        content = msg.get("content")
        if role == "system":
            txt = _extract_text_from_content(content).strip()
            if txt:
                system_notes.append(txt)
            continue
        if role not in ("user", "assistant"):
            continue

        if role == "user" and isinstance(content, list):
            blocks: list[dict[str, Any]] = []
            text_parts: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype in ("text", "input_text"):
                    t = str(part.get("text") or "")
                    if t:
                        text_parts.append(t)
                        blocks.append({"type": "input_text", "text": t})
                elif ptype == "image_url":
                    raw_img = part.get("image_url")
                    url = raw_img.get("url", "") if isinstance(raw_img, dict) else str(raw_img or "")
                    if url:
                        has_images = True
                        blocks.append({"type": "input_image", "image_url": url})
                elif ptype == "input_image" and part.get("image_url"):
                    has_images = True
                    blocks.append({"type": "input_image", "image_url": str(part["image_url"])})
            if not blocks:
                blocks.append({"type": "input_text", "text": "请阅读我上传的图片并分析。"})
            latest_user_text = "\n".join(text_parts).strip()
            sdk_items.append({"role": "user", "content": blocks})
        else:
            txt = _extract_text_from_content(content)
            if role == "user":
                latest_user_text = txt.strip()
            sdk_items.append({"role": role, "content": txt})

    # 将 `/skill <技能名>` 快捷语法无缝展开，并附带 Cherry Studio 助手补充要求
    if sdk_items and sdk_items[-1].get("role") == "user":
        last = sdk_items[-1]
        prefix = ""
        if system_notes:
            prefix = "客户端附加要求：\n" + "\n".join(system_notes) + "\n\n"
        if isinstance(last["content"], str):
            expanded = _expand_skill_prefix(last["content"])
            last["content"] = f"{prefix}{expanded}" if prefix else expanded
        elif isinstance(last["content"], list):
            for blk in last["content"]:
                if blk.get("type") == "input_text":
                    expanded = _expand_skill_prefix(str(blk.get("text") or ""))
                    blk["text"] = f"{prefix}{expanded}" if prefix else expanded
                    break

    return sdk_items, latest_user_text, has_images


def _cherry_safe_approval(req: ApprovalRequest) -> bool:
    """外部 OpenAI 客户端无 HITL 弹窗时的非阻塞安全审批策略：
    常规科学计算与沙盒训练自动放行；删除本地文献库等破坏性操作一律安全拒绝并提示回工作台确认。
    """
    if req.risk_level == "high" or req.tool_name == "delete_indexed_literature":
        return False
    return True


def _format_process_event_for_reasoning(ev: StreamEvent) -> str:
    """将内核思考/阶段/工具事件格式化为 Cherry Studio 折叠思考框里的简洁进度行。"""
    et = ev.event_type
    if et == "thinking":
        return ev.content
    if et == "stage_change":
        tag = f"{ev.agent_name} · {ev.stage}" if ev.stage else (ev.agent_name or "阶段")
        return f"\n[{tag}] {ev.content}\n"
    if et == "agent_handoff":
        return f"\n[专员交接] {ev.content}\n"
    if et == "tool_call":
        args_preview = str((ev.metadata or {}).get("arguments") or "")
        suffix = f" ({args_preview[:140]})" if args_preview else ""
        return f"\n[调用工具] {ev.agent_name or 'Agent'} -> {ev.content}{suffix}\n"
    if et == "tool_result":
        preview = (ev.content or "").replace("\n", " ")[:180]
        return f"[工具返回] {preview}\n"
    return ""


def _build_artifact_markdown_footer(request: Request, run_state: RunState) -> str:
    """将本次求解新产出的曲线图、框架图或论文 PDF 拼成 Cherry Studio 可直接内嵌预览的 Markdown 链接。"""
    base = str(request.base_url).rstrip("/")
    lines: list[str] = []

    def _art_url(p: str) -> str:
        return f"{base}/v1/artifacts?path={urllib.parse.quote(p, safe='')}"

    for fp in run_state.figure_paths[:6]:
        if Path(fp).is_file():
            name = Path(fp).name
            lines.append(f"![{name}]({_art_url(fp)})")
    for dp in run_state.diagram_paths[:4]:
        if Path(dp).is_file():
            name = Path(dp).name
            if dp.lower().endswith(".png"):
                lines.append(f"![{name}]({_art_url(dp)})")
            else:
                lines.append(f"- 框架图产物：[{name}]({_art_url(dp)})（本机路径：`{dp}`）")
    manuscript_pdf = getattr(run_state, "manuscript_pdf_path", None)
    if manuscript_pdf and Path(manuscript_pdf).is_file():
        name = Path(manuscript_pdf).name
        lines.append(f"- 编译论文 PDF：[{name}]({_art_url(str(manuscript_pdf))})（本机路径：`{manuscript_pdf}`）")
    if not lines:
        return ""
    return "\n\n本次生成科研产物：\n" + "\n".join(lines)


def _is_connection_probe(body: ChatCompletionsRequest, latest_user_text: str) -> bool:
    """识别 Cherry Studio 点击「检查」按钮发出的极短连通探针（max_tokens <= 16 且为简短问候）。"""
    tok_lim = body.max_tokens if body.max_tokens is not None else body.max_completion_tokens
    if tok_lim is None or tok_lim > 16:
        return False
    probe = latest_user_text.strip().lower().strip(".!！。")
    return probe in ("hi", "hello", "ping", "test", "ok", "你好", "1+1=?", "1+1")


def _resolve_team_for_bridge(
    request: Request,
    model_id: str,
    effort_override: Optional[str],
):
    """按虚拟模型 ID 与客户端传入的 reasoning_effort 组装 7 人科研团队。"""
    m = (model_id or "dynopt-master").strip().lower()
    want_effort = (effort_override or "").strip().lower()
    if not want_effort:
        if m == "dynopt-fast":
            want_effort = "low"
        elif m == "dynopt-deep":
            want_effort = "max"

    core = get_settings()
    caps = get_model_capabilities(core.llm_model, "", core.resolved_llm_base_url)
    ms = build_effective_model_settings(want_effort, caps)
    if ms is not None:
        return request.app.state.build_team_with_model(None, ms)
    return request.app.state.get_or_build_team()


async def _run_bridge_events(
    request: Request,
    body: ChatCompletionsRequest,
    run_state: RunState,
) -> AsyncIterator[StreamEvent]:
    sdk_items, latest_user_text, has_images = _convert_openai_messages_to_sdk_input(body.messages)
    if not sdk_items:
        yield StreamEvent(event_type="error", agent_name="Bridge", content="messages 不能为空。")
        yield StreamEvent(event_type="done", agent_name="Bridge", content="")
        return

    model_id = (body.model or "dynopt-master").strip().lower()
    mode: Literal["chat", "solve"] = "solve" if model_id == "dynopt-solve" else "chat"
    effective_text = latest_user_text
    if effective_text.startswith("/solve "):
        mode = "solve"
        effective_text = effective_text[len("/solve ") :].strip()

    custom_runner: Optional[CustomRunnerFn] = getattr(request.app.state, "custom_runner", None)
    if custom_runner is not None:
        async for ev in custom_runner(effective_text, mode, run_state, sdk_items[:-1], _cherry_safe_approval):
            yield ev
        return

    # 识别 Cherry Studio 「检查连通」极短探针，零 Token 秒回，不浪费额度
    if _is_connection_probe(body, latest_user_text):
        core = get_settings()
        yield StreamEvent(
            event_type="text_delta",
            agent_name="DynOpt-Master",
            content=f"DynOpt-Master 已就绪（底层模型：{core.llm_model}）。",
        )
        yield StreamEvent(event_type="done", agent_name="DynOpt-Master", content="")
        return

    team = _resolve_team_for_bridge(request, model_id, body.reasoning_effort)
    if mode == "solve" and not has_images:
        engine = WorkflowEngine(team=team)
        async for ev in engine.run_streamed(
            _expand_skill_prefix(effective_text),
            state=run_state,
            approval_handler=_cherry_safe_approval,
        ):
            yield ev
    else:
        run_input: Any = sdk_items if len(sdk_items) > 1 or has_images else sdk_items[0]["content"]
        async for ev in stream_agent_turn(
            team.coordinator,
            run_input,
            run_state=run_state,
            approval_handler=_cherry_safe_approval,
        ):
            yield ev


@router.get("/models")
def list_openai_models(_auth: None = Depends(verify_bridge_api_key)) -> dict[str, Any]:
    """OpenAI 标准 `/v1/models` 接口，供 Cherry Studio 一键拉取 DynOpt-Master 可选模式。"""
    return {
        "object": "list",
        "data": VIRTUAL_AGENT_MODELS,
    }


@router.get("/artifacts")
def serve_bridge_artifact(
    request: Request,
    path: str = Query(..., description="位于 runs/ 或 data/diagrams、data/manuscripts 下的科研产物路径"),
) -> FileResponse:
    """只读科研产物预览接口（严格 Path-Jail + 扩展名白名单，供 Cherry Studio 内嵌展示曲线图与 PDF）。"""
    ws = request.app.state.web_settings
    allowed_roots = [
        ws.runs_dir.resolve(),
        (ws.data_dir / "diagrams").resolve(),
        (ws.data_dir / "manuscripts").resolve(),
    ]
    target = Path(path).resolve()
    if not any(target.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="禁止访问允许目录之外的文件。")
    if target.suffix.lower() not in ALLOWED_ARTIFACT_SUFFIXES:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="不支持预览该文件类型。")
    if not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="产物文件不存在。")
    return FileResponse(str(target))


@router.post("/chat/completions")
async def create_chat_completion(
    body: ChatCompletionsRequest,
    request: Request,
    _auth: None = Depends(verify_bridge_api_key),
):
    """OpenAI 标准 `/v1/chat/completions` 接口（流式 SSE + 非流式 JSON，适配 Cherry Studio 深度思考折叠框与多模态读图）。"""
    completion_id = f"chatcmpl-dynopt-{uuid.uuid4().hex[:16]}"
    created_ts = int(time.time())
    model_name = body.model or "dynopt-master"
    run_state = RunState(session_id=completion_id)

    if body.stream:
        include_usage = bool((body.stream_options or {}).get("include_usage"))

        async def sse_gen() -> AsyncIterator[str]:
            def _chunk(delta: dict[str, Any], finish_reason: Optional[str] = None, usage: Optional[dict[str, int]] = None) -> str:
                payload: dict[str, Any] = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish_reason,
                        }
                    ],
                }
                if usage is not None:
                    payload["usage"] = usage
                return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            yield _chunk({"role": "assistant", "content": ""})
            emitted_text = False
            total_out_chars = 0

            try:
                async for ev in _run_bridge_events(request, body, run_state):
                    if ev.event_type == "text_delta" and ev.content:
                        emitted_text = True
                        total_out_chars += len(ev.content)
                        yield _chunk({"content": ev.content})
                    elif ev.event_type in ("thinking", "stage_change", "agent_handoff", "tool_call", "tool_result"):
                        r_txt = _format_process_event_for_reasoning(ev)
                        if r_txt:
                            total_out_chars += len(r_txt)
                            yield _chunk({"reasoning_content": r_txt})
                    elif ev.event_type in ("guardrail", "error") and ev.content:
                        msg = f"\n\n[{ev.event_type}] {ev.content}"
                        emitted_text = True
                        total_out_chars += len(msg)
                        yield _chunk({"content": msg})
                    elif ev.event_type == "done":
                        if not emitted_text and ev.content:
                            total_out_chars += len(ev.content)
                            yield _chunk({"content": ev.content})
                        footer = _build_artifact_markdown_footer(request, run_state)
                        if footer:
                            total_out_chars += len(footer)
                            yield _chunk({"content": footer})
            except Exception as exc:
                yield _chunk({"content": f"\n\n[error] {type(exc).__name__}: {exc}"})

            usage_obj = None
            if include_usage:
                prompt_chars = sum(len(_extract_text_from_content(m.get("content"))) for m in body.messages)
                p_tok = max(1, prompt_chars // 2)
                c_tok = max(1, total_out_chars // 2)
                usage_obj = {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok}

            yield _chunk({}, finish_reason="stop", usage=usage_obj)
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            sse_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # 非流式 JSON 响应
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    done_fallback = ""
    async for ev in _run_bridge_events(request, body, run_state):
        if ev.event_type == "text_delta" and ev.content:
            content_parts.append(ev.content)
        elif ev.event_type in ("thinking", "stage_change", "agent_handoff", "tool_call", "tool_result"):
            r_txt = _format_process_event_for_reasoning(ev)
            if r_txt:
                reasoning_parts.append(r_txt)
        elif ev.event_type in ("guardrail", "error") and ev.content:
            content_parts.append(f"\n\n[{ev.event_type}] {ev.content}")
        elif ev.event_type == "done" and ev.content:
            done_fallback = ev.content

    final_content = "".join(content_parts).strip() or done_fallback
    footer = _build_artifact_markdown_footer(request, run_state)
    if footer:
        final_content += footer
    final_reasoning = "".join(reasoning_parts).strip()

    msg_obj: dict[str, Any] = {"role": "assistant", "content": final_content}
    if final_reasoning:
        msg_obj["reasoning_content"] = final_reasoning

    prompt_chars = sum(len(_extract_text_from_content(m.get("content"))) for m in body.messages)
    p_tok = max(1, prompt_chars // 2)
    c_tok = max(1, (len(final_content) + len(final_reasoning)) // 2)
    return JSONResponse(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": created_ts,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            },
        }
    )
