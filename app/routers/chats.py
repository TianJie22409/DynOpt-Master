"""多会话管理与 SSE 流式科研执行路由（直连 dynopt.runner / dynopt.workflow，支持异步 HITL 审批）。"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.model_catalog import ALLOWED_EFFORT_VALUES, format_context_window, parse_context_window
from app.routers.approvals import ApprovalBroker, UserOptionsBroker
from app.routers.auth import get_current_user
from app.routers.models import (
    build_kernel_default_settings,
    build_runtime_from_config,
    resolve_user_model_selection,
)
from app.routers.uploads import extract_uploaded_document_safe, read_uploaded_file_meta
from app.routers.workspace import ensure_active_workspace, ensure_active_workspace_for_app
from dynopt.agents.common import (
    MCP_DISPLAY_LABELS,
    normalize_enabled_mcps,
    normalize_execution_mode,
    normalize_target_agent,
)
from dynopt.context import RunState
from dynopt.context_compact import CompactionConfig
from dynopt.hitl import (
    ApprovalRequest,
    HitlPolicy,
    normalize_permission_mode,
    reset_active_permission_mode,
    set_active_permission_mode,
)
from dynopt.multimodal import build_multimodal_user_item
from dynopt.runner import ApprovalHandler, StreamEvent, stream_agent_turn
from dynopt.skills import load_skill_content
from dynopt.tools.background_jobs import reset_active_job_context, set_active_job_context
from dynopt.tools.elsevier import get_elsevier_provider_status
from dynopt.tools.interaction import reset_user_options_handler, set_user_options_handler
from dynopt.tools.workspace import reset_active_workspace_root, set_active_workspace_root
from dynopt.workflow import WorkflowEngine

router = APIRouter(prefix="/api/chats", tags=["chats"])

# 可注入的流式运行函数签名（生产默认走 dynopt 内核，测试时可注入零 Token 假流）
CustomRunnerFn = Callable[
    [str, Literal["chat", "solve"], RunState, list[Any], ApprovalHandler],
    AsyncIterator[StreamEvent],
]


class CreateChatBody(BaseModel):
    title: str = Field(default="新科研会话", max_length=80)
    mode: Literal["chat", "solve"] = "chat"
    workspace_id: Optional[str] = Field(
        default=None,
        max_length=64,
        description="可选关联的项目工作区 ID；省略时自动关联当前激活项目",
    )


class PinChatBody(BaseModel):
    pinned: bool = True


class AssignChatWorkspaceBody(BaseModel):
    workspace_id: Optional[str] = Field(default=None, max_length=64)


class CancelChatBody(BaseModel):
    reason: Literal["user_cancel", "steer_interrupt"] = "user_cancel"


class InjectChatBody(BaseModel):
    message: str = Field(default="", max_length=20000)
    images: list[str] = Field(default_factory=list, description="可选随追加问题一起上传的图片 image_id 列表")
    files: list[str] = Field(default_factory=list, description="可选随追加问题一起上传的文档 file_id 列表")


class StreamTurnBody(BaseModel):
    message: str = Field(default="", max_length=20000)
    mode: Literal["chat", "solve"] = "chat"
    images: list[str] = Field(default_factory=list, description="通过 /api/uploads/image 上传的图片 image_id 列表")
    files: list[str] = Field(default_factory=list, description="通过 /api/uploads/file 上传的文档 file_id 列表")
    model_config_id: Optional[str] = Field(default=None, description="可选指定本次对话使用的自定义模型 config_id")
    reasoning_effort: Optional[str] = Field(default=None, description="可选覆盖本次对话的思考强度（按模型官方支持档位）")
    context_window: Optional[int] = Field(default=None, description="可选覆盖本次对话的上下文窗口（支持整数或 '128K'/'1M'）")
    permission_mode: Optional[str] = Field(default=None, description="可选指定本次对话的项目本地权限档位（默认跟随当前活动工作区配置）")
    enabled_mcps: list[str] = Field(
        default_factory=list,
        description="本次显式开启的外部科研 MCP 检索源（academic_mcp / elsevier_research / arxiv_research / lacuna_research）；空列表表示仅查本地文献库",
    )
    execution_mode: Literal["standard", "plan", "goal"] = Field(
        default="standard",
        description="执行模式：standard（标准）/ plan（计划模式）/ goal（目标模式）",
    )
    target_agent: str = Field(
        default="auto",
        description="可选指定起始执行专员（auto 表示由 Coordinator 自主调度，或指定 Formulator/Solver/Coder/Debugger/Analyst/Illustrator/PaperWriter/Reviewer）",
    )

    @field_validator("enabled_mcps", mode="before")
    @classmethod
    def _validate_enabled_mcps(cls, value: Any) -> list[str]:
        return normalize_enabled_mcps(value)

    @field_validator("execution_mode", mode="before")
    @classmethod
    def _validate_execution_mode(cls, value: Any) -> str:
        return normalize_execution_mode(value)

    @field_validator("target_agent", mode="before")
    @classmethod
    def _validate_target_agent(cls, value: Any) -> str:
        return normalize_target_agent(value)

    @field_validator("permission_mode", mode="before")
    @classmethod
    def _validate_permission(cls, value: Any) -> Optional[str]:
        if value is None or str(value).strip() == "":
            return None
        return normalize_permission_mode(value, allow_none=True)

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _validate_effort(cls, value: Any) -> Optional[str]:
        if value is None or str(value).strip() == "":
            return None
        s = str(value).strip().lower()
        if s not in ALLOWED_EFFORT_VALUES:
            raise ValueError(f"不支持的思考强度：{value!r}")
        return s

    @field_validator("context_window", mode="before")
    @classmethod
    def _validate_ctx(cls, value: Any) -> Optional[int]:
        if value is None or str(value).strip() == "":
            return None
        return parse_context_window(value)


def _sse_line(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _is_chat_running(request: Request, chat_id: str) -> bool:
    """精确判定某个会话当前是否真的有活跃执行任务（按 chat_id 严格隔离）。"""
    active_runs: dict[str, dict[str, Any]] = getattr(request.app.state, "active_runs", {})
    entry = active_runs.get(chat_id)
    if not entry:
        return False
    task: Optional[asyncio.Task[Any]] = entry.get("task")
    return task is not None and not task.done()


def _finalize_task_steps(
    steps: list[dict[str, Any]],
    *,
    fallback_status: Literal["done", "failed", "cancelled"],
) -> tuple[list[dict[str, Any]], bool]:
    """将非运行状态下遗留的 in_progress 步骤收口，防止空闲/已完成会话误显示运行中。"""
    changed = False
    cleaned: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        item = dict(step)
        if item.get("status") == "in_progress":
            item["status"] = fallback_status
            changed = True
        cleaned.append(item)
    return cleaned, changed


@router.get("")
def list_chats(request: Request, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    db = request.app.state.db
    chats_out: list[dict[str, Any]] = []
    for c in db.list_chats(user["user_id"]):
        row = dict(c)
        row["is_running"] = _is_chat_running(request, str(row.get("chat_id") or ""))
        chats_out.append(row)
    return {"status": "ok", "chats": chats_out}


@router.post("")
def create_chat(
    body: CreateChatBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    db = request.app.state.db
    ws_id: Optional[str] = None
    if body.workspace_id is not None:
        clean_ws = body.workspace_id.strip()
        if clean_ws:
            found = db.get_workspace(user["user_id"], clean_ws)
            if found is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="目标项目目录不存在。")
            ws_id = clean_ws
    else:
        active_ws = db.get_active_workspace(user["user_id"])
        if active_ws is not None:
            ws_id = str(active_ws["workspace_id"])
    chat = dict(db.create_chat(user["user_id"], title=body.title, mode=body.mode, workspace_id=ws_id))
    chat["is_running"] = False
    return {"status": "ok", "chat": chat}


@router.put("/{chat_id}/pin")
def pin_chat(
    chat_id: str,
    body: PinChatBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """置顶或取消置顶指定会话。"""
    db = request.app.state.db
    updated = db.set_chat_pinned(user["user_id"], chat_id, body.pinned)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在。")
    updated["is_running"] = _is_chat_running(request, chat_id)
    return {"status": "ok", "chat": updated}


@router.put("/{chat_id}/workspace")
def assign_chat_workspace(
    chat_id: str,
    body: AssignChatWorkspaceBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """调整会话归属的项目目录（传 null/空串表示移出项目分组）。"""
    db = request.app.state.db
    ws_id: Optional[str] = None
    if body.workspace_id and body.workspace_id.strip():
        clean_ws = body.workspace_id.strip()
        if db.get_workspace(user["user_id"], clean_ws) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="目标项目目录不存在。")
        ws_id = clean_ws
    updated = db.set_chat_workspace(user["user_id"], chat_id, ws_id)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在。")
    updated["is_running"] = _is_chat_running(request, chat_id)
    return {"status": "ok", "chat": updated}


@router.get("/{chat_id}")
def get_chat_detail(
    chat_id: str,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    db = request.app.state.db
    chat = db.get_chat(chat_id, user["user_id"])
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在或无权访问。")
    chat_out = dict(chat)
    running = _is_chat_running(request, chat_id)
    chat_out["is_running"] = running
    # 若该会话当前并未在后端运行，清理任何历史残留的 in_progress 步骤（如曾异常退出或服务重启）
    if not running and isinstance(chat_out.get("run_state"), dict):
        rs = dict(chat_out["run_state"])
        raw_steps = rs.get("task_steps")
        if isinstance(raw_steps, list) and any(
            isinstance(s, dict) and s.get("status") == "in_progress" for s in raw_steps
        ):
            items = chat_out.get("items") or []
            last_item = items[-1] if items else None
            last_ev = str(last_item.get("event_type") or "") if isinstance(last_item, dict) else ""
            last_payload = last_item.get("payload") if isinstance(last_item, dict) else {}
            last_interrupted = bool(isinstance(last_payload, dict) and last_payload.get("interrupted"))
            fallback: Literal["done", "failed", "cancelled"] = (
                "done"
                if (last_ev == "assistant_message" and not last_interrupted)
                else ("failed" if last_ev == "error" else "cancelled")
            )
            cleaned_steps, changed = _finalize_task_steps(raw_steps, fallback_status=fallback)
            if changed:
                rs["task_steps"] = cleaned_steps
                chat_out["run_state"] = rs
                db.update_chat_state(chat_id, run_state=rs)
    return {"status": "ok", "chat": chat_out}


@router.delete("/{chat_id}")
def delete_chat(
    chat_id: str,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    db = request.app.state.db
    chat = db.get_chat(chat_id, user["user_id"])
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在或无权删除。")
    # 删除会话前先平稳取消该会话可能仍在后台运行的任务（不影响其他会话）
    active_runs: dict[str, dict[str, Any]] = getattr(request.app.state, "active_runs", {})
    entry = active_runs.pop(chat_id, None)
    if entry is not None:
        entry["reason"] = "user_cancel"
        cancel_ev: Optional[asyncio.Event] = entry.get("cancel_event")
        if cancel_ev is not None:
            cancel_ev.set()
        task: Optional[asyncio.Task[Any]] = entry.get("task")
        if task is not None and not task.done():
            task.cancel()
    ok = db.delete_chat(chat_id, user["user_id"])
    if not ok:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在或无权删除。")
    return {"status": "ok", "deleted": chat_id}


@router.post("/{chat_id}/cancel")
async def cancel_chat_run(
    chat_id: str,
    request: Request,
    body: Optional[CancelChatBody] = None,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """显式打断当前会话正在运行的智能体任务（支持手动 Cancel 或 Send-After 立即插入）。"""
    db = request.app.state.db
    chat = db.get_chat(chat_id, user["user_id"])
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在或无权访问。")

    reason = body.reason if body is not None else "user_cancel"
    active_runs: dict[str, dict[str, Any]] = getattr(request.app.state, "active_runs", {})
    entry = active_runs.get(chat_id)
    if entry is None:
        return {"status": "ok", "cancelled": False, "chat_id": chat_id, "reason": reason}

    entry["reason"] = reason
    cancel_ev: Optional[asyncio.Event] = entry.get("cancel_event")
    if cancel_ev is not None:
        cancel_ev.set()
    task: Optional[asyncio.Task[Any]] = entry.get("task")
    if task is not None and not task.done():
        task.cancel()
    return {"status": "ok", "cancelled": True, "chat_id": chat_id, "reason": reason}


@router.post("/{chat_id}/inject")
async def inject_chat_message(
    chat_id: str,
    body: InjectChatBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """运行中无损并入新问题：绝不打断或覆盖正在执行的原问题，让新老问题一并完整执行。"""
    db = request.app.state.db
    chat = db.get_chat(chat_id, user["user_id"])
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在或无权访问。")

    image_paths = _resolve_uploaded_image_paths(request, body.images)
    attached_files = _resolve_uploaded_files(request, body.files)
    clean_message = body.message.strip()
    if not clean_message and not image_paths and not attached_files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="请输入消息文本，或上传至少一张图片/一份文档。",
        )
    if not clean_message:
        clean_message = _default_attachment_prompt(image_paths=image_paths, attached_files=attached_files)

    active_runs: dict[str, dict[str, Any]] = getattr(request.app.state, "active_runs", {})
    entry = active_runs.get(chat_id)
    if entry is None:
        return {"status": "ok", "injected": False, "mode": "fallback_send", "chat_id": chat_id}

    cancel_ev: Optional[asyncio.Event] = entry.get("cancel_event")
    task: Optional[asyncio.Task[Any]] = entry.get("task")
    inject_q: Optional[asyncio.Queue[dict[str, Any]]] = entry.get("inject_queue")
    if (
        not entry.get("accepting_inject", False)
        or inject_q is None
        or (cancel_ev is not None and cancel_ev.is_set())
        or (task is not None and task.done())
    ):
        return {"status": "ok", "injected": False, "mode": "fallback_send", "chat_id": chat_id}

    expanded_msg = _expand_skill_prefix(clean_message)
    files_ctx = _format_attached_files_context(request, attached_files)
    model_msg = f"{expanded_msg}\n\n{files_ctx}" if files_ctx else expanded_msg
    serialized_files = _serialize_attached_files(attached_files)
    inject_payload: dict[str, Any] = {
        "content": clean_message,
        "model_content": model_msg,
        "input_item": build_multimodal_user_item(model_msg, image_paths) if image_paths else None,
        "images": [f"/api/uploads/image/{p.name}" for p in image_paths],
        "files": serialized_files,
        "image_paths": list(image_paths),
        "injected": True,
    }
    inject_q.put_nowait(inject_payload)
    return {
        "status": "ok",
        "injected": True,
        "mode": "live_append",
        "chat_id": chat_id,
        "queued_injects": inject_q.qsize(),
    }


def _resolve_uploaded_image_paths(request: Request, image_ids: list[str]) -> list[Path]:
    up_dir = request.app.state.web_settings.resolved_uploads_dir
    out: list[Path] = []
    for iid in image_ids:
        clean = Path(iid).name
        if clean != iid or ".." in iid:
            continue
        p = (up_dir / clean).resolve()
        try:
            p.relative_to(up_dir)
        except ValueError:
            continue
        if p.is_file():
            out.append(p)
    return out


def _resolve_uploaded_files(request: Request, file_ids: list[str]) -> list[dict[str, Any]]:
    """按严格单文件名 Path-Jail 解析用户随本轮消息上传的文档列表，并回填原始文件名与元信息。"""
    up_dir = request.app.state.web_settings.resolved_uploads_dir
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fid in file_ids:
        clean = Path(fid).name
        if not clean or clean != fid or ".." in fid or clean.lower().endswith(".meta.json") or clean in seen:
            continue
        p = (up_dir / clean).resolve()
        try:
            p.relative_to(up_dir)
        except ValueError:
            continue
        if not p.is_file():
            continue
        seen.add(clean)
        meta = read_uploaded_file_meta(p)
        ext = p.suffix.lower()
        out.append(
            {
                "file_id": clean,
                "filename": str(meta.get("filename") or clean),
                "ext": str(meta.get("ext") or ext),
                "size": int(meta.get("size") or p.stat().st_size),
                "format": str(meta.get("format") or ext.lstrip(".") or "text"),
                "page_count": meta.get("page_count"),
                "slide_count": meta.get("slide_count"),
                "sheet_count": meta.get("sheet_count"),
                "url": f"/api/uploads/file/{clean}",
                "abs_path": str(p),
                "path": p,
            }
        )
    return out


def _serialize_attached_files(attached_files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """去除内部 Path 对象，生成可直接落盘 SQLite 与推给前端渲染的干净附件列表。"""
    return [
        {k: v for k, v in item.items() if k != "path"}
        for item in attached_files
    ]


def _default_attachment_prompt(
    *,
    image_paths: list[Path],
    attached_files: list[dict[str, Any]],
) -> str:
    if attached_files and image_paths:
        return "请阅读我上传的图片和文件内容并进行分析。"
    if attached_files:
        names = "、".join(str(f.get("filename") or f.get("file_id")) for f in attached_files[:3])
        suffix = "等" if len(attached_files) > 3 else ""
        return f"请阅读我上传的文件（{names}{suffix}）并进行分析。"
    return "请阅读我上传的图片内容并进行分析。"


def _format_table_rows(rows: list[list[str]], *, max_rows: int = 40, max_cols: int = 16) -> str:
    lines: list[str] = []
    for row in rows[:max_rows]:
        cells = [str(c or "").replace("\r", " ").replace("\n", " ").strip() for c in row[:max_cols]]
        lines.append(" | ".join(cells))
    if len(rows) > max_rows:
        lines.append(f"...（其余 {len(rows) - max_rows} 行已省略）")
    return "\n".join(lines)


def _format_attached_files_context(
    request: Request,
    attached_files: list[dict[str, Any]],
    *,
    max_per_file: int = 10000,
    max_total: int = 24000,
) -> str:
    """提取用户上传文档的可读正文与磁盘路径，以结构化上下文块注入本轮 Agent 输入。"""
    if not attached_files:
        return ""
    up_dir = request.app.state.web_settings.resolved_uploads_dir
    remaining = max_total
    blocks: list[str] = [
        "[用户随本条消息上传的文档附件]",
        "以下为系统自动提取的附件内容预览与本机绝对路径。若文档较长、被截断、或需要翻看后续页码/运行 Python 处理表格，可直接调用 `read_document_file` / `read_local_file` 传入对应路径继续读取。",
    ]

    for idx, f in enumerate(attached_files, start=1):
        fp: Path = f["path"]
        fname = str(f.get("filename") or fp.name)
        fmt = str(f.get("format") or fp.suffix.lstrip(".") or "file")
        size_kb = max(0.1, float(f.get("size") or 0) / 1024.0)
        budget = min(max_per_file, max(800, remaining))
        header_parts = [f"附件 {idx}: `{fname}`", f"格式: {fmt}", f"大小: {size_kb:.1f} KB"]
        if isinstance(f.get("page_count"), int):
            header_parts.append(f"共 {f['page_count']} 页")
        elif isinstance(f.get("slide_count"), int):
            header_parts.append(f"共 {f['slide_count']} 页幻灯片")
        elif isinstance(f.get("sheet_count"), int):
            header_parts.append(f"共 {f['sheet_count']} 个工作表")

        section_lines = [
            f"--- {' | '.join(header_parts)} ---",
            f"本地路径: `{fp}`",
        ]

        if remaining <= 0:
            section_lines.append("（因本轮附件总字符预览上限已满，请按需调用 `read_document_file` 读取该文件。）")
            blocks.append("\n".join(section_lines))
            continue

        try:
            parsed = extract_uploaded_document_safe(
                fp,
                up_dir,
                start_page=1,
                end_page=12,
                max_chars=budget,
            )
            body_parts: list[str] = []
            text_content = str(parsed.get("content") or "").strip()
            if text_content:
                body_parts.append(text_content)

            if parsed.get("format") == "docx":
                tables = parsed.get("tables") or []
                if tables:
                    tbl_lines = ["[Word 表格提取]"]
                    for ti, rows in enumerate(tables[:5], start=1):
                        tbl_lines.append(f"表 {ti}:\n{_format_table_rows(rows, max_rows=25)}")
                    body_parts.append("\n".join(tbl_lines))
            elif parsed.get("format") == "xlsx":
                sheets = parsed.get("sheets") or []
                for sh in sheets[:4]:
                    sh_name = sh.get("sheet") or "Sheet"
                    rows = sh.get("rows") or []
                    body_parts.append(f"[工作表 {sh_name}（返回 {len(rows)} 行）]\n{_format_table_rows(rows, max_rows=45)}")
            elif parsed.get("format") in ("csv", "tsv"):
                rows = parsed.get("rows") or []
                total_rows = parsed.get("total_rows") or len(rows)
                body_parts.append(f"[表格数据（共 {total_rows} 行，预览前 {len(rows)} 行）]\n{_format_table_rows(rows, max_rows=50)}")

            if parsed.get("note"):
                body_parts.append(f"备注: {parsed['note']}")

            joined_body = "\n\n".join(p for p in body_parts if p).strip()
            if len(joined_body) > budget:
                joined_body = joined_body[:budget] + "\n...[预览已截断，完整内容请调用 read_document_file 分页或分段读取]"
            elif parsed.get("has_more_pages"):
                pr = parsed.get("page_range") or [1, 12]
                tp = parsed.get("total_pages") or "?"
                joined_body += (
                    f"\n...[当前预览第 {pr[0]}-{pr[-1]} 页 / 共 {tp} 页，"
                    f"可调用 read_document_file(file_path='{fp}', start_page={int(pr[-1]) + 1}, end_page={int(pr[-1]) + 15}) 继续读取后续页]"
                )
            elif parsed.get("truncated"):
                joined_body += f"\n...[文本预览已截断，如需全文请调用 read_local_file(file_path='{fp}') 分段读取]"

            if not joined_body:
                joined_body = "（未能提取到可见纯文本，可能是扫描版 PDF 或空白文档；可按需检查原文件。）"

            remaining -= len(joined_body)
            section_lines.append(joined_body)
        except Exception as exc:
            section_lines.append(f"（自动预览解析失败：{exc}；你仍可直接调用 `read_document_file` 或 Python 检查该文件。）")

        blocks.append("\n".join(section_lines))

    blocks.append("[/用户随本条消息上传的文档附件]")
    return "\n\n".join(blocks)


def _expand_skill_prefix(message: str) -> str:
    """若用户输入以 `/skill <技能名>` 开头，自动零拷贝展开该本地技能的完整 SKILL.md 规范。"""
    stripped = message.strip()
    if not stripped.startswith("/skill "):
        return message
    rest = stripped[len("/skill ") :].strip()
    if not rest:
        return message
    parts = rest.split(maxsplit=1)
    s_name = parts[0]
    s_task = parts[1] if len(parts) > 1 else "请先按该技能规范了解步骤并指导我如何开始。"
    loaded = load_skill_content(s_name)
    if loaded is None:
        return message
    return (
        f"请严格遵循本地技能 `{loaded['name']}` 的完整规范完成任务：\n\n"
        f"--- SKILL ({loaded['name']}) ---\n{loaded['content']}\n--- END SKILL ---\n\n"
        f"用户任务：{s_task}"
    )


def _select_active_mcp_servers_for_app(
    app: Any,
    enabled_mcps: list[str],
) -> tuple[list[Any], list[str], list[str]]:
    """按本次显式勾选的外部检索源过滤活跃 MCP 服务；未勾选返回空列表（严格仅本地库）。"""
    wanted = normalize_enabled_mcps(enabled_mcps)
    if not wanted:
        return [], [], []
    live_servers = list(getattr(app.state, "mcp_servers", []) or [])
    by_name: dict[str, Any] = {}
    for srv in live_servers:
        s_name = str(getattr(srv, "name", "") or "").strip()
        if s_name:
            by_name[s_name] = srv
    selected: list[Any] = []
    connected: list[str] = []
    missing: list[str] = []
    for name in wanted:
        if name == "elsevier_research":
            if get_elsevier_provider_status().get("connected"):
                connected.append(name)
            else:
                missing.append(name)
        elif name in by_name:
            selected.append(by_name[name])
            connected.append(name)
        else:
            missing.append(name)
    return selected, connected, missing


def _select_active_mcp_servers(
    request: Request,
    enabled_mcps: list[str],
) -> tuple[list[Any], list[str], list[str]]:
    return _select_active_mcp_servers_for_app(request.app, enabled_mcps)


async def run_kernel_stream_for_app(
    app: Any,
    user_id: str,
    message: str,
    mode: Literal["chat", "solve"],
    run_state: RunState,
    history: list[Any],
    approval_handler: ApprovalHandler,
    *,
    image_paths: list[Path],
    model_config_id: Optional[str] = None,
    model_selection: Optional[dict[str, Any]] = None,
    reasoning_effort: Optional[str] = None,
    context_window: Optional[int] = None,
    permission_mode: Optional[str] = None,
    enabled_mcps: Optional[list[str]] = None,
    execution_mode: Literal["standard", "plan", "goal"] = "standard",
    target_agent: str = "auto",
    cancel_event: Optional[asyncio.Event] = None,
    injected_messages: Optional[asyncio.Queue[Any]] = None,
) -> AsyncIterator[StreamEvent]:
    """生产模式：直接基于 FastAPI app.state 消费核心内核 StreamEvent 流（同时支撑用户对话与后台任务自动唤醒续跑）。"""
    db = app.state.db
    selection = model_selection or resolve_user_model_selection(db, user_id, model_config_id)
    custom_cfg = selection.get("custom_cfg")

    norm_mcps = normalize_enabled_mcps(enabled_mcps or [])
    eff_exec_mode = normalize_execution_mode(execution_mode)
    eff_target_agent = normalize_target_agent(target_agent)
    local_only = len(norm_mcps) == 0
    selected_mcps, connected_mcps, missing_mcps = _select_active_mcp_servers_for_app(app, norm_mcps)

    run_state.enabled_mcps = list(norm_mcps)
    run_state.retrieval_scope_controlled = True
    run_state.execution_mode = eff_exec_mode
    run_state.target_agent = eff_target_agent
    if eff_exec_mode == "goal":
        run_state.max_debug_rounds = max(int(run_state.max_debug_rounds or 3), 5)

    if custom_cfg is not None:
        custom_model, custom_settings, cfg_ctx = build_runtime_from_config(
            custom_cfg,
            effort_override=reasoning_effort,
        )
        team = app.state.build_team_with_model(
            custom_model,
            custom_settings,
            mcp_servers=selected_mcps,
            local_literature_only=local_only,
            execution_mode=eff_exec_mode,
            enabled_mcps=norm_mcps,
        )
        effective_ctx = context_window or cfg_ctx
    else:
        default_settings, default_ctx = build_kernel_default_settings(reasoning_effort)
        team = app.state.build_team_with_model(
            None,
            default_settings,
            mcp_servers=selected_mcps,
            local_literature_only=local_only,
            execution_mode=eff_exec_mode,
            enabled_mcps=norm_mcps,
        )
        effective_ctx = context_window or default_ctx

    if selection.get("protocol_warning"):
        yield StreamEvent(
            event_type="stage_change",
            agent_name="ModelRouter",
            stage="协议自动兼容",
            content=str(selection["protocol_warning"]),
            metadata={
                "resolved_model": selection.get("model"),
                "effective_protocol": selection.get("effective_protocol"),
            },
        )

    if eff_exec_mode == "plan":
        yield StreamEvent(
            event_type="stage_change",
            agent_name="ModeController",
            stage="计划模式",
            content="已启用计划模式（只读规划）：先调研现状并输出可执行计划待你确认，不会直接修改文件或启动重计算。",
            metadata={"execution_mode": "plan"},
        )
    elif eff_exec_mode == "goal":
        yield StreamEvent(
            event_type="stage_change",
            agent_name="ModeController",
            stage="目标模式",
            content="已启用目标模式（闭环达成）：步数预算提升至 320 步，将按里程碑持续迭代并通过确定性验证后再交付。",
            metadata={"execution_mode": "goal"},
        )

    if norm_mcps:
        chosen_labels = " + ".join(MCP_DISPLAY_LABELS.get(m, m) for m in norm_mcps)
        msg_mcp = f"已开启外部科研检索源：{chosen_labels}（与本地文献库联合检索）。"
        if missing_mcps:
            miss_labels = "、".join(MCP_DISPLAY_LABELS.get(m, m) for m in missing_mcps)
            msg_mcp += f"（注：{miss_labels} 当前未连接在线，将自动降级结合本地库与可用学术检索完成。）"
        yield StreamEvent(
            event_type="stage_change",
            agent_name="RetrievalRouter",
            stage="检索源配置",
            content=msg_mcp,
            metadata={
                "enabled_mcps": norm_mcps,
                "connected_mcps": connected_mcps,
                "missing_mcps": missing_mcps,
            },
        )

    # 按有效上下文窗口换算安全自动压缩预算，并设 240K 字符（约 80K tokens）实用聚焦上限，
    # 避免 1M 窗口模型堆积数十万字符工具噪音导致注意力发散和单轮思考剧增
    compact_cfg = CompactionConfig(max_chars=min(max(16_000, int(effective_ctx * 2.0)), 240_000))

    # 绑定当前用户激活的项目工作区目录与本地权限档位（Request Review / Default / Auto / Turbo）
    active_ws = ensure_active_workspace_for_app(app, user_id)
    effective_perm = normalize_permission_mode(
        permission_mode or active_ws.get("effective_permission_mode") or "default",
        allow_none=False,
    )
    assert effective_perm is not None
    ws_token = set_active_workspace_root(active_ws["root_path"])
    perm_token = set_active_permission_mode(effective_perm)
    active_hitl = HitlPolicy(permission_mode=effective_perm)

    expanded_msg = _expand_skill_prefix(message)
    try:
        # 计划模式或用户显式指定子专员时，直接走指定专员对话流，不绕去五阶段硬编排
        if mode == "solve" and not image_paths and eff_exec_mode != "plan" and eff_target_agent == "auto":
            engine = WorkflowEngine(team=team)
            async for ev in engine.run_streamed(
                expanded_msg,
                state=run_state,
                approval_handler=approval_handler,
                cancel_event=cancel_event,
            ):
                yield ev
        else:
            if image_paths:
                user_item = build_multimodal_user_item(expanded_msg, image_paths)
                run_input: Any = list(history) + [user_item]
            else:
                run_input = list(history) + [{"role": "user", "content": expanded_msg}] if history else expanded_msg
            starting_agent = team.resolve_starting_agent(
                eff_target_agent,
                active_agent_name=run_state.active_agent_name,
                has_history=bool(history),
            )
            if eff_target_agent != "auto":
                yield StreamEvent(
                    event_type="stage_change",
                    agent_name=starting_agent.name,
                    stage="指定专员接管",
                    content=f"已按你的选择直接由 {starting_agent.name} 接管执行本轮任务。",
                    metadata={"target_agent": eff_target_agent, "explicit_target_agent": True},
                )
            # 步数与 Token/时长软硬预算统一由内核 dynopt/budget.py 按执行模式分层解析（Plan 24/12、Standard 120/30、Goal 320/40），
            # 且均支持环境变量 DYNOPT_MAX_TURNS / DYNOPT_MAX_TOKENS_BUDGET / DYNOPT_MAX_WALL_SECONDS 覆盖
            turn_budget: Optional[int] = None
            seg_budget: Optional[int] = None

            async for ev in stream_agent_turn(
                starting_agent,
                run_input,
                run_state=run_state,
                max_turns=turn_budget,
                segment_max_turns=seg_budget,
                hitl_policy=active_hitl,
                approval_handler=approval_handler,
                compaction_config=compact_cfg,
                cancel_event=cancel_event,
                injected_messages=injected_messages,
            ):
                yield ev
    finally:
        reset_active_permission_mode(perm_token)
        reset_active_workspace_root(ws_token)


async def _default_kernel_stream(
    request: Request,
    user_id: str,
    message: str,
    mode: Literal["chat", "solve"],
    run_state: RunState,
    history: list[Any],
    approval_handler: ApprovalHandler,
    *,
    image_paths: list[Path],
    model_config_id: Optional[str] = None,
    model_selection: Optional[dict[str, Any]] = None,
    reasoning_effort: Optional[str] = None,
    context_window: Optional[int] = None,
    permission_mode: Optional[str] = None,
    enabled_mcps: Optional[list[str]] = None,
    execution_mode: Literal["standard", "plan", "goal"] = "standard",
    target_agent: str = "auto",
    cancel_event: Optional[asyncio.Event] = None,
    injected_messages: Optional[asyncio.Queue[Any]] = None,
) -> AsyncIterator[StreamEvent]:
    async for ev in run_kernel_stream_for_app(
        request.app,
        user_id,
        message,
        mode,
        run_state,
        history,
        approval_handler,
        image_paths=image_paths,
        model_config_id=model_config_id,
        model_selection=model_selection,
        reasoning_effort=reasoning_effort,
        context_window=context_window,
        permission_mode=permission_mode,
        enabled_mcps=enabled_mcps,
        execution_mode=execution_mode,
        target_agent=target_agent,
        cancel_event=cancel_event,
        injected_messages=injected_messages,
    ):
        yield ev


@router.post("/{chat_id}/stream")
async def stream_chat_turn(
    chat_id: str,
    body: StreamTurnBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> StreamingResponse:
    """以 SSE 流式返回一轮科研对话或五阶段闭环，并无损落库所有消息/多模态图片/工具/校验事件。"""
    db = request.app.state.db
    broker: ApprovalBroker = request.app.state.approval_broker
    chat = db.get_chat(chat_id, user["user_id"])
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在或无权访问。")

    image_paths = _resolve_uploaded_image_paths(request, body.images)
    attached_files = _resolve_uploaded_files(request, body.files)
    clean_message = body.message.strip()
    if not clean_message and not image_paths and not attached_files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="请输入消息文本，或上传至少一张图片/一份文档。",
        )
    if not clean_message:
        clean_message = _default_attachment_prompt(image_paths=image_paths, attached_files=attached_files)

    serialized_files = _serialize_attached_files(attached_files)
    files_ctx = _format_attached_files_context(request, attached_files)
    model_message = f"{clean_message}\n\n{files_ctx}" if files_ctx else clean_message

    # 先确定性解析本次对话目标模型（支持 "__kernel__" 显式命中 .env，绝不静默误调其他模型）
    try:
        model_selection = resolve_user_model_selection(db, user["user_id"], body.model_config_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    # 自动用首条科研问题命名默认标题
    if chat["title"] in ("新科研会话", "New Session") and clean_message:
        db.update_chat_state(chat_id, title=clean_message[:36], mode=body.mode)
    else:
        db.update_chat_state(chat_id, mode=body.mode)

    # 无损记录用户输入（含多模态图片 URL、上传文档元数据、实际命中的底层模型与协议、选定思考强度与上下文窗口）
    db.append_item(
        chat_id,
        role="user",
        event_type="user_message",
        payload={
            "content": clean_message,
            "mode": body.mode,
            "images": [f"/api/uploads/image/{p.name}" for p in image_paths],
            "files": serialized_files,
            "model_config_id": model_selection["config_id"],
            "resolved_model": model_selection["model"],
            "resolved_protocol": model_selection["effective_protocol"],
            "model_source": model_selection["source"],
            "reasoning_effort": body.reasoning_effort,
            "context_window": body.context_window,
            "context_window_label": format_context_window(body.context_window) if body.context_window else None,
            "enabled_mcps": list(body.enabled_mcps),
            "execution_mode": body.execution_mode,
            "target_agent": body.target_agent,
        },
    )

    run_state = RunState(session_id=chat_id)
    run_state.restore_from_summary(chat.get("run_state"))
    run_state.enabled_mcps = list(body.enabled_mcps)
    run_state.retrieval_scope_controlled = True
    run_state.execution_mode = body.execution_mode
    run_state.target_agent = body.target_agent
    if body.execution_mode == "goal":
        run_state.max_debug_rounds = max(int(run_state.max_debug_rounds or 3), 5)
    prev_history = chat.get("history", [])
    custom_runner: Optional[CustomRunnerFn] = getattr(request.app.state, "custom_runner", None)

    async def event_generator() -> AsyncIterator[str]:
        queue: asyncio.Queue[Optional[StreamEvent]] = asyncio.Queue()
        cancel_event = asyncio.Event()
        inject_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        text_chunks: list[str] = []
        last_text_agent: str = "Coordinator"
        flushed_assistant_segments: int = 0
        thinking_chunks: list[str] = []
        thinking_agent: str = ""
        new_history: Optional[list[Any]] = None
        active_runs: dict[str, dict[str, Any]] = getattr(request.app.state, "active_runs", {})
        run_entry: dict[str, Any] = {
            "user_id": user["user_id"],
            "cancel_event": cancel_event,
            "inject_queue": inject_queue,
            "accepting_inject": True,
            "task": None,
            "reason": "",
        }

        # 若同一会话已有残留未结束任务，先平稳打断旧任务再启动新轮
        prev_entry = active_runs.get(chat_id)
        if prev_entry is not None:
            if prev_entry.get("cancel_event") is not None:
                prev_entry["cancel_event"].set()
            if prev_entry.get("task") is not None and not prev_entry["task"].done():
                prev_entry["task"].cancel()

        def _flush_thinking_to_db() -> None:
            nonlocal thinking_agent
            if not thinking_chunks:
                return
            merged = "".join(thinking_chunks).strip()
            thinking_chunks.clear()
            if merged:
                db.append_item(
                    chat_id,
                    role="system",
                    event_type="thinking",
                    payload={
                        "event_type": "thinking",
                        "agent_name": thinking_agent or "Coordinator",
                        "stage": "思考过程",
                        "content": merged,
                        "metadata": {},
                    },
                )
            thinking_agent = ""

        async def web_approval_handler(req: ApprovalRequest) -> bool:
            pending = broker.create(
                user_id=user["user_id"],
                chat_id=chat_id,
                request_payload=req.model_dump(mode="json"),
            )
            await queue.put(
                StreamEvent(
                    event_type="approval_required",
                    agent_name="HITL",
                    stage=run_state.current_stage,
                    content=req.reason,
                    metadata={**req.model_dump(mode="json"), "approval_id": pending.approval_id},
                )
            )
            cancel_wait = asyncio.create_task(cancel_event.wait())
            try:
                done, _ = await asyncio.wait(
                    {pending.future, cancel_wait},
                    timeout=300.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if pending.future in done and not pending.future.cancelled():
                    approved = bool(pending.future.result())
                else:
                    broker.discard(pending.approval_id)
                    approved = False
            finally:
                if not cancel_wait.done():
                    cancel_wait.cancel()
            if cancel_event.is_set():
                return False
            await queue.put(
                StreamEvent(
                    event_type="stage_change",
                    agent_name="HITL",
                    stage="审批决定",
                    content=f"人工审批已{'批准' if approved else '拒绝'}工具 {req.tool_name}。",
                    metadata={"approval_id": pending.approval_id, "approved": approved},
                )
            )
            return approved

        async def web_options_handler(payload: dict[str, Any]) -> dict[str, Any]:
            opt_broker: UserOptionsBroker = request.app.state.options_broker
            pending = opt_broker.create(
                user_id=user["user_id"],
                chat_id=chat_id,
                payload=payload,
            )
            await queue.put(
                StreamEvent(
                    event_type="user_options_required",
                    agent_name="Coordinator",
                    stage="等待用户选择",
                    content=str(payload.get("title") or "请确认你的偏好选项"),
                    metadata={"question_id": pending.question_id, **payload},
                )
            )
            cancel_wait = asyncio.create_task(cancel_event.wait())
            try:
                done, _ = await asyncio.wait(
                    {pending.future, cancel_wait},
                    timeout=600.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if pending.future in done and not pending.future.cancelled():
                    res_data = pending.future.result()
                    answers = list(res_data.get("answers") or [])
                    cancelled = bool(res_data.get("cancelled", False))
                else:
                    opt_broker.discard(pending.question_id)
                    answers = []
                    cancelled = True
            finally:
                if not cancel_wait.done():
                    cancel_wait.cancel()

            if cancel_event.is_set():
                return {"status": "cancelled", "question_id": pending.question_id, "answers": [], "summary": "任务已取消"}

            parts: list[str] = []
            for a in answers:
                q_txt = str(a.get("question") or a.get("question_id") or "").strip()
                picks = [str(x).strip() for x in (a.get("selected") or []) if str(x).strip()]
                custom = str(a.get("custom_text") or "").strip()
                if custom:
                    picks.append(f"自定义：{custom}")
                if picks:
                    parts.append(f"{q_txt} -> {'、'.join(picks)}" if q_txt else "、".join(picks))
            summary = "用户已取消选项确认，请采用最合理的默认推荐方案继续或直接简明作答。" if cancelled else (
                "；".join(parts) if parts else "用户已确认继续。"
            )
            await queue.put(
                StreamEvent(
                    event_type="user_options_resolved",
                    agent_name="User",
                    stage="已确认选择",
                    content=summary,
                    metadata={
                        "question_id": pending.question_id,
                        "cancelled": cancelled,
                        "answers": answers,
                        "summary": summary,
                    },
                )
            )
            return {
                "status": "cancelled" if cancelled else "answered",
                "question_id": pending.question_id,
                "answers": answers,
                "summary": summary,
            }

        async def _producer() -> None:
            nonlocal new_history
            # 刷新当前运行事件循环供后台训练任务完成后跨线程唤醒使用
            request.app.state.event_loop = asyncio.get_running_loop()
            opts_token = set_user_options_handler(web_options_handler)
            job_ctx_token = set_active_job_context(
                chat_id=chat_id,
                user_id=user["user_id"],
                auto_resume_depth=0,
                run_meta={
                    "model_config_id": body.model_config_id,
                    "reasoning_effort": body.reasoning_effort,
                    "context_window": body.context_window,
                    "permission_mode": body.permission_mode,
                    "enabled_mcps": list(body.enabled_mcps),
                    "execution_mode": body.execution_mode,
                    "target_agent": body.target_agent,
                },
            )
            cur_history: list[Any] = list(prev_history)
            pending_done_ev: Optional[StreamEvent] = None
            try:
                async def _consume_leg(stream_iter: AsyncIterator[StreamEvent]) -> None:
                    nonlocal new_history, cur_history, pending_done_ev
                    leg_emitted_text = False
                    async for ev in stream_iter:
                        if cancel_event.is_set() and ev.event_type not in ("cancelled", "task_list"):
                            break
                        # 若内核未带 approval_id，交由 web_approval_handler 发出规范化审批事件，避免前端重复弹窗
                        if ev.event_type == "approval_required" and "approval_id" not in ev.metadata:
                            continue
                        if ev.event_type == "text_delta" and ev.content:
                            leg_emitted_text = True
                        if ev.event_type == "done":
                            in_list = ev.metadata.get("input_list")
                            if (
                                isinstance(in_list, list)
                                and len(in_list) > 0
                                and not ev.metadata.get("had_error")
                            ):
                                cur_history = list(in_list)
                                new_history = cur_history
                            pending_done_ev = ev
                            if not leg_emitted_text and ev.content and not inject_queue.empty():
                                await queue.put(
                                    StreamEvent(
                                        event_type="text_delta",
                                        agent_name=ev.agent_name or "Coordinator",
                                        stage=ev.stage,
                                        content=ev.content,
                                    )
                                )
                            continue
                        await queue.put(ev)

                first_iter = (
                    custom_runner(model_message, body.mode, run_state, cur_history, web_approval_handler)
                    if custom_runner is not None
                    else _default_kernel_stream(
                        request,
                        user["user_id"],
                        model_message,
                        body.mode,
                        run_state,
                        cur_history,
                        web_approval_handler,
                        image_paths=image_paths,
                        model_config_id=body.model_config_id,
                        model_selection=model_selection,
                        reasoning_effort=body.reasoning_effort,
                        context_window=body.context_window,
                        permission_mode=body.permission_mode,
                        enabled_mcps=body.enabled_mcps,
                        execution_mode=body.execution_mode,
                        target_agent=body.target_agent,
                        cancel_event=cancel_event,
                        injected_messages=inject_queue,
                    )
                )
                await _consume_leg(first_iter)

                # 若 solve 闭环、自定义 runner 或收尾瞬间仍有未消费的追加新问题，绝不丢弃：原问题已完整执行，顺接继续执行新问题
                while not cancel_event.is_set() and not inject_queue.empty():
                    extra_batch: list[dict[str, Any]] = []
                    while True:
                        try:
                            extra_batch.append(inject_queue.get_nowait())
                        except asyncio.QueueEmpty:
                            break
                    if not extra_batch:
                        break
                    for item in extra_batch:
                        await queue.put(
                            StreamEvent(
                                event_type="user_injected",
                                agent_name="User",
                                stage="顺带追加",
                                content=str(item.get("content") or ""),
                                metadata={
                                    "images": list(item.get("images") or []),
                                    "files": list(item.get("files") or []),
                                    "injected": True,
                                },
                            )
                        )
                    await queue.put(
                        StreamEvent(
                            event_type="stage_change",
                            agent_name=run_state.active_agent_name or "Coordinator",
                            stage="顺接追加新问题",
                            content=(
                                f"原问题已完整执行，正在保留全部上下文顺接执行 {len(extra_batch)} 条追加的新问题..."
                            ),
                            metadata={"injected_followup": True, "count": len(extra_batch)},
                        )
                    )
                    followup_texts = [
                        str(it.get("model_content") or it.get("content") or "").strip()
                        for it in extra_batch
                        if str(it.get("model_content") or it.get("content") or "").strip()
                    ]
                    followup_msg = "\n\n".join(followup_texts) or "请阅读我上传的附件内容并进行分析。"
                    followup_img_paths: list[Path] = []
                    for it in extra_batch:
                        for p in it.get("image_paths") or []:
                            if isinstance(p, Path):
                                followup_img_paths.append(p)

                    # 若 custom_runner 未返回 input_list，保底把原问题及已答内容补入历史，确保新问题看到原问题语境
                    if not cur_history:
                        cur_history = [{"role": "user", "content": model_message}]
                        if pending_done_ev is not None and pending_done_ev.content:
                            cur_history.append({"role": "assistant", "content": pending_done_ev.content})

                    pending_done_ev = None
                    followup_iter = (
                        custom_runner(followup_msg, "chat", run_state, cur_history, web_approval_handler)
                        if custom_runner is not None
                        else _default_kernel_stream(
                            request,
                            user["user_id"],
                            followup_msg,
                            "chat",
                            run_state,
                            cur_history,
                            web_approval_handler,
                            image_paths=followup_img_paths,
                            model_config_id=body.model_config_id,
                            model_selection=model_selection,
                            reasoning_effort=body.reasoning_effort,
                            context_window=body.context_window,
                            permission_mode=body.permission_mode,
                            enabled_mcps=body.enabled_mcps,
                            execution_mode=body.execution_mode,
                            target_agent=body.target_agent,
                            cancel_event=cancel_event,
                            injected_messages=inject_queue,
                        )
                    )
                    await _consume_leg(followup_iter)

                # 在单线程事件循环中原子关闭注入窗口后再发最终 done，彻底消除收尾竞态
                run_entry["accepting_inject"] = False
                if pending_done_ev is not None and not cancel_event.is_set():
                    await queue.put(pending_done_ev)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await queue.put(
                    StreamEvent(
                        event_type="error",
                        agent_name="WebShell",
                        stage=run_state.current_stage,
                        content=f"{type(exc).__name__}: {exc}",
                    )
                )
            finally:
                run_entry["accepting_inject"] = False
                reset_active_job_context(job_ctx_token)
                reset_user_options_handler(opts_token)
                await queue.put(None)

        producer_task = asyncio.create_task(_producer())
        run_entry["task"] = producer_task
        active_runs[chat_id] = run_entry
        completed_normally = False
        explicit_cancelled_emitted = False
        client_disconnected = False
        errored = False
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=0.4)
                except asyncio.TimeoutError:
                    if cancel_event.is_set():
                        break
                    if await request.is_disconnected():
                        client_disconnected = True
                        cancel_event.set()
                        break
                    continue
                if ev is None:
                    _flush_thinking_to_db()
                    break
                if ev.event_type == "thinking":
                    thinking_chunks.append(ev.content)
                    if ev.agent_name:
                        thinking_agent = ev.agent_name
                    yield _sse_line(ev.model_dump(mode="json"))
                elif ev.event_type == "text_delta":
                    _flush_thinking_to_db()
                    text_chunks.append(ev.content)
                    if ev.agent_name:
                        last_text_agent = ev.agent_name
                    yield _sse_line(ev.model_dump(mode="json"))
                elif ev.event_type == "user_injected":
                    _flush_thinking_to_db()
                    prior_text = "".join(text_chunks).strip()
                    text_chunks.clear()
                    if prior_text:
                        flushed_assistant_segments += 1
                        db.append_item(
                            chat_id,
                            role="assistant",
                            event_type="assistant_message",
                            payload={
                                "content": prior_text,
                                "agent_name": last_text_agent or "Coordinator",
                                "resolved_model": model_selection["model"],
                                "resolved_protocol": model_selection["effective_protocol"],
                                "model_source": model_selection["source"],
                                "run_state_summary": run_state.compact_summary(),
                            },
                        )
                    inj_imgs = ev.metadata.get("images") if isinstance(ev.metadata, dict) else []
                    inj_files = ev.metadata.get("files") if isinstance(ev.metadata, dict) else []
                    db.append_item(
                        chat_id,
                        role="user",
                        event_type="user_message",
                        payload={
                            "content": ev.content,
                            "mode": body.mode,
                            "images": list(inj_imgs) if isinstance(inj_imgs, list) else [],
                            "files": list(inj_files) if isinstance(inj_files, list) else [],
                            "injected": True,
                            "model_config_id": model_selection["config_id"],
                            "resolved_model": model_selection["model"],
                            "resolved_protocol": model_selection["effective_protocol"],
                            "model_source": model_selection["source"],
                        },
                    )
                    yield _sse_line(ev.model_dump(mode="json"))
                elif ev.event_type == "task_list":
                    steps = ev.metadata.get("steps")
                    if isinstance(steps, list):
                        run_state.set_task_steps(steps, manual=run_state.task_steps_manual)
                    yield _sse_line(
                        {
                            "event_type": "task_list",
                            "agent_name": ev.agent_name,
                            "stage": ev.stage,
                            "content": "",
                            "metadata": {"steps": list(run_state.task_steps)},
                        }
                    )
                else:
                    _flush_thinking_to_db()
                    # 剥离不可 JSON 序列化的内部 SDK 对象后再落盘与发 SSE
                    clean_meta = {
                        k: v
                        for k, v in ev.metadata.items()
                        if k not in ("input_list", "active_agent")
                    }
                    safe_ev = {
                        "event_type": ev.event_type,
                        "agent_name": ev.agent_name,
                        "stage": ev.stage,
                        "content": ev.content,
                        "metadata": json.loads(json.dumps(clean_meta, default=str, ensure_ascii=False)),
                    }
                    is_transient_heartbeat = (
                        ev.event_type == "stage_change"
                        and isinstance(ev.metadata, dict)
                        and bool(ev.metadata.get("heartbeat"))
                    )
                    if (
                        not is_transient_heartbeat
                        and ev.event_type
                        in (
                            "stage_change",
                            "agent_handoff",
                            "tool_call",
                            "tool_result",
                            "guardrail",
                            "approval_required",
                            "user_options_required",
                            "user_options_resolved",
                            "error",
                        )
                    ):
                        db.append_item(
                            chat_id,
                            role="system",
                            event_type=ev.event_type,
                            payload=safe_ev,
                        )
                        if ev.event_type == "error":
                            errored = True
                            if run_state.task_steps:
                                cleaned_steps, changed = _finalize_task_steps(
                                    run_state.task_steps, fallback_status="failed"
                                )
                                if changed:
                                    run_state.task_steps = cleaned_steps
                                    db.update_chat_state(chat_id, run_state=run_state.compact_summary())
                    elif ev.event_type == "cancelled":
                        explicit_cancelled_emitted = True
                        cancel_event.set()
                        if run_state.task_steps:
                            cleaned_steps, _ = _finalize_task_steps(
                                run_state.task_steps, fallback_status="cancelled"
                            )
                            run_state.task_steps = cleaned_steps
                        state_summary = run_state.compact_summary()
                        partial = "".join(text_chunks).strip()
                        if partial:
                            db.append_item(
                                chat_id,
                                role="assistant",
                                event_type="assistant_message",
                                payload={
                                    "content": partial + "\n\n（已由用户打断取消）",
                                    "agent_name": ev.agent_name or "Coordinator",
                                    "run_state_summary": state_summary,
                                    "interrupted": True,
                                },
                            )
                        db.append_item(chat_id, role="system", event_type="cancelled", payload=safe_ev)
                        db.update_chat_state(chat_id, run_state=state_summary)
                        if active_runs.get(chat_id) is run_entry:
                            active_runs.pop(chat_id, None)
                    elif ev.event_type == "done":
                        completed_normally = True
                        if run_state.task_steps:
                            cleaned_steps, _ = _finalize_task_steps(
                                run_state.task_steps, fallback_status="done"
                            )
                            run_state.task_steps = cleaned_steps
                        final_text = "".join(text_chunks).strip() or (
                            "" if flushed_assistant_segments > 0 else ev.content
                        )
                        state_summary = run_state.compact_summary()
                        safe_ev["content"] = final_text
                        safe_ev["metadata"]["run_state_summary"] = state_summary
                        safe_ev["metadata"]["resolved_model"] = model_selection["model"]
                        safe_ev["metadata"]["resolved_protocol"] = model_selection["effective_protocol"]
                        safe_ev["metadata"]["model_source"] = model_selection["source"]
                        if final_text:
                            db.append_item(
                                chat_id,
                                role="assistant",
                                event_type="assistant_message",
                                payload={
                                    "content": final_text,
                                    "agent_name": ev.agent_name or "Coordinator",
                                    "resolved_model": model_selection["model"],
                                    "resolved_protocol": model_selection["effective_protocol"],
                                    "model_source": model_selection["source"],
                                    "run_state_summary": state_summary,
                                },
                            )
                        db.update_chat_state(
                            chat_id,
                            run_state=state_summary,
                            history=(
                                new_history
                                if (new_history and not errored)
                                else prev_history
                            ),
                        )
                        if active_runs.get(chat_id) is run_entry:
                            active_runs.pop(chat_id, None)
                    yield _sse_line(safe_ev)

            # 若通过 /cancel API 显式打断而 producer 尚未发出 cancelled 事件，补发规范化 cancelled 帧给前端
            if cancel_event.is_set() and not completed_normally and not explicit_cancelled_emitted and not client_disconnected:
                for step in run_state.task_steps:
                    if step.get("status") == "in_progress":
                        step["status"] = "cancelled"
                if run_state.task_steps:
                    yield _sse_line(
                        {
                            "event_type": "task_list",
                            "agent_name": "WebShell",
                            "stage": "已取消",
                            "content": "",
                            "metadata": {"steps": list(run_state.task_steps)},
                        }
                    )
                reason_label = (
                    "已打断当前任务，准备立即插入新指令。"
                    if run_entry.get("reason") == "steer_interrupt"
                    else "任务已由用户点击 Cancel 打断取消。"
                )
                cancel_payload = {
                    "event_type": "cancelled",
                    "agent_name": "WebShell",
                    "stage": "已取消",
                    "content": reason_label,
                    "metadata": {"reason": run_entry.get("reason") or "user_cancel"},
                }
                explicit_cancelled_emitted = True
                partial = "".join(text_chunks).strip()
                state_summary = run_state.compact_summary()
                if partial:
                    db.append_item(
                        chat_id,
                        role="assistant",
                        event_type="assistant_message",
                        payload={
                            "content": partial + "\n\n（已由用户打断取消）",
                            "agent_name": "Coordinator",
                            "run_state_summary": state_summary,
                            "interrupted": True,
                        },
                    )
                db.append_item(chat_id, role="system", event_type="cancelled", payload=cancel_payload)
                db.update_chat_state(chat_id, run_state=state_summary)
                yield _sse_line(cancel_payload)
        finally:
            if active_runs.get(chat_id) is run_entry:
                active_runs.pop(chat_id, None)
            if not producer_task.done():
                producer_task.cancel()
            await asyncio.gather(producer_task, return_exceptions=True)
            chat_still_exists = db.get_chat(chat_id, user["user_id"]) is not None
            if chat_still_exists:
                _flush_thinking_to_db()
                if (client_disconnected or cancel_event.is_set()) and not completed_normally and not explicit_cancelled_emitted:
                    for step in run_state.task_steps:
                        if step.get("status") == "in_progress":
                            step["status"] = "cancelled"
                    state_summary = run_state.compact_summary()
                    partial = "".join(text_chunks).strip()
                    if partial:
                        db.append_item(
                            chat_id,
                            role="assistant",
                            event_type="assistant_message",
                            payload={
                                "content": partial + "\n\n（已由用户打断取消）",
                                "agent_name": "Coordinator",
                                "run_state_summary": state_summary,
                                "interrupted": True,
                            },
                        )
                    else:
                        db.append_item(
                            chat_id,
                            role="system",
                            event_type="cancelled",
                            payload={
                                "event_type": "cancelled",
                                "agent_name": "WebShell",
                                "stage": "已取消",
                                "content": "用户已手动打断本轮推理，后台任务已取消。",
                                "metadata": {"interrupted": True},
                            },
                        )
                    db.update_chat_state(chat_id, run_state=state_summary)
                elif not completed_normally and not explicit_cancelled_emitted and run_state.task_steps:
                    fallback: Literal["done", "failed", "cancelled"] = "failed" if errored else "cancelled"
                    cleaned_steps, changed = _finalize_task_steps(run_state.task_steps, fallback_status=fallback)
                    if changed:
                        run_state.task_steps = cleaned_steps
                        db.update_chat_state(chat_id, run_state=run_state.compact_summary())

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
