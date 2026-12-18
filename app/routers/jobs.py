"""异步后台训练 / 长耗时脚本管理路由、持久化事件广播与自动唤醒续聊引擎。

职责：
    1. 提供 REST 接口查看实时训练日志、任务列表与一键强杀进程树释放 GPU 显存（`/api/jobs`）；
    2. 提供会话级常驻 SSE 通道（`GET /api/chats/{chat_id}/events`），让后台任务状态变化与
       任务完成后的 Agent 自动唤醒续写实时推送到前端界面；
    3. 当后台任务结束时，自动采集退出码、末尾日志与新生成结果文件，在会话空闲时直接唤醒 Agent
       继续分析回答并无损落库；若会话正忙，则自动并入 `after_turn` 无损队列不打断用户当前对话。
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse

from app.routers.approvals import ApprovalBroker, UserOptionsBroker
from app.routers.auth import get_current_user
from app.routers.chats import (
    _finalize_task_steps,
    build_interrupted_turn_history,
    reconcile_chat_history_from_items,
    run_kernel_stream_for_app,
)
from app.routers.models import resolve_user_model_selection
from dynopt.context import RunState
from dynopt.hitl import ApprovalRequest
from dynopt.runner import StreamEvent
from dynopt.tools.background_jobs import (
    BackgroundJobManager,
    BackgroundJobRecord,
    reset_active_job_context,
    set_active_job_context,
    set_default_job_manager,
)
from dynopt.tools.interaction import reset_user_options_handler, set_user_options_handler

router = APIRouter(tags=["background_jobs"])


def _sse_line(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


class ChatEventHub:
    """按 chat_id 隔离的轻量异步事件广播中心，支撑常驻 SSE 实时推送后台任务与自动唤醒回复。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subs: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}

    def subscribe(self, chat_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=500)
        with self._lock:
            self._subs.setdefault(chat_id, set()).add(q)
        return q

    def unsubscribe(self, chat_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            bucket = self._subs.get(chat_id)
            if bucket is not None:
                bucket.discard(q)
                if not bucket:
                    self._subs.pop(chat_id, None)

    def publish(self, chat_id: str, payload: dict[str, Any]) -> None:
        if not chat_id:
            return
        with self._lock:
            queues = list(self._subs.get(chat_id, ()))
        for q in queues:
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                try:
                    q.put_nowait(payload)
                except Exception:
                    pass


def _serialize_job_for_ui(mgr: BackgroundJobManager, rec: BackgroundJobRecord, *, tail_lines: int = 30) -> dict[str, Any]:
    data = rec.model_dump(mode="json")
    data["log_tail"] = mgr.read_log_tail(rec.job_id, tail_lines=tail_lines, max_chars=3000)
    return data


def _build_wakeup_prompt(mgr: BackgroundJobManager, rec: BackgroundJobRecord) -> str:
    """构造后台任务完成后的结构化唤醒指令，让 Agent 醒来即可读取日志与产物并继续汇报。"""
    log_tail = mgr.read_log_tail(rec.job_id, tail_lines=60, max_chars=4500)
    outputs_info = mgr.inspect_outputs(rec)
    exp_lines: list[str] = []
    for item in outputs_info.get("expected_outputs") or []:
        flag = f"已生成 ({item['size_kb']} KB)" if item.get("exists") else "未生成"
        exp_lines.append(f"- {item['path']} [{flag}]")
    recent_files = outputs_info.get("recent_artifacts") or []

    status_cn = {
        "completed": "已正常完成",
        "failed": "运行报错退出",
        "timed_out": "因超时已终止",
        "cancelled": "已手动取消",
    }.get(rec.status, rec.status)

    parts = [
        f"【系统后台任务完成自动唤醒通知】",
        f"你之前在后台启动的任务「{rec.label}」（job_id={rec.job_id}）{status_cn}。",
        f"- 运行状态：{rec.status}（exit_code={rec.exit_code}，耗时 {rec.duration_seconds:.1f}s）",
        f"- 工作目录：{rec.cwd}",
        f"- 日志文件：{rec.log_path}",
    ]
    if rec.error_message:
        parts.append(f"- 异常摘要：{rec.error_message}")
    if exp_lines:
        parts.append("- 预期产物核查：\n" + "\n".join(exp_lines))
    if recent_files:
        parts.append("- 本次任务期间新生成/更新的文件：\n" + "\n".join(f"  - {p}" for p in recent_files[:12]))
    if rec.on_complete_instruction:
        parts.append(f"- 原定后续计划：{rec.on_complete_instruction}")
    if log_tail:
        parts.append(f"- 运行日志末尾摘录：\n```text\n{log_tail}\n```")

    if rec.status == "completed":
        parts.append(
            "请立即读取相关输出文件与核心指标（不要重复重新启动同一个已成功脚本），"
            "基于真实结果继续向用户汇报分析结论、关键指标、生成的图表/文件链接及下一步建议。"
        )
    else:
        parts.append(
            "请读取上述报错日志与相关脚本，精准定位根因并向用户说明失败原因与修复方案；"
            "如明确可一键修复，修复代码后再决定是否重跑（注意连续自动唤醒上限）。"
        )
    return "\n".join(parts)


async def run_autonomous_chat_turn(
    app: Any,
    record: BackgroundJobRecord,
) -> None:
    """后台任务结束后自动唤醒对应会话的 Agent，执行完整流式推理、实时推送 SSE 并无损落库。"""
    chat_id = record.chat_id
    user_id = record.user_id
    if not chat_id or not user_id:
        return

    db = app.state.db
    mgr: BackgroundJobManager = app.state.job_manager
    hub: ChatEventHub = app.state.chat_event_hub
    broker: ApprovalBroker = app.state.approval_broker
    options_broker: UserOptionsBroker = app.state.options_broker
    active_runs: dict[str, dict[str, Any]] = app.state.active_runs

    # 校验会话仍存在
    chat = db.get_chat(chat_id, user_id)
    if chat is None:
        return

    wakeup_msg = _build_wakeup_prompt(mgr, record)
    wakeup_summary = (
        f"后台任务「{record.label}」{('已完成' if record.status == 'completed' else '已结束')} "
        f"（exit={record.exit_code}，耗时 {record.duration_seconds:.1f}s），正在自动唤醒 Agent 读取结果并继续回答..."
    )

    # 若同一会话此刻正有用户在运行，优先走无损 after_turn 注入，避免打断当前对话
    existing = active_runs.get(chat_id)
    if existing is not None:
        ex_task = existing.get("task")
        if ex_task is not None and not ex_task.done():
            if existing.get("accepting_inject") and existing.get("inject_queue") is not None:
                await existing["inject_queue"].put(
                    {
                        "content": wakeup_msg,
                        "images": [],
                        "image_paths": [],
                        "system_wakeup": True,
                        "job_id": record.job_id,
                    }
                )
                hub.publish(
                    chat_id,
                    {
                        "event_type": "background_job_notice",
                        "agent_name": "JobScheduler",
                        "stage": "排队自动唤醒",
                        "content": f"后台任务「{record.label}」已结束，将在你当前这轮回答完成后自动读取结果并接着汇报。",
                        "metadata": {"job_id": record.job_id, "status": record.status},
                    },
                )
                return
            # 若上一轮正在收尾，稍等其释放 active_runs 再起新一轮
            for _ in range(30):
                if ex_task.done() or active_runs.get(chat_id) is not existing:
                    break
                await asyncio.sleep(0.1)

    # 重新读取最新会话状态与历史
    chat = db.get_chat(chat_id, user_id)
    if chat is None:
        return

    run_meta = dict(record.run_meta or {})
    model_config_id = run_meta.get("model_config_id")
    reasoning_effort = run_meta.get("reasoning_effort")
    context_window = run_meta.get("context_window")
    permission_mode = run_meta.get("permission_mode")
    enabled_mcps = list(run_meta.get("enabled_mcps") or [])
    execution_mode = str(run_meta.get("execution_mode") or "standard")
    if execution_mode not in ("standard", "plan", "goal"):
        execution_mode = "standard"
    target_agent = str(run_meta.get("target_agent") or "auto")

    try:
        model_selection = resolve_user_model_selection(db, user_id, model_config_id)
    except Exception:
        model_selection = resolve_user_model_selection(db, user_id, None)

    # 持久化系统唤醒触发记录，刷新页面也能清晰看到为什么冒出新回复
    wakeup_notice_payload = {
        "event_type": "background_job_wakeup",
        "agent_name": "JobScheduler",
        "stage": "后台任务完成 · 自动续跑",
        "content": wakeup_summary,
        "metadata": {
            "job_id": record.job_id,
            "label": record.label,
            "status": record.status,
            "exit_code": record.exit_code,
            "duration_seconds": record.duration_seconds,
            "log_path": record.log_path,
            "auto_resume_depth": record.auto_resume_depth + 1,
        },
    }
    db.append_item(chat_id, role="system", event_type="background_job_wakeup", payload=wakeup_notice_payload)
    hub.publish(chat_id, {**wakeup_notice_payload, "event_type": "auto_resume_started"})

    run_state = RunState(session_id=chat_id)
    run_state.restore_from_summary(chat.get("run_state"))
    run_state.enabled_mcps = list(enabled_mcps)
    run_state.retrieval_scope_controlled = True
    run_state.execution_mode = execution_mode  # type: ignore[assignment]
    run_state.target_agent = target_agent
    chat_workspace_id: Optional[str] = chat.get("workspace_id")
    chat_workspace_root: Optional[str] = chat.get("workspace_root") or (record.cwd or None)
    prev_history = reconcile_chat_history_from_items(list(chat.get("history") or []), list(chat.get("items") or []))
    custom_runner = getattr(app.state, "custom_runner", None)

    cancel_event = asyncio.Event()
    inject_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    run_entry: dict[str, Any] = {
        "user_id": user_id,
        "cancel_event": cancel_event,
        "inject_queue": inject_queue,
        "accepting_inject": True,
        "task": asyncio.current_task(),
        "reason": "",
        "autonomous": True,
        "job_id": record.job_id,
        "cleanup_done": asyncio.Event(),
    }
    active_runs[chat_id] = run_entry

    text_chunks: list[str] = []
    last_text_agent = "Coordinator"
    thinking_chunks: list[str] = []
    thinking_agent = ""
    new_history: Optional[list[Any]] = None
    completed_normally = False
    errored = False

    def _flush_thinking() -> None:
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
                    "metadata": {"autonomous_wakeup": True, "job_id": record.job_id},
                },
            )

    async def auto_approval_handler(req: ApprovalRequest) -> bool:
        pending = broker.create(
            chat_id=chat_id,
            user_id=user_id,
            tool_name=req.tool_name,
            risk_level=req.risk_level,
            reason=req.reason,
            arguments_preview=req.arguments_preview,
        )
        hub.publish(
            chat_id,
            {
                "event_type": "approval_required",
                "agent_name": "HITL",
                "stage": "等待人工审批",
                "content": req.reason,
                "metadata": {
                    "approval_id": pending.approval_id,
                    "tool_name": req.tool_name,
                    "risk_level": req.risk_level,
                    "arguments_preview": req.arguments_preview,
                },
            },
        )
        try:
            return await asyncio.wait_for(pending.future, timeout=600.0)
        except asyncio.TimeoutError:
            broker.resolve(pending.approval_id, user_id, False)
            return False

    async def auto_options_handler(payload: dict[str, Any]) -> dict[str, Any]:
        pending = options_broker.create(
            chat_id=chat_id,
            user_id=user_id,
            title=str(payload.get("title") or "请确认下一步方案"),
            description=str(payload.get("description") or ""),
            questions=list(payload.get("questions") or []),
            allow_custom=bool(payload.get("allow_custom", True)),
        )
        hub.publish(
            chat_id,
            {
                "event_type": "user_options_required",
                "agent_name": "Coordinator",
                "stage": "等待用户选择",
                "content": pending.title,
                "metadata": {
                    "question_id": pending.question_id,
                    "title": pending.title,
                    "description": pending.description,
                    "questions": pending.questions,
                    "allow_custom": pending.allow_custom,
                },
            },
        )
        try:
            result = await asyncio.wait_for(pending.future, timeout=600.0)
        except asyncio.TimeoutError:
            options_broker.resolve(pending.question_id, user_id, {}, cancelled=True)
            result = {"cancelled": True, "answers": {}}
        return {
            "status": "cancelled" if result.get("cancelled") else "answered",
            "question_id": pending.question_id,
            "answers": result.get("answers") or {},
        }

    opts_token = set_user_options_handler(auto_options_handler)
    job_ctx_token = set_active_job_context(
        chat_id=chat_id,
        user_id=user_id,
        auto_resume_depth=record.auto_resume_depth + 1,
        max_auto_resume_depth=record.max_auto_resume_depth,
        run_meta=run_meta,
    )

    try:
        stream_iter = (
            custom_runner(wakeup_msg, "chat", run_state, prev_history, auto_approval_handler)
            if custom_runner is not None
            else run_kernel_stream_for_app(
                app,
                user_id,
                wakeup_msg,
                "chat",
                run_state,
                prev_history,
                auto_approval_handler,
                image_paths=[],
                workspace_id=chat_workspace_id,
                workspace_root=chat_workspace_root,
                workspace_locked=bool(chat_workspace_id or chat_workspace_root),
                model_config_id=model_config_id,
                model_selection=model_selection,
                reasoning_effort=reasoning_effort,
                context_window=context_window,
                permission_mode=permission_mode,
                enabled_mcps=enabled_mcps,
                execution_mode=execution_mode,  # type: ignore[arg-type]
                target_agent=target_agent,
                cancel_event=cancel_event,
                injected_messages=inject_queue,
            )
        )

        async for ev in stream_iter:
            if cancel_event.is_set() and ev.event_type not in ("cancelled", "task_list"):
                break
            if ev.event_type == "approval_required" and "approval_id" not in ev.metadata:
                continue

            if ev.event_type == "thinking":
                thinking_chunks.append(ev.content)
                if ev.agent_name:
                    thinking_agent = ev.agent_name
                hub.publish(chat_id, ev.model_dump(mode="json"))
            elif ev.event_type == "text_delta":
                _flush_thinking()
                text_chunks.append(ev.content)
                if ev.agent_name:
                    last_text_agent = ev.agent_name
                hub.publish(chat_id, ev.model_dump(mode="json"))
            elif ev.event_type == "task_list":
                steps = ev.metadata.get("steps")
                if isinstance(steps, list):
                    run_state.set_task_steps(steps, manual=run_state.task_steps_manual)
                hub.publish(
                    chat_id,
                    {
                        "event_type": "task_list",
                        "agent_name": ev.agent_name,
                        "stage": ev.stage,
                        "content": "",
                        "metadata": {"steps": list(run_state.task_steps)},
                    },
                )
            elif ev.event_type == "done":
                _flush_thinking()
                completed_normally = True
                in_list = ev.metadata.get("input_list")
                if isinstance(in_list, list) and len(in_list) > 0 and not ev.metadata.get("had_error"):
                    new_history = list(in_list)
                if run_state.task_steps:
                    cleaned_steps, _ = _finalize_task_steps(run_state.task_steps, fallback_status="done")
                    run_state.task_steps = cleaned_steps
                final_text = "".join(text_chunks).strip() or ev.content
                state_summary = run_state.compact_summary()
                if final_text:
                    db.append_item(
                        chat_id,
                        role="assistant",
                        event_type="assistant_message",
                        payload={
                            "content": final_text,
                            "agent_name": ev.agent_name or last_text_agent or "Coordinator",
                            "resolved_model": model_selection["model"],
                            "resolved_protocol": model_selection["effective_protocol"],
                            "model_source": model_selection["source"],
                            "run_state_summary": state_summary,
                            "autonomous_wakeup": True,
                            "job_id": record.job_id,
                        },
                    )
                if not new_history and final_text:
                    new_history = list(prev_history) + [
                        {"role": "user", "content": wakeup_msg},
                        {"role": "assistant", "content": final_text},
                    ]
                db.update_chat_state(
                    chat_id,
                    run_state=state_summary,
                    history=new_history if (new_history and not errored) else prev_history,
                )
                hub.publish(
                    chat_id,
                    {
                        "event_type": "done",
                        "agent_name": ev.agent_name or last_text_agent or "Coordinator",
                        "stage": ev.stage or "完成",
                        "content": final_text,
                        "metadata": {
                            "autonomous_wakeup": True,
                            "job_id": record.job_id,
                            "run_state_summary": state_summary,
                            "resolved_model": model_selection["model"],
                        },
                    },
                )
            else:
                _flush_thinking()
                clean_meta = {k: v for k, v in ev.metadata.items() if k not in ("input_list", "active_agent")}
                safe_ev = {
                    "event_type": ev.event_type,
                    "agent_name": ev.agent_name,
                    "stage": ev.stage,
                    "content": ev.content,
                    "metadata": json.loads(json.dumps(clean_meta, default=str, ensure_ascii=False)),
                }
                if ev.event_type in ("stage_change", "agent_handoff", "tool_call", "tool_result", "guardrail", "error"):
                    if not (ev.event_type == "stage_change" and safe_ev["metadata"].get("heartbeat")):
                        db.append_item(chat_id, role="system", event_type=ev.event_type, payload=safe_ev)
                    if ev.event_type == "error":
                        errored = True
                hub.publish(chat_id, safe_ev)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        errored = True
        err_ev = {
            "event_type": "error",
            "agent_name": "JobScheduler",
            "stage": "自动续跑异常",
            "content": f"{type(exc).__name__}: {exc}",
            "metadata": {"job_id": record.job_id, "autonomous_wakeup": True},
        }
        db.append_item(chat_id, role="system", event_type="error", payload=err_ev)
        hub.publish(chat_id, err_ev)
    finally:
        try:
            run_entry["accepting_inject"] = False
            reset_active_job_context(job_ctx_token)
            reset_user_options_handler(opts_token)
            _flush_thinking()
            if active_runs.get(chat_id) is run_entry:
                active_runs.pop(chat_id, None)
            if not completed_normally and (cancel_event.is_set() or errored):
                partial = "".join(text_chunks).strip()
                state_summary = run_state.compact_summary()
                interrupted_hist = build_interrupted_turn_history(
                    prev_history,
                    wakeup_msg,
                    partial_text=partial,
                    interrupt_reason="user_cancel" if cancel_event.is_set() else "error",
                )
                db.update_chat_state(chat_id, run_state=state_summary, history=interrupted_hist)
            if not completed_normally and cancel_event.is_set():
                cancel_ev = {
                    "event_type": "cancelled",
                    "agent_name": "JobScheduler",
                    "stage": "已取消",
                    "content": "用户已打断后台任务自动续跑。",
                    "metadata": {"job_id": record.job_id, "autonomous_wakeup": True},
                }
                db.append_item(chat_id, role="system", event_type="cancelled", payload=cancel_ev)
                hub.publish(chat_id, cancel_ev)
        finally:
            cleanup_ev = run_entry.get("cleanup_done")
            if isinstance(cleanup_ev, asyncio.Event):
                cleanup_ev.set()


def attach_background_job_runtime(app: Any, *, logs_root: Optional[Path | str] = None) -> BackgroundJobManager:
    """将 BackgroundJobManager 与 ChatEventHub 绑定到 FastAPI app，接通落库、事件推送与完成自动唤醒。"""
    db = app.state.db
    hub = ChatEventHub()
    mgr = BackgroundJobManager(logs_root=logs_root)
    mgr.set_persist_callback(lambda rec: db.upsert_background_job(rec.model_dump(mode="json")))

    # 启动时从 SQLite 恢复历史记录（上次重启前遗留的 running 自动收敛为 cancelled）
    try:
        saved_rows = db.list_background_jobs(limit=100)
        restored = [BackgroundJobRecord.model_validate(r) for r in saved_rows]
        mgr.load_persisted_jobs(restored)
    except Exception:
        pass

    autonomous_tasks: set[asyncio.Task[Any]] = set()
    app.state.autonomous_wakeup_tasks = autonomous_tasks

    def _on_job_event(event_name: str, record: BackgroundJobRecord) -> None:
        loop: Optional[asyncio.AbstractEventLoop] = getattr(app.state, "event_loop", None)

        def _dispatch() -> None:
            job_payload = _serialize_job_for_ui(mgr, record, tail_lines=30)
            if record.chat_id:
                hub.publish(
                    record.chat_id,
                    {
                        "event_type": "background_job_update",
                        "agent_name": "JobScheduler",
                        "stage": "后台任务状态更新",
                        "content": record.label,
                        "metadata": {"event": event_name, "job": job_payload},
                    },
                )
            if event_name != "job_finished":
                return
            if not record.auto_resume or not record.chat_id or not record.user_id:
                return
            if record.status not in ("completed", "failed", "timed_out"):
                return
            if record.auto_resume_depth >= record.max_auto_resume_depth:
                cap_msg = (
                    f"后台任务「{record.label}」已结束（{record.status}，exit={record.exit_code}），"
                    f"因已达到连续自动唤醒上限（{record.max_auto_resume_depth} 次），本次不再自动触发续跑，"
                    "你可以直接让我查看日志或分析结果。"
                )
                cap_payload = {
                    "event_type": "background_job_notice",
                    "agent_name": "JobScheduler",
                    "stage": "已达自动唤醒上限",
                    "content": cap_msg,
                    "metadata": {
                        "job_id": record.job_id,
                        "status": record.status,
                        "auto_resume_capped": True,
                        "max_auto_resume_depth": record.max_auto_resume_depth,
                    },
                }
                db.append_item(record.chat_id, role="system", event_type="background_job_notice", payload=cap_payload)
                hub.publish(record.chat_id, cap_payload)
                return

            task = asyncio.create_task(run_autonomous_chat_turn(app, record))
            autonomous_tasks.add(task)
            task.add_done_callback(autonomous_tasks.discard)

        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(_dispatch)

    mgr.register_listener(_on_job_event)
    app.state.job_manager = mgr
    app.state.chat_event_hub = hub
    set_default_job_manager(mgr)
    return mgr


@router.get("/api/jobs")
def list_background_jobs(
    request: Request,
    chat_id: Optional[str] = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    mgr: BackgroundJobManager = request.app.state.job_manager
    records = mgr.list_jobs(chat_id=chat_id, limit=limit)
    visible = [
        _serialize_job_for_ui(mgr, r, tail_lines=25)
        for r in records
        if (not r.user_id or r.user_id == user["user_id"])
    ]
    return {
        "jobs": visible,
        "running_count": sum(1 for j in visible if j.get("status") == "running"),
    }


@router.get("/api/jobs/{job_id}")
def get_background_job_detail(
    job_id: str,
    request: Request,
    tail_lines: int = Query(default=120, ge=10, le=500),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    mgr: BackgroundJobManager = request.app.state.job_manager
    rec = mgr.get_job(job_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="后台任务不存在。")
    if rec.user_id and rec.user_id != user["user_id"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权查看该后台任务。")
    out = rec.model_dump(mode="json")
    out["log_tail"] = mgr.read_log_tail(rec.job_id, tail_lines=tail_lines, max_chars=16000)
    out["outputs"] = mgr.inspect_outputs(rec)
    return {"job": out}


@router.post("/api/jobs/{job_id}/cancel")
def cancel_background_job_endpoint(
    job_id: str,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    mgr: BackgroundJobManager = request.app.state.job_manager
    rec = mgr.get_job(job_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="后台任务不存在。")
    if rec.user_id and rec.user_id != user["user_id"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权终止该后台任务。")
    updated = mgr.cancel_job(job_id)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="后台任务不存在。")
    return {"status": "ok", "job": _serialize_job_for_ui(mgr, updated, tail_lines=40)}


@router.get("/api/chats/{chat_id}/events")
async def stream_chat_background_events(
    chat_id: str,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> StreamingResponse:
    """会话级轻量常驻 SSE 通道：持续推送后台训练状态更新与任务完成后自动唤醒的 Agent 续写回复。"""
    db = request.app.state.db
    chat = db.get_chat(chat_id, user["user_id"])
    if chat is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在或无权访问。")

    request.app.state.event_loop = asyncio.get_running_loop()
    hub: ChatEventHub = request.app.state.chat_event_hub
    mgr: BackgroundJobManager = request.app.state.job_manager

    async def event_stream() -> AsyncIterator[str]:
        q = hub.subscribe(chat_id)
        try:
            # 建连瞬间发送一次当前会话后台任务快照，前后端秒同步
            cur_jobs = [
                _serialize_job_for_ui(mgr, r, tail_lines=25)
                for r in mgr.list_jobs(chat_id=chat_id, limit=15)
                if (not r.user_id or r.user_id == user["user_id"])
            ]
            yield _sse_line(
                {
                    "event_type": "jobs_snapshot",
                    "agent_name": "JobScheduler",
                    "stage": "已连接",
                    "content": "",
                    "metadata": {"jobs": cur_jobs},
                }
            )
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield _sse_line(ev)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            hub.unsubscribe(chat_id, q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
