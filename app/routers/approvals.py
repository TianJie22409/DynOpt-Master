"""异步 HITL 人工审批协调器（ApprovalBroker）与审批决策路由（第 17 关）。

核心原理：
    当 SSE 流中的智能体触发高风险操作（长耗时 GPU 训练、删库等）时，
    后端创建 `asyncio.Future[bool]` 并通过 SSE 推送 `approval_required` 事件（附带 `approval_id`）；
    前端弹出交互审批弹窗，用户点击批准/拒绝后调用 `POST /api/approvals/{approval_id}/decision`，
    唤醒对应 `Future`，令挂起的 SSE 推理流原地无缝恢复执行。
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.routers.auth import get_current_user

router = APIRouter(prefix="/api/approvals", tags=["approvals"])


@dataclass
class PendingApproval:
    approval_id: str
    user_id: str
    chat_id: str
    request_payload: dict[str, Any]
    future: asyncio.Future[bool]
    created_at: float


class ApprovalBroker:
    """进程内异步审批队列（线程/协程安全，支持超时清理与用户归属校验）。"""

    def __init__(self) -> None:
        self._pending: dict[str, PendingApproval] = {}

    def create(
        self,
        *,
        user_id: str,
        chat_id: str,
        request_payload: dict[str, Any],
    ) -> PendingApproval:
        loop = asyncio.get_running_loop()
        aid = f"appr_{uuid.uuid4().hex[:12]}"
        item = PendingApproval(
            approval_id=aid,
            user_id=user_id,
            chat_id=chat_id,
            request_payload=dict(request_payload),
            future=loop.create_future(),
            created_at=time.time(),
        )
        self._pending[aid] = item
        return item

    def list_for_user(self, user_id: str) -> list[dict[str, Any]]:
        return [
            {
                "approval_id": p.approval_id,
                "chat_id": p.chat_id,
                "request": p.request_payload,
                "created_at": p.created_at,
            }
            for p in self._pending.values()
            if p.user_id == user_id and not p.future.done()
        ]

    def resolve(self, approval_id: str, *, user_id: str, approved: bool) -> bool:
        item = self._pending.get(approval_id)
        if item is None or item.user_id != user_id:
            return False
        if not item.future.done():
            item.future.set_result(bool(approved))
        self._pending.pop(approval_id, None)
        return True

    def discard(self, approval_id: str) -> None:
        item = self._pending.pop(approval_id, None)
        if item is not None and not item.future.done():
            item.future.cancel()


class ApprovalDecisionBody(BaseModel):
    approved: bool


@router.get("/pending")
def list_pending_approvals(
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    broker: ApprovalBroker = request.app.state.approval_broker
    return {"status": "ok", "pending": broker.list_for_user(user["user_id"])}


@router.post("/{approval_id}/decision")
def submit_approval_decision(
    approval_id: str,
    body: ApprovalDecisionBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    broker: ApprovalBroker = request.app.state.approval_broker
    ok = broker.resolve(approval_id, user_id=user["user_id"], approved=body.approved)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"未找到待处理审批单 {approval_id} 或无权操作。",
        )
    return {"status": "ok", "approval_id": approval_id, "approved": body.approved}


# =============================================================================
# 交互式用户可选项协调器（UserOptionsBroker，用于 ask_user_options 异步挂起与恢复）
# =============================================================================


@dataclass
class PendingUserOptions:
    question_id: str
    user_id: str
    chat_id: str
    payload: dict[str, Any]
    future: asyncio.Future[dict[str, Any]]
    created_at: float


class UserOptionsBroker:
    """进程内异步交互选项队列（与 ApprovalBroker 同构，按用户归属校验）。"""

    def __init__(self) -> None:
        self._pending: dict[str, PendingUserOptions] = {}

    def create(
        self,
        *,
        user_id: str,
        chat_id: str,
        payload: dict[str, Any],
    ) -> PendingUserOptions:
        loop = asyncio.get_running_loop()
        qid = f"qopt_{uuid.uuid4().hex[:12]}"
        item = PendingUserOptions(
            question_id=qid,
            user_id=user_id,
            chat_id=chat_id,
            payload=dict(payload),
            future=loop.create_future(),
            created_at=time.time(),
        )
        self._pending[qid] = item
        return item

    def list_for_user(self, user_id: str) -> list[dict[str, Any]]:
        return [
            {
                "question_id": p.question_id,
                "chat_id": p.chat_id,
                "payload": p.payload,
                "created_at": p.created_at,
            }
            for p in self._pending.values()
            if p.user_id == user_id and not p.future.done()
        ]

    def resolve(
        self,
        question_id: str,
        *,
        user_id: str,
        answers: list[dict[str, Any]],
        cancelled: bool = False,
    ) -> bool:
        item = self._pending.get(question_id)
        if item is None or item.user_id != user_id:
            return False
        if not item.future.done():
            item.future.set_result({"answers": answers, "cancelled": bool(cancelled)})
        self._pending.pop(question_id, None)
        return True

    def discard(self, question_id: str) -> None:
        item = self._pending.pop(question_id, None)
        if item is not None and not item.future.done():
            item.future.cancel()


class UserOptionAnswerItem(BaseModel):
    question_id: str = Field(default="")
    question: str = Field(default="")
    selected: list[str] = Field(default_factory=list)
    custom_text: str = Field(default="")


class UserOptionsSubmitBody(BaseModel):
    answers: list[UserOptionAnswerItem] = Field(default_factory=list)
    cancelled: bool = False


@router.get("/options/pending")
def list_pending_user_options(
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    broker: UserOptionsBroker = request.app.state.options_broker
    return {"status": "ok", "pending": broker.list_for_user(user["user_id"])}


@router.post("/options/{question_id}/submit")
def submit_user_options(
    question_id: str,
    body: UserOptionsSubmitBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """提交用户在对话卡片中勾选的选项或自定义回答，立即唤醒挂起的智能体推理流。"""
    broker: UserOptionsBroker = request.app.state.options_broker
    ok = broker.resolve(
        question_id,
        user_id=user["user_id"],
        answers=[a.model_dump(mode="json") for a in body.answers],
        cancelled=body.cancelled,
    )
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"未找到待确认选项卡片 {question_id} 或已超时取消。",
        )
    return {"status": "ok", "question_id": question_id, "cancelled": body.cancelled}
