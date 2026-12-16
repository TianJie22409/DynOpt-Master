"""外接第三方 Agent 工具插件中心路由（Codex / Qoder / 豆包工作 / Antigravity / DSH / Claude / 自定义）。"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.routers.auth import get_current_user
from app.routers.workspace import ensure_active_workspace
from dynopt.plugins import (
    ExternalPluginConfig,
    check_plugin_status,
    invoke_external_plugin,
    load_plugins_registry,
    save_plugins_registry,
)

router = APIRouter(prefix="/api/plugins", tags=["external_plugins"])


class UpsertPluginBody(BaseModel):
    plugin_id: str = Field(min_length=1, max_length=48)
    display_name: str = Field(min_length=1, max_length=80)
    kind: Literal["cli", "http_openai", "mcp_bridge"] = "cli"
    description: str = Field(default="", max_length=300)
    enabled: bool = True
    executable: str = Field(default="", max_length=300)
    args_template: list[str] = Field(default_factory=list)
    base_url: str = Field(default="", max_length=300)
    api_key_env: str = Field(default="", max_length=80)
    api_key: str = Field(default="", max_length=300)
    model: str = Field(default="", max_length=120)
    mcp_server_name: str = Field(default="", max_length=80)
    timeout_seconds: float = Field(default=120.0, gt=1.0, le=600.0)


class InvokePluginBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=10000)


@router.get("")
def list_plugins(_user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    statuses = [check_plugin_status(cfg).model_dump(mode="json") for cfg in load_plugins_registry()]
    return {
        "status": "ok",
        "count": len(statuses),
        "plugins": statuses,
    }


@router.post("")
def upsert_plugin(
    body: UpsertPluginBody,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    safe_id = re.sub(r"[^0-9A-Za-z_\-]", "_", body.plugin_id.strip()).lower()
    if not safe_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="插件 ID 必须为合法英文标识。")

    current = load_plugins_registry()
    existing = next((p for p in current if p.plugin_id == safe_id), None)
    # 修改时若 api_key 留空则保留原密钥
    resolved_key = body.api_key.strip() if body.api_key.strip() else (existing.api_key if existing else "")

    new_cfg = ExternalPluginConfig(
        plugin_id=safe_id,
        display_name=body.display_name.strip(),
        kind=body.kind,
        description=body.description.strip(),
        enabled=body.enabled,
        executable=body.executable.strip(),
        args_template=list(body.args_template),
        base_url=body.base_url.strip(),
        api_key_env=body.api_key_env.strip(),
        api_key=resolved_key,
        model=body.model.strip(),
        mcp_server_name=body.mcp_server_name.strip(),
        timeout_seconds=body.timeout_seconds,
    )

    updated = [p for p in current if p.plugin_id != safe_id]
    updated.append(new_cfg)
    save_plugins_registry(updated)
    return {
        "status": "ok",
        "plugin": check_plugin_status(new_cfg).model_dump(mode="json"),
    }


@router.delete("/{plugin_id}")
def delete_plugin(
    plugin_id: str,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    current = load_plugins_registry()
    remaining = [p for p in current if p.plugin_id != plugin_id]
    if len(remaining) == len(current):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"未找到插件 `{plugin_id}`。")
    save_plugins_registry(remaining)
    return {"status": "ok", "deleted": plugin_id}


@router.post("/{plugin_id}/invoke")
async def invoke_plugin(
    plugin_id: str,
    body: InvokePluginBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """在当前活动项目工作区目录中调用指定外接 Agent 插件。"""
    active_ws = ensure_active_workspace(request, user["user_id"])
    res = await asyncio.to_thread(
        invoke_external_plugin,
        plugin_id,
        body.prompt,
        cwd=active_ws["root_path"],
    )
    return {"status": "ok" if res.ok else "error", "result": res.model_dump(mode="json")}
