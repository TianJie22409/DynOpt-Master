"""配置驱动的外部科研 MCP 生命周期管理器（支持 stdio / streamable_http / sse 并发握手与故障优雅降级）。

核心工程原则：
    1. **基于 OpenAI Agents SDK 原生 `MCPServerManager`**：
       统一管理所有外部 MCP 服务的异步建连、工具发现与退出清理，避免子进程泄露；
    2. **单点故障隔离与优雅降级（Graceful Degradation）**：
       `drop_failed_servers=True, strict=False`，任意外部服务断网、超时或命令错误时仅跳过该项并记录降级原因，
       绝不影响其他健康 MCP 服务与任何本地核心能力；
    3. **支持工具白/黑名单静态过滤**：
       通过 `create_static_tool_filter` 精确控制暴露给大模型的工具集合，防止外部冗余工具污染上下文。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from agents.mcp import (
    MCPServer,
    MCPServerManager,
    MCPServerSse,
    MCPServerStdio,
    MCPServerStreamableHttp,
    create_static_tool_filter,
)
from pydantic import BaseModel, Field

from dynopt.config import Settings, get_settings
from dynopt.mcp_client.config import MCPServerEntry, MCPServersConfig, load_mcp_config
from dynopt.tracing import get_active_tracing_processor


class MCPServerStatus(BaseModel):
    """单个外部 MCP 服务器的实时健康与工具发现状态。"""

    name: str
    transport: str
    enabled: bool
    connected: bool = False
    description: str = ""
    endpoint_or_cmd: str = ""
    tool_names: list[str] = Field(default_factory=list)
    error: Optional[str] = None


def _build_sdk_mcp_server(entry: MCPServerEntry) -> MCPServer:
    """将声明式配置条目实例化为对应的 OpenAI Agents SDK MCPServer 对象。"""
    tool_filter = None
    if entry.allowed_tools or entry.blocked_tools:
        tool_filter = create_static_tool_filter(
            allowed_tool_names=entry.allowed_tools or None,
            blocked_tool_names=entry.blocked_tools or None,
        )

    if entry.transport == "stdio":
        merged_env = os.environ.copy()
        merged_env.update(entry.env)
        merged_env.setdefault("PYTHONIOENCODING", "utf-8")
        merged_env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        params: dict[str, Any] = {
            "command": entry.command,
            "args": entry.args,
            "env": merged_env,
        }
        if entry.cwd:
            params["cwd"] = entry.cwd
        return MCPServerStdio(
            params=params,  # type: ignore[arg-type]
            name=entry.name,
            cache_tools_list=entry.cache_tools_list,
            client_session_timeout_seconds=entry.timeout_seconds,
            tool_filter=tool_filter,
        )

    if entry.transport == "streamable_http":
        http_params: dict[str, Any] = {
            "url": entry.url,
            "timeout": entry.timeout_seconds,
        }
        if entry.headers:
            http_params["headers"] = entry.headers
        return MCPServerStreamableHttp(
            params=http_params,  # type: ignore[arg-type]
            name=entry.name,
            cache_tools_list=entry.cache_tools_list,
            client_session_timeout_seconds=entry.timeout_seconds,
            tool_filter=tool_filter,
        )

    # sse 传输方式
    sse_params: dict[str, Any] = {
        "url": entry.url,
        "timeout": entry.timeout_seconds,
    }
    if entry.headers:
        sse_params["headers"] = entry.headers
    return MCPServerSse(
        params=sse_params,  # type: ignore[arg-type]
        name=entry.name,
        cache_tools_list=entry.cache_tools_list,
        client_session_timeout_seconds=entry.timeout_seconds,
        tool_filter=tool_filter,
    )


class ResearchMCPManager:
    """DynOpt-Master 外部科研 MCP 异步上下文管理器（热插拔 + 单点降级 + 退出自动清理）。"""

    def __init__(
        self,
        config: MCPServersConfig,
        *,
        connect_timeout_seconds: float = 20.0,
        cleanup_timeout_seconds: float = 10.0,
    ) -> None:
        self.config = config
        self.connect_timeout_seconds = connect_timeout_seconds
        self.cleanup_timeout_seconds = cleanup_timeout_seconds
        self._sdk_manager: Optional[MCPServerManager] = None
        self._active_servers: list[MCPServer] = []
        self._statuses: list[MCPServerStatus] = []

    @classmethod
    def from_config_file(
        cls,
        config_path: Optional[Path | str] = None,
        *,
        settings: Optional[Settings] = None,
        connect_timeout_seconds: float = 20.0,
    ) -> ResearchMCPManager:
        cfg = settings or get_settings()
        mcp_cfg = load_mcp_config(config_path, settings=cfg)
        return cls(mcp_cfg, connect_timeout_seconds=connect_timeout_seconds)

    @property
    def active_servers(self) -> list[MCPServer]:
        return list(self._active_servers)

    @property
    def statuses(self) -> list[MCPServerStatus]:
        return list(self._statuses)

    async def __aenter__(self) -> ResearchMCPManager:
        self._active_servers = []
        self._statuses = []

        sdk_servers: list[MCPServer] = []
        entry_by_name: dict[str, MCPServerEntry] = {}
        pre_failed: dict[str, str] = {}

        for entry in self.config.servers:
            entry_by_name[entry.name] = entry
            endpoint = entry.url if entry.url else f"{entry.command} {' '.join(entry.args)}".strip()
            if not entry.enabled:
                self._statuses.append(
                    MCPServerStatus(
                        name=entry.name,
                        transport=entry.transport,
                        enabled=False,
                        connected=False,
                        description=entry.description,
                        endpoint_or_cmd=endpoint,
                        error="disabled_in_config",
                    )
                )
                continue
            try:
                sdk_servers.append(_build_sdk_mcp_server(entry))
            except Exception as exc:
                pre_failed[entry.name] = f"{type(exc).__name__}: {exc}"

        if sdk_servers:
            self._sdk_manager = MCPServerManager(
                sdk_servers,
                connect_timeout_seconds=self.connect_timeout_seconds,
                cleanup_timeout_seconds=self.cleanup_timeout_seconds,
                drop_failed_servers=True,
                strict=False,
                suppress_cancelled_error=True,
                connect_in_parallel=True,
            )
            await self._sdk_manager.connect_all()
            self._active_servers = list(self._sdk_manager.active_servers)

            active_map = {srv.name: srv for srv in self._active_servers}
            failed_errors = getattr(self._sdk_manager, "errors", {}) or {}
            failed_by_name = {getattr(srv, "name", str(srv)): str(err) for srv, err in failed_errors.items()}

            for entry in self.config.servers:
                if not entry.enabled:
                    continue
                endpoint = entry.url if entry.url else f"{entry.command} {' '.join(entry.args)}".strip()
                if entry.name in pre_failed:
                    self._statuses.append(
                        MCPServerStatus(
                            name=entry.name,
                            transport=entry.transport,
                            enabled=True,
                            connected=False,
                            description=entry.description,
                            endpoint_or_cmd=endpoint,
                            error=pre_failed[entry.name],
                        )
                    )
                elif entry.name in active_map:
                    srv = active_map[entry.name]
                    t_names: list[str] = []
                    try:
                        tools = await srv.list_tools()
                        t_names = [t.name for t in tools]
                    except Exception:
                        t_names = []
                    self._statuses.append(
                        MCPServerStatus(
                            name=entry.name,
                            transport=entry.transport,
                            enabled=True,
                            connected=True,
                            description=entry.description,
                            endpoint_or_cmd=endpoint,
                            tool_names=t_names,
                        )
                    )
                else:
                    self._statuses.append(
                        MCPServerStatus(
                            name=entry.name,
                            transport=entry.transport,
                            enabled=True,
                            connected=False,
                            description=entry.description,
                            endpoint_or_cmd=endpoint,
                            error=failed_by_name.get(entry.name, "连接失败或超时（已优雅降级跳过）"),
                        )
                    )
        else:
            for name, err in pre_failed.items():
                entry = entry_by_name[name]
                endpoint = entry.url if entry.url else f"{entry.command} {' '.join(entry.args)}".strip()
                self._statuses.append(
                    MCPServerStatus(
                        name=entry.name,
                        transport=entry.transport,
                        enabled=True,
                        connected=False,
                        description=entry.description,
                        endpoint_or_cmd=endpoint,
                        error=err,
                    )
                )

        tracer = get_active_tracing_processor()
        if tracer is not None:
            tracer.log_custom_event(
                "mcp_connect_summary",
                {"servers": [s.model_dump(mode="json") for s in self._statuses]},
            )
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._sdk_manager is not None:
            try:
                await self._sdk_manager.cleanup_all()
            finally:
                self._sdk_manager = None
                self._active_servers = []

    def format_status_lines(self) -> list[str]:
        """格式化适合终端 `/mcp` 或启动横幅展示的精简状态清单。"""
        if not self._statuses:
            return ["当前未配置任何外部 MCP 服务（可在根目录编辑 mcp_servers.json 热插拔接入）。"]
        lines: list[str] = []
        for s in self._statuses:
            if not s.enabled:
                lines.append(f"  [禁用] {s.name} ({s.transport}) | {s.description or s.endpoint_or_cmd}")
            elif s.connected:
                preview = ", ".join(s.tool_names[:8]) + (f" ...共 {len(s.tool_names)} 个工具" if len(s.tool_names) > 8 else "")
                lines.append(f"  [在线] {s.name} ({s.transport}) | 工具: {preview or '无'}")
            else:
                lines.append(f"  [降级跳过] {s.name} ({s.transport}) | 原因: {s.error}")
        return lines
