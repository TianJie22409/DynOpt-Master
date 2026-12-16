"""声明式外部科研 MCP 配置文件解析与环境变量安全展开（支持 stdio / streamable_http / sse）。

特性：
    - 支持两种常见 JSON 结构：
      1) 标准列表格式 `{"servers": [{"name": "...", "transport": "stdio"|"streamable_http"|"sse", ...}]}`；
      2) Cursor / Claude 风格字典格式 `{"mcpServers": {"name": {"url": ... 或 "command": ...}}}`；
    - 支持 `${SCIENCE_PYTHON}`、`${PROJECT_ROOT}`、`${DATA_DIR}` 及任意 `${ENV_VAR}` 占位符，绝不在配置中写明文密钥；
    - 配置文件缺失时优雅返回空配置，绝不阻塞本地科研工作台启动。
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from dynopt.config import Settings, get_settings

MCPTransport = Literal["stdio", "streamable_http", "sse"]

_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class MCPServerEntry(BaseModel):
    """单个外部科研 MCP 服务器的声明式配置项。"""

    name: str = Field(min_length=1, description="MCP 服务唯一标识名（纯英文 ASCII）")
    transport: MCPTransport = Field(description="传输协议：stdio / streamable_http / sse")
    enabled: bool = Field(default=True, description="热插拔开关，设 false 时跳过连接")
    description: str = Field(default="", description="服务用途说明")

    # stdio 本地子进程参数
    command: Optional[str] = Field(default=None, description="stdio 可执行命令路径或名称")
    args: list[str] = Field(default_factory=list, description="stdio 命令行参数列表")
    cwd: Optional[str] = Field(default=None, description="stdio 子进程工作目录")
    env: dict[str, str] = Field(default_factory=dict, description="stdio 额外注入环境变量")

    # streamable_http / sse 远程服务参数
    url: Optional[str] = Field(default=None, description="远程 MCP Endpoint URL")
    headers: dict[str, str] = Field(default_factory=dict, description="远程请求头（如 Authorization）")

    # 通用连接与工具过滤控制
    timeout_seconds: float = Field(default=15.0, gt=0.0, description="单次握手/请求超时时间（秒）")
    cache_tools_list: bool = Field(default=True, description="是否缓存已发现工具列表")
    allowed_tools: list[str] = Field(default_factory=list, description="可选工具白名单（非空时仅暴露列表内工具）")
    blocked_tools: list[str] = Field(default_factory=list, description="可选工具黑名单")

    @model_validator(mode="after")
    def _validate_transport_fields(self) -> MCPServerEntry:
        if not self.name.isascii():
            raise ValueError(f"MCP 服务名称必须为纯英文 ASCII，收到: {self.name}")
        if self.transport == "stdio" and not (self.command or "").strip():
            raise ValueError(f"stdio 类型 MCP `{self.name}` 必须提供 command。")
        if self.transport in ("streamable_http", "sse") and not (self.url or "").strip():
            raise ValueError(f"{self.transport} 类型 MCP `{self.name}` 必须提供 url。")
        return self


class MCPServersConfig(BaseModel):
    """项目级外部科研 MCP 注册表。"""

    servers: list[MCPServerEntry] = Field(default_factory=list)


def _build_placeholder_vars(settings: Optional[Settings]) -> dict[str, str]:
    cfg = settings or get_settings()
    py_exe = str(cfg.science_python if cfg.science_python.is_file() else Path(sys.executable))
    return {
        "SCIENCE_PYTHON": py_exe,
        "PROJECT_ROOT": str(cfg.project_root.resolve()),
        "DATA_DIR": str(cfg.resolved_data_dir.resolve()),
    }


def expand_placeholders(value: str, builtin_vars: dict[str, str]) -> str:
    """展开 `${VAR}` 占位符（优先内置路径变量，其次读取当前环境变量；未定义时原样保留或置空）。"""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        if var_name in builtin_vars:
            return builtin_vars[var_name]
        return os.environ.get(var_name, "")

    return _ENV_PLACEHOLDER_RE.sub(_replace, value)


def _expand_entry(raw: dict[str, Any], builtin_vars: dict[str, str]) -> dict[str, Any]:
    out = dict(raw)
    for str_key in ("command", "cwd", "url", "description"):
        if isinstance(out.get(str_key), str):
            out[str_key] = expand_placeholders(out[str_key], builtin_vars)
    if isinstance(out.get("args"), list):
        out["args"] = [
            expand_placeholders(str(a), builtin_vars) for a in out["args"]
        ]
    for dict_key in ("env", "headers"):
        if isinstance(out.get(dict_key), dict):
            expanded_map: dict[str, str] = {}
            for k, v in out[dict_key].items():
                ev = expand_placeholders(str(v), builtin_vars)
                # 若占位符指向未设置的密钥导致整段值为空，避免发送空 Authorization 头
                if ev.strip() and not ev.strip().endswith("Bearer"):
                    expanded_map[str(k)] = ev
            out[dict_key] = expanded_map
    return out


def load_mcp_config(
    config_path: Optional[Path | str] = None,
    *,
    settings: Optional[Settings] = None,
) -> MCPServersConfig:
    """从 `mcp_servers.json` 加载外部 MCP 清单；文件不存在时优雅返回空配置。"""
    cfg = settings or get_settings()
    target = Path(config_path) if config_path is not None else (cfg.project_root / "mcp_servers.json")
    if not target.is_file():
        return MCPServersConfig(servers=[])

    raw_data = json.loads(target.read_text(encoding="utf-8"))
    builtin_vars = _build_placeholder_vars(cfg)

    entries: list[MCPServerEntry] = []
    if isinstance(raw_data, dict) and isinstance(raw_data.get("servers"), list):
        for item in raw_data["servers"]:
            if isinstance(item, dict):
                entries.append(MCPServerEntry.model_validate(_expand_entry(item, builtin_vars)))
    elif isinstance(raw_data, dict) and isinstance(raw_data.get("mcpServers"), dict):
        # 兼容 Cursor / Claude Desktop 风格的 mcpServers 字典配置
        for name, spec in raw_data["mcpServers"].items():
            if not isinstance(spec, dict):
                continue
            item = dict(spec)
            item.setdefault("name", str(name))
            if "transport" not in item:
                item["transport"] = "streamable_http" if item.get("url") else "stdio"
            entries.append(MCPServerEntry.model_validate(_expand_entry(item, builtin_vars)))

    return MCPServersConfig(servers=entries)
