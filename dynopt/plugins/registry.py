"""外接 Agent 工具插件核心注册表与执行桥接器（CLI / OpenAI 兼容 HTTP / MCP 三模式统一接入）。

内置开箱即用连接器模板：
    - `codex`       : OpenAI Codex CLI (`codex exec {prompt}`)
    - `qoder`       : Qoder CLI / IDE 协同桥接
    - `doubao`      : 豆包工作 / 火山方舟 OpenAI 兼容 HTTP 或 CLI
    - `antigravity` : Antigravity 协同工作区 / CLI 桥接
    - `dsh`         : DeepSeek Harness (`dsh`，自动探测本机 PATH)
    - `claude`      : Claude Code CLI（自动探测本机 PATH）
    - 支持在 Web 界面或 `external_plugins.json` 中随时增删自定义外部 Agent 插件。
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Literal, Optional

import httpx
from pydantic import BaseModel, Field

from dynopt.config import get_settings, mask_secret

DEFAULT_PLUGINS_FILENAME = "external_plugins.json"
_OVERRIDE_PLUGINS_PATH: Optional[Path] = None

PluginKind = Literal["cli", "http_openai", "mcp_bridge"]


class ExternalPluginConfig(BaseModel):
    """单个外部 Agent 插件声明式配置。"""

    plugin_id: str = Field(description="唯一短标识（纯英文），如 codex / qoder / doubao / antigravity / dsh")
    display_name: str = Field(description="界面展示名称")
    kind: PluginKind = Field(default="cli", description="连接器协议：cli / http_openai / mcp_bridge")
    description: str = Field(default="", description="插件定位与擅长任务描述")
    enabled: bool = Field(default=True, description="是否启用")
    # CLI 模式字段
    executable: str = Field(default="", description="可执行命令或绝对路径，如 codex / dsh / qoder")
    args_template: list[str] = Field(
        default_factory=list,
        description="参数模板列表，支持 {prompt} 与 {cwd} 占位符（列表安全传参，杜绝 shell 注入）",
    )
    # HTTP OpenAI 兼容模式字段（如豆包工作/方舟、远端 Agent 网关）
    base_url: str = Field(default="", description="OpenAI 兼容 API 基地址")
    api_key_env: str = Field(default="", description="读取密钥的环境变量名（优先）")
    api_key: str = Field(default="", description="可选直接保存的密钥（前端只读掩码）")
    model: str = Field(default="", description="远端模型/智能体标识")
    # MCP 桥接字段
    mcp_server_name: str = Field(default="", description="关联 mcp_servers.json 中的服务名")
    timeout_seconds: float = Field(default=120.0, gt=1.0, le=600.0)


class PluginStatus(BaseModel):
    """插件实时可用性体检结果（绝不回传明文密钥）。"""

    plugin_id: str
    display_name: str
    kind: PluginKind
    description: str
    enabled: bool
    available: bool
    detected_path: str = ""
    base_url: str = ""
    model: str = ""
    api_key_masked: str = ""
    executable: str = ""
    args_template: list[str] = Field(default_factory=list)
    mcp_server_name: str = ""
    status_note: str = ""


class PluginInvokeResult(BaseModel):
    """外部 Agent 插件执行返回结果。"""

    ok: bool
    plugin_id: str
    kind: PluginKind
    output: str = ""
    stderr: str = ""
    returncode: int = 0
    duration_sec: float = 0.0
    error: str = ""


def default_builtin_plugins() -> list[ExternalPluginConfig]:
    """返回开箱即用的 6 大外接 Agent 预设清单（支持用户按需编辑或扩展）。"""
    return [
        ExternalPluginConfig(
            plugin_id="codex",
            display_name="OpenAI Codex",
            kind="cli",
            description="外接本地 OpenAI Codex CLI，适合自动化代码生成、重构与测试修复。",
            enabled=True,
            executable="codex",
            args_template=["exec", "{prompt}"],
        ),
        ExternalPluginConfig(
            plugin_id="qoder",
            display_name="Qoder Agent",
            kind="cli",
            description="外接 Qoder CLI / IDE 协同工程代理，适合多文件代码理解与任务编排。",
            enabled=True,
            executable="qoder",
            args_template=["-p", "{prompt}"],
        ),
        ExternalPluginConfig(
            plugin_id="doubao",
            display_name="豆包工作 (Doubao)",
            kind="http_openai",
            description="外接豆包工作 / 火山方舟 OpenAI 兼容接口（可配置 Endpoint ID 与 API Key）。",
            enabled=True,
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            api_key_env="DOUBAO_API_KEY",
            model="doubao-seed-1-6-250615",
        ),
        ExternalPluginConfig(
            plugin_id="antigravity",
            display_name="Antigravity Bridge",
            kind="cli",
            description="外接 Antigravity 代理或自定义脚本桥接器，支持将子任务委派至外部工作流。",
            enabled=True,
            executable="antigravity",
            args_template=["run", "{prompt}"],
        ),
        ExternalPluginConfig(
            plugin_id="dsh",
            display_name="DeepSeek Harness (DSH)",
            kind="cli",
            description="外接本机 DeepSeek Harness (`dsh`) 终端编程与评测代理。",
            enabled=True,
            executable="dsh",
            args_template=["-p", "{prompt}"],
        ),
        ExternalPluginConfig(
            plugin_id="claude",
            display_name="Claude Code CLI",
            kind="cli",
            description="外接本机 Claude Code CLI 辅助代码审查与架构设计。",
            enabled=True,
            executable="claude",
            args_template=["-p", "{prompt}"],
        ),
    ]


def set_plugins_config_path(path: Optional[Path | str]) -> None:
    """设置测试隔离配置文件路径（传 None 恢复默认根目录 external_plugins.json）。"""
    global _OVERRIDE_PLUGINS_PATH
    _OVERRIDE_PLUGINS_PATH = Path(path).resolve() if path is not None else None


def get_plugins_config_path() -> Path:
    if _OVERRIDE_PLUGINS_PATH is not None:
        return _OVERRIDE_PLUGINS_PATH
    return (get_settings().project_root / DEFAULT_PLUGINS_FILENAME).resolve()


def load_plugins_registry() -> list[ExternalPluginConfig]:
    """读取外部插件配置；若文件尚不存在则返回默认 6 套预设清单（不强行写盘）。"""
    cfg_path = get_plugins_config_path()
    if not cfg_path.is_file():
        return default_builtin_plugins()
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        items = raw.get("plugins", raw) if isinstance(raw, dict) else raw
        return [ExternalPluginConfig.model_validate(item) for item in items]
    except Exception:
        return default_builtin_plugins()


def save_plugins_registry(plugins: list[ExternalPluginConfig]) -> Path:
    """将插件列表持久化至 external_plugins.json。"""
    cfg_path = get_plugins_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "1.0",
        "plugins": [p.model_dump(mode="json") for p in plugins],
    }
    cfg_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg_path


def _resolve_executable(executable: str) -> str:
    if not executable.strip():
        return ""
    p = Path(executable.strip())
    if p.is_file():
        return str(p.resolve())
    found = shutil.which(executable.strip())
    if found:
        return found
    if os.name == "nt":
        for ext in (".cmd", ".bat", ".exe", ".ps1"):
            found2 = shutil.which(executable.strip() + ext)
            if found2:
                return found2
    return ""


def _resolve_plugin_api_key(cfg: ExternalPluginConfig) -> str:
    if cfg.api_key.strip():
        return cfg.api_key.strip()
    if cfg.api_key_env.strip():
        val = os.environ.get(cfg.api_key_env.strip(), "").strip()
        if val:
            return val
    return ""


def check_plugin_status(cfg: ExternalPluginConfig) -> PluginStatus:
    """无副作用检测插件是否已就绪（仅查本机 PATH / 环境变量 / 配置，不发起外网请求）。"""
    if cfg.kind == "cli":
        found = _resolve_executable(cfg.executable)
        avail = bool(cfg.enabled and found)
        note = f"已探测到本机可执行文件：{found}" if found else f"未在系统 PATH 找到 `{cfg.executable}`，安装或填写绝对路径后即可启用。"
        return PluginStatus(
            plugin_id=cfg.plugin_id,
            display_name=cfg.display_name,
            kind=cfg.kind,
            description=cfg.description,
            enabled=cfg.enabled,
            available=avail,
            detected_path=found,
            executable=cfg.executable,
            args_template=list(cfg.args_template),
            status_note=note,
        )

    if cfg.kind == "http_openai":
        key = _resolve_plugin_api_key(cfg)
        avail = bool(cfg.enabled and cfg.base_url.strip() and key and cfg.model.strip())
        note = (
            f"HTTP 接口已就绪（{cfg.model} @ {cfg.base_url}）"
            if avail
            else f"请填写 API Key（或配置环境变量 {cfg.api_key_env or 'API_KEY'}）与模型名称。"
        )
        return PluginStatus(
            plugin_id=cfg.plugin_id,
            display_name=cfg.display_name,
            kind=cfg.kind,
            description=cfg.description,
            enabled=cfg.enabled,
            available=avail,
            base_url=cfg.base_url,
            model=cfg.model,
            api_key_masked=mask_secret(key) if key else "",
            status_note=note,
        )

    # mcp_bridge
    avail = bool(cfg.enabled and cfg.mcp_server_name.strip())
    note = f"已绑定 MCP 服务 `{cfg.mcp_server_name}`" if avail else "请填写关联的 mcp_servers.json 服务名。"
    return PluginStatus(
        plugin_id=cfg.plugin_id,
        display_name=cfg.display_name,
        kind=cfg.kind,
        description=cfg.description,
        enabled=cfg.enabled,
        available=avail,
        mcp_server_name=cfg.mcp_server_name,
        status_note=note,
    )


def invoke_external_plugin(
    plugin_id: str,
    prompt: str,
    *,
    cwd: Optional[Path | str] = None,
    timeout_seconds: Optional[float] = None,
) -> PluginInvokeResult:
    """安全调用指定外部 Agent 插件（CLI 子进程或 HTTP OpenAI 兼容端点）。"""
    t0 = time.perf_counter()
    plugins = {p.plugin_id: p for p in load_plugins_registry()}
    cfg = plugins.get(plugin_id.strip())
    if cfg is None:
        return PluginInvokeResult(
            ok=False,
            plugin_id=plugin_id,
            kind="cli",
            error=f"未找到插件 `{plugin_id}`，请先在外部插件中心配置。",
        )
    if not cfg.enabled:
        return PluginInvokeResult(
            ok=False,
            plugin_id=plugin_id,
            kind=cfg.kind,
            error=f"插件 `{plugin_id}` 当前处于停用状态。",
        )

    work_dir = Path(cwd).resolve() if cwd else get_settings().project_root.resolve()
    tout = float(timeout_seconds or cfg.timeout_seconds)

    if cfg.kind == "cli":
        exe = _resolve_executable(cfg.executable)
        if not exe:
            return PluginInvokeResult(
                ok=False,
                plugin_id=cfg.plugin_id,
                kind="cli",
                error=f"本机未找到可执行命令 `{cfg.executable}`，请先安装或在插件配置中填写绝对路径。",
                duration_sec=round(time.perf_counter() - t0, 3),
            )

        rendered_args = [
            a.replace("{prompt}", prompt).replace("{cwd}", str(work_dir))
            for a in (cfg.args_template or ["{prompt}"])
        ]
        # Windows `.ps1` 脚本需要通过 powershell -ExecutionPolicy Bypass 调用
        if os.name == "nt" and exe.lower().endswith(".ps1"):
            cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", exe, *rendered_args]
        elif os.name == "nt" and exe.lower().endswith((".cmd", ".bat")):
            cmd = ["cmd", "/c", exe, *rendered_args]
        else:
            cmd = [exe, *rendered_args]

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=tout,
                check=False,
            )
            return PluginInvokeResult(
                ok=proc.returncode == 0,
                plugin_id=cfg.plugin_id,
                kind="cli",
                output=proc.stdout.strip()[:16000],
                stderr=proc.stderr.strip()[:4000],
                returncode=proc.returncode,
                duration_sec=round(time.perf_counter() - t0, 3),
                error="" if proc.returncode == 0 else f"插件进程返回非零退出码 {proc.returncode}",
            )
        except subprocess.TimeoutExpired:
            return PluginInvokeResult(
                ok=False,
                plugin_id=cfg.plugin_id,
                kind="cli",
                error=f"插件 `{cfg.plugin_id}` 执行超过 {tout}s 超时中止。",
                duration_sec=round(time.perf_counter() - t0, 3),
            )
        except Exception as exc:
            return PluginInvokeResult(
                ok=False,
                plugin_id=cfg.plugin_id,
                kind="cli",
                error=f"调用 CLI 插件失败: {type(exc).__name__}: {exc}",
                duration_sec=round(time.perf_counter() - t0, 3),
            )

    if cfg.kind == "http_openai":
        key = _resolve_plugin_api_key(cfg)
        if not cfg.base_url.strip() or not key or not cfg.model.strip():
            return PluginInvokeResult(
                ok=False,
                plugin_id=cfg.plugin_id,
                kind="http_openai",
                error=f"插件 `{cfg.plugin_id}` 缺少 base_url、model 或 API Key 配置。",
                duration_sec=round(time.perf_counter() - t0, 3),
            )
        endpoint = cfg.base_url.rstrip("/") + "/chat/completions"
        try:
            with httpx.Client(timeout=tout) as client:
                resp = client.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={
                        "model": cfg.model,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
            if resp.status_code >= 400:
                safe_err = resp.text.replace(key, "***")[:1000]
                return PluginInvokeResult(
                    ok=False,
                    plugin_id=cfg.plugin_id,
                    kind="http_openai",
                    error=f"远端插件接口返回 HTTP {resp.status_code}: {safe_err}",
                    duration_sec=round(time.perf_counter() - t0, 3),
                )
            data = resp.json()
            text = str(data["choices"][0]["message"]["content"]).strip()
            return PluginInvokeResult(
                ok=True,
                plugin_id=cfg.plugin_id,
                kind="http_openai",
                output=text[:16000],
                duration_sec=round(time.perf_counter() - t0, 3),
            )
        except Exception as exc:
            safe_msg = str(exc).replace(key, "***")
            return PluginInvokeResult(
                ok=False,
                plugin_id=cfg.plugin_id,
                kind="http_openai",
                error=f"调用 HTTP Agent 插件失败: {safe_msg}",
                duration_sec=round(time.perf_counter() - t0, 3),
            )

    return PluginInvokeResult(
        ok=False,
        plugin_id=cfg.plugin_id,
        kind="mcp_bridge",
        error=f"MCP 桥接插件 `{cfg.plugin_id}` 请直接通过已挂载的 MCP 工具集（服务名 {cfg.mcp_server_name}）调用。",
        duration_sec=round(time.perf_counter() - t0, 3),
    )
