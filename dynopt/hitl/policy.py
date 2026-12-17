"""分级人工审批与项目本地权限策略（HITL + 4 档 Local Permissions）。

4 档项目本地权限模式（全局默认 + 按项目工作区覆盖）：
    - `request_review`（Request Review / 逐条审批）：每次命令、脚本执行、文件写入或删库均需人工审批；
    - `default`（Default / 默认保护）：只读命令与常规短时计算放行，写盘、非只读终端命令、重算力 GPU 与删库弹窗审批；
    - `auto`（Auto / 智能放行）：常规开发、文件编辑与科研计算命令自动放行，仅破坏性/不可逆命令、超重算力或删库暂停确认；
    - `turbo`（Turbo / 极速无阻）：免弹窗审批直接放行所有允许范围内的命令与写操作（仍保留凭证隔离与系统级灾难防线）。
"""

from __future__ import annotations

import contextvars
import json
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

PermissionMode = Literal["request_review", "default", "auto", "turbo"]

VALID_PERMISSION_MODES: tuple[PermissionMode, ...] = (
    "request_review",
    "default",
    "auto",
    "turbo",
)

PERMISSION_MODE_CATALOG: list[dict[str, str]] = [
    {
        "mode": "request_review",
        "label": "逐条审批",
        "zh_label": "逐条审批",
        "description": "每次执行命令都需要人工审批。",
        "zh_description": "每次命令、脚本运行、文件写入或删库操作都需要人工审批。",
    },
    {
        "mode": "default",
        "label": "默认保护",
        "zh_label": "默认保护",
        "description": "敏感操作前暂停并询问确认。",
        "zh_description": "常规只读命令自动放行，文件写入、非只读终端命令与重算力任务前弹窗审批。",
    },
    {
        "mode": "auto",
        "label": "智能放行",
        "zh_label": "智能放行",
        "description": "自动判断命令是否可直接运行。",
        "zh_description": "自动判定：常规文件修改、科研脚本与开发命令自动放行，仅破坏性命令或删库确认。",
    },
    {
        "mode": "turbo",
        "label": "极速无阻",
        "zh_label": "极速无阻",
        "description": "无限制自动执行全部允许命令。",
        "zh_description": "不弹窗审批，自动放行所有允许范围内的命令与文件修改（保留敏感凭证隔离）。",
    },
]

_ACTIVE_PERMISSION_MODE: contextvars.ContextVar[Optional[PermissionMode]] = contextvars.ContextVar(
    "_ACTIVE_PERMISSION_MODE", default=None
)


def normalize_permission_mode(
    value: Any,
    *,
    allow_none: bool = False,
) -> Optional[PermissionMode]:
    """校验并归一化项目权限档位（支持大小写与空格清理）。"""
    if value is None or str(value).strip() == "":
        if allow_none:
            return None
        return "default"
    clean = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if clean not in VALID_PERMISSION_MODES:
        raise ValueError(
            f"不支持的项目权限模式：{value!r}（仅允许 {', '.join(VALID_PERMISSION_MODES)}）"
        )
    return clean  # type: ignore[return-value]


def set_active_permission_mode(mode: Optional[str]) -> contextvars.Token[Optional[PermissionMode]]:
    """在当前协程上下文中激活指定项目权限档位（Web 每轮对话自动绑定当前项目权限）。"""
    norm = normalize_permission_mode(mode, allow_none=True)
    return _ACTIVE_PERMISSION_MODE.set(norm)


def reset_active_permission_mode(token: contextvars.Token[Optional[PermissionMode]]) -> None:
    _ACTIVE_PERMISSION_MODE.reset(token)


def get_active_permission_mode(default: PermissionMode = "default") -> PermissionMode:
    """获取当前协程生效的项目权限档位（未显式绑定时返回 default）。"""
    cur = _ACTIVE_PERMISSION_MODE.get()
    return cur if cur is not None else default


_EPOCHS_RE = re.compile(r"\bEPOCHS\s*=\s*(\d+)")
_COLLOC_RE = re.compile(r"\bN_COLLOC\s*=\s*(\d+)")
_SELF_PLAY_RE = re.compile(r"\bSELF_PLAY_ROUNDS\s*=\s*(\d+)")

# 工作区终端只读安全检查命令前缀白名单（无副作用且不含链式管道/重定向时免审批直通）
_SAFE_READONLY_CMD_RE = re.compile(
    r"^\s*(?:"
    r"git\s+(?:status|diff|log|branch|show|rev-parse)\b|"
    r"nvidia-smi\b|"
    r"pytest\b|"
    r"python(?:\.exe)?\s+(?:--version|-V|-m\s+pytest\b)|"
    r"ls\b|dir\b|pwd\b|cd\s*$|where\b|which\b|echo\b|whoami\b|hostname\b"
    r")",
    re.IGNORECASE,
)
_SHELL_CHAIN_RE = re.compile(r"[;&|><`]|(\$\()")

# Auto 模式下仍需暂停人工确认的高风险/破坏性命令模式
_AUTO_RISKY_CMD_RE = re.compile(
    r"(?:"
    r"\brm\s+|\bdel\s+|\berase\s+|\brd\s+|\brmdir\s+|\bRemove-Item\b|"
    r"\bgit\s+(?:reset\s+--hard|clean\b|push\s+(?:--force|-f\b)|branch\s+-D\b)|"
    r"\bformat\s+[a-z]:|\bshutdown\b|\breboot\b|\bmkfs\b|\bdd\s+if=|\btaskkill\b|\bStop-Process\b|"
    r"\bInvoke-Expression\b|\biex\b|"
    r"(?:\bcurl\b|\bwget\b|\biwr\b|\bInvoke-WebRequest\b).*\|.*(?:\bsh\b|\bbash\b|\bpowershell\b|\bpwsh\b|\biex\b)|"
    r"\breg\s+(?:add|delete)\b|\bnetsh\b|\bsc\s+(?:delete|stop|config)\b|\bchmod\s+-R\b|\bchown\s+-R\b"
    r")",
    re.IGNORECASE,
)

# Request Review 模式下逐条需要人工审批的命令/执行/写盘/外派工具清单
_REVIEW_REQUIRED_TOOLS: dict[str, tuple[Literal["medium", "high"], str]] = {
    "run_workspace_command": ("high", "执行项目工作区终端命令"),
    "start_background_job": ("high", "在后台启动长耗时训练或脚本任务"),
    "cancel_background_job": ("medium", "终止正在运行的后台训练或脚本进程"),
    "edit_workspace_file": ("medium", "新建或修改项目工作区文件"),
    "run_in_cuda_sandbox": ("medium", "在 CUDA 科学计算沙盒中执行代码"),
    "run_python_analysis": ("medium", "运行 Python 科学计算与分析脚本"),
    "delete_indexed_literature": ("high", "从本地知识库永久删除文献"),
    "delegate_to_external_agent": ("high", "委派外接第三方 Agent 插件执行任务"),
    "compile_latex_pdf": ("medium", "调用 TeX Live 编译 LaTeX 论文 PDF"),
    "run_diagram_script": ("medium", "执行 Python 绘图脚本生成框架图"),
    "download_and_ingest_arxiv": ("medium", "从 arXiv 下载论文并写入本地文献库"),
    "fetch_and_ingest_elsevier_article": ("medium", "从 Elsevier 官方接口拉取论文全文并写入本地文献库"),
    "read_local_file": ("medium", "跨目录只读读取本机本地文件"),
    "list_local_directory": ("medium", "跨目录只读浏览本机文件夹"),
    "read_document_file": ("medium", "读取本地多格式文档内容"),
    "clone_code_recipe_to_workspace": ("medium", "从本地私有代码库克隆算法骨架到项目工作区"),
    "register_local_code_recipe": ("medium", "将项目工作区代码沉淀保存到本地私有代码库"),
}


def is_readonly_workspace_command(command: str) -> bool:
    """判断终端命令是否属于无副作用的纯只读诊断命令。"""
    cmd = (command or "").strip()
    if not cmd or _SHELL_CHAIN_RE.search(cmd):
        return False
    return bool(_SAFE_READONLY_CMD_RE.match(cmd))


def is_risky_command_for_auto_mode(command: str) -> bool:
    """判断命令在 Auto（智能放行）模式下是否仍属于高危或破坏性操作。"""
    cmd = (command or "").strip()
    if not cmd:
        return False
    return bool(_AUTO_RISKY_CMD_RE.search(cmd))


class HitlPolicy(BaseModel):
    """分级审批阈值与项目权限档位配置。"""

    permission_mode: Optional[PermissionMode] = Field(
        default=None,
        description="显式指定权限档位；为 None 时自动读取当前协程绑定的项目本地权限（默认 default）",
    )
    long_timeout_threshold_sec: float = Field(default=120.0, gt=0.0)
    heavy_epochs_threshold: int = Field(default=4000, gt=0)
    heavy_colloc_threshold: int = Field(default=20000, gt=0)
    heavy_self_play_rounds_threshold: int = Field(default=10, gt=0)
    destructive_tools: tuple[str, ...] = ("delete_indexed_literature",)


class ApprovalRequest(BaseModel):
    """触发人工审批时展示给用户（CLI 或未来 Web 弹窗）的结构化请求单。"""

    tool_name: str
    risk_level: Literal["medium", "high"]
    reason: str
    arguments_preview: str = ""
    call_id: str = ""


def _parse_params_dict(params: Any) -> dict[str, Any]:
    if isinstance(params, dict):
        return params
    if isinstance(params, str):
        try:
            loaded = json.loads(params)
            return loaded if isinstance(loaded, dict) else {}
        except Exception:
            return {}
    return {}


def _resolve_effective_mode(policy: Optional[HitlPolicy]) -> PermissionMode:
    if policy is not None and policy.permission_mode is not None:
        return policy.permission_mode
    return get_active_permission_mode("default")


def evaluate_hitl_approval(
    tool_name: str,
    params: Any,
    *,
    policy: Optional[HitlPolicy] = None,
    call_id: str = "",
) -> Optional[ApprovalRequest]:
    """确定性判定某次工具调用在当前项目权限档位下是否必须暂停并请求人工审批（返回 None 表示自动放行）。"""
    pol = policy or HitlPolicy()
    mode = _resolve_effective_mode(pol)
    args = _parse_params_dict(params)
    preview = json.dumps(args, ensure_ascii=False)[:240]

    # 1. Turbo（极速无阻）：全部工具免弹窗审批直接放行
    if mode == "turbo":
        return None

    # 2. Request Review（逐条审批）：所有命令、脚本运行、写盘与删除操作均需审批
    if mode == "request_review":
        if tool_name in pol.destructive_tools:
            cite_key = args.get("cite_key", "<未知>")
            return ApprovalRequest(
                tool_name=tool_name,
                risk_level="high",
                reason=f"[逐条审批] 即将永久删除本地文献 `{cite_key}`，请确认批准。",
                arguments_preview=preview,
                call_id=call_id,
            )
        if tool_name in _REVIEW_REQUIRED_TOOLS:
            risk, label = _REVIEW_REQUIRED_TOOLS[tool_name]
            detail = ""
            if tool_name in ("run_workspace_command", "start_background_job"):
                detail = f"：`{str(args.get('command', '')).strip()[:120]}`"
            elif tool_name == "cancel_background_job":
                detail = f"：`{str(args.get('job_id', '')).strip()}`"
            elif tool_name == "edit_workspace_file":
                target_file = args.get("rel_path") or args.get("file_path") or "<未指定>"
                op_mode = str(args.get("mode", "replace")).strip().lower()
                if op_mode == "delete":
                    risk = "high"
                detail = f"：`{target_file}`（模式 {op_mode}）"
            elif tool_name == "delegate_to_external_agent":
                detail = f"：`{args.get('plugin_id', '<未知插件>')}`"
            elif tool_name in ("read_local_file", "read_document_file"):
                detail = f"：`{str(args.get('file_path', '<未指定>')).strip()[:140]}`"
            elif tool_name == "list_local_directory":
                detail = f"：`{str(args.get('dir_path', '<未指定>')).strip()[:140]}`"
            elif tool_name == "clone_code_recipe_to_workspace":
                detail = f"：`{str(args.get('recipe_id', '<未指定>')).strip()}` -> `{str(args.get('target_subdir', 'code/<recipe>')).strip()}`"
            elif tool_name == "register_local_code_recipe":
                detail = f"：`{str(args.get('source_subdir', '<未指定>')).strip()}` -> `{str(args.get('recipe_id', '<未指定>')).strip()}`"
            return ApprovalRequest(
                tool_name=tool_name,
                risk_level=risk,
                reason=f"[逐条审批] 即将{label}{detail}，请确认批准后继续执行。",
                arguments_preview=preview,
                call_id=call_id,
            )
        return None

    # 高风险共性：删除本地科研文献库条目（Default 与 Auto 均必须人工批准）
    if tool_name in pol.destructive_tools:
        cite_key = args.get("cite_key", "<未知>")
        return ApprovalRequest(
            tool_name=tool_name,
            risk_level="high",
            reason=f"即将从本地知识库永久删除文献 `{cite_key}` 及其全部切块和向量，需要你明确批准。",
            arguments_preview=preview,
            call_id=call_id,
        )

    # 3. Auto（智能放行）：常规编辑/计算/开发命令自动放行，仅破坏性命令或超重算力暂停确认
    if mode == "auto":
        if tool_name in ("run_workspace_command", "start_background_job"):
            cmd = str(args.get("command", "")).strip()
            if is_risky_command_for_auto_mode(cmd):
                return ApprovalRequest(
                    tool_name=tool_name,
                    risk_level="high",
                    reason=f"[智能放行] 检测到高风险或破坏性命令 `{cmd[:120]}`，已暂停等待你人工确认。",
                    arguments_preview=preview,
                    call_id=call_id,
                )
            return None

        if tool_name == "run_in_cuda_sandbox":
            reasons: list[str] = []
            timeout = args.get("timeout_seconds")
            auto_timeout = max(300.0, pol.long_timeout_threshold_sec * 2.5)
            auto_epochs = max(10000, pol.heavy_epochs_threshold * 2)
            auto_colloc = max(50000, pol.heavy_colloc_threshold * 2)
            auto_sp = max(25, pol.heavy_self_play_rounds_threshold * 2)
            if isinstance(timeout, (int, float)) and timeout > auto_timeout:
                reasons.append(f"超时预算 {timeout}s 超过 Auto 阈值 {auto_timeout:.0f}s")
            code = str(args.get("code", ""))
            if code:
                m_ep = _EPOCHS_RE.search(code)
                if m_ep and int(m_ep.group(1)) >= auto_epochs:
                    reasons.append(f"训练轮次 EPOCHS={m_ep.group(1)} 达到超重算力确认线 ({auto_epochs})")
                m_col = _COLLOC_RE.search(code)
                if m_col and int(m_col.group(1)) >= auto_colloc:
                    reasons.append(f"配点数 N_COLLOC={m_col.group(1)} 达到超重算力确认线 ({auto_colloc})")
                m_sp = _SELF_PLAY_RE.search(code)
                if m_sp and int(m_sp.group(1)) >= auto_sp:
                    reasons.append(f"RL Self-Play 轮数 {m_sp.group(1)} 达到超重算力确认线 ({auto_sp})")
            if reasons:
                return ApprovalRequest(
                    tool_name=tool_name,
                    risk_level="medium",
                    reason="[智能放行] 检测到超重算力 GPU 任务（" + "；".join(reasons) + "），是否批准继续？",
                    arguments_preview=preview,
                    call_id=call_id,
                )
            return None

        if tool_name == "edit_workspace_file":
            op_mode = str(args.get("mode", "replace")).strip().lower()
            if op_mode == "delete":
                target_file = str(args.get("rel_path") or args.get("file_path") or "<未指定>")
                return ApprovalRequest(
                    tool_name=tool_name,
                    risk_level="high",
                    reason=f"[智能放行] 即将永久删除项目工作区文件 `{target_file}`，已暂停等待你人工确认。",
                    arguments_preview=preview,
                    call_id=call_id,
                )
            return None

        # Auto 模式下工作区常规代码编辑（受 Path-Jail 与敏感文件保护）自动放行
        return None

    # 4. Default（默认保护）：敏感操作（长耗时 GPU / 文件写盘 / 非只读终端命令）弹窗审批
    if tool_name == "run_in_cuda_sandbox":
        reasons = []
        timeout = args.get("timeout_seconds")
        if isinstance(timeout, (int, float)) and timeout > pol.long_timeout_threshold_sec:
            reasons.append(f"超时预算 {timeout}s 超过常规阈值 {pol.long_timeout_threshold_sec}s")

        code = str(args.get("code", ""))
        if code:
            m_ep = _EPOCHS_RE.search(code)
            if m_ep and int(m_ep.group(1)) >= pol.heavy_epochs_threshold:
                reasons.append(f"GPU 训练轮次 EPOCHS={m_ep.group(1)} 达到重算力审批线 ({pol.heavy_epochs_threshold})")
            m_col = _COLLOC_RE.search(code)
            if m_col and int(m_col.group(1)) >= pol.heavy_colloc_threshold:
                reasons.append(f"配点数 N_COLLOC={m_col.group(1)} 达到重算力审批线 ({pol.heavy_colloc_threshold})")
            m_sp = _SELF_PLAY_RE.search(code)
            if m_sp and int(m_sp.group(1)) >= pol.heavy_self_play_rounds_threshold:
                reasons.append(f"RL Self-Play 轮数 {m_sp.group(1)} 达到长耗时审批线 ({pol.heavy_self_play_rounds_threshold})")

        if reasons:
            return ApprovalRequest(
                tool_name=tool_name,
                risk_level="medium",
                reason="检测到长耗时 GPU/RL 计算任务（" + "；".join(reasons) + "），是否批准占用显卡继续运行？",
                arguments_preview=preview,
                call_id=call_id,
            )

    if tool_name == "edit_workspace_file":
        rel = str(args.get("rel_path") or args.get("file_path") or "<未指定>")
        mode_op = str(args.get("mode", "replace")).strip().lower()
        if mode_op == "delete":
            return ApprovalRequest(
                tool_name=tool_name,
                risk_level="high",
                reason=f"即将永久删除当前项目工作区文件 `{rel}`，是否批准删除？",
                arguments_preview=preview,
                call_id=call_id,
            )
        return ApprovalRequest(
            tool_name=tool_name,
            risk_level="medium",
            reason=f"即将以 `{mode_op}` 方式写入或修改当前项目工作区文件 `{rel}`，是否批准写入磁盘？",
            arguments_preview=preview,
            call_id=call_id,
        )

    if tool_name == "run_workspace_command":
        cmd = str(args.get("command", "")).strip()
        if not is_readonly_workspace_command(cmd):
            return ApprovalRequest(
                tool_name=tool_name,
                risk_level="high",
                reason=f"即将在当前项目工作区执行终端命令 `{cmd[:120]}`（非只读诊断命令），是否批准运行？",
                arguments_preview=preview,
                call_id=call_id,
            )

    if tool_name == "start_background_job":
        cmd = str(args.get("command", "")).strip()
        lbl = str(args.get("label", "")).strip()
        tag = f"「{lbl}」" if lbl else ""
        return ApprovalRequest(
            tool_name=tool_name,
            risk_level="medium",
            reason=f"即将在后台启动长耗时任务{tag} `{cmd[:120]}`（完成后自动唤醒汇报），是否批准启动？",
            arguments_preview=preview,
            call_id=call_id,
        )

    if tool_name == "clone_code_recipe_to_workspace":
        rid = str(args.get("recipe_id", "<未指定>")).strip()
        sub = str(args.get("target_subdir") or f"code/{rid}").strip()
        return ApprovalRequest(
            tool_name=tool_name,
            risk_level="medium",
            reason=f"即将从本地私有代码库克隆 `{rid}` 到工作区 `{sub}`，是否批准写入磁盘？",
            arguments_preview=preview,
            call_id=call_id,
        )

    if tool_name == "register_local_code_recipe":
        rid = str(args.get("recipe_id", "<未指定>")).strip()
        src = str(args.get("source_subdir", "<未指定>")).strip()
        return ApprovalRequest(
            tool_name=tool_name,
            risk_level="medium",
            reason=f"即将把工作区 `{src}` 沉淀保存到本地私有代码库 `{rid}`，是否批准写入？",
            arguments_preview=preview,
            call_id=call_id,
        )

    return None


def make_sdk_needs_approval_hook(
    tool_name: str,
    policy: Optional[HitlPolicy] = None,
):
    """构造可直接传给 `@function_tool(needs_approval=...)` 的异步审批判定钩子（自动感知当前协程项目权限）。"""
    pol = policy or HitlPolicy()

    async def _needs_approval(_ctx: Any, params: dict[str, Any], call_id: str) -> bool:
        return evaluate_hitl_approval(tool_name, params, policy=pol, call_id=call_id) is not None

    return _needs_approval
