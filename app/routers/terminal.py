"""集成控制终端路由（支持按项目工作区持久化 cwd、命令执行、超时强杀与危险命令护栏）。"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.routers.auth import get_current_user
from app.routers.workspace import ensure_active_workspace

router = APIRouter(prefix="/api/terminal", tags=["terminal"])

# 拦截极端破坏性系统命令，防止误操作损毁系统盘
_BLOCKED_CMD_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\brm\s+-rf\s+/\s*$", re.IGNORECASE),
    re.compile(r"\brd\s+/s\s+/q\s+[a-z]:\\\s*$", re.IGNORECASE),
    re.compile(r"\bdel\s+/[fqsa]+\s+[a-z]:\\\s*$", re.IGNORECASE),
    re.compile(r"\bshutdown\s+/", re.IGNORECASE),
]


class TerminalExecBody(BaseModel):
    command: str = Field(min_length=1, max_length=4000)
    shell: Literal["powershell", "cmd"] = "powershell"
    timeout_seconds: float = Field(default=30.0, gt=1.0, le=120.0)


def _get_user_cwd(request: Request, user_id: str) -> Path:
    cwds: dict[str, str] = request.app.state.terminal_cwds
    raw = cwds.get(user_id)
    if raw and Path(raw).is_dir():
        return Path(raw).resolve()
    ws = ensure_active_workspace(request, user_id)
    p = Path(ws["root_path"]).resolve()
    cwds[user_id] = str(p)
    return p


@router.get("/state")
def get_terminal_state(
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    cwd = _get_user_cwd(request, user["user_id"])
    hist = request.app.state.terminal_history.get(user["user_id"], [])
    return {
        "status": "ok",
        "cwd": str(cwd),
        "os": os.name,
        "history": hist[-50:],
    }


def _run_subprocess_sync(cmd_list: list[str], cwd: Path, timeout_sec: float) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd_list,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        return 124, out, f"命令执行超过 {timeout_sec:.0f} 秒已自动中止。"


@router.post("/exec")
async def exec_terminal_command(
    body: TerminalExecBody,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """在当前项目终端会话目录下执行命令并回传 stdout/stderr/退出码。"""
    raw_cmd = body.command.strip()
    for pat in _BLOCKED_CMD_PATTERNS:
        if pat.search(raw_cmd):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="终端安全护栏已拦截高危系统破坏命令。",
            )

    cwd = _get_user_cwd(request, user["user_id"])
    t0 = time.perf_counter()

    # 原生支持独立 `cd <dir>` 切换并持久记忆当前工作目录
    if re.match(r"^cd(\s+.*)?$", raw_cmd, flags=re.IGNORECASE) and "&&" not in raw_cmd and ";" not in raw_cmd:
        arg = raw_cmd[2:].strip().strip('"').strip("'")
        if not arg:
            out_text = str(cwd)
            rc, err_text = 0, ""
        else:
            cand = Path(arg).expanduser()
            target = cand.resolve() if cand.is_absolute() else (cwd / cand).resolve()
            if target.is_dir():
                request.app.state.terminal_cwds[user["user_id"]] = str(target)
                cwd = target
                out_text, err_text, rc = f"工作目录已切换至: {cwd}", "", 0
            else:
                out_text, err_text, rc = "", f"目录不存在: {target}", 1
        dur = round(time.perf_counter() - t0, 3)
    else:
        if os.name == "nt":
            if body.shell == "cmd":
                cmd_list = ["cmd", "/c", f"chcp 65001 >nul && {raw_cmd}"]
            else:
                ps_script = (
                    "$OutputEncoding = [System.Text.Encoding]::UTF8; "
                    "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
                    + raw_cmd
                )
                cmd_list = ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script]
        else:
            cmd_list = ["bash", "-lc", raw_cmd]

        rc, out_text, err_text = await asyncio.to_thread(
            _run_subprocess_sync, cmd_list, cwd, float(body.timeout_seconds)
        )
        dur = round(time.perf_counter() - t0, 3)

    hist_map: dict[str, list[dict[str, Any]]] = request.app.state.terminal_history
    entry = {
        "command": raw_cmd,
        "cwd": str(cwd),
        "returncode": rc,
        "duration_sec": dur,
    }
    hist_map.setdefault(user["user_id"], []).append(entry)
    if len(hist_map[user["user_id"]]) > 100:
        hist_map[user["user_id"]] = hist_map[user["user_id"]][-100:]

    return {
        "status": "ok",
        "command": raw_cmd,
        "cwd": str(cwd),
        "returncode": rc,
        "stdout": out_text[:32000],
        "stderr": err_text[:8000],
        "duration_sec": dur,
    }
