"""异步后台长任务（PyTorch 训练 / 长耗时仿真脚本）管理引擎与 Agent 工具（纯 Python 内核，零 Web 依赖）。

核心工作流：
    1. Agent 写完训练或长耗时仿真脚本后，调用 `start_background_job` 将其投递到独立子进程运行；
    2. 工具立即返回 `job_id`、PID 与实时日志路径，不阻塞当前对话，Agent 简洁告知用户后结束本轮回答；
    3. 守护线程等待子进程结束（强制 `PYTHONUNBUFFERED=1` 实时落盘训练日志），退出后采集退出码、
       耗时、末尾日志与新生成结果文件，触发完成回调（如 Web 外壳自动唤醒同一会话的 Agent 续跑）；
    4. 取消任务或进程退出时在 Windows 下执行 `taskkill /PID <pid> /T /F` 清理整棵进程树，立刻释放 GPU 显存。
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from agents import FunctionTool, function_tool
from pydantic import BaseModel, Field

from dynopt.config import get_settings
from dynopt.hitl import HitlPolicy, make_sdk_needs_approval_hook
from dynopt.tools.workspace import (
    _DANGEROUS_CMD_PATTERNS,
    get_active_workspace_root,
    get_external_workspace_root,
)

JobStatus = Literal["running", "completed", "failed", "cancelled", "timed_out"]

DEFAULT_JOB_TIMEOUT_SECONDS = 7200.0  # 默认 2 小时（适合长时 GPU 训练）
MAX_JOB_TIMEOUT_SECONDS = 86400.0  # 最长支持 24 小时过夜训练
DEFAULT_MAX_AUTO_RESUME_DEPTH = 3  # 最多连续自动唤醒接力 3 次，防报错死循环烧 Token

_SECRET_ENV_KEYS = frozenset(
    {
        "OPENAI_API_KEY",
        "LLM_API_KEY",
        "MINIMAX_API_KEY",
        "EMBEDDING_API_KEY",
        "SILICONFLOW_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "DEEPSEEK_API_KEY",
        "ZHIPU_API_KEY",
        "ELSEVIER_API_KEY",
        "ELSEVIER_INSTTOKEN",
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_default_max_auto_resume_depth() -> int:
    raw = (os.environ.get("DYNOPT_MAX_AUTO_RESUME_DEPTH") or "").strip()
    if raw:
        try:
            return max(0, min(10, int(raw)))
        except ValueError:
            pass
    return DEFAULT_MAX_AUTO_RESUME_DEPTH


class ActiveJobContext(BaseModel):
    """绑定在当前协程中的对话上下文，让后台任务工具自动归属到对应会话与用户模型配置。"""

    chat_id: str = ""
    user_id: str = ""
    auto_resume_depth: int = 0
    max_auto_resume_depth: int = DEFAULT_MAX_AUTO_RESUME_DEPTH
    run_meta: dict[str, Any] = Field(default_factory=dict)


_ACTIVE_JOB_CONTEXT: contextvars.ContextVar[Optional[ActiveJobContext]] = contextvars.ContextVar(
    "_ACTIVE_JOB_CONTEXT", default=None
)


def set_active_job_context(
    *,
    chat_id: str = "",
    user_id: str = "",
    auto_resume_depth: int = 0,
    max_auto_resume_depth: Optional[int] = None,
    run_meta: Optional[dict[str, Any]] = None,
) -> contextvars.Token[Optional[ActiveJobContext]]:
    ctx = ActiveJobContext(
        chat_id=str(chat_id or ""),
        user_id=str(user_id or ""),
        auto_resume_depth=max(0, int(auto_resume_depth)),
        max_auto_resume_depth=(
            _resolve_default_max_auto_resume_depth()
            if max_auto_resume_depth is None
            else max(0, int(max_auto_resume_depth))
        ),
        run_meta=dict(run_meta or {}),
    )
    return _ACTIVE_JOB_CONTEXT.set(ctx)


def reset_active_job_context(token: contextvars.Token[Optional[ActiveJobContext]]) -> None:
    _ACTIVE_JOB_CONTEXT.reset(token)


def get_active_job_context() -> ActiveJobContext:
    cur = _ACTIVE_JOB_CONTEXT.get()
    if cur is not None:
        return cur
    return ActiveJobContext(max_auto_resume_depth=_resolve_default_max_auto_resume_depth())


class BackgroundJobRecord(BaseModel):
    """单个异步后台训练 / 长耗时脚本任务的结构化记录。"""

    job_id: str
    chat_id: str = ""
    user_id: str = ""
    label: str
    command: str
    resolved_command: str = ""
    cwd: str
    log_path: str
    expected_outputs: list[str] = Field(default_factory=list)
    on_complete_instruction: str = ""
    auto_resume: bool = True
    auto_resume_depth: int = 0
    max_auto_resume_depth: int = DEFAULT_MAX_AUTO_RESUME_DEPTH
    timeout_seconds: float = DEFAULT_JOB_TIMEOUT_SECONDS
    status: JobStatus = "running"
    pid: Optional[int] = None
    exit_code: Optional[int] = None
    started_at: str = Field(default_factory=_utc_now)
    finished_at: Optional[str] = None
    duration_seconds: float = 0.0
    error_message: str = ""
    run_meta: dict[str, Any] = Field(default_factory=dict)


JobEventCallback = Callable[[str, BackgroundJobRecord], None]
JobPersistCallback = Callable[[BackgroundJobRecord], None]


def _kill_process_tree(pid: Optional[int], proc: Optional[subprocess.Popen[Any]] = None) -> None:
    """跨平台彻底终止子进程及其所有派生进程（Windows 用 taskkill /T /F 立即释放 GPU 显存）。"""
    if pid is not None and pid > 0:
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception:
                pass
        else:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                try:
                    os.kill(pid, signal.SIGKILL)
                except Exception:
                    pass
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
        except Exception:
            pass


def _resolve_science_python_executable() -> str:
    try:
        sp = get_settings().science_python
        if sp and Path(sp).is_file():
            return str(Path(sp).resolve())
    except Exception:
        pass
    return sys.executable


def _normalize_background_command(raw_command: str, cwd: Path) -> str:
    """将常见 Python 启动命令自动路由至本机 CUDA `SCIENCE_PYTHON` 并启用无缓冲输出 `-u`。"""
    cmd = (raw_command or "").strip()
    if not cmd:
        raise ValueError("后台命令不能为空。")
    for pat in _DANGEROUS_CMD_PATTERNS:
        if pat.search(cmd):
            raise PermissionError(f"安全拦截：命令命中高危系统破坏模式，拒绝在后台执行：{cmd}")

    py_bin = _resolve_science_python_executable()

    # 若直接传入 .py 文件路径（如 "code/train_pinn.py --epochs 5000"），自动补全 CUDA python -u
    first_tok = ""
    try:
        parts = shlex.split(cmd, posix=(os.name != "nt"))
        first_tok = parts[0] if parts else ""
    except Exception:
        first_tok = cmd.split()[0] if cmd.split() else ""

    if first_tok.lower().endswith(".py") and (cwd / first_tok.strip('"').strip("'")).exists():
        return f'"{py_bin}" -u {cmd}'

    # 若命令以裸 `python ` / `python3 ` 开头，替换为绝对 CUDA `science_python -u`
    m = re.match(r"^(?:python3?|py)(?:\.exe)?(\s+.*)$", cmd, flags=re.IGNORECASE)
    if m:
        rest = m.group(1)
        if not re.match(r"^\s+-u\b", rest):
            return f'"{py_bin}" -u{rest}'
        return f'"{py_bin}"{rest}'

    return cmd


def _build_child_env(cwd: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() not in _SECRET_ENV_KEYS}
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    py_bin = Path(_resolve_science_python_executable())
    env["PATH"] = f"{py_bin.parent}{os.pathsep}{env.get('PATH', '')}"
    existing_pp = env.get("PYTHONPATH", "")
    cwd_str = str(cwd)
    if cwd_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{cwd_str}{os.pathsep}{existing_pp}" if existing_pp else cwd_str
    return env


def _read_tail_text(path: Path, *, tail_lines: int = 40, max_chars: int = 4000) -> str:
    if not path.is_file():
        return ""
    try:
        raw = path.read_bytes()
    except Exception:
        return ""
    # 大日志文件仅从末尾 256KB 解码，避免读取几十 MB 训练日志卡顿
    if len(raw) > 262_144:
        raw = raw[-262_144:]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw.decode("gbk", errors="replace")
        except Exception:
            text = raw.decode("utf-8", errors="replace")
    # 处理 tqdm 回车覆盖行，保留每行最后一段可见进度
    cleaned_lines: list[str] = []
    for raw_ln in text.splitlines():
        if "\r" in raw_ln:
            parts = [p for p in raw_ln.split("\r") if p.strip()]
            cleaned_lines.append(parts[-1] if parts else "")
        else:
            cleaned_lines.append(raw_ln)
    selected = "\n".join(cleaned_lines[-max(1, int(tail_lines)) :])
    if len(selected) > max_chars:
        selected = "...(前文省略)\n" + selected[-max_chars:]
    return selected


class BackgroundJobManager:
    """线程安全的异步后台进程管理器（纯 Python，可独立于 Web 运行与测试）。"""

    def __init__(
        self,
        *,
        logs_root: Optional[Path | str] = None,
        max_concurrent_jobs: int = 4,
    ) -> None:
        self._logs_root = Path(logs_root).resolve() if logs_root is not None else None
        self._max_concurrent_jobs = max(1, int(max_concurrent_jobs))
        self._lock = threading.RLock()
        self._jobs: dict[str, BackgroundJobRecord] = {}
        self._procs: dict[str, subprocess.Popen[Any]] = {}
        self._start_monotonics: dict[str, float] = {}
        self._cancel_flags: set[str] = set()
        self._listeners: list[JobEventCallback] = []
        self._persist_cb: Optional[JobPersistCallback] = None

    def set_persist_callback(self, cb: Optional[JobPersistCallback]) -> None:
        with self._lock:
            self._persist_cb = cb

    def register_listener(self, cb: JobEventCallback) -> None:
        with self._lock:
            if cb not in self._listeners:
                self._listeners.append(cb)

    def remove_listener(self, cb: JobEventCallback) -> None:
        with self._lock:
            self._listeners = [x for x in self._listeners if x is not cb]

    def load_persisted_jobs(self, records: list[BackgroundJobRecord]) -> None:
        """服务启动时从持久化层恢复历史任务记录（已失联的 running 标记为 cancelled 避免幽灵状态）。"""
        with self._lock:
            for rec in records:
                if rec.job_id in self._jobs:
                    continue
                if rec.status == "running":
                    rec = rec.model_copy(
                        update={
                            "status": "cancelled",
                            "finished_at": rec.finished_at or _utc_now(),
                            "error_message": rec.error_message or "引擎重启前运行中的后台任务已中断。",
                        }
                    )
                    self._persist_safe(rec)
                self._jobs[rec.job_id] = rec

    def _persist_safe(self, record: BackgroundJobRecord) -> None:
        cb = self._persist_cb
        if cb is not None:
            try:
                cb(record.model_copy(deep=True))
            except Exception:
                pass

    def _emit_event(self, event_name: str, record: BackgroundJobRecord) -> None:
        with self._lock:
            listeners = list(self._listeners)
        snapshot = record.model_copy(deep=True)
        for cb in listeners:
            try:
                cb(event_name, snapshot)
            except Exception:
                pass

    def _resolve_log_path(self, cwd: Path, job_id: str) -> Path:
        if self._logs_root is not None:
            log_dir = self._logs_root
        else:
            ext_ws = get_external_workspace_root()
            if ext_ws is not None and cwd == ext_ws:
                log_dir = ext_ws / ".dynopt_jobs"
            else:
                try:
                    log_dir = get_settings().resolved_data_dir / "jobs"
                except Exception:
                    log_dir = cwd / ".dynopt_jobs"
        log_dir.mkdir(parents=True, exist_ok=True)
        return (log_dir / f"{job_id}.log").resolve()

    def count_running(self, *, chat_id: Optional[str] = None) -> int:
        with self._lock:
            return sum(
                1
                for r in self._jobs.values()
                if r.status == "running" and (chat_id is None or r.chat_id == chat_id)
            )

    def start_job(
        self,
        command: str,
        *,
        label: str = "",
        cwd: Optional[Path | str] = None,
        expected_outputs: Optional[list[str]] = None,
        on_complete_instruction: str = "",
        timeout_seconds: float = DEFAULT_JOB_TIMEOUT_SECONDS,
        auto_resume: bool = True,
        chat_id: Optional[str] = None,
        user_id: Optional[str] = None,
        auto_resume_depth: Optional[int] = None,
        max_auto_resume_depth: Optional[int] = None,
        run_meta: Optional[dict[str, Any]] = None,
    ) -> BackgroundJobRecord:
        """在独立后台子进程中异步启动训练或长耗时代码任务，立即返回任务记录。"""
        work_dir = Path(cwd).resolve() if cwd is not None else get_active_workspace_root()
        if not work_dir.is_dir():
            raise FileNotFoundError(f"目标工作目录不存在：{work_dir}")

        with self._lock:
            running_now = sum(1 for r in self._jobs.values() if r.status == "running")
            if running_now >= self._max_concurrent_jobs:
                raise RuntimeError(
                    f"当前已有 {running_now} 个后台任务同时运行（上限 {self._max_concurrent_jobs}），"
                    "请先等待部分任务完成或调用 cancel_background_job 释放算力后再启动。"
                )

        resolved_cmd = _normalize_background_command(command, work_dir)
        safe_timeout = max(5.0, min(MAX_JOB_TIMEOUT_SECONDS, float(timeout_seconds)))
        ctx = get_active_job_context()

        eff_chat_id = ctx.chat_id if chat_id is None else str(chat_id)
        eff_user_id = ctx.user_id if user_id is None else str(user_id)
        eff_depth = ctx.auto_resume_depth if auto_resume_depth is None else max(0, int(auto_resume_depth))
        eff_max_depth = (
            ctx.max_auto_resume_depth
            if max_auto_resume_depth is None
            else max(0, int(max_auto_resume_depth))
        )
        eff_meta = dict(ctx.run_meta)
        if run_meta:
            eff_meta.update(run_meta)

        job_id = f"job_{uuid.uuid4().hex[:10]}"
        clean_label = (label or "").strip() or command.strip()[:60]
        log_path = self._resolve_log_path(work_dir, job_id)
        exp_list = [str(p).strip() for p in (expected_outputs or []) if str(p).strip()]

        log_fh = log_path.open("wb")
        header = (
            f"[DynOpt BackgroundJob {job_id}] label={clean_label}\n"
            f"[cwd] {work_dir}\n"
            f"[cmd] {resolved_cmd}\n"
            f"[started_at] {_utc_now()}\n"
            + ("-" * 64)
            + "\n"
        )
        log_fh.write(header.encode("utf-8"))
        log_fh.flush()

        env = _build_child_env(work_dir)
        popen_kwargs: dict[str, Any] = {
            "cwd": str(work_dir),
            "stdout": log_fh,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
            "env": env,
            "shell": True,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
                subprocess, "CREATE_NO_WINDOW", 0
            )
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(resolved_cmd, **popen_kwargs)
        except Exception:
            log_fh.close()
            raise

        record = BackgroundJobRecord(
            job_id=job_id,
            chat_id=eff_chat_id,
            user_id=eff_user_id,
            label=clean_label,
            command=command.strip(),
            resolved_command=resolved_cmd,
            cwd=str(work_dir),
            log_path=str(log_path),
            expected_outputs=exp_list,
            on_complete_instruction=(on_complete_instruction or "").strip(),
            auto_resume=bool(auto_resume),
            auto_resume_depth=eff_depth,
            max_auto_resume_depth=eff_max_depth,
            timeout_seconds=safe_timeout,
            status="running",
            pid=proc.pid,
            started_at=_utc_now(),
            run_meta=eff_meta,
        )

        with self._lock:
            self._jobs[job_id] = record
            self._procs[job_id] = proc
            self._start_monotonics[job_id] = time.monotonic()

        self._persist_safe(record)
        self._emit_event("job_started", record)

        watcher = threading.Thread(
            target=self._watch_process,
            args=(job_id, proc, log_fh, safe_timeout),
            name=f"dynopt-bg-{job_id}",
            daemon=True,
        )
        watcher.start()
        return record.model_copy(deep=True)

    def _watch_process(
        self,
        job_id: str,
        proc: subprocess.Popen[Any],
        log_fh: Any,
        timeout_seconds: float,
    ) -> None:
        exit_code: Optional[int] = None
        timed_out = False
        err_msg = ""
        try:
            exit_code = proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            err_msg = f"后台任务超出最大超时上限（{timeout_seconds:.0f}s），已强杀进程树释放算力。"
            _kill_process_tree(proc.pid, proc)
            try:
                exit_code = proc.wait(timeout=5)
            except Exception:
                exit_code = -9
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            _kill_process_tree(proc.pid, proc)
            exit_code = -1
        finally:
            try:
                footer = f"\n" + ("-" * 64) + f"\n[finished_at] {_utc_now()} exit_code={exit_code}\n"
                log_fh.write(footer.encode("utf-8"))
                log_fh.flush()
            except Exception:
                pass
            try:
                log_fh.close()
            except Exception:
                pass

        with self._lock:
            rec = self._jobs.get(job_id)
            self._procs.pop(job_id, None)
            t0 = self._start_monotonics.pop(job_id, None)
            was_cancelled = job_id in self._cancel_flags
            self._cancel_flags.discard(job_id)
            if rec is None:
                return
            duration = round(max(0.0, time.monotonic() - t0), 2) if t0 is not None else rec.duration_seconds
            if was_cancelled:
                final_status: JobStatus = "cancelled"
                if not err_msg:
                    err_msg = "用户或系统已手动终止该后台任务。"
            elif timed_out:
                final_status = "timed_out"
            elif exit_code == 0:
                final_status = "completed"
            else:
                final_status = "failed"
                if not err_msg:
                    err_msg = f"子进程以非零退出码 {exit_code} 结束。"

            updated = rec.model_copy(
                update={
                    "status": final_status,
                    "exit_code": exit_code,
                    "finished_at": _utc_now(),
                    "duration_seconds": duration,
                    "error_message": err_msg,
                }
            )
            self._jobs[job_id] = updated

        self._persist_safe(updated)
        self._emit_event("job_finished", updated)

    def get_job(self, job_id: str) -> Optional[BackgroundJobRecord]:
        with self._lock:
            rec = self._jobs.get(job_id.strip())
            if rec is None:
                return None
            if rec.status == "running":
                t0 = self._start_monotonics.get(rec.job_id)
                if t0 is not None:
                    return rec.model_copy(update={"duration_seconds": round(max(0.0, time.monotonic() - t0), 2)})
            return rec.model_copy(deep=True)

    def list_jobs(
        self,
        *,
        chat_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 30,
    ) -> list[BackgroundJobRecord]:
        with self._lock:
            items: list[BackgroundJobRecord] = []
            for rec in self._jobs.values():
                if chat_id is not None and rec.chat_id != chat_id:
                    continue
                if status is not None and rec.status != status:
                    continue
                if rec.status == "running":
                    t0 = self._start_monotonics.get(rec.job_id)
                    if t0 is not None:
                        rec = rec.model_copy(update={"duration_seconds": round(max(0.0, time.monotonic() - t0), 2)})
                items.append(rec.model_copy(deep=True))
        items.sort(key=lambda r: (0 if r.status == "running" else 1, r.started_at), reverse=False)
        # Running first (newest first), then finished (newest first)
        running = sorted([x for x in items if x.status == "running"], key=lambda r: r.started_at, reverse=True)
        finished = sorted([x for x in items if x.status != "running"], key=lambda r: r.started_at, reverse=True)
        return (running + finished)[: max(1, int(limit))]

    def read_log_tail(self, job_id: str, *, tail_lines: int = 40, max_chars: int = 4000) -> str:
        rec = self.get_job(job_id)
        if rec is None:
            return ""
        return _read_tail_text(Path(rec.log_path), tail_lines=tail_lines, max_chars=max_chars)

    def inspect_outputs(self, record: BackgroundJobRecord) -> dict[str, Any]:
        """检查预期产物是否存在，并扫描 results/、figures/、code/ 下本次任务新生成的文件。"""
        cwd = Path(record.cwd)
        expected_status: list[dict[str, Any]] = []
        for raw_p in record.expected_outputs:
            p = Path(raw_p)
            resolved = p if p.is_absolute() else (cwd / p).resolve()
            exists = resolved.is_file()
            expected_status.append(
                {
                    "path": str(resolved),
                    "exists": exists,
                    "size_kb": round(resolved.stat().st_size / 1024.0, 2) if exists else 0.0,
                }
            )

        recent_files: list[str] = []
        try:
            started_dt = datetime.fromisoformat(record.started_at)
            started_ts = started_dt.timestamp() - 2.0
        except Exception:
            started_ts = 0.0

        if started_ts > 0 and cwd.is_dir():
            for sub in ("results", "figures", "diagrams", "code"):
                sub_dir = cwd / sub
                if not sub_dir.is_dir():
                    continue
                for f in sorted(sub_dir.rglob("*")):
                    if not f.is_file():
                        continue
                    try:
                        if f.stat().st_mtime >= started_ts:
                            recent_files.append(str(f.resolve()))
                    except Exception:
                        pass
                    if len(recent_files) >= 20:
                        break

        return {
            "expected_outputs": expected_status,
            "recent_artifacts": recent_files[:20],
        }

    def cancel_job(self, job_id: str) -> Optional[BackgroundJobRecord]:
        """立即强杀后台任务整棵进程树（释放 GPU 显存）并标记为 cancelled。"""
        with self._lock:
            rec = self._jobs.get(job_id.strip())
            if rec is None:
                return None
            if rec.status != "running":
                return rec.model_copy(deep=True)
            self._cancel_flags.add(rec.job_id)
            proc = self._procs.get(rec.job_id)
            pid = rec.pid
        _kill_process_tree(pid, proc)
        # 稍等守护线程收口（最多 2s），确保状态更新落盘
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            cur = self.get_job(job_id)
            if cur is not None and cur.status != "running":
                return cur
            time.sleep(0.05)
        with self._lock:
            cur2 = self._jobs.get(job_id.strip())
            if cur2 is not None and cur2.status == "running":
                cur2 = cur2.model_copy(
                    update={
                        "status": "cancelled",
                        "finished_at": _utc_now(),
                        "error_message": "用户已手动终止该后台任务。",
                    }
                )
                self._jobs[cur2.job_id] = cur2
                self._persist_safe(cur2)
            return cur2.model_copy(deep=True) if cur2 is not None else None

    def shutdown_all(self) -> int:
        """优雅关闭服务时彻底终止全部仍在运行的后台训练进程树，不留僵尸 GPU 进程。"""
        with self._lock:
            running_ids = [jid for jid, r in self._jobs.items() if r.status == "running"]
        for jid in running_ids:
            self.cancel_job(jid)
        return len(running_ids)


_DEFAULT_JOB_MANAGER: Optional[BackgroundJobManager] = None


def set_default_job_manager(manager: Optional[BackgroundJobManager]) -> None:
    global _DEFAULT_JOB_MANAGER
    _DEFAULT_JOB_MANAGER = manager


def get_default_job_manager() -> BackgroundJobManager:
    global _DEFAULT_JOB_MANAGER
    if _DEFAULT_JOB_MANAGER is None:
        _DEFAULT_JOB_MANAGER = BackgroundJobManager()
    return _DEFAULT_JOB_MANAGER


def make_start_background_job_tool(hitl_policy: Optional[HitlPolicy] = None) -> FunctionTool:
    """构造受项目权限与 HITL 保护的异步后台长任务启动工具（专为 PyTorch 训练 / 长时间仿真设计）。"""
    pol = hitl_policy or HitlPolicy()

    @function_tool(
        name_override="start_background_job",
        strict_mode=False,
        needs_approval=make_sdk_needs_approval_hook("start_background_job", pol),
    )
    def _start_background_job(
        command: str,
        label: str = "",
        expected_outputs: str = "",
        on_complete_instruction: str = "",
        timeout_seconds: float = DEFAULT_JOB_TIMEOUT_SECONDS,
        auto_resume: bool = True,
    ) -> str:
        """将长耗时 PyTorch 训练或数值仿真脚本提交到独立后台进程运行，立刻返回不阻塞当前对话；任务完成后系统会自动唤醒你读取结果并继续回答用户。

        适用场景：PyTorch/PINN/Deep BSDE/RL 模型训练、多随机种子批量实验、或预计运行超过 30 秒的仿真脚本。
        调用本工具成功后，请简洁告知用户任务已在后台运行并立即结束本轮回答，严禁再循环 sleep 或盲目轮询等待！

        Args:
            command: 待运行的命令（例如 `python code/train_pinn.py --epochs 5000`；`python` 会自动指向本机 CUDA 环境并开启实时无缓冲日志）。
            label: 简短清晰的任务名称（如 `PINN 5000 轮训练`），将展示在前端后台任务栏。
            expected_outputs: 可选；逗号或分号分隔的预期产出文件相对路径（如 `results/metrics.json;figures/loss.png`）。
            on_complete_instruction: 可选；任务跑完系统自动唤醒你时要接着完成的动作（如 `读取 results/metrics.json 并绘制训练损失与轨迹图，向用户总结结果`）。
            timeout_seconds: 最大超时上限（秒，默认 7200 即 2 小时，最长支持 86400 即 24 小时）。
            auto_resume: 完成后是否自动唤醒当前对话继续汇报结果（默认 True）。
        """
        mgr = get_default_job_manager()
        running_before = mgr.count_running()
        exp_list = [s.strip() for s in re.split(r"[;,\n]+", expected_outputs or "") if s.strip()]
        try:
            rec = mgr.start_job(
                command=command,
                label=label,
                expected_outputs=exp_list,
                on_complete_instruction=on_complete_instruction,
                timeout_seconds=timeout_seconds,
                auto_resume=auto_resume,
            )
            payload: dict[str, Any] = {
                "status": "started",
                "job_id": rec.job_id,
                "label": rec.label,
                "pid": rec.pid,
                "cwd": rec.cwd,
                "log_path": rec.log_path,
                "auto_resume": rec.auto_resume,
                "auto_resume_depth": rec.auto_resume_depth,
                "max_auto_resume_depth": rec.max_auto_resume_depth,
                "timeout_seconds": rec.timeout_seconds,
                "concurrent_running_jobs": running_before + 1,
                "next_action": (
                    "后台任务已成功启动。请现在简洁告知用户脚本已在后台开始运行（附上任务名与日志路径），"
                    "并说明跑完后系统会自动唤醒你读取结果并继续汇报，随后立即结束本轮回答；严禁 sleep 或反复轮询。"
                ),
            }
            if running_before >= 1:
                payload["gpu_vram_warning"] = (
                    f"注意：当前已有 {running_before + 1} 个后台任务在同时运行，若涉及 GPU 训练请留意显存占用。"
                )
            if rec.auto_resume and rec.auto_resume_depth >= rec.max_auto_resume_depth:
                payload["auto_resume_cap_notice"] = (
                    f"已达到连续自动唤醒上限（{rec.max_auto_resume_depth} 次），本任务结束后不会再次自动触发续跑，需由用户手动查看。"
                )
            return json.dumps(payload, ensure_ascii=False, indent=2)
        except Exception as exc:
            return json.dumps(
                {"status": "error", "message": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
                indent=2,
            )

    return _start_background_job


@function_tool(strict_mode=False)
def get_background_job_status(job_id: str = "", tail_lines: int = 40) -> str:
    """查询指定后台训练任务的状态与最新实时训练日志（epoch/loss），或列出当前会话所有后台任务。

    Args:
        job_id: 可选任务 ID；留空时列出当前会话及最近后台任务清单。
        tail_lines: 查看单个任务日志时的末尾行数（默认 40，最多 200）。
    """
    mgr = get_default_job_manager()
    safe_lines = max(5, min(200, int(tail_lines)))
    if job_id.strip():
        rec = mgr.get_job(job_id.strip())
        if rec is None:
            return json.dumps({"status": "not_found", "job_id": job_id.strip()}, ensure_ascii=False)
        out = rec.model_dump(mode="json")
        out["log_tail"] = mgr.read_log_tail(rec.job_id, tail_lines=safe_lines)
        out["outputs"] = mgr.inspect_outputs(rec)
        return json.dumps({"status": "ok", "job": out}, ensure_ascii=False, indent=2)

    ctx = get_active_job_context()
    jobs = mgr.list_jobs(chat_id=ctx.chat_id if ctx.chat_id else None, limit=20)
    return json.dumps(
        {
            "status": "ok",
            "running_count": sum(1 for j in jobs if j.status == "running"),
            "jobs": [
                {
                    "job_id": j.job_id,
                    "label": j.label,
                    "status": j.status,
                    "pid": j.pid,
                    "exit_code": j.exit_code,
                    "duration_seconds": j.duration_seconds,
                    "log_path": j.log_path,
                    "auto_resume": j.auto_resume,
                }
                for j in jobs
            ],
        },
        ensure_ascii=False,
        indent=2,
    )


def make_cancel_background_job_tool(hitl_policy: Optional[HitlPolicy] = None) -> FunctionTool:
    """构造后台任务强杀工具（按进程树彻底终止，立刻释放 GPU 显存）。"""
    pol = hitl_policy or HitlPolicy()

    @function_tool(
        name_override="cancel_background_job",
        strict_mode=False,
        needs_approval=make_sdk_needs_approval_hook("cancel_background_job", pol),
    )
    def _cancel_background_job(job_id: str) -> str:
        """终止指定正在运行的后台训练或脚本进程树并释放 GPU 显存。

        Args:
            job_id: 要终止的后台任务 ID。
        """
        mgr = get_default_job_manager()
        rec = mgr.cancel_job(job_id.strip())
        if rec is None:
            return json.dumps({"status": "not_found", "job_id": job_id.strip()}, ensure_ascii=False)
        return json.dumps(
            {
                "status": "ok",
                "job_id": rec.job_id,
                "job_status": rec.status,
                "label": rec.label,
                "message": f"后台任务 `{rec.label}` ({rec.job_id}) 已终止并释放进程树资源。",
            },
            ensure_ascii=False,
            indent=2,
        )

    return _cancel_background_job
