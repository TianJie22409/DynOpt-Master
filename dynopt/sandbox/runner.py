"""双模式可插拔科学计算执行沙盒：默认 LocalCudaSandbox（直通 RTX 5060 Ti）+ 预留 Docker 后端。

四层纵深安全防御（解决无 Docker 环境下的本地 CUDA 安全执行难题）：
    1. **AST 静态安检**（`ast_guard.audit_python_code`）：拒绝非白名单模块与高危动态执行语法；
    2. **环境变量脱敏清洗**：启动子进程前剥离所有 API Key / Token / Secret 环境变量；
    3. **运行时 Path Jail 目录牢笼**：在隔离子进程引导脚本中拦截来自 `user_script.py` 的越权读写，
       所有写入严格锁定在 `runs/<run_id>/`，严禁读取 `.env` 或沙盒外个人文件；
    4. **显存占比上限 + 超时进程树强杀**：通过 `SCIENCE_PYTHON` 直通本机 CUDA GPU，
       按需设定 `torch.cuda.set_per_process_memory_fraction()`，超时后在 Windows 用
       `taskkill /F /T /PID` 将父子进程树连根拔起，彻底杜绝死循环卡死。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from dynopt.config import Settings, get_settings
from dynopt.sandbox.ast_guard import audit_python_code

# 标准三件套产物文件名（README 第 5.3 节硬性协议）
STANDARD_ARTIFACT_FILES: tuple[str, ...] = (
    "solution_artifact.npz",
    "policy_eval.py",
    "metrics.json",
)

# 剥离传给沙盒子进程的敏感环境变量关键字，防止任何库或代码意外读取密钥
_SENSITIVE_ENV_KEYWORDS: tuple[str, ...] = (
    "KEY",
    "SECRET",
    "TOKEN",
    "PASS",
    "AUTH",
    "MINIMAX",
    "SILICONFLOW",
    "OPENAI",
    "ANTHROPIC",
    "AGENT_ENV_FILE",
)

# 注入到隔离子进程中的运行时引导与 Path Jail 守卫模板
_BOOTSTRAP_SCRIPT_TEMPLATE = r'''"""DynOpt-Master 沙盒运行时引导器（设置显存上限 + 栈感知 Path Jail 守卫）。"""
from __future__ import annotations

import builtins
import io
import os
import pathlib
import sys
import traceback

WORK_DIR = pathlib.Path(__file__).resolve().parent
USER_SCRIPT_PATH = (WORK_DIR / "user_script.py").resolve()
USER_SCRIPT_STR = str(USER_SCRIPT_PATH).lower()

# 允许第三方科学库（torch/scipy/matplotlib）自身只读加载的系统与安装目录前缀（不包含宿主机 %TEMP%）
_TRUSTED_READ_ROOTS: list[pathlib.Path] = []
for _raw_root in (
    sys.prefix,
    sys.base_prefix,
    os.environ.get("MPLCONFIGDIR", ""),
    r"C:\Windows\Fonts",
):
    if _raw_root:
        try:
            _TRUSTED_READ_ROOTS.append(pathlib.Path(_raw_root).resolve())
        except Exception:
            pass

# 同时放行 Python 自身 site-packages 只读加载（如 Roaming/Python/Python314/site-packages）
for _sp in sys.path:
    if _sp and ("site-packages" in _sp.lower() or "lib" in _sp.lower()):
        try:
            _TRUSTED_READ_ROOTS.append(pathlib.Path(_sp).resolve())
        except Exception:
            pass


def _is_under(target: pathlib.Path, root: pathlib.Path) -> bool:
    try:
        target.relative_to(root)
        return True
    except ValueError:
        return False


def _inspect_user_call_origin() -> tuple[bool, bool]:
    """栈感知判定：返回 `(是否由 user_script 触发, 是否为 user_script 直接调用文件 API)`。"""
    try:
        frame = sys._getframe(2)
    except ValueError:
        return False, False
    depth = 0
    saw_third_party_lib = False
    while frame is not None and depth < 12:
        fname = (frame.f_code.co_filename or "").lower()
        if fname == USER_SCRIPT_STR or fname.endswith("user_script.py"):
            return True, (not saw_third_party_lib)
        # 跳过 pathlib / io / _sandbox_bootstrap 自身薄封装，其余帧视为底层科学库内部调用
        if not (
            fname.endswith("_sandbox_bootstrap.py")
            or "pathlib" in fname
            or fname.endswith("io.py")
            or fname.startswith("<frozen ")
        ):
            saw_third_party_lib = True
        frame = frame.f_back
        depth += 1
    return False, False


def _enforce_path_jail(raw_path: object, *, is_write: bool) -> None:
    """强制目录牢笼：禁止用户脚本越出 WORK_DIR 写入或偷读任何沙盒外文件。"""
    if not isinstance(raw_path, (str, os.PathLike)):
        return
    from_user, is_direct_user_call = _inspect_user_call_origin()
    if not from_user:
        return

    try:
        candidate = pathlib.Path(raw_path)
        resolved = candidate.resolve() if candidate.is_absolute() else (WORK_DIR / candidate).resolve()
    except Exception:
        raise PermissionError(f"[PathJail] 非法路径访问被拒绝: {raw_path!r}")

    # 绝对禁止访问任何 .env 文件（即便藏在任意路径下）
    if resolved.name.lower() == ".env" or resolved.name.lower().startswith(".env."):
        raise PermissionError(f"[PathJail] 严禁在沙盒内读取敏感密钥文件: {resolved}")

    if _is_under(resolved, WORK_DIR):
        return

    # 任何写/删操作严禁越出 WORK_DIR
    if is_write:
        raise PermissionError(f"[PathJail] 禁止向沙盒目录之外写入或删除文件: {resolved}")

    # 用户脚本直接调 open()/Path.read_text() 等一律严禁越出 WORK_DIR
    if is_direct_user_call:
        raise PermissionError(f"[PathJail] 禁止用户代码越权读取沙盒目录之外的文件: {resolved}")

    # 仅允许底层科学库（如 torch/matplotlib）自身只读加载安装包或系统字体
    for root in _TRUSTED_READ_ROOTS:
        if _is_under(resolved, root):
            return
    raise PermissionError(f"[PathJail] 禁止越权读取沙盒目录之外的文件: {resolved}")


# 1. 可选配置 RTX CUDA 显存上限（防单次实验 OOM 拖垮宿主机显卡）
_GPU_MEM_FRAC = float(os.environ.get("DYNOPT_GPU_MEM_FRACTION", "0.7"))
if 0.05 <= _GPU_MEM_FRAC < 1.0:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(_GPU_MEM_FRAC, device=0)
    except Exception:
        pass

# 2. 安装栈感知 Path Jail 拦截钩子
_orig_open = builtins.open
_orig_io_open = io.open
_orig_path_open = pathlib.Path.open
_orig_path_unlink = pathlib.Path.unlink
_orig_path_rmdir = pathlib.Path.rmdir
_orig_path_iterdir = pathlib.Path.iterdir
_orig_path_glob = pathlib.Path.glob
_orig_path_rglob = pathlib.Path.rglob


def _is_write_mode(mode: object) -> bool:
    return isinstance(mode, str) and any(flag in mode for flag in ("w", "a", "x", "+"))


def _guarded_open(file, mode="r", *args, **kwargs):
    _enforce_path_jail(file, is_write=_is_write_mode(mode))
    return _orig_open(file, mode, *args, **kwargs)


def _guarded_io_open(file, mode="r", *args, **kwargs):
    _enforce_path_jail(file, is_write=_is_write_mode(mode))
    return _orig_io_open(file, mode, *args, **kwargs)


def _guarded_path_open(self, mode="r", *args, **kwargs):
    _enforce_path_jail(self, is_write=_is_write_mode(mode))
    return _orig_path_open(self, mode, *args, **kwargs)


def _guarded_path_unlink(self, *args, **kwargs):
    _enforce_path_jail(self, is_write=True)
    return _orig_path_unlink(self, *args, **kwargs)


def _guarded_path_rmdir(self, *args, **kwargs):
    _enforce_path_jail(self, is_write=True)
    return _orig_path_rmdir(self, *args, **kwargs)


def _guarded_path_iterdir(self):
    _enforce_path_jail(self, is_write=False)
    return _orig_path_iterdir(self)


def _guarded_path_glob(self, pattern, *args, **kwargs):
    _enforce_path_jail(self, is_write=False)
    return _orig_path_glob(self, pattern, *args, **kwargs)


def _guarded_path_rglob(self, pattern, *args, **kwargs):
    _enforce_path_jail(self, is_write=False)
    return _orig_path_rglob(self, pattern, *args, **kwargs)


builtins.open = _guarded_open
io.open = _guarded_io_open
pathlib.Path.open = _guarded_path_open
pathlib.Path.unlink = _guarded_path_unlink
pathlib.Path.rmdir = _guarded_path_rmdir
pathlib.Path.iterdir = _guarded_path_iterdir
pathlib.Path.glob = _guarded_path_glob
pathlib.Path.rglob = _guarded_path_rglob

# 3. 切换工作目录至独立沙盒目录并执行 user_script.py
os.chdir(WORK_DIR)
_user_source = _orig_open(USER_SCRIPT_PATH, "r", encoding="utf-8").read()
_compiled = compile(_user_source, str(USER_SCRIPT_PATH), "exec")
_exec_globals = {"__name__": "__main__", "__file__": str(USER_SCRIPT_PATH)}
try:
    exec(_compiled, _exec_globals)
except PermissionError as _pe:
    print(str(_pe), file=sys.stderr)
    sys.exit(126)
except Exception:
    traceback.print_exc()
    sys.exit(1)
'''


class SandboxResult(BaseModel):
    """沙盒单次执行的强类型结构化回执（大数组落盘，只把紧凑摘要交回 LLM）。"""

    run_id: str = Field(description="当次沙盒运行唯一 ID")
    work_dir: str = Field(description="当次隔离运行目录 runs/<run_id>")
    artifacts_dir: str = Field(description="标准产物目录 runs/<run_id>/artifacts")
    success: bool = Field(description="是否正常退出（exit_code == 0 且无安全拦截或超时）")
    blocked_by_security: bool = Field(default=False, description="是否被 AST 安检或 Path Jail 拦杀")
    timed_out: bool = Field(default=False, description="是否因超过时间上限被进程树强杀")
    exit_code: Optional[int] = Field(default=None, description="子进程退出码")
    wall_time_sec: float = Field(default=0.0, description="墙钟耗时（秒）")
    security_violations: list[str] = Field(default_factory=list, description="安全违规详情列表")
    stdout_tail: str = Field(default="", description="截断后的标准输出尾部日志")
    stderr_tail: str = Field(default="", description="截断后的标准错误尾部日志")
    artifacts_present: dict[str, bool] = Field(
        default_factory=dict,
        description="标准三件套（solution_artifact.npz / policy_eval.py / metrics.json）是否存在",
    )
    metrics: Optional[dict[str, Any]] = Field(
        default=None,
        description="自动从 artifacts/metrics.json 读取的紧凑量化指标摘要",
    )
    figure_files: list[str] = Field(
        default_factory=list,
        description="本次在 artifacts/ 中生成的图像文件路径列表（PNG/PDF）",
    )
    deliverable_code_files: list[str] = Field(
        default_factory=list,
        description="挂载外部项目目录时自动镜像到 <项目目录>/code/ 的可复现源码文件列表",
    )
    deliverable_result_files: list[str] = Field(
        default_factory=list,
        description="挂载外部项目目录时自动镜像到 <项目目录>/results/<run_id>/ 的数据与指标文件列表",
    )
    deliverable_figure_files: list[str] = Field(
        default_factory=list,
        description="挂载外部项目目录时自动镜像到 <项目目录>/figures/ 的图表文件列表",
    )


def _truncate_log(text: str, max_chars: int = 3500) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return "...[已截断前段日志]...\n" + cleaned[-max_chars:]


def _build_scrubbed_env(work_dir: Path, gpu_memory_fraction: float) -> dict[str, str]:
    """构造剥离所有 API 密钥的安全子进程环境变量字典。"""
    clean_env: dict[str, str] = {}
    for k, v in os.environ.items():
        upper_k = k.upper()
        if any(bad in upper_k for bad in _SENSITIVE_ENV_KEYWORDS):
            continue
        clean_env[k] = v

    mpl_cache = work_dir / ".mplcache"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    sandbox_tmp = work_dir / ".tmp"
    sandbox_tmp.mkdir(parents=True, exist_ok=True)
    clean_env["TEMP"] = str(sandbox_tmp)
    clean_env["TMP"] = str(sandbox_tmp)
    clean_env["MPLBACKEND"] = "Agg"
    clean_env["MPLCONFIGDIR"] = str(mpl_cache)
    clean_env["PYTHONIOENCODING"] = "utf-8"
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
    clean_env["DYNOPT_GPU_MEM_FRACTION"] = str(gpu_memory_fraction)
    return clean_env


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """跨平台强杀子进程及其派生进程树（Windows 使用 taskkill /F /T）。"""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        else:
            import signal

            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class SandboxBackend(ABC):
    """可插拔沙盒后端抽象接口（支持本地 CUDA 子进程后端与可选 Docker 后端）。"""

    @abstractmethod
    def execute(
        self,
        code: str,
        *,
        run_id: Optional[str] = None,
        timeout_seconds: float = 120.0,
        gpu_memory_fraction: float = 0.7,
    ) -> SandboxResult:
        """在受限隔离环境中执行科学计算代码并返回结构化回执。"""


class LocalCudaSandbox(SandboxBackend):
    """默认本地受限 CUDA 子进程沙盒（直通本机 MyPytorch RTX 5060 Ti 显卡）。"""

    def __init__(
        self,
        *,
        science_python: Path | str,
        runs_dir: Path | str,
        default_timeout_seconds: float = 120.0,
        default_gpu_memory_fraction: float = 0.7,
        follow_active_workspace: bool = False,
    ) -> None:
        self.science_python = Path(science_python)
        self.runs_dir = Path(runs_dir).resolve()
        self.default_timeout_seconds = default_timeout_seconds
        self.default_gpu_memory_fraction = default_gpu_memory_fraction
        self.follow_active_workspace = follow_active_workspace
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_settings(
        cls,
        settings: Optional[Settings] = None,
        *,
        runs_dir: Optional[Path | str] = None,
    ) -> LocalCudaSandbox:
        cfg = settings or get_settings()
        target_runs = Path(runs_dir) if runs_dir is not None else cfg.resolved_runs_dir
        python_exe = cfg.science_python if cfg.science_python.is_file() else Path(sys.executable)
        return cls(
            science_python=python_exe,
            runs_dir=target_runs,
            follow_active_workspace=(runs_dir is None),
        )

    def execute(
        self,
        code: str,
        *,
        run_id: Optional[str] = None,
        timeout_seconds: float | None = None,
        gpu_memory_fraction: float | None = None,
    ) -> SandboxResult:
        """按「AST 静态安检 -> 准备隔离目录 -> 启 CUDA 子进程 + Path Jail -> 回收产物」执行代码。"""
        safe_run_id = (run_id or f"run_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}").strip()
        # 防止调用方在 run_id 中注入路径穿越字符
        safe_run_id = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in safe_run_id)
        effective_runs_dir = self.runs_dir
        ext_ws: Optional[Path] = None
        if self.follow_active_workspace:
            from dynopt.tools.workspace import get_external_workspace_root

            ext_ws = get_external_workspace_root()
            if ext_ws is not None:
                effective_runs_dir = (ext_ws / ".dynopt_runs").resolve()
                effective_runs_dir.mkdir(parents=True, exist_ok=True)
        work_dir = (effective_runs_dir / safe_run_id).resolve()
        artifacts_dir = work_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        # 第 1 道防线：AST 静态安全白名单检查
        audit = audit_python_code(code)
        if not audit.safe:
            return SandboxResult(
                run_id=safe_run_id,
                work_dir=str(work_dir),
                artifacts_dir=str(artifacts_dir),
                success=False,
                blocked_by_security=True,
                security_violations=audit.violations,
                stderr_tail="\n".join(audit.violations),
                artifacts_present={name: False for name in STANDARD_ARTIFACT_FILES},
            )

        user_script_path = work_dir / "user_script.py"
        bootstrap_path = work_dir / "_sandbox_bootstrap.py"
        user_script_path.write_text(code, encoding="utf-8")
        bootstrap_path.write_text(_BOOTSTRAP_SCRIPT_TEMPLATE, encoding="utf-8")

        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self.default_timeout_seconds
        )
        effective_mem_frac = (
            gpu_memory_fraction
            if gpu_memory_fraction is not None
            else self.default_gpu_memory_fraction
        )
        env = _build_scrubbed_env(work_dir, effective_mem_frac)

        popen_kwargs: dict[str, Any] = {
            "cwd": str(work_dir),
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        t0 = time.perf_counter()
        timed_out = False
        stdout_raw = ""
        stderr_raw = ""
        exit_code: Optional[int] = None

        proc = subprocess.Popen(
            [str(self.science_python), "-B", str(bootstrap_path)],
            **popen_kwargs,
        )
        try:
            stdout_raw, stderr_raw = proc.communicate(timeout=effective_timeout)
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            _kill_process_tree(proc)
            try:
                out_after, err_after = proc.communicate(timeout=5)
            except Exception:
                out_after, err_after = "", ""
            stdout_raw = (exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")) + (out_after or "")
            stderr_raw = (exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")) + (err_after or "")
            stderr_raw = (
                f"[Timeout] 沙盒执行超过 {effective_timeout}s 上限，已强制终止整个进程树。\n"
                + stderr_raw
            )
            exit_code = -9

        wall_time = round(time.perf_counter() - t0, 3)

        # 检查是否触发了运行时 Path Jail 拦截
        path_jail_hit = ("[PathJail]" in stderr_raw) or (exit_code == 126)
        violations: list[str] = []
        if path_jail_hit:
            violations = [
                line.strip()
                for line in stderr_raw.splitlines()
                if "[PathJail]" in line
            ] or ["运行时 Path Jail 拦截了越权文件访问。"]

        # 盘点标准三件套产物与图像文件
        artifacts_present = {
            name: (artifacts_dir / name).is_file()
            for name in STANDARD_ARTIFACT_FILES
        }
        metrics_data: Optional[dict[str, Any]] = None
        metrics_file = artifacts_dir / "metrics.json"
        if metrics_file.is_file():
            try:
                metrics_data = json.loads(metrics_file.read_text(encoding="utf-8"))
            except Exception:
                metrics_data = None

        figure_files = sorted(
            str(p)
            for p in artifacts_dir.glob("*")
            if p.is_file() and p.suffix.lower() in {".png", ".pdf", ".svg"}
        )

        succeeded = exit_code == 0 and not timed_out and not path_jail_hit
        deliverable_code_files: list[str] = []
        deliverable_result_files: list[str] = []
        deliverable_figure_files: list[str] = []

        # 挂载外部项目工作区且运行成功时，将论文对应的源码、数值产物与图表自动同步到可见交付目录（code/、results/、figures/）
        if ext_ws is not None and succeeded:
            ws_code_dir = (ext_ws / "code").resolve()
            ws_code_dir.mkdir(parents=True, exist_ok=True)
            dst_solver = (ws_code_dir / f"solver_{safe_run_id}.py").resolve()
            shutil.copy2(user_script_path, dst_solver)
            deliverable_code_files.append(str(dst_solver))

            policy_file = artifacts_dir / "policy_eval.py"
            if policy_file.is_file():
                dst_policy = (ws_code_dir / f"policy_eval_{safe_run_id}.py").resolve()
                shutil.copy2(policy_file, dst_policy)
                deliverable_code_files.append(str(dst_policy))

            data_candidates = sorted(
                p
                for p in artifacts_dir.rglob("*")
                if p.is_file()
                and p.suffix.lower() in {".npz", ".json", ".csv", ".mat", ".txt", ".md"}
                and not p.name.startswith(".")
            )
            if data_candidates:
                ws_res_dir = (ext_ws / "results" / safe_run_id).resolve()
                ws_res_dir.mkdir(parents=True, exist_ok=True)
                for p in data_candidates:
                    dst_data = (ws_res_dir / p.name).resolve()
                    shutil.copy2(p, dst_data)
                    deliverable_result_files.append(str(dst_data))

            if figure_files:
                ws_fig_dir = (ext_ws / "figures").resolve()
                ws_fig_dir.mkdir(parents=True, exist_ok=True)
                mirrored_figs: list[str] = []
                for fpath in figure_files:
                    src_f = Path(fpath)
                    dst_f = (ws_fig_dir / src_f.name).resolve()
                    shutil.copy2(src_f, dst_f)
                    mirrored_figs.append(str(dst_f))
                deliverable_figure_files = mirrored_figs
                figure_files = mirrored_figs

        return SandboxResult(
            run_id=safe_run_id,
            work_dir=str(work_dir),
            artifacts_dir=str(artifacts_dir),
            success=succeeded,
            blocked_by_security=path_jail_hit,
            timed_out=timed_out,
            exit_code=exit_code,
            wall_time_sec=wall_time,
            security_violations=violations,
            stdout_tail=_truncate_log(stdout_raw),
            stderr_tail=_truncate_log(stderr_raw),
            artifacts_present=artifacts_present,
            metrics=metrics_data,
            figure_files=figure_files,
            deliverable_code_files=deliverable_code_files,
            deliverable_result_files=deliverable_result_files,
            deliverable_figure_files=deliverable_figure_files,
        )


class DockerSandboxBackend(SandboxBackend):
    """可选 Docker GPU 沙盒后端占位（面向未来多租户服务器部署，默认无需安装 Docker）。"""

    def __init__(self, image: str = "pytorch/pytorch:latest") -> None:
        self.image = image

    def execute(
        self,
        code: str,
        *,
        run_id: Optional[str] = None,
        timeout_seconds: float = 120.0,
        gpu_memory_fraction: float = 0.7,
    ) -> SandboxResult:
        raise NotImplementedError(
            "DockerSandboxBackend 为可选服务器部署扩展接口；"
            "当前 Windows 本机请使用默认 LocalCudaSandbox 直通 RTX 5060 Ti 显卡。"
        )
