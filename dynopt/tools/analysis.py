"""轻量受控 Python 科研计算与工作区数据分析工具（P2）。

与重型 `run_in_cuda_sandbox`（要求白盒模板与三件套产物）形成互补：
    - 专为日常轻计算设计：矩阵特征值/条件数/Lyapunov 检验、解析与数值微积分、
      读取工作区 `.csv`/`.json`/`.npz` 计算统计指标、t 检验或快速生成对比图；
    - 严格继承 AST 白名单、环境变量脱敏与超时进程树强杀；
    - 注入 `WORKSPACE_DIR`（仅允许只读，屏蔽 `.env`/`.git`）与 `OUT_DIR`（唯一可写产物目录）；
    - 若脚本生成了 `.png` 图件，自动登记到 `RunState.figure_paths`，Web 聊天流直接内嵌预览。
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from agents import RunContextWrapper, function_tool

from dynopt.config import get_settings
from dynopt.context import RunState
from dynopt.hitl import make_sdk_needs_approval_hook
from dynopt.sandbox.runner import _build_scrubbed_env, _kill_process_tree
from dynopt.tools.workspace import get_active_workspace_root, get_external_workspace_root

_ALLOWED_ANALYSIS_MODULES = {
    "math",
    "cmath",
    "statistics",
    "random",
    "json",
    "csv",
    "re",
    "collections",
    "itertools",
    "functools",
    "decimal",
    "fractions",
    "pathlib",
    "numpy",
    "scipy",
    "sympy",
    "pandas",
    "matplotlib",
    "mpl_toolkits",
    "seaborn",
    "torch",
    "figure_safety",
    "audit_panel_alignment",
    "plot_templates",
}

_FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "input", "breakpoint"}
_FORBIDDEN_ATTRS = {"__subclasses__", "__globals__", "__builtins__", "__code__", "__class__"}


def _check_analysis_ast(code: str) -> list[str]:
    violations: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"Python 语法错误（第 {exc.lineno} 行）：{exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in _ALLOWED_ANALYSIS_MODULES:
                    violations.append(f"禁止导入非白名单模块：{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in _ALLOWED_ANALYSIS_MODULES:
                violations.append(f"禁止从非白名单模块导入：{node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                violations.append(f"禁止调用高危内置函数：{node.func.id}")
        elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_ATTRS:
            violations.append(f"禁止反射访问危险属性：{node.attr}")
    return violations


_RESULT_DATA_EXTS = {".json", ".csv", ".npz", ".mat", ".txt", ".md", ".tex"}
_FIGURE_EXTS = {".png", ".pdf", ".svg"}


def _sanitize_script_filename(raw_name: Optional[str], fallback: str) -> str:
    """将用户/智能体提供的脚本名规整为安全的 `.py` 文件名（无路径穿越字符）。"""
    base = Path((raw_name or "").strip()).name
    if base.lower().endswith(".py"):
        base = base[:-3]
    clean = re.sub(r"[^0-9A-Za-z_\-]", "_", base).strip("_")
    if not clean:
        clean = fallback
    return f"{clean}.py"


def _make_standalone_analysis_code(code: str) -> str:
    """若分析脚本直接引用了沙盒预注入的 WORKSPACE_DIR/OUT_DIR，在镜像至项目 code/ 时补齐轻量独立运行头，
    确保用户可直接执行 `python code/<script>.py` 复现，而无需依赖内部运行包装器。"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    loaded_names: set[str] = set()
    assigned_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                loaded_names.add(node.id)
            elif isinstance(node.ctx, ast.Store):
                assigned_names.add(node.id)

    need_ws = "WORKSPACE_DIR" in loaded_names and "WORKSPACE_DIR" not in assigned_names
    need_out = "OUT_DIR" in loaded_names and "OUT_DIR" not in assigned_names
    if not (need_ws or need_out):
        return code

    # 找到模块文档字符串及所有 `from __future__ import ...` 之后的第一个安全插入行（1-indexed）
    insert_after_line = 0
    for idx, stmt in enumerate(tree.body):
        if idx == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            insert_after_line = max(insert_after_line, int(getattr(stmt, "end_lineno", stmt.lineno)))
        elif isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            insert_after_line = max(insert_after_line, int(getattr(stmt, "end_lineno", stmt.lineno)))
        else:
            break

    shim_lines = [
        "# Auto-added standalone path setup (safe to run directly from project directory)",
        "from pathlib import Path as _DynOptPath",
        "if 'WORKSPACE_DIR' not in globals():",
        "    WORKSPACE_DIR = _DynOptPath(__file__).resolve().parent.parent",
        "if 'OUT_DIR' not in globals():",
        "    OUT_DIR = WORKSPACE_DIR / 'results'",
        "    OUT_DIR.mkdir(parents=True, exist_ok=True)",
        "",
    ]
    lines = code.splitlines()
    new_code = "\n".join(lines[:insert_after_line] + shim_lines + lines[insert_after_line:])
    if code.endswith("\n") and not new_code.endswith("\n"):
        new_code += "\n"
    try:
        ast.parse(new_code)
        return new_code
    except SyntaxError:
        return code


def execute_python_analysis(
    code: str,
    *,
    timeout_seconds: float = 30.0,
    workspace_root: Optional[Path] = None,
    runs_dir: Optional[Path] = None,
    save_script_name: Optional[str] = None,
) -> dict[str, Any]:
    """在受限 AST + 只读工作区 Path-Jail 沙盒中执行轻量 Python 计算与数据分析脚本。"""
    violations = _check_analysis_ast(code)
    if violations:
        return {"status": "blocked", "violations": violations, "message": "AST 安全审查拦截：" + "；".join(violations)}

    cfg = get_settings()
    ws_root = (workspace_root or get_active_workspace_root()).resolve()
    ext_ws = get_external_workspace_root() if workspace_root is None else None
    if runs_dir is not None:
        base_runs = runs_dir.resolve()
    elif ext_ws is not None:
        base_runs = (ext_ws / ".dynopt_runs").resolve()
    else:
        base_runs = cfg.resolved_runs_dir.resolve()
    run_id = f"analysis_{uuid.uuid4().hex[:8]}"
    out_dir = (base_runs / run_id / "figures").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = out_dir.parent / "analysis_script.py"
    runner_path = out_dir.parent / "_run_analysis.py"

    script_path.write_text(code, encoding="utf-8")

    # 轻量运行时 Path-Jail：允许只读 WORKSPACE_DIR 与内置 nature_figure/scripts，仅允许写入隔离 RUN_DIR
    run_dir = out_dir.parent.resolve()
    nf_scripts_dir = (cfg.project_root / "templates" / "figures" / "nature_figure" / "scripts").resolve()
    wrapper_code = f"""
import builtins, io, os, site, sys
from pathlib import Path

WORKSPACE_DIR = Path({str(ws_root)!r}).resolve()
RUN_DIR = Path({str(run_dir)!r}).resolve()
OUT_DIR = Path({str(out_dir)!r}).resolve()
NATURE_FIGURE_SCRIPTS_DIR = Path({str(nf_scripts_dir)!r}).resolve()
if NATURE_FIGURE_SCRIPTS_DIR.is_dir() and str(NATURE_FIGURE_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(NATURE_FIGURE_SCRIPTS_DIR))
_orig_open = builtins.open
_orig_io_open = io.open
_SENSITIVE = {{'.env', '.env.local', '.env.production', 'id_rsa', 'id_ed25519'}}

_TRUSTED_READ_ROOTS = [
    RUN_DIR,
    WORKSPACE_DIR,
    NATURE_FIGURE_SCRIPTS_DIR,
    Path(sys.prefix).resolve(),
    Path(sys.base_prefix).resolve(),
]
for _sp in (site.getsitepackages() if hasattr(site, 'getsitepackages') else []):
    _TRUSTED_READ_ROOTS.append(Path(_sp).resolve())
if hasattr(site, 'getusersitepackages'):
    _TRUSTED_READ_ROOTS.append(Path(site.getusersitepackages()).resolve())

def _is_within(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root)
        return True
    except ValueError:
        return False

def _guarded_open(file, mode='r', *args, **kwargs):
    if isinstance(file, (str, os.PathLike)):
        p = Path(file)
        is_write = any(m in str(mode) for m in ('w', 'a', 'x', '+'))
        if not p.is_absolute():
            if is_write:
                p = (OUT_DIR / p).resolve()
            elif (OUT_DIR / p).exists():
                p = (OUT_DIR / p).resolve()
            else:
                p = (WORKSPACE_DIR / p).resolve()
        else:
            p = p.resolve()
        name_l = p.name.lower()
        if name_l in _SENSITIVE or (name_l.startswith('.env.') and name_l != '.env.example') or '.git' in [x.lower() for x in p.parts]:
            raise PermissionError(f'Blocked sensitive path: {{p.name}}')
        if is_write:
            if not _is_within(p, RUN_DIR):
                raise PermissionError(f'Write outside RUN_DIR blocked: {{p}}')
        else:
            if not (any(_is_within(p, r) for r in _TRUSTED_READ_ROOTS) or 'matplotlib' in str(p).lower() or 'fonts' in str(p).lower()):
                raise PermissionError(f'Read outside workspace blocked: {{p}}')
        file = str(p)
    return _orig_open(file, mode, *args, **kwargs)

builtins.open = _guarded_open
io.open = _guarded_open

import matplotlib
matplotlib.use('Agg')
# 默认预置 Nature-Figure 出版级基础风格（脚本可按需微调，确保任何数据图默认具备可编辑矢量与简洁 Nature 视觉）
matplotlib.rcParams.update({{
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'Microsoft YaHei', 'sans-serif'],
    'axes.unicode_minus': False,
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'legend.frameon': False,
}})
os.chdir(str(OUT_DIR))
ns = {{'__name__': '__main__', 'WORKSPACE_DIR': WORKSPACE_DIR, 'OUT_DIR': OUT_DIR}}
exec(compile(Path({str(script_path)!r}).read_text(encoding='utf-8'), 'analysis_script.py', 'exec'), ns)
"""
    runner_path.write_text(wrapper_code, encoding="utf-8")

    safe_timeout = max(2.0, min(90.0, float(timeout_seconds)))
    env = _build_scrubbed_env(out_dir.parent, gpu_memory_fraction=0.7)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(cfg.science_python), "-B", str(runner_path)],
        cwd=str(out_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=safe_timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_tree(proc)
        stdout, stderr = proc.communicate(timeout=5)
    elapsed = round(time.perf_counter() - t0, 3)

    raw_pngs = sorted(p.resolve() for p in out_dir.glob("*.png"))
    raw_pdfs = sorted(p.resolve() for p in out_dir.glob("*.pdf"))
    raw_svgs = sorted(p.resolve() for p in out_dir.glob("*.svg"))
    raw_results = sorted(
        p.resolve()
        for p in out_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in _RESULT_DATA_EXTS
        and not p.name.startswith(".")
    )
    figs = [str(p) for p in raw_pngs]
    vector_figs = [str(p) for p in raw_pdfs + raw_svgs]
    result_files = [str(p) for p in raw_results]
    saved_script_path: Optional[str] = None

    succeeded = (not timed_out) and (proc.returncode == 0)
    if ext_ws is not None and runs_dir is None:
        if raw_pngs or raw_pdfs or raw_svgs:
            ws_fig_dir = (ext_ws / "figures").resolve()
            ws_fig_dir.mkdir(parents=True, exist_ok=True)
            mirrored_pngs: list[str] = []
            mirrored_vectors: list[str] = []
            for p in raw_pngs:
                dst = ws_fig_dir / p.name
                shutil.copy2(p, dst)
                mirrored_pngs.append(str(dst.resolve()))
            for p in raw_pdfs + raw_svgs:
                dst = ws_fig_dir / p.name
                shutil.copy2(p, dst)
                mirrored_vectors.append(str(dst.resolve()))
            figs = mirrored_pngs
            vector_figs = mirrored_vectors

        if raw_results:
            ws_res_dir = (ext_ws / "results").resolve()
            ws_res_dir.mkdir(parents=True, exist_ok=True)
            mirrored_results: list[str] = []
            for p in raw_results:
                dst = ws_res_dir / p.name
                shutil.copy2(p, dst)
                mirrored_results.append(str(dst.resolve()))
            result_files = mirrored_results

        if succeeded:
            ws_code_dir = (ext_ws / "code").resolve()
            ws_code_dir.mkdir(parents=True, exist_ok=True)
            script_fname = _sanitize_script_filename(save_script_name, run_id)
            dst_script = (ws_code_dir / script_fname).resolve()
            dst_script.write_text(_make_standalone_analysis_code(code), encoding="utf-8")
            saved_script_path = str(dst_script)

    return {
        "status": "timeout" if timed_out else ("ok" if proc.returncode == 0 else "error"),
        "run_id": run_id,
        "wall_time_sec": elapsed,
        "returncode": proc.returncode,
        "stdout": (stdout or "")[-6000:],
        "stderr": (stderr or "")[-2500:],
        "figure_files": figs,
        "vector_figure_files": vector_figs,
        "result_files": result_files,
        "saved_script_path": saved_script_path,
        "out_dir": str(out_dir),
    }


@function_tool(
    strict_mode=False,
    needs_approval=make_sdk_needs_approval_hook("run_python_analysis"),
)
def run_python_analysis(
    ctx: RunContextWrapper[RunState],
    code: str,
    timeout_seconds: float = 30.0,
    save_script_name: Optional[str] = None,
) -> str:
    """运行轻量受控 Python 脚本完成科学数值计算、矩阵分析、工作区 CSV/JSON 统计或快速画图。

    脚本中可直接使用预注入变量 `WORKSPACE_DIR`（只读当前项目工作区数据文件）与 `OUT_DIR`（保存 `.png`/`.pdf` 图表与 `.json`/`.csv`/`.npz` 数据文件）。
    挂载外部项目工作区时，运行成功后会自动将可独立运行的脚本镜像到 `<项目目录>/code/<save_script_name>.py`、数据文件镜像到 `<项目目录>/results/`、图表镜像到 `<项目目录>/figures/`。
    支持 numpy / scipy / sympy / pandas / matplotlib / torch，禁止网络与系统命令。

    Args:
        code: 待执行的轻量 Python 分析代码。
        timeout_seconds: 超时上限（秒，默认 30，最高 90）。
        save_script_name: 可选语义化保存文件名（如 `solve_qvi_equilibrium.py` 或 `plot_paper_figures`），运行成功后自动落盘到当前项目 `code/` 目录。
    """
    result = execute_python_analysis(
        code,
        timeout_seconds=timeout_seconds,
        save_script_name=save_script_name,
    )
    state = getattr(ctx, "context", None)
    if state is not None and result.get("figure_files"):
        state.figure_paths = list(dict.fromkeys(list(state.figure_paths) + list(result["figure_files"])))
    return json.dumps(result, ensure_ascii=False, indent=2)
