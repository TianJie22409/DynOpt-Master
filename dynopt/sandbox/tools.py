"""CUDA 沙盒与白盒代码模板的 `@function_tool(strict_mode=False)` Agent 工具封装。

严格遵守 MiniMax 兼容铁律与大数组不进上下文铁律：
    - 所有工具均设 `strict_mode=False`，工具名为纯英文 ASCII；
    - `run_in_cuda_sandbox` 仅返回紧凑 JSON 回执与 `metrics.json` 摘要，大数组落盘在 `runs/<run_id>/artifacts/`；
    - 支持通过 `set_default_sandbox()` 注入 `tmp_path` 隔离沙盒，确保单测绝不污染真实 `runs/` 目录。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Optional

from agents import function_tool

from dynopt.config import get_settings
from dynopt.sandbox.runner import LocalCudaSandbox, SandboxBackend

_ACTIVE_SANDBOX: Optional[SandboxBackend] = None
_ACTIVE_TEMPLATES_DIR: Optional[Path] = None


def set_default_sandbox(
    sandbox: Optional[SandboxBackend],
    *,
    templates_dir: Optional[Path | str] = None,
) -> None:
    """设置或重置工具层默认沙盒与模板目录（供单元测试隔离）。"""
    global _ACTIVE_SANDBOX, _ACTIVE_TEMPLATES_DIR
    _ACTIVE_SANDBOX = sandbox
    _ACTIVE_TEMPLATES_DIR = Path(templates_dir).resolve() if templates_dir is not None else None


def get_default_sandbox() -> SandboxBackend:
    """获取当前生效的沙盒后端（默认指向本机 MyPytorch LocalCudaSandbox）。"""
    global _ACTIVE_SANDBOX
    if _ACTIVE_SANDBOX is None:
        _ACTIVE_SANDBOX = LocalCudaSandbox.from_settings()
    return _ACTIVE_SANDBOX


def get_templates_dir() -> Path:
    """获取极简白盒模板库目录（默认 `<project_root>/templates`）。"""
    if _ACTIVE_TEMPLATES_DIR is not None:
        return _ACTIVE_TEMPLATES_DIR
    return (get_settings().project_root / "templates").resolve()


def _extract_module_summary(py_file: Path) -> str:
    """提取模板文件顶层 docstring 的首行摘要，供渐进式披露列出模板清单。"""
    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        doc = ast.get_docstring(tree) or ""
        return doc.splitlines()[0].strip() if doc else py_file.stem
    except Exception:
        return py_file.stem


@function_tool(strict_mode=False)
def list_solver_templates() -> str:
    """列出 templates/ 目录下全部可用的极简白盒科学计算与绘图模板清单。

    Returns:
        包含模板文件名、行数与适用场景摘要的 JSON 字符串。
    """
    tpl_dir = get_templates_dir()
    if not tpl_dir.is_dir():
        return json.dumps({"templates": [], "message": f"模板目录不存在: {tpl_dir}"}, ensure_ascii=False)

    items = []
    for f in sorted(tpl_dir.glob("tpl_*.py")):
        lines = f.read_text(encoding="utf-8").splitlines()
        items.append(
            {
                "template_name": f.name,
                "line_count": len(lines),
                "summary": _extract_module_summary(f),
            }
        )
    return json.dumps({"templates": items}, ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def read_solver_template(template_name: str) -> str:
    """读取指定白盒模板的完整源码（明确标出 `# [AGENT_EDIT_ZONE]` 填空区）。

    Args:
        template_name: 模板文件名（如 `tpl_lqr_riccati.py` 或 `tpl_pinn_hjb_hji.py`）。

    Returns:
        模板源码文本；若文件名不合法或不存在则返回 JSON 错误说明。
    """
    clean_name = Path(template_name).name
    if clean_name != template_name or not clean_name.startswith("tpl_") or not clean_name.endswith(".py"):
        return json.dumps(
            {
                "status": "error",
                "message": f"非法模板名 `{template_name}`，仅允许读取 `tpl_*.py` 白盒模板。",
            },
            ensure_ascii=False,
        )

    target = (get_templates_dir() / clean_name).resolve()
    if not target.is_file():
        return json.dumps(
            {"status": "error", "message": f"模板 `{clean_name}` 不存在。"},
            ensure_ascii=False,
        )
    return target.read_text(encoding="utf-8")


@function_tool(strict_mode=False)
def run_in_cuda_sandbox(
    code: str,
    run_id: Optional[str] = None,
    timeout_seconds: float = 90.0,
) -> str:
    """将科学计算或绘图 Python 代码提交到受限 CUDA 沙盒执行（AST 安检 + Path Jail + 超时强杀）。

    使用铁律：
        1. 优先先调用 `read_solver_template` 读取对应白盒模板，仅修改 `# [AGENT_EDIT_ZONE]`；
        2. 禁止导入 `os`/`subprocess`/`socket` 等非白名单库，禁止访问沙盒外文件；
        3. 所有产物自动保存至 `runs/<run_id>/artifacts/`，本工具只返回精简 JSON 指标与日志尾部。

    Args:
        code: 待在 CUDA 沙盒中运行的完整 Python 代码。
        run_id: 可选任务运行编号（如 `lqr_demo_01`），留空自动生成唯一 ID。
        timeout_seconds: 最大允许运行秒数（上限 300 秒，默认 90 秒）。

    Returns:
        包含 success、blocked_by_security、timed_out、artifacts_present、metrics 与日志尾部的 JSON 字符串。
    """
    safe_timeout = max(2.0, min(300.0, float(timeout_seconds)))
    sandbox = get_default_sandbox()
    result = sandbox.execute(code, run_id=run_id, timeout_seconds=safe_timeout)
    return json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2)
