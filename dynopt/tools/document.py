"""多格式文档与表格读取工具（P3：PDF / Word .docx / Excel .xlsx / CSV / LaTeX / Markdown）。

安全边界：
    - 默认支持读取当前激活项目工作区、`data/papers/`、`runs/` 以及本机跨工作目录的非敏感文档
      （由 `ALLOW_GLOBAL_LOCAL_READ` 与 `LOCAL_READ_ALLOWED_DIRS` 控制）；
    - 严格拦截 `.env`、私钥、数据库、UNC 网络共享路径与系统敏感凭据目录；
    - `.xlsx` 内置纯标准库 zipfile+XML 兜底读取器，即使未安装 openpyxl 也能稳定读取表格。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agents import function_tool

from dynopt.hitl import make_sdk_needs_approval_hook
from dynopt.tools.local_files import (
    _read_xlsx_stdlib,
    read_local_file_content,
    resolve_local_readable_path,
)


def _resolve_readable_doc(path_str: str) -> Path:
    return resolve_local_readable_path(path_str, allow_dir=False)


def extract_document_content(
    file_path: str,
    *,
    start_page: int = 1,
    end_page: int = 10,
    max_chars: int = 12000,
) -> dict[str, Any]:
    """读取 PDF / Word(.docx) / PowerPoint(.pptx) / Excel(.xlsx) / CSV / 文本文件内容并返回结构化摘要（支持本机跨目录只读）。"""
    target = _resolve_readable_doc(file_path)
    ext = target.suffix.lower()
    if ext in (".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".tsv"):
        return read_local_file_content(
            str(target),
            start_page=start_page,
            end_page=end_page,
            max_chars=max_chars,
        )
    limit = max(500, min(40000, int(max_chars)))
    sample = target.read_bytes()[:2048]
    if b"\x00" in sample:
        raise ValueError(
            f"`{target.name}` 为非文本二进制文件，暂不支持直接文本读取（支持 PDF、Word .docx、PowerPoint .pptx、Excel .xlsx、CSV/TSV 及常见文本/代码文件）。"
        )
    text = target.read_text(encoding="utf-8", errors="replace")
    return {
        "status": "ok",
        "file_path": str(target),
        "file_name": target.name,
        "format": ext.lstrip(".") or "text",
        "total_chars": len(text),
        "truncated": len(text) > limit,
        "content": text[:limit],
    }


@function_tool(
    strict_mode=False,
    needs_approval=make_sdk_needs_approval_hook("read_document_file"),
)
def read_document_file(
    file_path: str,
    start_page: int = 1,
    end_page: int = 10,
    max_chars: int = 12000,
) -> str:
    """读取当前项目工作区、文献库或本机任意目录中的 PDF、Word(.docx)、Excel(.xlsx)、CSV、LaTeX 或 Markdown 文档内容。

    特别适合读取在写论文初稿 PDF、审稿意见 Word/PDF、实验统计 CSV/Excel 表格、补充材料与长篇论文指定页码。

    Args:
        file_path: 本机绝对路径（如 `D:\\Papers\\manuscript\\draft.pdf`）或相对当前工作区/`data/papers/` 的路径。
        start_page: PDF 起始页码（1-based，默认 1）。
        end_page: PDF 结束页码（含，默认 10）。
        max_chars: 最大返回字符数（默认 12000）。
    """
    try:
        data = extract_document_content(
            file_path,
            start_page=start_page,
            end_page=end_page,
            max_chars=max_chars,
        )
    except Exception as exc:
        data = {"status": "error", "file_path": file_path, "message": f"{type(exc).__name__}: {exc}"}
    return json.dumps(data, ensure_ascii=False, indent=2)
