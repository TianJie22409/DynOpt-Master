"""受 Path-Jail、文件级并发锁、原子写盘与分级 HITL 保护的项目工作区读写、大纲解析、代码检索与终端命令工具。

架构与稳定性铁律：
    - 核心内核 `dynopt/` 绝不导入 `app/`；
    - 通过协程级 `contextvars.ContextVar` 绑定当前激活的项目工作区目录；
    - 严禁读取或写入 `.env` 等敏感密钥文件，严禁越权跳出当前工作区根目录；
    - 文件级并发互斥锁（`_get_file_lock`）+ 同目录临时文件原子替换（`os.replace`）：
      彻底杜绝多工具并发编辑同一文件时的写覆盖丢改与半截 UTF-8 字节损坏；
    - 增强编辑模式：`replace` / `batch_replace` / `replace_lines` / `create` / `overwrite` / `append` / `delete`，
      自动兼容 CRLF/LF、保留原换行符、失配时返回最近候选行号；
    - Windows 终端加固：自动直通多行 `python -c`（绕开 `cmd.exe` 换行截断）、智能 UTF-8/GB18030 解码杜绝中文乱码。
"""

from __future__ import annotations

import ast
import contextvars
import difflib
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

from agents import FunctionTool, function_tool

from dynopt.config import get_settings
from dynopt.hitl import HitlPolicy, make_sdk_needs_approval_hook
from dynopt.sandbox.runner import _SENSITIVE_ENV_KEYWORDS, _kill_process_tree

_ACTIVE_WORKSPACE_ROOT: contextvars.ContextVar[Optional[Path]] = contextvars.ContextVar(
    "_ACTIVE_WORKSPACE_ROOT", default=None
)

# 每个规范化文件路径对应一把可重入互斥锁，彻底杜绝并发 edit_workspace_file 相互覆写或写烂 UTF-8 字节
_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[str, threading.RLock] = {}


def _get_file_lock(path: Path) -> threading.RLock:
    key = str(path.resolve()).lower()
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _FILE_LOCKS[key] = lock
        return lock


_SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
}

_SENSITIVE_FILE_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}

_DANGEROUS_CMD_PATTERNS = [
    re.compile(r"\brm\s+-[a-z]*r[a-z]*f", re.IGNORECASE),
    re.compile(r"\bdel\s+/[sqf]", re.IGNORECASE),
    re.compile(r"\brd\s+/s\s+/q", re.IGNORECASE),
    re.compile(r"\brmdir\s+/s\s+/q", re.IGNORECASE),
    re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\bshutdown\b|\breboot\b|\bmkfs\b|\bdd\s+if=", re.IGNORECASE),
    re.compile(r"\bRemove-Item\b.*-Recurse.*-Force", re.IGNORECASE),
]


def set_active_workspace_root(root: Optional[Path | str]) -> contextvars.Token[Optional[Path]]:
    """绑定当前协程上下文的项目工作区根目录。"""
    resolved = Path(root).expanduser().resolve() if root is not None else None
    return _ACTIVE_WORKSPACE_ROOT.set(resolved)


def reset_active_workspace_root(token: contextvars.Token[Optional[Path]]) -> None:
    _ACTIVE_WORKSPACE_ROOT.reset(token)


def get_active_workspace_root() -> Path:
    """获取当前生效的工作区根目录（未显式绑定时回退项目根目录）。"""
    cur = _ACTIVE_WORKSPACE_ROOT.get()
    if cur is not None and cur.is_dir():
        return cur
    return get_settings().project_root.resolve()


def get_external_workspace_root() -> Optional[Path]:
    """若当前协程显式绑定了一个非 DynOpt-Master 自身源码目录的外部项目工作区，返回其根目录；否则返回 None。

    供论文、出图、框架图与沙盒分析工具自动感知用户挂载的外部项目目录，把科研产物直接落盘到用户项目内，
    同时保证未挂载外部目录或默认工作在 DynOpt-Master 仓库本身时 100% 沿用 `runs/` 与 `data/`。
    """
    cur = _ACTIVE_WORKSPACE_ROOT.get()
    if cur is None or not cur.is_dir():
        return None
    resolved_cur = cur.resolve()
    own_root = get_settings().project_root.resolve()
    if str(resolved_cur).lower() == str(own_root).lower():
        return None
    return resolved_cur


def _resolve_workspace_path(
    rel_path: str,
    *,
    allow_root: bool = False,
    file_path_alias: str = "",
) -> tuple[Path, Path]:
    """严格 Path-Jail 校验：确保目标位于当前工作区内部且不触碰敏感密钥文件。

    同时容错 `file_path` 别名参数与指向工作区内部的绝对路径，避免模型混用参数名或传全路径时误报错。
    """
    root = get_active_workspace_root()
    raw_in = (rel_path or "").strip() or (file_path_alias or "").strip()
    if len(raw_in) >= 2 and raw_in[0] == raw_in[-1] and raw_in[0] in ('"', "'"):
        raw_in = raw_in[1:-1].strip()
    if not raw_in or raw_in in (".", "./", ".\\"):
        if allow_root:
            return root, root
        raise ValueError("必须提供相对于工作区根目录的文件路径（rel_path）。")

    cand_path = Path(raw_in)
    if cand_path.is_absolute():
        target = cand_path.expanduser().resolve()
    else:
        target = (root / raw_in.replace("\\", "/")).resolve()

    try:
        rel = target.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Path-Jail 拦截：路径 `{raw_in}` 越出当前工作区 `{root}`。") from exc

    parts_lower = {p.lower() for p in rel.parts}
    if ".git" in parts_lower:
        raise PermissionError("安全拦截：禁止直接读写 `.git` 内部元数据目录。")
    if target.name.lower() in _SENSITIVE_FILE_NAMES or target.name.lower().startswith(".env."):
        if target.name.lower() != ".env.example":
            raise PermissionError(f"安全拦截：禁止读写敏感凭证文件 `{target.name}`。")
    return root, target


def _is_binary_file(path: Path) -> bool:
    try:
        sample = path.read_bytes()[:4096]
        return b"\x00" in sample
    except Exception:
        return True


def _read_text_with_meta(path: Path) -> tuple[str, str, str, Optional[str]]:
    """健壮读取文本文件：自动识别 UTF-8 / UTF-8-SIG / GB18030，保留原换行符并在字节受损时优雅降级告警。

    Returns:
        (normalized_lf_text, encoding_name, original_newline, warning_or_none)
    """
    raw = path.read_bytes()
    encoding_used = "utf-8"
    warning: Optional[str] = None
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            decoded = raw.decode("utf-8-sig")
            encoding_used = "utf-8-sig"
        except UnicodeDecodeError:
            decoded = raw.decode("utf-8-sig", errors="replace")
            encoding_used = "utf-8-sig"
            warning = "检测到文件含受损 UTF-8 字节，已采用容错解码并在下次保存时自动修复为标准 UTF-8。"
    else:
        try:
            decoded = raw.decode("utf-8")
            encoding_used = "utf-8"
        except UnicodeDecodeError as exc:
            # 区分真正的 GBK/GB18030 中文文件与尾部被写坏的 UTF-8 文件
            if exc.start >= max(0, len(raw) - 16):
                decoded = raw.decode("utf-8", errors="replace")
                encoding_used = "utf-8"
                warning = (
                    f"检测到文件末尾字节偏移 {exc.start} 处存在损坏的 UTF-8 字节（{exc.reason}），"
                    "已安全容错读取，保存后将自动修复为干净的 UTF-8。"
                )
            else:
                try:
                    decoded = raw.decode("gb18030")
                    encoding_used = "gb18030"
                except UnicodeDecodeError:
                    decoded = raw.decode("utf-8", errors="replace")
                    encoding_used = "utf-8"
                    warning = (
                        f"检测到字节偏移 {exc.start} 处存在非标准编码字节，已采用 UTF-8 容错解码。"
                    )

    crlf_count = decoded.count("\r\n")
    lf_only_count = decoded.count("\n") - crlf_count
    orig_newline = "\r\n" if crlf_count > lf_only_count else "\n"
    normalized = decoded.replace("\r\n", "\n").replace("\r", "\n")
    return normalized, encoding_used, orig_newline, warning


def _atomic_write_text(
    target: Path,
    normalized_lf_text: str,
    *,
    newline: str = "\n",
    encoding: str = "utf-8",
) -> int:
    """使用同目录临时文件 + flush/fsync + 原子 `os.replace` 落盘，彻底消除并发写损坏或半截文件。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    clean_lf = normalized_lf_text.replace("\r\n", "\n").replace("\r", "\n")
    out_text = clean_lf.replace("\n", newline) if newline != "\n" else clean_lf
    out_bytes = out_text.encode(encoding)

    tmp_path = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp_path.open("wb") as fh:
            fh.write(out_bytes)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        last_err: Optional[OSError] = None
        for attempt in range(4):
            try:
                os.replace(tmp_path, target)
                last_err = None
                break
            except OSError as exc:
                last_err = exc
                time.sleep(0.025 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return len(out_bytes)


def _find_closest_lines(full_text: str, target_text: str, limit: int = 5) -> list[dict[str, Any]]:
    """当 target_text 精确匹配失败时，定位最相似的候选行及行号，帮模型一次纠偏（如半角/全角括号差异）。"""
    lines = full_text.splitlines()
    first_probe = next((ln.strip() for ln in target_text.splitlines() if ln.strip()), "")
    if not first_probe or not lines:
        return []
    probe_low = first_probe.lower()
    scored: list[tuple[float, int, str]] = []
    for idx, line in enumerate(lines, 1):
        s = line.strip()
        if not s:
            continue
        if probe_low in s.lower() or s.lower() in probe_low:
            ratio = 0.92
        else:
            ratio = difflib.SequenceMatcher(None, probe_low[:120], s.lower()[:120]).ratio()
        if ratio >= 0.48:
            scored.append((ratio, idx, line[:200]))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [{"line": idx, "similarity": round(score, 3), "text": txt} for score, idx, txt in scored[:limit]]


def _compute_changed_line_span(old_text: str, new_text: str) -> list[int]:
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    prefix = 0
    min_len = min(len(old_lines), len(new_lines))
    while prefix < min_len and old_lines[prefix] == new_lines[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < (min_len - prefix)
        and old_lines[len(old_lines) - 1 - suffix] == new_lines[len(new_lines) - 1 - suffix]
    ):
        suffix += 1
    start_l = prefix + 1
    end_l = max(start_l, len(new_lines) - suffix)
    return [start_l, end_l]


def _decode_console_bytes(raw: bytes) -> str:
    """智能解码 Windows / Linux 子进程字节流：优先 UTF-8，自动回退中文 Windows GB18030，消灭控制台乱码。"""
    if not raw:
        return ""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    try:
        return raw.decode("gb18030")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace")


def _extract_direct_python_dash_c(cmd: str) -> Optional[str]:
    """识别形如 `python -c "..."`（尤其含多行换行的脚本）并提取代码正文，避免 Windows `cmd.exe` 在换行处截断吞输出。"""
    stripped = cmd.strip()
    m = re.match(r"^(?:python3?|py)(?:\.exe)?\s+(?:-[uB]\s+)*-c\s+([\s\S]+)$", stripped, re.IGNORECASE)
    if not m:
        return None
    rest = m.group(1).strip()
    # 允许末尾跟纯 `2>&1` 重定向
    rest = re.sub(r"\s+2>&1\s*$", "", rest).strip()
    if len(rest) < 2:
        return None
    quote = rest[0]
    if quote not in ('"', "'") or rest[-1] != quote:
        return None
    inner = rest[1:-1]
    # 若引号之后还有链式 shell 命令（例如 `python -c "a" && echo b`），检查是否存在未转义的闭合引号后跟 shell 操作符
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == "\\" and quote == '"' and i + 1 < len(inner):
            i += 2
            continue
        if ch == quote:
            # 内部出现未转义同种引号，说明可能是两段链式命令，交给 shell 处理
            return None
        i += 1
    if quote == '"':
        inner = inner.replace('\\"', '"')
    return inner


def _extract_file_outline(path: Path, text: str, max_items: int = 200) -> dict[str, Any]:
    """针对 Markdown / LaTeX / Python / TS-JS / JSON 快速提取带精确行号的结构大纲。"""
    suf = path.suffix.lower()
    lines = text.splitlines()
    items: list[dict[str, Any]] = []

    if suf in (".md", ".markdown"):
        in_fence = False
        for idx, line in enumerate(lines, 1):
            st = line.strip()
            if st.startswith("```") or st.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
            if m:
                items.append({"line": idx, "level": len(m.group(1)), "kind": "heading", "title": m.group(2).strip()})
                if len(items) >= max_items:
                    break
        return {"format": "markdown", "total_lines": len(lines), "count": len(items), "outline": items}

    if suf in (".tex", ".sty", ".cls"):
        tex_re = re.compile(r"\\(part|chapter|section|subsection|subsubsection|label)\*?\{([^}]{1,160})\}")
        level_map = {"part": 1, "chapter": 1, "section": 2, "subsection": 3, "subsubsection": 4, "label": 5}
        for idx, line in enumerate(lines, 1):
            if line.lstrip().startswith("%"):
                continue
            for m in tex_re.finditer(line):
                kind = m.group(1)
                items.append({"line": idx, "level": level_map[kind], "kind": kind, "title": m.group(2).strip()})
                if len(items) >= max_items:
                    break
            if len(items) >= max_items:
                break
        return {"format": "latex", "total_lines": len(lines), "count": len(items), "outline": items}

    if suf == ".py":
        try:
            tree = ast.parse(text)
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    items.append(
                        {
                            "line": node.lineno,
                            "end_line": getattr(node, "end_lineno", node.lineno),
                            "level": 1,
                            "kind": "class",
                            "title": node.name,
                        }
                    )
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            items.append(
                                {
                                    "line": child.lineno,
                                    "end_line": getattr(child, "end_lineno", child.lineno),
                                    "level": 2,
                                    "kind": "method",
                                    "title": f"{node.name}.{child.name}",
                                }
                            )
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    items.append(
                        {
                            "line": node.lineno,
                            "end_line": getattr(node, "end_lineno", node.lineno),
                            "level": 1,
                            "kind": "function",
                            "title": node.name,
                        }
                    )
                if len(items) >= max_items:
                    break
            return {"format": "python", "total_lines": len(lines), "count": len(items[:max_items]), "outline": items[:max_items]}
        except SyntaxError:
            pass

    if suf in (".ts", ".tsx", ".js", ".jsx"):
        ts_re = re.compile(
            r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(function|class|interface|type|const)\s+([A-Za-z_$][A-Za-z0-9_$]*)"
        )
        for idx, line in enumerate(lines, 1):
            m = ts_re.match(line)
            if m:
                items.append({"line": idx, "level": 1, "kind": m.group(1), "title": m.group(2)})
                if len(items) >= max_items:
                    break
        return {"format": "typescript_js", "total_lines": len(lines), "count": len(items), "outline": items}

    if suf == ".json":
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                for k, v in list(obj.items())[:max_items]:
                    summary = f"{type(v).__name__}(len={len(v)})" if isinstance(v, (list, dict, str)) else repr(v)[:60]
                    items.append({"line": 1, "level": 1, "kind": "json_key", "title": f"{k}: {summary}"})
            elif isinstance(obj, list):
                items.append({"line": 1, "level": 1, "kind": "json_list", "title": f"array(len={len(obj)})"})
            return {"format": "json", "total_lines": len(lines), "count": len(items), "outline": items}
        except Exception:
            pass

    # 通用回退：提取非空首段与显著小节行
    for idx, line in enumerate(lines, 1):
        if re.match(r"^(?:#{1,6}\s+|\d+\.\s+|第\s*[0-9一二三四五六七八九十]+\s*[章节])", line.strip()):
            items.append({"line": idx, "level": 1, "kind": "section", "title": line.strip()[:140]})
            if len(items) >= max_items:
                break
    return {"format": "text", "total_lines": len(lines), "count": len(items), "outline": items}


@function_tool(strict_mode=False)
def list_workspace_files(rel_path: str = "", max_entries: int = 120) -> str:
    """列出当前激活项目工作区下的目录与文件清单（受 Path-Jail 保护）。

    Args:
        rel_path: 相对工作区根目录的子目录路径，留空表示查看工作区根目录。
        max_entries: 最多返回的条目数量（默认 120）。

    Returns:
        包含当前工作区根目录与条目列表（name/rel_path/is_dir/size）的 JSON 字符串。
    """
    try:
        root, target = _resolve_workspace_path(rel_path, allow_root=True)
        if not target.exists() or not target.is_dir():
            return json.dumps({"status": "error", "message": f"目录不存在：{rel_path or '/'}"}, ensure_ascii=False)
        limit = max(1, min(300, int(max_entries)))
        entries: list[dict[str, Any]] = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if child.name in _SKIP_DIRS or child.name.lower() in _SENSITIVE_FILE_NAMES:
                continue
            rel = child.relative_to(root).as_posix()
            entries.append(
                {
                    "name": child.name,
                    "rel_path": rel,
                    "is_dir": child.is_dir(),
                    "size": 0 if child.is_dir() else child.stat().st_size,
                }
            )
            if len(entries) >= limit:
                break
        return json.dumps(
            {
                "status": "ok",
                "workspace_root": str(root),
                "rel_path": target.relative_to(root).as_posix() if target != root else "",
                "count": len(entries),
                "entries": entries,
            },
            ensure_ascii=False,
            indent=2,
        )
    except Exception as exc:
        return json.dumps({"status": "error", "message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)


@function_tool(strict_mode=False)
def inspect_file_outline(
    rel_path: str = "",
    file_path: str = "",
    max_items: int = 200,
) -> str:
    """一步提取长文档或源码的结构大纲与精确行号（支持 Markdown 标题、LaTeX 章节/标签、Python 类/函数、TS/JS 符号、JSON 顶层键）。

    修改长文档（如千行 Markdown 规范或 LaTeX 论文）前强烈建议先调用本工具，1 步即可看清全篇结构与行号，无需手写临时统计脚本。

    Args:
        rel_path: 相对当前项目工作区的文件路径。
        file_path: 可选别名（支持工作区内相对路径或本机任意只读路径）。
        max_items: 最多返回的大纲条目数（默认 200，上限 400）。
    """
    try:
        raw_p = (rel_path or "").strip() or (file_path or "").strip()
        if not raw_p:
            return json.dumps({"status": "error", "message": "请提供 rel_path 或 file_path。"}, ensure_ascii=False)
        target: Path
        rel_display = raw_p
        try:
            root, target = _resolve_workspace_path(rel_path, allow_root=False, file_path_alias=file_path)
            rel_display = target.relative_to(root).as_posix()
        except PermissionError:
            from dynopt.tools.local_files import resolve_local_readable_path

            target = resolve_local_readable_path(raw_p)
            rel_display = str(target)

        if not target.exists() or not target.is_file():
            return json.dumps({"status": "error", "message": f"文件不存在：{raw_p}"}, ensure_ascii=False)
        if _is_binary_file(target):
            return json.dumps(
                {"status": "error", "message": f"`{raw_p}` 为二进制文件，请改用 `read_document_file` 或 `read_local_file` 读取。"},
                ensure_ascii=False,
            )
        text, enc, nl, warn = _read_text_with_meta(target)
        limit = max(1, min(400, int(max_items)))
        outline_res = _extract_file_outline(target, text, max_items=limit)
        payload: dict[str, Any] = {
            "status": "ok",
            "path": rel_display,
            "encoding": enc,
            "line_ending": "CRLF" if nl == "\r\n" else "LF",
            **outline_res,
        }
        if warn:
            payload["encoding_warning"] = warn
        return json.dumps(payload, ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps({"status": "error", "message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)


@function_tool(strict_mode=False)
def read_workspace_file(
    rel_path: str = "",
    start_line: int = 1,
    end_line: int = 400,
    file_path: str = "",
) -> str:
    """按行号范围读取当前项目工作区中的代码、配置、LaTeX 或长 Markdown 文档（单次最多 1000 行，自动识别编码与换行符）。

    Args:
        rel_path: 相对当前工作区根目录的文件路径，如 `solvers/riccati.py` 或 `agent_math_convention.md`。
        start_line: 起始行号（1-based，默认 1）。
        end_line: 结束行号（含，默认 400，单次最多读取 1000 行 / 45000 字符）。
        file_path: 可选参数别名（兼容传入 `file_path` 或工作区内绝对路径）。

    Returns:
        包含带行号内容、总行数、编码、换行格式与截断提示的 JSON 字符串。
    """
    try:
        root, target = _resolve_workspace_path(rel_path, allow_root=False, file_path_alias=file_path)
        if not target.exists() or not target.is_file():
            return json.dumps({"status": "error", "message": f"文件不存在：{rel_path or file_path}"}, ensure_ascii=False)
        if _is_binary_file(target):
            return json.dumps(
                {
                    "status": "error",
                    "message": f"`{rel_path or file_path}` 为二进制文件；若是 PDF/Word/Excel 请改用 `read_document_file` 读取。",
                },
                ensure_ascii=False,
            )
        text, enc, nl, warn = _read_text_with_meta(target)
        lines = text.splitlines()
        total = len(lines)
        if total == 0:
            return json.dumps(
                {
                    "status": "ok",
                    "rel_path": target.relative_to(root).as_posix(),
                    "encoding": enc,
                    "line_ending": "CRLF" if nl == "\r\n" else "LF",
                    "total_lines": 0,
                    "start_line": 0,
                    "end_line": 0,
                    "has_more": False,
                    "content": "",
                },
                ensure_ascii=False,
                indent=2,
            )
        s = max(1, min(total, int(start_line)))
        req_end = max(s, min(s + 999, int(end_line)))
        e = min(total, req_end)

        # 控制单次返回字符上限（45,000 字符），避免超长压缩行撑爆上下文
        out_lines: list[str] = []
        used_chars = 0
        actual_end = s - 1
        for idx in range(s, e + 1):
            piece = f"{idx}: {lines[idx - 1]}"
            if out_lines and used_chars + len(piece) + 1 > 45_000:
                break
            out_lines.append(piece)
            used_chars += len(piece) + 1
            actual_end = idx

        payload: dict[str, Any] = {
            "status": "ok",
            "rel_path": target.relative_to(root).as_posix(),
            "encoding": enc,
            "line_ending": "CRLF" if nl == "\r\n" else "LF",
            "total_lines": total,
            "start_line": s,
            "end_line": actual_end,
            "has_more": actual_end < total,
            "content": "\n".join(out_lines),
        }
        if warn:
            payload["encoding_warning"] = warn
        return json.dumps(payload, ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps({"status": "error", "message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)


@function_tool(strict_mode=False)
def search_workspace_code(
    query: str,
    rel_path: str = "",
    glob_ext: str = "",
    max_matches: int = 60,
    context_lines: int = 0,
    file_path: str = "",
) -> str:
    """在当前项目工作区（目录或单个文件）中搜索关键词或正则表达式（自动跳过 .git / node_modules / 二进制文件）。

    Args:
        query: 要搜索的字符串或正则表达式（不区分大小写）。
        rel_path: 可选限定子目录或单个文件路径，留空搜全工作区。
        glob_ext: 可选后缀过滤（如 `.py` 或 `.md`），留空不过滤。
        max_matches: 最多返回命中行数（默认 60，最高 200）。
        context_lines: 可选附带每条命中前后的上下文行数（0~3，默认 0）。
        file_path: 可选参数别名，等同于 `rel_path`。

    Returns:
        包含命中文件路径、行号、行内容与可选上下文的 JSON 字符串。
    """
    try:
        clean_q = (query or "").strip()
        if not clean_q:
            return json.dumps({"status": "error", "message": "搜索关键词不能为空。"}, ensure_ascii=False)
        root, base = _resolve_workspace_path(rel_path, allow_root=True, file_path_alias=file_path)
        if not base.exists():
            return json.dumps({"status": "error", "message": f"搜索路径不存在：{rel_path or file_path}"}, ensure_ascii=False)
        try:
            pattern = re.compile(clean_q, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(clean_q), re.IGNORECASE)

        ext_filter = glob_ext.strip().lower()
        if ext_filter and not ext_filter.startswith("."):
            ext_filter = "." + ext_filter

        limit = max(1, min(200, int(max_matches)))
        ctx_n = max(0, min(3, int(context_lines)))
        matches: list[dict[str, Any]] = []
        files_scanned = 0

        candidate_files: list[Path] = []
        if base.is_file():
            candidate_files.append(base)
        else:
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
                for fn in sorted(filenames):
                    if fn.lower() in _SENSITIVE_FILE_NAMES or (fn.lower().startswith(".env.") and fn.lower() != ".env.example"):
                        continue
                    if ext_filter and not fn.lower().endswith(ext_filter):
                        continue
                    candidate_files.append(Path(dirpath) / fn)

        for fpath in candidate_files:
            try:
                if fpath.stat().st_size > 5_000_000 or _is_binary_file(fpath):
                    continue
                text, _, _, _ = _read_text_with_meta(fpath)
            except Exception:
                continue
            files_scanned += 1
            rel = fpath.relative_to(root).as_posix()
            lines = text.splitlines()
            for idx, line in enumerate(lines):
                if pattern.search(line):
                    entry: dict[str, Any] = {
                        "rel_path": rel,
                        "line": idx + 1,
                        "text": line.strip()[:360],
                    }
                    if ctx_n > 0:
                        lo = max(0, idx - ctx_n)
                        hi = min(len(lines), idx + ctx_n + 1)
                        entry["context"] = [f"{j + 1}: {lines[j][:240]}" for j in range(lo, hi)]
                    matches.append(entry)
                    if len(matches) >= limit:
                        break
            if len(matches) >= limit:
                break

        return json.dumps(
            {
                "status": "ok",
                "query": clean_q,
                "files_scanned": files_scanned,
                "match_count": len(matches),
                "truncated": len(matches) >= limit,
                "matches": matches,
            },
            ensure_ascii=False,
            indent=2,
        )
    except Exception as exc:
        return json.dumps({"status": "error", "message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)


def _apply_single_text_replace(
    full_text: str,
    target_text: str,
    replacement: str,
    *,
    replace_all: bool = False,
) -> tuple[Optional[str], int, int]:
    """在已统一为 LF 的文本上执行替换，返回 (new_text_or_None, made_count, remaining_count)。"""
    norm_target = target_text.replace("\r\n", "\n").replace("\r", "\n")
    norm_repl = replacement.replace("\r\n", "\n").replace("\r", "\n")
    occurrences = full_text.count(norm_target)
    if occurrences == 0:
        return None, 0, 0
    if replace_all:
        return full_text.replace(norm_target, norm_repl), occurrences, 0
    return full_text.replace(norm_target, norm_repl, 1), 1, occurrences - 1


def _apply_line_range_replace(
    full_text: str,
    start_line: int,
    end_line: int,
    replacement: str,
) -> tuple[str, int, int]:
    """按 1-based 闭区间 [start_line, end_line] 替换行（支持 end_line == start_line - 1 在 start_line 前插入）。"""
    had_trailing_nl = full_text.endswith("\n")
    lines = full_text.splitlines()
    total = len(lines)
    s = int(start_line)
    e = int(end_line)
    if s < 1 or s > total + 1:
        raise ValueError(f"start_line={s} 越界（文件总行数 {total}）。")
    if e < s - 1 or e > total:
        raise ValueError(f"end_line={e} 越界（需满足 {s - 1} <= end_line <= {total}）。")

    norm_repl = replacement.replace("\r\n", "\n").replace("\r", "\n")
    repl_lines = norm_repl.splitlines() if norm_repl != "" else []
    new_lines = lines[: s - 1] + repl_lines + lines[e:]
    new_text = "\n".join(new_lines)
    if new_lines and (had_trailing_nl or norm_repl.endswith("\n")):
        new_text += "\n"
    return new_text, s, max(s, s + len(repl_lines) - 1)


def make_edit_workspace_file_tool(hitl_policy: Optional[HitlPolicy] = None) -> FunctionTool:
    """创建受 Path-Jail、文件级互斥锁、原子落盘与 HITL 审批保护的增强型工作区文件编辑工具。"""
    pol = hitl_policy or HitlPolicy()

    @function_tool(
        name_override="edit_workspace_file",
        strict_mode=False,
        needs_approval=make_sdk_needs_approval_hook("edit_workspace_file", pol),
    )
    def _edit_workspace_file(
        rel_path: str = "",
        mode: Literal["replace", "batch_replace", "replace_lines", "create", "overwrite", "append", "delete"] = "replace",
        content: str = "",
        target_text: str = "",
        edits_json: str = "",
        start_line: int = 0,
        end_line: int = 0,
        replace_all: bool = False,
        file_path: str = "",
    ) -> str:
        """在当前项目工作区中安全新建、批量原子替换、按行号修改、追加或删除文件（内置并发互斥锁与原子落盘，绝不写烂 UTF-8）。

        重要提效建议：对同一文件做多处修改（如重排章节编号、批量改交叉引用）时，请务必使用 `mode="batch_replace"`
        通过 `edits_json` 在单次调用内原子完成，不要对同一文件并行发多条单独的 `replace`。

        Args:
            rel_path: 相对工作区根目录的文件路径。
            mode: 操作模式：
                - `replace`：局部精确替换 `target_text -> content`（自动兼容 CRLF/LF，设 `replace_all=True` 可全量替换）；
                - `batch_replace`：单次原子执行多处替换，通过 `edits_json` 传入 JSON 列表，每项支持 `{"target_text", "content", "replace_all"}` 或 `{"start_line", "end_line", "content"}`；
                - `replace_lines`：按 1-based 闭区间 `[start_line, end_line]` 精准替换或删除行（`end_line = start_line - 1` 表示在 `start_line` 前插入）；
                - `create`：仅新建不存在的文件；
                - `overwrite`：整文件原子覆写；
                - `append`：向文件末尾追加内容（文件不存在时自动创建）；
                - `delete`：安全删除工作区内的单个临时或废弃文件。
            content: 写入的新内容或替换后的文本。
            target_text: 仅 `mode="replace"` 时必填。
            edits_json: 仅 `mode="batch_replace"` 时必填，JSON 数组字符串。
            start_line: 仅 `mode="replace_lines"` 时必填（1-based）。
            end_line: 仅 `mode="replace_lines"` 时必填（1-based，含）。
            replace_all: `mode="replace"` 时是否替换全部匹配项（默认 False，仅替首处并报告剩余处数）。
            file_path: 可选参数别名（等同于 `rel_path`）。
        """
        try:
            root, target = _resolve_workspace_path(rel_path, allow_root=False, file_path_alias=file_path)
            rel_posix = target.relative_to(root).as_posix()

            # 整段 读 -> 改 -> 原子写 严格串行在同一文件锁下，彻底消除并发丢改与字节交错损坏
            with _get_file_lock(target):
                if mode == "delete":
                    if not target.exists():
                        return json.dumps({"status": "error", "message": f"文件不存在：{rel_posix}"}, ensure_ascii=False)
                    if target.is_dir():
                        return json.dumps({"status": "error", "message": f"拒绝删除目录：{rel_posix}（delete 仅支持单个文件）。"}, ensure_ascii=False)
                    target.unlink()
                    return json.dumps({"status": "ok", "rel_path": rel_posix, "mode": "delete", "deleted": True}, ensure_ascii=False)

                if mode == "create":
                    if target.exists():
                        return json.dumps(
                            {"status": "error", "message": f"文件 `{rel_posix}` 已存在，若需修改请使用 replace / batch_replace / overwrite。"},
                            ensure_ascii=False,
                        )
                    bw = _atomic_write_text(target, content, newline="\n", encoding="utf-8")
                    return json.dumps(
                        {
                            "status": "ok",
                            "rel_path": rel_posix,
                            "mode": "create",
                            "total_lines": len(content.splitlines()),
                            "bytes_written": bw,
                        },
                        ensure_ascii=False,
                    )

                if mode == "overwrite":
                    nl = "\n"
                    if target.is_file():
                        try:
                            _, _, nl, _ = _read_text_with_meta(target)
                        except Exception:
                            nl = "\n"
                    bw = _atomic_write_text(target, content, newline=nl, encoding="utf-8")
                    return json.dumps(
                        {
                            "status": "ok",
                            "rel_path": rel_posix,
                            "mode": "overwrite",
                            "total_lines": len(content.splitlines()),
                            "bytes_written": bw,
                        },
                        ensure_ascii=False,
                    )

                if mode == "append":
                    old_text = ""
                    nl = "\n"
                    warn = None
                    if target.is_file():
                        old_text, _, nl, warn = _read_text_with_meta(target)
                    norm_add = content.replace("\r\n", "\n").replace("\r", "\n")
                    sep = "\n" if (old_text and not old_text.endswith("\n") and norm_add and not norm_add.startswith("\n")) else ""
                    new_text = old_text + sep + norm_add
                    bw = _atomic_write_text(target, new_text, newline=nl, encoding="utf-8")
                    res: dict[str, Any] = {
                        "status": "ok",
                        "rel_path": rel_posix,
                        "mode": "append",
                        "total_lines": len(new_text.splitlines()),
                        "bytes_written": bw,
                    }
                    if warn:
                        res["encoding_warning"] = warn
                    return json.dumps(res, ensure_ascii=False)

                if not target.is_file():
                    return json.dumps({"status": "error", "message": f"文件不存在：{rel_posix}"}, ensure_ascii=False)

                old_text, _, nl, warn = _read_text_with_meta(target)

                if mode == "replace":
                    if not target_text:
                        return json.dumps({"status": "error", "message": "replace 模式必须提供非空 target_text。"}, ensure_ascii=False)
                    new_text, made, remaining = _apply_single_text_replace(
                        old_text, target_text, content, replace_all=bool(replace_all)
                    )
                    if new_text is None:
                        return json.dumps(
                            {
                                "status": "error",
                                "message": "未在文件中找到完全匹配的 target_text（已自动统一 CRLF/LF 换行符）。请核对下方最相似候选行或改用 replace_lines。",
                                "closest_candidates": _find_closest_lines(old_text, target_text),
                            },
                            ensure_ascii=False,
                            indent=2,
                        )
                    bw = _atomic_write_text(target, new_text, newline=nl, encoding="utf-8")
                    res = {
                        "status": "ok",
                        "rel_path": rel_posix,
                        "mode": "replace",
                        "replacements_made": made,
                        "remaining_occurrences": remaining,
                        "changed_line_range": _compute_changed_line_span(old_text, new_text),
                        "total_lines": len(new_text.splitlines()),
                        "bytes_written": bw,
                    }
                    if warn:
                        res["encoding_warning"] = warn
                    return json.dumps(res, ensure_ascii=False)

                if mode == "replace_lines":
                    if start_line <= 0:
                        return json.dumps(
                            {"status": "error", "message": "replace_lines 模式必须提供 1-based 的 start_line 与 end_line。"},
                            ensure_ascii=False,
                        )
                    eff_end = end_line if end_line >= start_line - 1 else start_line
                    new_text, s_out, e_out = _apply_line_range_replace(old_text, start_line, eff_end, content)
                    bw = _atomic_write_text(target, new_text, newline=nl, encoding="utf-8")
                    res = {
                        "status": "ok",
                        "rel_path": rel_posix,
                        "mode": "replace_lines",
                        "changed_line_range": [s_out, e_out],
                        "total_lines": len(new_text.splitlines()),
                        "bytes_written": bw,
                    }
                    if warn:
                        res["encoding_warning"] = warn
                    return json.dumps(res, ensure_ascii=False)

                if mode == "batch_replace":
                    raw_edits = (edits_json or "").strip()
                    if not raw_edits:
                        return json.dumps(
                            {"status": "error", "message": "batch_replace 模式必须提供非空 JSON 列表 edits_json。"},
                            ensure_ascii=False,
                        )
                    try:
                        edits = json.loads(raw_edits)
                    except json.JSONDecodeError as exc:
                        return json.dumps({"status": "error", "message": f"edits_json JSON 解析失败：{exc}"}, ensure_ascii=False)
                    if not isinstance(edits, list) or not edits:
                        return json.dumps({"status": "error", "message": "edits_json 必须是非空 JSON 列表。"}, ensure_ascii=False)

                    cur_text = old_text
                    applied_summary: list[dict[str, Any]] = []
                    for idx_e, item in enumerate(edits):
                        if not isinstance(item, dict):
                            return json.dumps(
                                {"status": "error", "failed_edit_index": idx_e, "message": f"第 {idx_e} 项编辑不是字典对象，已原子回滚未落盘。"},
                                ensure_ascii=False,
                            )
                        if "start_line" in item and int(item.get("start_line") or 0) > 0:
                            s_l = int(item["start_line"])
                            e_l = int(item.get("end_line", s_l))
                            repl_c = str(item.get("content", ""))
                            try:
                                cur_text, s_out, e_out = _apply_line_range_replace(cur_text, s_l, e_l, repl_c)
                            except ValueError as exc_lr:
                                return json.dumps(
                                    {
                                        "status": "error",
                                        "failed_edit_index": idx_e,
                                        "message": f"第 {idx_e} 项按行替换越界（{exc_lr}），整批操作已原子回滚未修改原文件。",
                                    },
                                    ensure_ascii=False,
                                )
                            applied_summary.append({"index": idx_e, "kind": "replace_lines", "lines": [s_out, e_out]})
                        else:
                            t_txt = str(item.get("target_text", ""))
                            repl_c = str(item.get("content", ""))
                            r_all = bool(item.get("replace_all", False))
                            if not t_txt:
                                return json.dumps(
                                    {"status": "error", "failed_edit_index": idx_e, "message": f"第 {idx_e} 项缺少 target_text，已原子回滚未落盘。"},
                                    ensure_ascii=False,
                                )
                            nxt, made, rem = _apply_single_text_replace(cur_text, t_txt, repl_c, replace_all=r_all)
                            if nxt is None:
                                return json.dumps(
                                    {
                                        "status": "error",
                                        "failed_edit_index": idx_e,
                                        "message": f"第 {idx_e} 项 target_text 未找到完全匹配，整批操作已原子回滚未修改原文件。",
                                        "target_preview": t_txt[:140],
                                        "closest_candidates": _find_closest_lines(cur_text, t_txt),
                                    },
                                    ensure_ascii=False,
                                    indent=2,
                                )
                            cur_text = nxt
                            applied_summary.append({"index": idx_e, "kind": "replace", "made": made, "remaining": rem})

                    bw = _atomic_write_text(target, cur_text, newline=nl, encoding="utf-8")
                    res = {
                        "status": "ok",
                        "rel_path": rel_posix,
                        "mode": "batch_replace",
                        "edits_applied": len(applied_summary),
                        "details": applied_summary,
                        "total_lines": len(cur_text.splitlines()),
                        "bytes_written": bw,
                    }
                    if warn:
                        res["encoding_warning"] = warn
                    return json.dumps(res, ensure_ascii=False)

                return json.dumps({"status": "error", "message": f"不支持的模式：{mode}"}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"status": "error", "message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)

    return _edit_workspace_file


def make_workspace_command_tool(hitl_policy: Optional[HitlPolicy] = None) -> FunctionTool:
    """创建受命令黑名单、Windows 多行脚本与 UTF-8/GBK 兼容保护、分级 HITL 审批与超时强杀保护的工作区终端执行工具。"""
    pol = hitl_policy or HitlPolicy()

    @function_tool(
        name_override="run_workspace_command",
        strict_mode=False,
        needs_approval=make_sdk_needs_approval_hook("run_workspace_command", pol),
    )
    def _run_workspace_command(
        command: str,
        rel_cwd: str = "",
        timeout_seconds: float = 45.0,
    ) -> str:
        """在当前激活项目工作区目录执行终端命令（支持单行与多行 python -c 脚本，自动解码中文输出，只读诊断命令免审批直通）。

        Args:
            command: 要执行的命令字符串。
            rel_cwd: 可选相对工作区的子目录，留空在工作区根目录执行。
            timeout_seconds: 命令超时上限（秒，范围 2~180，默认 45）。
        """
        cmd = (command or "").strip()
        if not cmd:
            return json.dumps({"status": "error", "message": "命令不能为空。"}, ensure_ascii=False)
        for pat in _DANGEROUS_CMD_PATTERNS:
            if pat.search(cmd):
                return json.dumps(
                    {"status": "blocked", "message": f"高危安全拦截：命令命中破坏性黑名单规则，已拒绝执行 `{cmd[:80]}`。"},
                    ensure_ascii=False,
                )
        try:
            root, cwd_path = _resolve_workspace_path(rel_cwd, allow_root=True)
            if not cwd_path.is_dir():
                return json.dumps({"status": "error", "message": f"执行目录不存在：{rel_cwd}"}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"status": "error", "message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)

        safe_timeout = max(2.0, min(180.0, float(timeout_seconds)))
        env = {
            k: v
            for k, v in os.environ.items()
            if not any(bad in k.upper() for bad in _SENSITIVE_ENV_KEYWORDS)
        }
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"

        # 关键加固：Windows 下 cmd.exe 会把多行 `python -c "\n...\n"` 在第一处换行直接截断并静默返回空输出！
        # 这里识别 `python -c "..."` 直接以列表参数调 Python 解释器（不经 cmd.exe），同时对其他多行命令切 PowerShell UTF-8。
        py_inline = _extract_direct_python_dash_c(cmd)
        if py_inline is not None:
            py_exe = str(get_settings().science_python or sys.executable)
            if not Path(py_exe).is_file():
                py_exe = sys.executable
            proc = subprocess.Popen(
                [py_exe, "-c", py_inline],
                shell=False,
                cwd=str(cwd_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
        elif os.name == "nt" and "\n" in cmd:
            ps_wrapped = (
                "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
                "$OutputEncoding = [System.Text.UTF8Encoding]::new($false);\n"
                + cmd
            )
            proc = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", ps_wrapped],
                shell=False,
                cwd=str(cwd_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
        else:
            proc = subprocess.Popen(
                cmd,
                shell=True,
                cwd=str(cwd_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )

        timed_out = False
        try:
            raw_out, raw_err = proc.communicate(timeout=safe_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_tree(proc)
            raw_out, raw_err = proc.communicate(timeout=5)

        stdout = _decode_console_bytes(raw_out or b"")
        stderr = _decode_console_bytes(raw_err or b"")

        result_payload: dict[str, Any] = {
            "status": "timeout" if timed_out else ("ok" if proc.returncode == 0 else "nonzero_exit"),
            "cwd": str(cwd_path.relative_to(root).as_posix() if cwd_path != root else "."),
            "returncode": proc.returncode,
            "timed_out": timed_out,
            "stdout": stdout[-8000:],
            "stderr": stderr[-4000:],
        }
        if os.name == "nt" and proc.returncode != 0 and ("不是内部或外部命令" in stderr or "not recognized" in stderr.lower()):
            result_payload["hint"] = (
                "当前操作系统为 Windows（cmd.exe），不支持 Unix 原生 ls/cat/grep；"
                "请优先使用内置工具 list_workspace_files / inspect_file_outline / read_workspace_file / search_workspace_code，或改用 dir / type / python。"
            )
        return json.dumps(result_payload, ensure_ascii=False, indent=2)

    return _run_workspace_command
