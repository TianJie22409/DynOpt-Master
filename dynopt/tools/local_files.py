"""本机全局跨工作目录只读文件与目录浏览工具（严守只读边界与敏感凭证隔离）。

设计目标：
    - 科研场景中，用户常直接给出本机其他盘符或目录的在写论文、审稿意见、实验表格或参考代码
      （如 `D:\\Papers\\manuscript\\draft.pdf`），这些文件往往不在当前激活工作区或
      `data/papers/` 内；
    - 本模块提供受配置开关与敏感黑名单保护的只读工具 `read_local_file` 与 `list_local_directory`，
      支持本机跨目录读取 PDF / Word(.docx) / Excel(.xlsx) / CSV / LaTeX / Markdown / 源码文件；
    - 严守三条安全红线：
      1. 严格只读，绝不提供任何跨目录写入、修改或删除能力；
      2. 全权限档位强制拦截 `.env`、SSH/TLS 私钥、数据库文件、UNC 远端共享路径与系统/浏览器凭据目录；
      3. 在「逐条审批」模式下接入 SDK 原生 HITL 人工审批，且支持通过 `ALLOW_GLOBAL_LOCAL_READ`
         与 `LOCAL_READ_ALLOWED_DIRS` 灵活收紧访问范围。
"""

from __future__ import annotations

import contextvars
import csv
import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Optional

from agents import function_tool

from dynopt.config import get_settings
from dynopt.hitl import make_sdk_needs_approval_hook
from dynopt.tools.workspace import get_active_workspace_root

# 协程级策略覆盖（供测试隔离或单次会话动态收紧跨目录只读权限）
_LOCAL_READ_POLICY_OVERRIDE: contextvars.ContextVar[Optional[tuple[Optional[bool], Optional[tuple[Path, ...]]]]] = (
    contextvars.ContextVar("_LOCAL_READ_POLICY_OVERRIDE", default=None)
)

_SENSITIVE_FILE_NAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
        ".env.staging",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "authorized_keys",
        "known_hosts",
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".git-credentials",
        "credentials",
        "credentials.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.json",
        "app.sqlite",
        "memory.sqlite",
        "knowledge.sqlite",
        "sam",
        "ntds.dit",
        "shadow",
        "passwd",
    }
)

_SENSITIVE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".kdbx",
        ".jks",
        ".keystore",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".sqlite-wal",
        ".sqlite-shm",
    }
)

_SENSITIVE_DIR_PARTS: frozenset[str] = frozenset(
    {
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
        ".docker",
        ".git",
    }
)

_SENSITIVE_SUBPATH_MARKERS: tuple[str, ...] = (
    "/windows/system32/config",
    "/appdata/local/microsoft/credentials",
    "/appdata/roaming/microsoft/credentials",
    "/appdata/roaming/microsoft/protect",
    "/appdata/local/google/chrome/user data",
    "/appdata/local/microsoft/edge/user data",
    "/appdata/roaming/mozilla/firefox/profiles",
)

_ENV_SAFE_TEMPLATES: frozenset[str] = frozenset(
    {".env.example", ".env.sample", ".env.template"}
)

_LIST_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".ssh",
        ".aws",
        ".gnupg",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "$recycle.bin",
        "system volume information",
    }
)


def set_local_read_policy(
    *,
    allow_global: Optional[bool] = None,
    allowed_dirs: Optional[list[Path | str]] = None,
) -> contextvars.Token[Optional[tuple[Optional[bool], Optional[tuple[Path, ...]]]]]:
    """在当前协程上下文覆盖本机跨工作目录只读策略（便于测试隔离或按需收紧）。"""
    norm_dirs: Optional[tuple[Path, ...]] = None
    if allowed_dirs is not None:
        norm_dirs = tuple(Path(d).expanduser().resolve() for d in allowed_dirs)
    return _LOCAL_READ_POLICY_OVERRIDE.set((allow_global, norm_dirs))


def reset_local_read_policy(
    token: contextvars.Token[Optional[tuple[Optional[bool], Optional[tuple[Path, ...]]]]]
) -> None:
    _LOCAL_READ_POLICY_OVERRIDE.reset(token)


def get_local_read_policy() -> tuple[bool, tuple[Path, ...]]:
    """获取当前生效的跨目录只读策略 `(allow_global, extra_allowed_dirs)`。"""
    cfg = get_settings()
    allow_global = bool(cfg.allow_global_local_read)
    allowed_dirs = cfg.resolved_local_read_allowed_dirs
    override = _LOCAL_READ_POLICY_OVERRIDE.get()
    if override is not None:
        ov_global, ov_dirs = override
        if ov_global is not None:
            allow_global = bool(ov_global)
        if ov_dirs is not None:
            allowed_dirs = ov_dirs
    return allow_global, allowed_dirs


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _clean_user_path_string(raw_path: str) -> str:
    """清理用户输入中常见的成对引号、反引号与 `file:///` URI 包装。"""
    s = (raw_path or "").strip()
    while len(s) >= 2 and (
        (s[0] == '"' and s[-1] == '"')
        or (s[0] == "'" and s[-1] == "'")
        or (s[0] == "`" and s[-1] == "`")
        or (s[0] == "“" and s[-1] == "”")
    ):
        s = s[1:-1].strip()
    if s.lower().startswith("file://"):
        parsed = urllib.parse.urlparse(s)
        p_txt = urllib.parse.unquote(parsed.path or "")
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            p_txt = f"//{parsed.netloc}{p_txt}"
        p_txt = re.sub(r"^/([A-Za-z]:/)", r"\1", p_txt)
        s = p_txt.strip()
    return s


def _is_sensitive_path(path: Path) -> Optional[str]:
    """判定目标路径是否命中敏感凭证或系统凭据目录硬黑名单；命中返回拦截原因，安全返回 None。"""
    resolved = path.resolve()
    name_low = resolved.name.lower()

    if name_low in _SENSITIVE_FILE_NAMES:
        return f"安全拦截：禁止读取敏感凭证或数据库文件 `{resolved.name}`。"
    if name_low.startswith(".env.") and name_low not in _ENV_SAFE_TEMPLATES:
        return f"安全拦截：禁止读取环境密钥文件 `{resolved.name}`。"
    if resolved.suffix.lower() in _SENSITIVE_SUFFIXES or name_low.endswith((".sqlite-wal", ".sqlite-shm")):
        return f"安全拦截：禁止读取私钥或数据库文件 `{resolved.name}`。"

    parts_low = [p.lower() for p in resolved.parts]
    for bad_dir in _SENSITIVE_DIR_PARTS:
        if bad_dir in parts_low:
            return f"安全拦截：禁止读取敏感配置目录 `{bad_dir}` 内的内容。"

    norm_posix = "/" + resolved.as_posix().lower().lstrip("/")
    for marker in _SENSITIVE_SUBPATH_MARKERS:
        if marker in norm_posix:
            return "安全拦截：禁止读取操作系统或浏览器敏感凭据目录。"

    return None


def is_path_within_standard_roots(path: Path) -> bool:
    """判断路径是否位于当前激活工作区、`data/papers/`、`data/uploads/` 或 `runs/` 标准目录内。"""
    ws_root = get_active_workspace_root().resolve()
    cfg = get_settings()
    std_roots = (
        ws_root,
        (cfg.resolved_data_dir / "papers").resolve(),
        (cfg.resolved_data_dir / "uploads").resolve(),
        cfg.resolved_runs_dir.resolve(),
    )
    return any(_is_within(path, r) for r in std_roots)


def resolve_local_readable_path(path_str: str, *, allow_dir: bool = False) -> Path:
    """解析并安全校验待读取的本机路径（支持当前工作区、白名单目录或本机全局只读）。"""
    clean = _clean_user_path_string(path_str)
    if not clean:
        raise ValueError("文件路径不能为空。")

    # 严格拦截 UNC 远端共享路径（防止 Windows NTLM 凭据外泄）
    if clean.startswith("\\\\") or clean.startswith("//"):
        raise PermissionError("安全拦截：禁止访问 UNC 远端网络共享路径，请仅读取本机磁盘文件。")

    ws_root = get_active_workspace_root().resolve()
    cfg = get_settings()
    papers_dir = (cfg.resolved_data_dir / "papers").resolve()
    uploads_dir = (cfg.resolved_data_dir / "uploads").resolve()
    runs_dir = cfg.resolved_runs_dir.resolve()
    std_roots = (ws_root, papers_dir, uploads_dir, runs_dir)

    raw_p = Path(clean).expanduser()
    if raw_p.is_absolute():
        cand = raw_p.resolve()
    else:
        cand = (ws_root / raw_p).resolve()
        if not cand.exists():
            for alt_root in (papers_dir, uploads_dir, runs_dir):
                alt_cand = (alt_root / raw_p).resolve()
                if alt_cand.exists():
                    cand = alt_cand
                    break

    # 1. 硬敏感黑名单优先执行（绝不泄露敏感文件是否存在）
    blocked_reason = _is_sensitive_path(cand)
    if blocked_reason is not None:
        raise PermissionError(blocked_reason)

    # 2. 跨目录读取策略校验
    in_standard = any(_is_within(cand, r) for r in std_roots)
    if not in_standard:
        allow_global, extra_dirs = get_local_read_policy()
        if extra_dirs:
            if not any(_is_within(cand, d) for d in extra_dirs):
                raise PermissionError(
                    f"路径访问受限：`{clean}` 不在当前工作区及允许的跨目录白名单（LOCAL_READ_ALLOWED_DIRS）内。"
                )
        elif not allow_global:
            raise PermissionError(
                f"路径访问受限：当前已关闭本机全局只读（ALLOW_GLOBAL_LOCAL_READ=false），无法读取工作区外路径 `{clean}`。"
            )

    # 3. 存在性与文件/目录类型校验
    if not cand.exists():
        raise FileNotFoundError(f"目标路径不存在：{clean}")
    if allow_dir:
        if not cand.is_dir():
            raise NotADirectoryError(f"目标路径不是目录：{clean}（若是文件请改用 read_local_file）")
    else:
        if cand.is_dir():
            raise IsADirectoryError(f"目标路径是目录而非文件：{clean}（请改用 list_local_directory 浏览该目录）")
    return cand


def _is_binary_file(path: Path) -> bool:
    try:
        sample = path.read_bytes()[:2048]
        return b"\x00" in sample
    except Exception:
        return True


def _read_xlsx_stdlib(path: Path, max_rows: int = 80) -> dict[str, Any]:
    """零依赖纯标准库 .xlsx 表格读取器（无需 openpyxl）。"""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall("main:si", ns):
                txt = "".join(t.text or "" for t in si.findall(".//main:t", ns))
                shared_strings.append(txt)

        sheet_files = sorted(
            n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        sheets: list[dict[str, Any]] = []
        for sf in sheet_files[:5]:
            root = ET.fromstring(zf.read(sf))
            rows: list[list[str]] = []
            for row_el in root.findall(".//main:sheetData/main:row", ns)[:max_rows]:
                vals: list[str] = []
                for c in row_el.findall("main:c", ns):
                    t_attr = c.attrib.get("t", "")
                    v_el = c.find("main:v", ns)
                    is_el = c.find("main:is/main:t", ns)
                    if t_attr == "s" and v_el is not None and v_el.text and v_el.text.isdigit():
                        idx = int(v_el.text)
                        vals.append(shared_strings[idx] if idx < len(shared_strings) else "")
                    elif is_el is not None:
                        vals.append(is_el.text or "")
                    elif v_el is not None:
                        vals.append(v_el.text or "")
                    else:
                        vals.append("")
                if any(v.strip() for v in vals):
                    rows.append(vals)
            sheets.append({"sheet": Path(sf).stem, "row_count_returned": len(rows), "rows": rows})
    return {"format": "xlsx", "sheets": sheets}


def read_local_file_content(
    file_path: str,
    *,
    start_page: int = 1,
    end_page: int = 10,
    start_line: int = 1,
    end_line: int = 220,
    max_chars: int = 12000,
) -> dict[str, Any]:
    """跨工作目录只读读取本机任意非敏感 PDF / Word / Excel / CSV / LaTeX / Markdown / 源码文件。"""
    target = resolve_local_readable_path(file_path, allow_dir=False)
    ext = target.suffix.lower()
    limit = max(500, min(40000, int(max_chars)))
    in_ws = is_path_within_standard_roots(target)
    common: dict[str, Any] = {
        "status": "ok",
        "file_path": str(target),
        "file_name": target.name,
        "in_workspace": in_ws,
        "size_bytes": target.stat().st_size,
    }

    if ext == ".pdf":
        import fitz

        doc = fitz.open(str(target))
        try:
            total_pages = len(doc)
            meta_title = ((doc.metadata or {}).get("title") or "").strip()
            s = max(1, int(start_page))
            e = min(total_pages, max(s, int(end_page))) if total_pages > 0 else 0
            pages_out: list[str] = []
            if total_pages > 0 and s <= total_pages:
                for pno in range(s, e + 1):
                    page = doc[pno - 1]
                    txt = page.get_text("text", sort=True).strip()
                    pages_out.append(f"--- Page {pno}/{total_pages} ---\n{txt}")
            joined = "\n\n".join(pages_out)
            res: dict[str, Any] = {
                **common,
                "format": "pdf",
                "metadata_title": meta_title,
                "total_pages": total_pages,
                "page_range": [s, e] if (total_pages > 0 and s <= total_pages) else [],
                "has_more_pages": total_pages > 0 and e < total_pages,
                "truncated": len(joined) > limit,
                "content": joined[:limit],
            }
            if total_pages > 0 and s > total_pages:
                res["note"] = f"请求的起始页 {s} 超出 PDF 总页数 {total_pages}。"
            elif total_pages > 0 and not any(p.split("\n", 1)[-1].strip() for p in pages_out):
                res["note"] = "当前页码范围未提取到可选中文本层，该 PDF 可能是扫描图片版。"
            return res
        finally:
            doc.close()

    if ext == ".docx":
        import docx

        d = docx.Document(str(target))
        parts: list[str] = [p.text.strip() for p in d.paragraphs if p.text.strip()]
        tables_out: list[list[list[str]]] = []
        for tbl in d.tables[:10]:
            rows = [[cell.text.strip().replace("\n", " ") for cell in row.cells] for row in tbl.rows[:50]]
            if rows:
                tables_out.append(rows)
        joined = "\n".join(parts)
        return {
            **common,
            "format": "docx",
            "paragraph_count": len(parts),
            "table_count": len(d.tables),
            "tables": tables_out,
            "truncated": len(joined) > limit,
            "content": joined[:limit],
        }

    if ext == ".xlsx":
        data = _read_xlsx_stdlib(target, max_rows=80)
        return {**common, **data}

    if ext == ".pptx":
        slides_out: list[str] = []
        total_slides = 0
        try:
            from pptx import Presentation  # type: ignore

            prs = Presentation(str(target))
            total_slides = len(prs.slides)
            for idx, slide in enumerate(prs.slides, start=1):
                lines: list[str] = []
                for shape in slide.shapes:
                    if getattr(shape, "has_text_frame", False) and shape.text_frame is not None:
                        txt = shape.text_frame.text.strip()
                        if txt:
                            lines.append(txt)
                    if getattr(shape, "has_table", False) and shape.table is not None:
                        for row in shape.table.rows:
                            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                            if any(cells):
                                lines.append(" | ".join(cells))
                slides_out.append(f"--- Slide {idx}/{total_slides} ---\n" + "\n".join(lines))
        except ImportError:
            with zipfile.ZipFile(target, "r") as zf:
                slide_files = sorted(
                    n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")
                )
                total_slides = len(slide_files)
                for idx, sf in enumerate(slide_files, start=1):
                    root = ET.fromstring(zf.read(sf))
                    texts = [el.text.strip() for el in root.iter() if el.tag.endswith("}t") and el.text and el.text.strip()]
                    slides_out.append(f"--- Slide {idx}/{total_slides} ---\n" + "\n".join(texts))
        joined = "\n\n".join(slides_out)
        return {
            **common,
            "format": "pptx",
            "total_slides": total_slides,
            "truncated": len(joined) > limit,
            "content": joined[:limit],
        }

    if ext in (".csv", ".tsv"):
        delim = "\t" if ext == ".tsv" else ","
        rows: list[list[str]] = []
        total_rows = 0
        with target.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.reader(f, delimiter=delim)
            for row in reader:
                total_rows += 1
                if len(rows) < 80:
                    rows.append(row)
        return {
            **common,
            "format": ext.lstrip("."),
            "total_rows": total_rows,
            "rows_returned": len(rows),
            "rows": rows,
        }

    if _is_binary_file(target):
        raise ValueError(
            f"`{target.name}` 为非文本二进制文件，暂不支持文本直接读取（支持 PDF、Word .docx、Excel .xlsx、CSV/TSV 及各类源码/LaTeX/Markdown 文本文件）。"
        )

    raw_text = target.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return {
            **common,
            "format": ext.lstrip(".") or "text",
            "total_lines": 0,
            "start_line": 1,
            "end_line": 0,
            "has_more": False,
            "truncated": False,
            "content": "",
        }
    s_line = max(1, min(total_lines, int(start_line)))
    e_line = min(total_lines, max(s_line, min(s_line + 399, int(end_line))))
    numbered = "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s_line, e_line + 1))
    return {
        **common,
        "format": ext.lstrip(".") or "text",
        "total_lines": total_lines,
        "start_line": s_line,
        "end_line": e_line,
        "has_more": e_line < total_lines,
        "truncated": len(numbered) > limit,
        "content": numbered[:limit],
    }


def list_local_directory_entries(
    dir_path: str,
    *,
    max_entries: int = 100,
) -> dict[str, Any]:
    """跨工作目录只读列出本机指定文件夹中的子目录与文件（自动隐藏敏感文件）。"""
    target = resolve_local_readable_path(dir_path, allow_dir=True)
    limit = max(1, min(300, int(max_entries)))
    entries: list[dict[str, Any]] = []
    for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if child.name.lower() in _LIST_SKIP_DIRS:
            continue
        if _is_sensitive_path(child) is not None:
            continue
        is_dir = child.is_dir()
        try:
            size = 0 if is_dir else child.stat().st_size
        except OSError:
            size = 0
        entries.append(
            {
                "name": child.name,
                "path": str(child.resolve()),
                "is_dir": is_dir,
                "size": size,
                "ext": "" if is_dir else child.suffix.lower(),
            }
        )
        if len(entries) >= limit:
            break
    return {
        "status": "ok",
        "dir_path": str(target),
        "in_workspace": is_path_within_standard_roots(target),
        "count": len(entries),
        "entries": entries,
    }


@function_tool(
    strict_mode=False,
    needs_approval=make_sdk_needs_approval_hook("read_local_file"),
)
def read_local_file(
    file_path: str,
    start_page: int = 1,
    end_page: int = 10,
    start_line: int = 1,
    end_line: int = 220,
    max_chars: int = 12000,
) -> str:
    """跨工作目录只读读取本机任意路径的本地文件（支持 PDF、Word .docx、Excel .xlsx、CSV/TSV、LaTeX、Markdown 与源码）。

    当用户给出本机其他盘符或文件夹的文件路径（例如 `D:\\Papers\\manuscript\\draft.pdf` 或
    `D:\\paper\\main.tex`），即使不在当前项目工作区或 `data/papers/` 内，也可直接用本工具只读查看。
    自动拦截 `.env`、私钥、数据库与系统凭据等敏感文件，绝不修改原文件。

    Args:
        file_path: 本机绝对路径（支持 Windows 盘符路径、`file:///` 或带引号路径），也兼容相对工作区路径。
        start_page: 读取 PDF 时的起始页码（1-based，默认 1）。
        end_page: 读取 PDF 时的结束页码（含，默认 10；长 PDF 可分批翻页读取）。
        start_line: 读取文本/LaTeX/源码文件时的起始行号（1-based，默认 1）。
        end_line: 读取文本/LaTeX/源码文件时的结束行号（含，默认 220，单次最多 400 行）。
        max_chars: 单次最大返回字符数（默认 12000，最高 40000）。
    """
    try:
        data = read_local_file_content(
            file_path,
            start_page=start_page,
            end_page=end_page,
            start_line=start_line,
            end_line=end_line,
            max_chars=max_chars,
        )
    except Exception as exc:
        data = {"status": "error", "file_path": file_path, "message": f"{type(exc).__name__}: {exc}"}
    return json.dumps(data, ensure_ascii=False, indent=2)


@function_tool(
    strict_mode=False,
    needs_approval=make_sdk_needs_approval_hook("list_local_directory"),
)
def list_local_directory(dir_path: str, max_entries: int = 100) -> str:
    """跨工作目录只读列出本机指定文件夹下的子目录与文件清单（自动跳过敏感文件与系统目录）。

    当用户只提供了一个本机文件夹路径（例如 `D:\\Papers\\manuscript`）时，先用本工具定位目标论文、
    数据表格或源码文件，再用 `read_local_file` 精准读取内容。

    Args:
        dir_path: 本机目录绝对路径（或相对当前工作区路径）。
        max_entries: 最多返回的条目数量（默认 100，最高 300）。
    """
    try:
        data = list_local_directory_entries(dir_path, max_entries=max_entries)
    except Exception as exc:
        data = {"status": "error", "dir_path": dir_path, "message": f"{type(exc).__name__}: {exc}"}
    return json.dumps(data, ensure_ascii=False, indent=2)
