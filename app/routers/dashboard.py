"""零 Token 侧边科研看板与 Path-Jail 安全文件预览/下载路由（Runs / 图表 / 框架图 / 论文 / 记忆 / MCP）。"""

from __future__ import annotations

import csv
import io
import json
import mimetypes
import os
import re
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.routers.auth import get_current_user
from app.routers.workspace import SKIP_DIR_NAMES, ensure_active_workspace
from benchmark import validate_benchmark_integrity
from dynopt.knowledge import get_default_knowledge_base
from dynopt.mcp_client import load_mcp_config
from dynopt.memory import MemoryCategory, get_default_memory_store
from dynopt.tools.document import _read_xlsx_stdlib
from dynopt.tools.elsevier import get_elsevier_provider_status

router = APIRouter(prefix="/api", tags=["dashboard"])


def _safe_resolve_artifact(raw_path: str, allowed_roots: list[Path]) -> Path:
    """严格 Path-Jail 校验：仅允许读取 runs/、data/diagrams/、data/manuscripts/ 内产物，拒绝任何越权路径。"""
    candidate = Path(raw_path).resolve()
    for root in allowed_roots:
        r_res = root.resolve()
        try:
            candidate.relative_to(r_res)
            return candidate
        except ValueError:
            continue
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="禁止访问工作区允许产物目录以外的文件路径。",
    )


def _scan_runs(runs_dir: Path, limit: int = 20) -> list[dict[str, Any]]:
    if not runs_dir.is_dir():
        return []
    entries = sorted(
        [p for p in runs_dir.iterdir() if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:limit]
    results: list[dict[str, Any]] = []
    for run_dir in entries:
        art = run_dir / "artifacts"
        metrics: dict[str, Any] = {}
        m_file = art / "metrics.json"
        if m_file.is_file():
            try:
                metrics = json.loads(m_file.read_text(encoding="utf-8"))
            except Exception:
                metrics = {}
        figs = sorted(str(p) for p in art.glob("*.png")) if art.is_dir() else []
        diagrams = sorted(str(p) for p in (run_dir / "diagrams").glob("*")) if (run_dir / "diagrams").is_dir() else []
        pdfs = sorted(str(p) for p in run_dir.rglob("*.pdf"))
        results.append(
            {
                "run_id": run_dir.name,
                "metrics": metrics,
                "figures": figs,
                "diagrams": diagrams,
                "pdfs": pdfs,
            }
        )
    return results


def _scan_standalone_assets(data_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    diagrams: list[dict[str, Any]] = []
    d_root = data_dir / "diagrams"
    if d_root.is_dir():
        for pptx in sorted(d_root.rglob("*.pptx"), key=lambda p: p.stat().st_mtime, reverse=True)[:15]:
            png = pptx.with_suffix(".png")
            pdf = pptx.with_suffix(".pdf")
            diagrams.append(
                {
                    "name": pptx.stem,
                    "pptx_path": str(pptx),
                    "png_path": str(png) if png.is_file() else None,
                    "pdf_path": str(pdf) if pdf.is_file() else None,
                }
            )

    manuscripts: list[dict[str, Any]] = []
    m_root = data_dir / "manuscripts"
    if m_root.is_dir():
        for pdf in sorted(m_root.rglob("main.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)[:15]:
            tex = pdf.parent / "main.tex"
            arxiv_tar = pdf.parent / "arxiv_submission.tar.gz"
            manuscripts.append(
                {
                    "name": f"{pdf.parent.parent.name}/{pdf.parent.name}",
                    "venue": pdf.parent.name,
                    "pdf_path": str(pdf),
                    "tex_path": str(tex) if tex.is_file() else None,
                    "arxiv_bundle_path": str(arxiv_tar) if arxiv_tar.is_file() else None,
                }
            )
    return diagrams, manuscripts


def _get_external_active_workspace_dir(request: Request, user_id: str) -> Optional[Path]:
    """若当前用户激活的项目工作区不是 DynOpt-Master 自身源码目录，返回其根目录。"""
    try:
        from dynopt.config import get_settings

        active = ensure_active_workspace(request, user_id)
        active_root = Path(active["root_path"]).resolve()
        own_root = get_settings().project_root.resolve()
        if str(active_root).lower() != str(own_root).lower() and active_root.is_dir():
            return active_root
    except Exception:
        return None
    return None


def _scan_workspace_assets(
    ws_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """扫描当前外部项目工作区内的科研运行记录、框架图、论文稿件、可复现代码与实验结果文件。"""
    ws_runs = _scan_runs(ws_root / ".dynopt_runs")
    diagrams: list[dict[str, Any]] = []
    d_root = ws_root / "diagrams"
    if d_root.is_dir():
        for pptx in sorted(d_root.rglob("*.pptx"), key=lambda p: p.stat().st_mtime, reverse=True)[:15]:
            png = pptx.with_suffix(".png")
            pdf = pptx.with_suffix(".pdf")
            diagrams.append(
                {
                    "name": f"{ws_root.name}/{pptx.stem}",
                    "pptx_path": str(pptx),
                    "png_path": str(png) if png.is_file() else None,
                    "pdf_path": str(pdf) if pdf.is_file() else None,
                }
            )

    manuscripts: list[dict[str, Any]] = []
    m_root = ws_root / "manuscript"
    if m_root.is_dir():
        for pdf in sorted(m_root.rglob("main.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)[:15]:
            tex = pdf.parent / "main.tex"
            arxiv_tar = pdf.parent / "arxiv_submission.tar.gz"
            rel_label = pdf.parent.relative_to(m_root).as_posix()
            manuscripts.append(
                {
                    "name": f"{ws_root.name}/{rel_label}",
                    "venue": pdf.parent.name,
                    "pdf_path": str(pdf),
                    "tex_path": str(tex) if tex.is_file() else None,
                    "arxiv_bundle_path": str(arxiv_tar) if arxiv_tar.is_file() else None,
                }
            )

    code_files: list[dict[str, Any]] = []
    c_root = ws_root / "code"
    if c_root.is_dir():
        for fp in sorted(
            [p for p in c_root.rglob("*") if p.is_file() and not p.name.startswith(".")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:40]:
            code_files.append(
                {
                    "name": fp.relative_to(c_root).as_posix(),
                    "path": str(fp),
                    "size_bytes": fp.stat().st_size,
                }
            )

    result_files: list[dict[str, Any]] = []
    r_root = ws_root / "results"
    if r_root.is_dir():
        for fp in sorted(
            [p for p in r_root.rglob("*") if p.is_file() and not p.name.startswith(".")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:40]:
            result_files.append(
                {
                    "name": fp.relative_to(r_root).as_posix(),
                    "path": str(fp),
                    "size_bytes": fp.stat().st_size,
                }
            )

    return ws_runs, diagrams, manuscripts, code_files, result_files


@router.get("/dashboard/overview")
def dashboard_overview(
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """零 Token 科研全景看板：聚合当前外部项目工作区与全局的实验运行产物、框架图、论文 PDF、可复现代码、长期记忆、RAG、MCP 与 60 题基准状态。"""
    settings = request.app.state.web_settings
    runs = _scan_runs(settings.runs_dir)
    diagrams, manuscripts = _scan_standalone_assets(settings.data_dir)
    code_files: list[dict[str, Any]] = []
    result_files: list[dict[str, Any]] = []
    ext_ws = _get_external_active_workspace_dir(request, user["user_id"])
    if ext_ws is not None:
        ws_runs, ws_diagrams, ws_manuscripts, code_files, result_files = _scan_workspace_assets(ext_ws)
        seen_runs = {r["run_id"] for r in ws_runs}
        runs = ws_runs + [r for r in runs if r["run_id"] not in seen_runs]
        diagrams = ws_diagrams + diagrams
        manuscripts = ws_manuscripts + manuscripts

    try:
        kb_docs = len(get_default_knowledge_base().list_documents())
    except Exception:
        kb_docs = 0

    try:
        mem_items = get_default_memory_store().list_memories(limit=200)
        memories = [m.model_dump(mode="json") for m in mem_items]
    except Exception:
        memories = []

    live_mcp = getattr(request.app.state, "mcp_statuses", None)
    if live_mcp:
        mcp_cfgs = list(live_mcp)
    else:
        try:
            mcp_cfg = load_mcp_config()
            mcp_cfgs = [
                {"name": c.name, "transport": c.transport, "enabled": c.enabled}
                for c in mcp_cfg.servers
            ]
        except Exception:
            mcp_cfgs = []

    try:
        els_status = get_elsevier_provider_status()
        if not any(str(c.get("name") or "") == "elsevier_research" for c in mcp_cfgs):
            mcp_cfgs.append(els_status)
    except Exception:
        pass

    try:
        bench = validate_benchmark_integrity()
    except Exception:
        bench = {"passed": False, "total_tasks": 0}

    return {
        "status": "ok",
        "runs": runs,
        "diagrams": diagrams,
        "manuscripts": manuscripts,
        "code_files": code_files,
        "result_files": result_files,
        "knowledge_doc_count": kb_docs,
        "memories": memories,
        "mcp_servers": mcp_cfgs,
        "benchmark": {
            "passed": bench.get("passed", False),
            "total_tasks": bench.get("total_tasks", 0),
            "level_counts": bench.get("level_counts", {}),
        },
    }


# =============================================================================
# 长期科研记忆可视化管理 API（列表 / 新增 / 单条删除 / 批量删除 / 一键清空 / 启用暂停）
# =============================================================================


class MemoryUpsertBody(BaseModel):
    key: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=4000)
    category: MemoryCategory = "preference"
    importance: int = Field(default=3, ge=1, le=5)


class MemoryBatchDeleteBody(BaseModel):
    keys: list[str] = Field(default_factory=list)


class MemoryToggleBody(BaseModel):
    enabled: bool


@router.get("/memories")
def list_research_memories(
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """列出全部长期科研记忆（含已暂停条目），供前端可视化管理与清理。"""
    items = get_default_memory_store().list_memories(limit=200)
    data = [m.model_dump(mode="json") for m in items]
    enabled_count = sum(1 for m in items if m.enabled)
    return {
        "status": "ok",
        "total": len(data),
        "enabled_count": enabled_count,
        "memories": data,
    }


@router.post("/memories")
def upsert_research_memory_api(
    body: MemoryUpsertBody,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """手动新增或覆盖更新一条长期科研记忆。"""
    store = get_default_memory_store()
    try:
        entry = store.upsert(
            body.key,
            body.content,
            category=body.category,
            importance=body.importance,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    all_items = [m.model_dump(mode="json") for m in store.list_memories(limit=200)]
    return {
        "status": "ok",
        "memory": entry.model_dump(mode="json"),
        "memories": all_items,
    }


@router.delete("/memories")
def clear_all_research_memories_api(
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """一键清空全部长期科研记忆，防止旧课题习惯干扰新任务。"""
    store = get_default_memory_store()
    deleted_count = store.clear_all()
    return {
        "status": "ok",
        "deleted_count": deleted_count,
        "memories": [],
    }


@router.post("/memories/batch-delete")
def batch_delete_research_memories_api(
    body: MemoryBatchDeleteBody,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """按勾选的 key 列表批量删除长期科研记忆。"""
    store = get_default_memory_store()
    deleted_count = store.delete_many(body.keys)
    all_items = [m.model_dump(mode="json") for m in store.list_memories(limit=200)]
    return {
        "status": "ok",
        "deleted_count": deleted_count,
        "memories": all_items,
    }


@router.patch("/memories/{key}/enabled")
def toggle_research_memory_enabled_api(
    key: str,
    body: MemoryToggleBody,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """启用或暂时停用某条长期科研记忆（暂停后不注入提示词，切回原课题时可一键恢复）。"""
    store = get_default_memory_store()
    updated = store.set_enabled(key, body.enabled)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"未找到记忆条目：{key}")
    all_items = [m.model_dump(mode="json") for m in store.list_memories(limit=200)]
    return {
        "status": "ok",
        "memory": updated.model_dump(mode="json"),
        "memories": all_items,
    }


@router.delete("/memories/{key}")
def delete_single_research_memory_api(
    key: str,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """按唯一 key 永久删除单条长期科研记忆。"""
    store = get_default_memory_store()
    ok = store.delete(key)
    if not ok:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"未找到记忆条目：{key}")
    all_items = [m.model_dump(mode="json") for m in store.list_memories(limit=200)]
    return {
        "status": "ok",
        "deleted": key,
        "memories": all_items,
    }


@router.get("/files/artifact")
def get_artifact_file(
    request: Request,
    path: str = Query(..., description="落盘实验图、框架图或论文 PDF 的绝对路径"),
    download: bool = Query(default=False),
    user: dict[str, Any] = Depends(get_current_user),
) -> FileResponse:
    """安全预览或下载实验 PNG、可编辑 .pptx、编译论文 .pdf 或 .tex 源码（带严格 Path-Jail）。"""
    settings = request.app.state.web_settings
    allowed = [
        settings.runs_dir,
        settings.data_dir / "diagrams",
        settings.data_dir / "manuscripts",
    ]
    ext_ws = _get_external_active_workspace_dir(request, user["user_id"])
    if ext_ws is not None:
        allowed.extend(
            [
                ext_ws / "manuscript",
                ext_ws / "code",
                ext_ws / "results",
                ext_ws / "figures",
                ext_ws / "diagrams",
                ext_ws / ".dynopt_runs",
            ]
        )
    resolved = _safe_resolve_artifact(path, allowed)
    _assert_not_sensitive_file(resolved)
    if not resolved.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="目标产物文件不存在。")

    mime, _ = mimetypes.guess_type(str(resolved))
    media_type = mime or "application/octet-stream"
    if download:
        return FileResponse(path=str(resolved), media_type=media_type, filename=resolved.name)
    return FileResponse(path=str(resolved), media_type=media_type)


# =============================================================================
# 回答内超链接与右侧边栏通用文档预览 API（Markdown / PDF / 图片 / 代码 / CSV / Office）
# =============================================================================

_SENSITIVE_FILE_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}
_SENSITIVE_SUFFIXES = {".sqlite", ".sqlite3", ".db", ".pem", ".key"}
_MAX_TEXT_PREVIEW_BYTES = 512 * 1024

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}
_MARKDOWN_EXTS = {".md", ".markdown"}
_CODE_LANG_MAP = {
    ".py": "python",
    ".tex": "latex",
    ".bib": "bibtex",
    ".cls": "latex",
    ".sty": "latex",
    ".json": "json",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "jsx",
    ".css": "css",
    ".html": "html",
    ".htm": "html",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".sh": "bash",
    ".ps1": "powershell",
    ".bat": "dos",
    ".sql": "sql",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "cpp",
    ".rs": "rust",
    ".go": "go",
    ".txt": "plaintext",
    ".log": "plaintext",
    ".ini": "ini",
    ".cfg": "ini",
}


def _is_within_any(path: Path, roots: list[Path]) -> bool:
    p = path.resolve()
    for root in roots:
        try:
            p.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def _is_indexed_knowledge_source(path: Path) -> bool:
    """允许侧边栏只读预览已入库 RAG 文献的原始文件，即使原文件位于当前工作区之外。"""
    try:
        target_key = os.path.normcase(str(path.resolve()))
        kb = get_default_knowledge_base()
        for doc in kb.list_documents():
            src = str(getattr(doc, "source_path", "") or "").strip()
            if not src:
                continue
            try:
                if os.path.normcase(str(Path(src).resolve())) == target_key:
                    return True
            except OSError:
                continue
    except Exception:
        return False
    return False


def _assert_not_sensitive_file(path: Path) -> None:
    lower_name = path.name.lower()
    if (
        lower_name in _SENSITIVE_FILE_NAMES
        or lower_name.endswith(".meta.json")
        or (lower_name.startswith(".env.") and lower_name != ".env.example")
        or path.suffix.lower() in _SENSITIVE_SUFFIXES
        or any(part.lower() == ".git" for part in path.parts)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"安全拦截：禁止在线预览敏感或数据库文件 `{path.name}`。",
        )


def _collect_preview_roots(request: Request, user_id: str) -> tuple[Path, list[Path]]:
    settings = request.app.state.web_settings
    active = ensure_active_workspace(request, user_id)
    active_root = Path(active["root_path"]).resolve()
    roots = [
        active_root,
        settings.papers_upload_dir.resolve(),
        settings.runs_dir.resolve(),
        (settings.data_dir / "diagrams").resolve(),
        (settings.data_dir / "manuscripts").resolve(),
        (settings.data_dir / "knowledge").resolve(),
        settings.resolved_uploads_dir.resolve(),
        settings.resolved_browser_shots_dir.resolve(),
    ]
    dedup: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        k = str(r).lower()
        if k not in seen:
            seen.add(k)
            dedup.append(r)
    return active_root, dedup


_MATH_SYMBOL_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("∞", " infinity "),
    ("ε", " epsilon "),
    ("ɛ", " epsilon "),
    ("α", " alpha "),
    ("β", " beta "),
    ("γ", " gamma "),
    ("δ", " delta "),
    ("λ", " lambda "),
    ("μ", " mu "),
    ("ν", " nu "),
    ("σ", " sigma "),
    ("π", " pi "),
    ("θ", " theta "),
    ("ω", " omega "),
)
_TITLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "for",
        "in",
        "on",
        "to",
        "and",
        "or",
        "with",
        "via",
        "by",
        "from",
        "using",
        "based",
        "under",
        "into",
        "at",
    }
)
_JUNK_DOC_TITLE_PREFIXES: tuple[str, ...] = (
    "science china",
    "proceedings of machine learning research",
    "main track",
    "research paper track",
    "research paper",
    "invited paper",
    "journal pre proof",
    "acta astronautica",
    "splanning",
    "untitled",
)
_OPENING_CHUNKS_CACHE: dict[str, Any] = {
    "key": None,
    "entries": {},
}


def _norm_title_key(raw: str) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return ""
    if re.search(r"\.(?:pdf|md|markdown|tex|txt|docx)$", txt, re.IGNORECASE):
        txt = Path(txt).stem
    # NFKC 归一化自动展开 PDF 连字（如 ﬁ -> fi、ﬂ -> fl）与全角符号
    txt = unicodedata.normalize("NFKC", txt)
    # 合并 PDF 跨行断词连字符（如 "recon-\nfiguration" -> "reconfiguration"）
    txt = re.sub(r"-\s*\r?\n\s*", "", txt)
    for sym, word in _MATH_SYMBOL_REPLACEMENTS:
        if sym in txt:
            txt = txt.replace(sym, word)
    txt = re.sub(r"\binfty\b", "infinity", txt, flags=re.IGNORECASE)
    txt = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", " ", txt).strip().lower()
    return txt


def _is_junk_doc_title(norm_title: str) -> bool:
    if not norm_title:
        return True
    for p in _JUNK_DOC_TITLE_PREFIXES:
        if norm_title == p or norm_title.startswith(p + " "):
            return True
    return False


def _title_tokens(norm: str) -> set[str]:
    toks: set[str] = set()
    for w in norm.split():
        if len(w) <= 1 and w.isascii():
            continue
        if w in _TITLE_STOPWORDS:
            continue
        if re.search(r"[\u4e00-\u9fff]", w) and len(w) >= 2:
            toks.add(w)
            for i in range(len(w) - 1):
                toks.add(w[i : i + 2])
        else:
            toks.add(w)
    return toks


def _score_title_candidate(
    q_norm: str,
    q_compact: str,
    q_tokens: set[str],
    cand_norm: str,
) -> float:
    if not cand_norm:
        return 0.0
    if cand_norm == q_norm:
        return 1.0
    c_compact = cand_norm.replace(" ", "")
    if not c_compact:
        return 0.0
    if c_compact == q_compact:
        return 0.99

    if q_compact in c_compact or c_compact in q_compact:
        shorter = min(len(q_compact), len(c_compact))
        longer = max(len(q_compact), len(c_compact))
        ratio = shorter / longer if longer else 0.0
        if (shorter >= 6 and ratio >= 0.55) or (
            q_compact in c_compact and len(q_compact) >= 14 and ratio >= 0.35
        ):
            return 0.75 + 0.22 * ratio

    if len(q_tokens) >= 3:
        c_tokens = _title_tokens(cand_norm)
        if c_tokens:
            overlap = len(q_tokens & c_tokens)
            if overlap >= 3:
                q_cov = overlap / len(q_tokens)
                c_cov = overlap / len(c_tokens)
                f1 = (2.0 * q_cov * c_cov) / (q_cov + c_cov)
                if (q_cov >= 0.72 and f1 >= 0.68) or (
                    len(q_tokens) >= 5 and q_cov >= 0.82 and c_cov >= 0.45
                ):
                    return 0.52 + 0.32 * f1
    return 0.0


def _get_opening_chunks_index(kb: Any) -> dict[str, tuple[str, str, set[str]]]:
    """按知识库状态签名缓存每篇文献首页（排除 References）的归一化文本，支撑数字/编号命名 PDF 的秒级反查。"""
    try:
        db_key = (str(kb.store.db_path.resolve()), kb.store.get_state_signature())
    except Exception:
        return {}
    if _OPENING_CHUNKS_CACHE.get("key") == db_key:
        return _OPENING_CHUNKS_CACHE["entries"]

    try:
        rows = kb.store.fetch_opening_chunks(max_chunk_index=2)
    except Exception:
        return {}

    grouped: dict[str, list[str]] = {}
    for doc_id, _cite_key, section_path, page_num, chunk_index, text in rows:
        sec_low = (section_path or "").strip().lower()
        if sec_low.startswith(("reference", "bibliography", "appendix", "acknowledg")):
            continue
        if page_num is not None and page_num > 2 and chunk_index > 0:
            continue
        grouped.setdefault(doc_id, []).append(text)

    entries: dict[str, tuple[str, str, set[str]]] = {}
    for doc_id, parts in grouped.items():
        joined = "\n".join(parts)[:2800]
        ref_cut = re.search(r"(?im)^\s*(?:\d+\.?\s+)?(?:references|bibliography)\s*$", joined)
        if ref_cut:
            joined = joined[: ref_cut.start()]
        norm_head = _norm_title_key(joined)
        if not norm_head:
            continue
        compact_head = norm_head.replace(" ", "")
        toks = _title_tokens(norm_head[:1000])
        entries[doc_id] = (norm_head, compact_head, toks)

    _OPENING_CHUNKS_CACHE["key"] = db_key
    _OPENING_CHUNKS_CACHE["entries"] = entries
    return entries


def _parse_preview_request(
    raw_target: str,
    page: Optional[int],
    line_start: Optional[int],
    line_end: Optional[int],
) -> tuple[str, bool, Optional[int], Optional[int], Optional[int]]:
    text = urllib.parse.unquote((raw_target or "").strip())
    frag = ""
    m_frag = re.search(r"#(page=\d+|L\d+(?:-L?\d+)?)$", text, re.IGNORECASE)
    if m_frag:
        frag = m_frag.group(1)
        text = text[: m_frag.start()].strip()

    if frag:
        m_page = re.search(r"page=(\d+)", frag, re.IGNORECASE)
        if m_page and page is None:
            page = max(1, int(m_page.group(1)))
        m_line = re.match(r"L(\d+)(?:-L?(\d+))?$", frag.strip(), re.IGNORECASE)
        if m_line:
            if line_start is None:
                line_start = max(1, int(m_line.group(1)))
            if line_end is None and m_line.group(2):
                line_end = max(line_start, int(m_line.group(2)))

    is_paper_query = False
    if text.startswith("paper://"):
        is_paper_query = True
        text = text[len("paper://") :].strip()
    elif text.startswith("local://"):
        text = text[len("local://") :].strip()
    elif text.lower().startswith("file://"):
        parsed = urllib.parse.urlparse(text)
        p_txt = urllib.parse.unquote(parsed.path or "")
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            p_txt = f"//{parsed.netloc}{p_txt}"
        p_txt = re.sub(r"^/([A-Za-z]:/)", r"\1", p_txt)
        text = p_txt.strip()
    elif text.startswith("/api/files/artifact") or text.startswith("/api/files/raw"):
        parsed = urllib.parse.urlparse(text)
        qs = urllib.parse.parse_qs(parsed.query)
        if qs.get("path"):
            text = qs["path"][0].strip()

    return text, is_paper_query, page, line_start, line_end


def _find_paper_by_title(query: str, papers_dir: Path, allowed_roots: list[Path]) -> Optional[Path]:
    q_norm = _norm_title_key(query)
    if not q_norm or len(q_norm) < 2:
        return None
    q_variants: list[tuple[str, str, set[str]]] = [
        (q_norm, q_norm.replace(" ", ""), _title_tokens(q_norm))
    ]
    # 兼容书名号里顺带写了末尾年份的情况（如《Title (2024)》）
    stripped_year = re.sub(r"\s*[（(]\s*(?:19|20)\d{2}[a-z]?\s*[）)]\s*$", "", query.strip())
    q_alt = _norm_title_key(stripped_year)
    if q_alt and q_alt != q_norm and len(q_alt) >= 4:
        q_variants.append((q_alt, q_alt.replace(" ", ""), _title_tokens(q_alt)))

    def _best_variant_score(cand_norm: str) -> float:
        return max(
            _score_title_candidate(qn, qc, qt, cand_norm) for qn, qc, qt in q_variants
        )

    # 1. 查已入库知识库文档元数据（cite_key / 清洗后 title / 原文件名）
    kb: Any = None
    docs: list[Any] = []
    try:
        kb = get_default_knowledge_base()
        docs = kb.list_documents()
    except Exception:
        docs = []

    valid_docs: dict[str, Path] = {}
    best_path: Optional[Path] = None
    best_score = 0.0
    for d in docs:
        src = Path(d.source_path)
        if not src.is_file() or not _is_within_any(src, allowed_roots):
            continue
        res_src = src.resolve()
        valid_docs[d.doc_id] = res_src

        t_norm = _norm_title_key(d.title)
        ck_norm = _norm_title_key(d.cite_key)
        fn_norm = _norm_title_key(src.name)
        cand_keys = [ck_norm, fn_norm]
        if t_norm and not _is_junk_doc_title(t_norm):
            cand_keys.insert(0, t_norm)

        for k in cand_keys:
            if not k:
                continue
            sc = _best_variant_score(k)
            if sc >= 0.99:
                return res_src
            if sc > best_score:
                best_score = sc
                best_path = res_src

    # 2. 扫描本地文献目录（含子文件夹）按清洗后文件名匹配（覆盖尚未入库的新文件）
    short_unmatched_pdfs: list[Path] = []
    if papers_dir.is_dir():
        for fp in papers_dir.rglob("*"):
            if not fp.is_file():
                continue
            if fp.suffix.lower() not in (".pdf", ".md", ".tex", ".txt", ".docx"):
                continue
            k = _norm_title_key(fp.name)
            if k:
                sc = _best_variant_score(k)
                if sc >= 0.99:
                    return fp.resolve()
                if sc > best_score:
                    best_score = sc
                    best_path = fp.resolve()
            if (
                fp.suffix.lower() == ".pdf"
                and (fp.stem.isdigit() or len(fp.stem) <= 16 or re.match(r"^\d{4}\.\d+", fp.stem))
                and len(short_unmatched_pdfs) < 50
            ):
                short_unmatched_pdfs.append(fp.resolve())

    if best_path is not None and best_score >= 0.80:
        return best_path

    # 3. 反查知识库每篇文献首页前导切块（精准定位 13.pdf、arXiv 编号等非标题命名文献，严格排除 References）
    q_primary_compact = q_variants[0][1]
    q_has_enough_signal = len(q_primary_compact) >= 10 or len(re.findall(r"[\u4e00-\u9fff]", q_norm)) >= 4
    if kb is not None and valid_docs and q_has_enough_signal:
        opening_idx = _get_opening_chunks_index(kb)
        for doc_id, res_src in valid_docs.items():
            entry = opening_idx.get(doc_id)
            if entry is None:
                continue
            norm_head, compact_head, head_tokens = entry
            for qn, qc, qt in q_variants:
                if len(qc) < 10 and len(re.findall(r"[\u4e00-\u9fff]", qn)) < 4:
                    continue
                pos = compact_head.find(qc)
                if pos >= 0:
                    # 越靠近首页顶部（论文标题区）置信度越高
                    sc = 0.95 if pos < 900 else 0.85
                    if sc > best_score:
                        best_score = sc
                        best_path = res_src
                    break
                if len(qt) >= 4 and head_tokens:
                    overlap = len(qt & head_tokens)
                    q_cov = overlap / len(qt)
                    if overlap >= 4 and q_cov >= 0.85:
                        sc = 0.68 + 0.14 * q_cov
                        if sc > best_score:
                            best_score = sc
                            best_path = res_src
                        break

    if best_path is not None and best_score >= 0.80:
        return best_path

    # 4. 对尚未入库的少量数字/短编号 PDF 读取文件头 metadata title 兜底
    if short_unmatched_pdfs and q_has_enough_signal:
        try:
            import fitz

            for fp in short_unmatched_pdfs:
                if not _is_within_any(fp, allowed_roots):
                    continue
                try:
                    with fitz.open(str(fp)) as pdf_doc:
                        meta_t = (pdf_doc.metadata or {}).get("title") or ""
                except Exception:
                    continue
                m_norm = _norm_title_key(meta_t)
                if not m_norm or _is_junk_doc_title(m_norm):
                    continue
                sc = _best_variant_score(m_norm)
                if sc >= 0.99:
                    return fp
                if sc > best_score:
                    best_score = sc
                    best_path = fp
        except Exception:
            pass

    return best_path if best_score >= 0.58 else None


def _find_by_basename_shallow(filename: str, root: Path, max_depth: int = 4) -> Optional[Path]:
    target_lower = filename.lower()
    if not root.is_dir():
        return None
    queue: list[tuple[Path, int]] = [(root, 0)]
    visited = 0
    while queue and visited < 1500:
        cur, depth = queue.pop(0)
        try:
            items = list(cur.iterdir())
        except OSError:
            continue
        for item in items:
            visited += 1
            if item.is_file() and item.name.lower() == target_lower:
                return item.resolve()
            if item.is_dir() and depth < max_depth and item.name not in SKIP_DIR_NAMES:
                queue.append((item, depth + 1))
    return None


def _resolve_preview_file(
    request: Request,
    user_id: str,
    raw_target: str,
    *,
    page: Optional[int] = None,
    line_start: Optional[int] = None,
    line_end: Optional[int] = None,
) -> tuple[Path, Path, Optional[int], Optional[int], Optional[int]]:
    settings = request.app.state.web_settings
    active_root, allowed_roots = _collect_preview_roots(request, user_id)
    clean, is_paper_query, p_no, l_start, l_end = _parse_preview_request(
        raw_target, page, line_start, line_end
    )
    if not clean:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="文件路径或文献名称不能为空。")

    papers_dir = settings.papers_upload_dir.resolve()
    runs_dir = settings.runs_dir.resolve()

    if is_paper_query:
        hit = _find_paper_by_title(clean, papers_dir, allowed_roots)
        if hit is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"本地文献库未找到《{clean}》对应的原文件。",
            )
        _assert_not_sensitive_file(hit)
        return hit, active_root, p_no, l_start, l_end

    # 检查是否存在显式越权遍历（如 ../../outside）
    norm_slashes = clean.replace("\\", "/")
    if norm_slashes.startswith("/api/uploads/file/"):
        raw_fid = urllib.parse.unquote(norm_slashes[len("/api/uploads/file/") :]).split("?", 1)[0]
        clean_fid = Path(raw_fid).name
        if clean_fid != raw_fid or ".." in raw_fid or clean_fid.lower().endswith(".meta.json"):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="非法上传文件路径。")
        up_cand = (settings.resolved_uploads_dir / clean_fid).resolve()
        if not _is_within_any(up_cand, allowed_roots):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="越权访问上传目录。")
        _assert_not_sensitive_file(up_cand)
        if not up_cand.is_file():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"上传文件不存在：{clean_fid}")
        return up_cand, active_root, p_no, l_start, l_end

    p_obj = Path(clean)

    if p_obj.is_absolute():
        cand = p_obj.resolve()
        if not _is_within_any(cand, allowed_roots) and not _is_indexed_knowledge_source(cand):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="安全拦截：仅允许预览当前项目工作区与科研产物/文献目录内的文件。",
            )
        _assert_not_sensitive_file(cand)
        if not cand.is_file():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"目标文件不存在：{clean}")
        return cand, active_root, p_no, l_start, l_end

    # 相对路径按工作区、papers、runs 与允许目录逐级尝试（严禁用 lstrip("./") 误删 .env / .gitignore 的前导点）
    rel_clean = re.sub(r"^(?:\./)+", "", norm_slashes).lstrip("/")
    candidates: list[Path] = [active_root / rel_clean]
    if rel_clean.lower().startswith("data/papers/"):
        candidates.append(papers_dir / rel_clean[len("data/papers/") :])
    if rel_clean.lower().startswith("runs/"):
        candidates.append(runs_dir / rel_clean[len("runs/") :])
    candidates.append(papers_dir / rel_clean)
    candidates.append(runs_dir / rel_clean)
    candidates.append(settings.data_dir / rel_clean)

    saw_escape = False
    for raw_cand in candidates:
        cand = raw_cand.resolve()
        if not _is_within_any(cand, allowed_roots):
            saw_escape = True
            continue
        if cand.is_file():
            _assert_not_sensitive_file(cand)
            return cand, active_root, p_no, l_start, l_end

    if saw_escape and ".." in norm_slashes.split("/"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="安全拦截：禁止通过相对路径越出允许的目录范围。",
        )

    # 裸文件名兜底查找（例如 [README.md](README.md) 或 [foo.pdf](foo.pdf)）
    if "/" not in rel_clean:
        for search_root in (active_root, papers_dir, runs_dir):
            found = _find_by_basename_shallow(rel_clean, search_root, max_depth=4)
            if found is not None and _is_within_any(found, allowed_roots):
                _assert_not_sensitive_file(found)
                return found, active_root, p_no, l_start, l_end

    # 最后按文献标题模糊匹配兜底
    paper_hit = _find_paper_by_title(clean, papers_dir, allowed_roots)
    if paper_hit is not None:
        _assert_not_sensitive_file(paper_hit)
        return paper_hit, active_root, p_no, l_start, l_end

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"未找到可预览的文件：{clean}")


@router.get("/files/raw")
def get_preview_raw_file(
    request: Request,
    path: str = Query(..., description="要内联预览或下载的文件路径"),
    download: bool = Query(default=False),
    user: dict[str, Any] = Depends(get_current_user),
) -> FileResponse:
    """面向右侧边栏内联预览（PDF iframe / 图片 / 下载）的 Path-Jail 安全文件流接口。"""
    resolved, _, _, _, _ = _resolve_preview_file(request, user["user_id"], path)
    mime, _ = mimetypes.guess_type(str(resolved))
    if resolved.suffix.lower() == ".pdf":
        media_type = "application/pdf"
    elif resolved.suffix.lower() == ".svg":
        media_type = "image/svg+xml"
    else:
        media_type = mime or "application/octet-stream"
    if download:
        return FileResponse(path=str(resolved), media_type=media_type, filename=resolved.name)
    # 省略 filename 以保持浏览器 inline 渲染（PDF 可直接在 iframe 中展示并支持 #page=N）
    return FileResponse(path=str(resolved), media_type=media_type)


@router.get("/files/preview")
def preview_file_in_sidebar(
    request: Request,
    target: str = Query(..., description="文件相对/绝对路径、file:// 链接或 paper:// 文献标题"),
    page: Optional[int] = Query(default=None, ge=1),
    line_start: Optional[int] = Query(default=None, ge=1),
    line_end: Optional[int] = Query(default=None, ge=1),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """解析超链接目标并返回适合右侧边栏直接展示的结构化预览数据。"""
    resolved, active_root, p_no, l_start, l_end = _resolve_preview_file(
        request, user["user_id"], target, page=page, line_start=line_start, line_end=line_end
    )
    ext = resolved.suffix.lower()
    size = resolved.stat().st_size
    encoded_path = urllib.parse.quote(str(resolved), safe="")
    raw_url = f"/api/files/raw?path={encoded_path}"
    download_url = f"/api/files/raw?path={encoded_path}&download=true"

    in_workspace = False
    workspace_rel_path: Optional[str] = None
    try:
        workspace_rel_path = resolved.relative_to(active_root).as_posix()
        in_workspace = True
    except ValueError:
        pass

    display_name = resolved.name
    display_path = workspace_rel_path or resolved.name
    try:
        up_dir = request.app.state.web_settings.resolved_uploads_dir
        if resolved.is_relative_to(up_dir):
            meta_file = resolved.parent / f"{resolved.name}.meta.json"
            if meta_file.is_file():
                meta_obj = json.loads(meta_file.read_text(encoding="utf-8"))
                orig_fn = str(meta_obj.get("filename") or "").strip()
                if orig_fn:
                    display_name = orig_fn
                    if not workspace_rel_path:
                        display_path = orig_fn
    except Exception:
        pass

    base: dict[str, Any] = {
        "status": "ok",
        "path": str(resolved),
        "name": display_name,
        "display_path": display_path,
        "ext": ext,
        "size": size,
        "in_workspace": in_workspace,
        "workspace_rel_path": workspace_rel_path,
        "raw_url": raw_url,
        "download_url": download_url,
        "page": p_no,
        "line_start": l_start,
        "line_end": l_end,
    }

    if ext == ".pdf":
        page_count: Optional[int] = None
        try:
            import fitz

            doc = fitz.open(str(resolved))
            try:
                page_count = len(doc)
            finally:
                doc.close()
        except Exception:
            pass
        return {**base, "viewer_kind": "pdf", "page_count": page_count}

    if ext in _IMAGE_EXTS:
        return {**base, "viewer_kind": "image"}

    if ext == ".docx":
        try:
            import docx

            d = docx.Document(str(resolved))
            paragraphs = [p.text.strip() for p in d.paragraphs if p.text.strip()][:400]
            tables: list[list[list[str]]] = []
            for tbl in d.tables[:10]:
                rows = [[c.text.strip().replace("\n", " ") for c in row.cells] for row in tbl.rows[:60]]
                if rows:
                    tables.append(rows)
            return {
                **base,
                "viewer_kind": "office",
                "office_format": "docx",
                "paragraphs": paragraphs,
                "tables": tables,
            }
        except Exception as exc:
            return {**base, "viewer_kind": "binary", "note": f"Word 文档解析失败，可直接下载查看：{exc}"}

    if ext == ".xlsx":
        try:
            parsed = _read_xlsx_stdlib(resolved, max_rows=120)
            return {
                **base,
                "viewer_kind": "office",
                "office_format": "xlsx",
                "sheets": parsed.get("sheets", []),
            }
        except Exception as exc:
            return {**base, "viewer_kind": "binary", "note": f"Excel 表格解析失败，可直接下载查看：{exc}"}

    if ext in (".csv", ".tsv"):
        raw = resolved.read_bytes()
        truncated = len(raw) > _MAX_TEXT_PREVIEW_BYTES
        text = raw[:_MAX_TEXT_PREVIEW_BYTES].decode("utf-8", errors="replace")
        delim = "\t" if ext == ".tsv" else ","
        all_rows = list(csv.reader(io.StringIO(text), delimiter=delim))
        headers = all_rows[0] if all_rows else []
        rows = all_rows[1:201] if len(all_rows) > 1 else []
        return {
            **base,
            "viewer_kind": "csv",
            "headers": headers,
            "rows": rows,
            "total_rows": max(0, len(all_rows) - 1),
            "content": text,
            "truncated": truncated,
        }

    if ext in _MARKDOWN_EXTS:
        raw = resolved.read_bytes()
        truncated = len(raw) > _MAX_TEXT_PREVIEW_BYTES
        text = raw[:_MAX_TEXT_PREVIEW_BYTES].decode("utf-8", errors="replace")
        return {
            **base,
            "viewer_kind": "markdown",
            "content": text,
            "line_count": text.count("\n") + 1,
            "truncated": truncated,
        }

    if ext == ".pptx":
        sibling_png = resolved.with_suffix(".png")
        sibling_pdf = resolved.with_suffix(".pdf")
        sibling_url = None
        sibling_kind = None
        if sibling_png.is_file():
            sibling_url = f"/api/files/raw?path={urllib.parse.quote(str(sibling_png), safe='')}"
            sibling_kind = "image"
        elif sibling_pdf.is_file():
            sibling_url = f"/api/files/raw?path={urllib.parse.quote(str(sibling_pdf), safe='')}"
            sibling_kind = "pdf"
        return {
            **base,
            "viewer_kind": "binary",
            "sibling_preview_url": sibling_url,
            "sibling_kind": sibling_kind,
            "note": "PPTX 演示文稿可预览导出图或点击右上角直接下载编辑。",
        }

    # 代码或常规 UTF-8 文本
    raw = resolved.read_bytes()
    if b"\x00" in raw[:4096]:
        return {**base, "viewer_kind": "binary", "note": "二进制文件暂不支持文本展开，可点击右上角下载或在新标签页打开。"}
    truncated = len(raw) > _MAX_TEXT_PREVIEW_BYTES
    text = raw[:_MAX_TEXT_PREVIEW_BYTES].decode("utf-8", errors="replace")
    return {
        **base,
        "viewer_kind": "code",
        "language": _CODE_LANG_MAP.get(ext, "plaintext"),
        "content": text,
        "line_count": text.count("\n") + 1,
        "truncated": truncated,
    }
