"""科研文献 RAG 管理与网页拖拽上传入库路由（零 LLM Token，直连 dynopt.knowledge）。"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field

from app.routers.auth import get_current_user
from dynopt.knowledge import CorpusType, get_default_knowledge_base
from dynopt.knowledge.parsers import extract_clean_pdf_title, sanitize_paper_title_filename

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])

ALLOWED_EXTENSIONS = {".pdf", ".tex", ".md", ".txt"}


def _get_sync_state(request: Request) -> dict[str, Any]:
    state = getattr(request.app.state, "knowledge_sync_state", None)
    if state is None:
        state = {
            "running": False,
            "processed": 0,
            "total": 0,
            "ingested": 0,
            "skipped": 0,
            "errors": 0,
            "current_file": "",
            "started_at": 0.0,
            "finished_at": 0.0,
            "last_error": "",
        }
        request.app.state.knowledge_sync_state = state
    return state


class SearchKnowledgeBody(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=6, ge=1, le=20)
    corpus_type: str = "all"


@router.get("/documents")
def list_knowledge_documents(
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    kb = get_default_knowledge_base()
    docs = kb.list_documents()
    items: list[dict[str, Any]] = []
    for d in docs:
        src = str(d.source_path or "").strip()
        file_exists = False
        if src:
            try:
                file_exists = Path(src).is_file()
            except OSError:
                file_exists = False
        items.append(
            {
                "doc_id": d.doc_id,
                "cite_key": d.cite_key,
                "title": d.title,
                "source_path": src,
                "file_exists": file_exists,
                "corpus_type": d.corpus_type,
                "file_type": d.file_type,
                "chunk_count": d.chunk_count,
                "updated_at": d.updated_at,
            }
        )
    return {
        "status": "ok",
        "total": len(items),
        "documents": items,
    }


@router.post("/upload")
async def upload_and_ingest_paper(
    request: Request,
    file: UploadFile = File(...),
    corpus_type: CorpusType = Form(default="paper"),
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """网页拖拽上传 PDF / .tex / .md 科研文献，保存并实时切块入本地 SQLite RAG 知识库。"""
    settings = request.app.state.web_settings
    orig_name = Path(file.filename or "uploaded.md").name
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"不支持的文件格式 {ext}，仅支持 {sorted(ALLOWED_EXTENSIONS)}。",
        )

    raw_bytes = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"上传文件超出 {settings.max_upload_mb} MB 上限。",
        )
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="上传文件为空。")

    # 统一采用干净空格标题命名（PDF 自动尝试提取首页真实论文标题），防路径穿越
    safe_stem = sanitize_paper_title_filename(Path(orig_name).stem, fallback="Paper")
    target_dir = settings.papers_upload_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = (target_dir / f"{safe_stem}{ext}").resolve()
    target_path.relative_to(target_dir.resolve())
    target_path.write_bytes(raw_bytes)

    if ext == ".pdf":
        extracted = extract_clean_pdf_title(target_path)
        title_stem = sanitize_paper_title_filename(extracted, fallback=safe_stem)
        if title_stem and title_stem != safe_stem:
            renamed = (target_dir / f"{title_stem}{ext}").resolve()
            if renamed.parent == target_dir.resolve() and not renamed.exists():
                target_path.rename(renamed)
                target_path = renamed

    kb = get_default_knowledge_base()
    res = kb.ingest_file(target_path, corpus_type=corpus_type, force=False)
    return {
        "status": "ok",
        "saved_path": str(target_path),
        "ingest": {
            "cite_key": res.cite_key,
            "title": res.title,
            "chunk_count": res.chunk_count,
            "skipped": res.status == "skipped_unchanged",
            "used_embedding": res.used_dense_vectors,
        },
    }


@router.post("/search")
def search_knowledge(
    body: SearchKnowledgeBody,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    kb = get_default_knowledge_base()
    corpus_arg = None if body.corpus_type == "all" else body.corpus_type
    resp = kb.search(body.query, top_k=body.top_k, corpus_type=corpus_arg)  # type: ignore[arg-type]
    doc_paths: dict[str, str] = {}
    if resp.hits:
        try:
            doc_paths = {d.cite_key: str(d.source_path or "").strip() for d in kb.list_documents()}
        except Exception:
            doc_paths = {}
    return {
        "status": "ok",
        "below_threshold": not resp.grounded,
        "top_score": resp.top_score,
        "hits": [
            {
                "cite_key": h.cite_key,
                "citation": h.citation,
                "source_path": doc_paths.get(h.cite_key, ""),
                "score": round(h.rerank_score, 4),
                "section_path": h.section_path,
                "page_num": h.page_num,
                "snippet": h.text[:360],
            }
            for h in resp.hits
        ],
    }


@router.get("/sync/status")
def get_knowledge_sync_status(
    request: Request,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """查询本地文献目录增量同步任务实时进度。"""
    return {"status": "ok", "sync": dict(_get_sync_state(request))}


@router.post("/sync")
def trigger_knowledge_sync(
    request: Request,
    background: bool = True,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """一键增量扫描本地 data/papers 与 data/knowledge 目录并同步新文献至 SQLite RAG（支持后台进度轮询）。"""
    sync_state = _get_sync_state(request)
    if sync_state.get("running"):
        return {"status": "already_running", "sync": dict(sync_state)}

    data_dir = request.app.state.web_settings.data_dir
    kb = get_default_knowledge_base()
    sync_state.update(
        {
            "running": True,
            "processed": 0,
            "total": 0,
            "ingested": 0,
            "skipped": 0,
            "errors": 0,
            "current_file": "正在扫描本地目录...",
            "started_at": time.time(),
            "finished_at": 0.0,
            "last_error": "",
        }
    )

    def _run_sync() -> None:
        try:
            def _cb(idx: int, total: int, res: Any) -> None:
                sync_state["processed"] = idx
                sync_state["total"] = total
                sync_state["current_file"] = Path(res.source_path).name
                if res.status == "ingested":
                    sync_state["ingested"] += 1
                elif res.status == "skipped_unchanged":
                    sync_state["skipped"] += 1
                else:
                    sync_state["errors"] += 1
                    sync_state["last_error"] = res.error_message or ""

            kb.sync_directories(data_dir=data_dir, force=False, on_progress=_cb)
        except Exception as exc:
            sync_state["last_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            sync_state["running"] = False
            sync_state["finished_at"] = time.time()

    if background:
        threading.Thread(target=_run_sync, daemon=True, name="dynopt-rag-sync").start()
        return {"status": "started", "sync": dict(sync_state)}

    _run_sync()
    return {"status": "completed", "sync": dict(sync_state)}
