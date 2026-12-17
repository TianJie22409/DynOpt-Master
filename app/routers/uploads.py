"""多模态图片与科研文档上传与安全预览路由（支持粘贴截图、拖拽上传与格式结构强校验）。"""

from __future__ import annotations

import json
import mimetypes
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse

from app.routers.auth import get_current_user
from dynopt.multimodal import SUPPORTED_IMAGE_EXTS, inspect_image_file
from dynopt.tools.document import extract_document_content
from dynopt.tools.local_files import (
    get_local_read_policy,
    reset_local_read_policy,
    set_local_read_policy,
)

router = APIRouter(prefix="/api/uploads", tags=["multimodal_uploads"])

SUPPORTED_DOCUMENT_EXTS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".docx",
        ".xlsx",
        ".csv",
        ".tsv",
        ".pptx",
        ".md",
        ".markdown",
        ".tex",
        ".bib",
        ".txt",
        ".json",
        ".yaml",
        ".yml",
        ".py",
        ".m",
        ".r",
        ".log",
        ".xml",
        ".html",
        ".htm",
        ".toml",
        ".ini",
        ".cfg",
        ".cls",
        ".sty",
    }
)

_LEGACY_OFFICE_HINTS: dict[str, str] = {
    ".doc": ".docx 或 .pdf",
    ".xls": ".xlsx 或 .csv",
    ".ppt": ".pptx 或 .pdf",
}


def extract_uploaded_document_safe(
    file_path: Path,
    uploads_dir: Path,
    *,
    start_page: int = 1,
    end_page: int = 12,
    max_chars: int = 12000,
) -> dict[str, Any]:
    """安全解析 uploads 目录内的已上传文档（即使收紧全局跨目录只读或在隔离测试目录中也稳定可用）。"""
    allow_global, extra_dirs = get_local_read_policy()
    up_resolved = uploads_dir.resolve()
    need_override = (not allow_global) or (
        bool(extra_dirs) and not any(up_resolved == d or up_resolved.is_relative_to(d) for d in extra_dirs)
    )
    tok = None
    if need_override:
        merged = list(extra_dirs)
        if up_resolved not in merged:
            merged.append(up_resolved)
        tok = set_local_read_policy(allow_global=allow_global, allowed_dirs=merged)
    try:
        return extract_document_content(
            str(file_path),
            start_page=start_page,
            end_page=end_page,
            max_chars=max_chars,
        )
    finally:
        if tok is not None:
            reset_local_read_policy(tok)


def read_uploaded_file_meta(file_path: Path) -> dict[str, Any]:
    """读取与已上传文档伴生的 .meta.json 元数据（用于保留中文/原始文件名与页数摘要）。"""
    meta_path = file_path.parent / f"{file_path.name}.meta.json"
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@router.post("/image")
async def upload_multimodal_image(
    request: Request,
    file: UploadFile = File(...),
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """接收前端上传或粘贴的图片，校验真实图片魔数并落盘至隔离的 uploads/ 目录。"""
    settings = request.app.state.web_settings
    orig_name = Path(file.filename or "clipboard.png").name
    ext = Path(orig_name).suffix.lower() or ".png"
    if ext not in SUPPORTED_IMAGE_EXTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"不支持的图片格式 {ext}，支持 {sorted(SUPPORTED_IMAGE_EXTS)}。",
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="上传图片为空。")
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="单张图片不能超过 20 MB。")

    up_dir = settings.resolved_uploads_dir
    up_dir.mkdir(parents=True, exist_ok=True)
    saved_name = f"img_{uuid.uuid4().hex[:14]}{ext}"
    saved_path = (up_dir / saved_name).resolve()
    saved_path.relative_to(up_dir)
    saved_path.write_bytes(raw)

    try:
        meta = inspect_image_file(saved_path)
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"文件内容不是有效图片，已拒绝保存: {exc}",
        ) from exc

    return {
        "status": "ok",
        "image": {
            "image_id": saved_name,
            "filename": orig_name,
            "url": f"/api/uploads/image/{saved_name}",
            **meta,
        },
    }


@router.get("/image/{image_id}")
def serve_uploaded_image(
    image_id: str,
    request: Request,
    _user: dict[str, Any] = Depends(get_current_user),
) -> FileResponse:
    """安全回显已上传的多模态图片（严格单文件名 Path-Jail 防路径穿越）。"""
    clean_name = Path(image_id).name
    if clean_name != image_id or ".." in image_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="非法图片路径。")
    up_dir = request.app.state.web_settings.resolved_uploads_dir
    target = (up_dir / clean_name).resolve()
    try:
        target.relative_to(up_dir)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="越权访问图片目录。") from exc
    if not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="图片不存在。")
    mime, _ = mimetypes.guess_type(str(target))
    return FileResponse(str(target), media_type=mime or "image/png")


@router.post("/file")
async def upload_document_file(
    request: Request,
    file: UploadFile = File(...),
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """接收前端上传的科研文档（PDF / Word / Excel / PPTX / CSV / TeX / Markdown / 源码），校验结构后落盘至 uploads/。"""
    settings = request.app.state.web_settings
    orig_name = Path(file.filename or "document.txt").name.strip() or "document.txt"
    ext = Path(orig_name).suffix.lower()

    if ext in _LEGACY_OFFICE_HINTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"暂不支持旧版二进制 {ext} 格式，请在 Word/WPS/Excel 中另存为 {_LEGACY_OFFICE_HINTS[ext]} 后再上传。",
        )
    if ext not in SUPPORTED_DOCUMENT_EXTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"暂不支持的文件格式 {ext or '(无扩展名)'}。"
                "当前支持 PDF (.pdf)、Word (.docx)、Excel (.xlsx)、PPT (.pptx)、CSV/TSV、"
                "LaTeX (.tex/.bib)、Markdown (.md)、JSON/YAML、TXT 与常见科研代码文件。"
            ),
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="上传文件为空。")
    max_mb = max(1, int(getattr(settings, "max_upload_mb", 50) or 50))
    if len(raw) > max_mb * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"单个文件不能超过 {max_mb} MB。",
        )

    up_dir = settings.resolved_uploads_dir
    up_dir.mkdir(parents=True, exist_ok=True)
    saved_name = f"doc_{uuid.uuid4().hex[:14]}{ext}"
    saved_path = (up_dir / saved_name).resolve()
    saved_path.relative_to(up_dir)
    saved_path.write_bytes(raw)

    try:
        parsed = extract_uploaded_document_safe(
            saved_path,
            up_dir,
            start_page=1,
            end_page=6,
            max_chars=4000,
        )
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"文件损坏或格式解析失败，已拒绝保存：{exc}",
        ) from exc

    page_count = parsed.get("total_pages") if isinstance(parsed.get("total_pages"), int) else None
    slide_count = parsed.get("total_slides") if isinstance(parsed.get("total_slides"), int) else None
    sheet_count = len(parsed.get("sheets") or []) if ext == ".xlsx" else None
    file_meta: dict[str, Any] = {
        "file_id": saved_name,
        "filename": orig_name,
        "ext": ext,
        "size": len(raw),
        "format": str(parsed.get("format") or ext.lstrip(".") or "text"),
        "page_count": page_count,
        "slide_count": slide_count,
        "sheet_count": sheet_count,
        "url": f"/api/uploads/file/{saved_name}",
        "abs_path": str(saved_path),
    }

    sidecar_meta = {k: v for k, v in file_meta.items() if k != "abs_path"}
    meta_path = (up_dir / f"{saved_name}.meta.json").resolve()
    meta_path.relative_to(up_dir)
    meta_path.write_text(json.dumps(sidecar_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "status": "ok",
        "file": file_meta,
    }


@router.get("/file/{file_id}")
def serve_uploaded_file(
    file_id: str,
    request: Request,
    download: bool = Query(default=False),
    _user: dict[str, Any] = Depends(get_current_user),
) -> FileResponse:
    """安全回显或下载已上传的科研文档（严格单文件名 Path-Jail 防路径穿越）。"""
    clean_name = Path(file_id).name
    if clean_name != file_id or ".." in file_id or clean_name.lower().endswith(".meta.json"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="非法文件路径。")
    up_dir = request.app.state.web_settings.resolved_uploads_dir
    target = (up_dir / clean_name).resolve()
    try:
        target.relative_to(up_dir)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="越权访问上传目录。") from exc
    if not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="上传文件不存在。")

    mime, _ = mimetypes.guess_type(str(target))
    if target.suffix.lower() == ".pdf":
        media_type = "application/pdf"
    else:
        media_type = mime or "application/octet-stream"
    if download:
        meta = read_uploaded_file_meta(target)
        dl_name = str(meta.get("filename") or target.name)
        return FileResponse(str(target), media_type=media_type, filename=dl_name)
    return FileResponse(str(target), media_type=media_type)
