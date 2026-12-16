"""多模态图片上传与安全预览路由（支持粘贴截图、拖拽上传与 Pillow 格式强校验）。"""

from __future__ import annotations

import mimetypes
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse

from app.routers.auth import get_current_user
from dynopt.multimodal import SUPPORTED_IMAGE_EXTS, inspect_image_file

router = APIRouter(prefix="/api/uploads", tags=["multimodal_uploads"])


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
