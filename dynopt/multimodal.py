"""多模态图片输入编解码与视觉消息组装器（支持读图、论文公式截图与实验图件直传大模型）。"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

from PIL import Image

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def inspect_image_file(path: Path | str) -> dict[str, Any]:
    """用 Pillow 校验真实图片文件并提取宽高与格式元信息（拦截伪造后缀的非图片文件）。"""
    p = Path(path)
    with Image.open(p) as im:
        width, height = im.size
        fmt = (im.format or p.suffix.lstrip(".") or "PNG").upper()
    mime, _ = mimetypes.guess_type(str(p))
    if not mime or not mime.startswith("image/"):
        mime = f"image/{'jpeg' if fmt == 'JPG' else fmt.lower()}"
    return {
        "width": int(width),
        "height": int(height),
        "format": fmt,
        "mime_type": mime,
        "size_bytes": p.stat().st_size,
    }


def encode_image_to_data_url(path: Path | str, *, max_side: int = 1600) -> str:
    """将本地图片编码为 OpenAI Agents SDK / Chat Completions 兼容的 Base64 Data URL。

    大图自动温和等比缩放到 max_side 以内，避免超大图超出上游 API payload 限制。
    """
    p = Path(path)
    info = inspect_image_file(p)
    mime = info["mime_type"]

    raw_bytes = p.read_bytes()
    if max(info["width"], info["height"]) > max_side and info["format"] != "GIF":
        import io

        with Image.open(p) as im:
            im.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            save_fmt = "JPEG" if info["format"] in ("JPEG", "JPG") else "PNG"
            if save_fmt == "JPEG" and im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            im.save(buf, format=save_fmt, optimize=True)
            raw_bytes = buf.getvalue()
            mime = "image/jpeg" if save_fmt == "JPEG" else "image/png"

    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_multimodal_user_item(
    text: str,
    image_paths: list[Path | str],
    *,
    detail: str = "auto",
) -> dict[str, Any]:
    """构造 OpenAI Agents SDK 标准多模态用户消息项（文本 + 一张或多张 input_image）。"""
    content: list[dict[str, Any]] = []
    cleaned_text = (text or "").strip() or "请仔细阅读我上传的图片内容，提取关键公式、曲线或信息并回答。"
    content.append({"type": "input_text", "text": cleaned_text})

    for img_p in image_paths:
        p = Path(img_p)
        if not p.is_file():
            continue
        data_url = encode_image_to_data_url(p)
        content.append(
            {
                "type": "input_image",
                "image_url": data_url,
                "detail": detail,
            }
        )

    return {"role": "user", "content": content}
