"""工作台内置浏览器路由（实时网页阅读抽取 + iframe 兼容判定 + 本机 Chrome/Edge 无头截图）。"""

from __future__ import annotations

import asyncio
import re
import subprocess
import uuid
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse
from lxml import html as lxml_html
from pydantic import BaseModel, Field

from app.routers.auth import get_current_user

router = APIRouter(prefix="/api/browser", tags=["browser"])

_CHROME_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)


class BrowserFetchBody(BaseModel):
    url: str = Field(min_length=4, max_length=2048)
    capture_screenshot: bool = False


def _normalize_http_url(raw: str) -> str:
    url = raw.strip()
    # 若显式声明了协议（如 file://、javascript:、ftp://），非 http/https 一律拒绝，绝不私自补 https://
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url) and not re.match(r"^https?://", url, flags=re.IGNORECASE):
        raise ValueError("仅支持合法的 http:// 或 https:// 网址。")
    if not re.match(r"^https?://", url, flags=re.IGNORECASE):
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("仅支持合法的 http:// 或 https:// 网址。")
    return url


def _detect_headless_browser() -> Optional[Path]:
    for cand in _CHROME_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def _extract_readable_html(raw_html: str, base_url: str) -> tuple[str, str, list[dict[str, str]]]:
    """用 lxml 安全解析网页标题、洁净正文与有效链接清单。"""
    if not raw_html.strip():
        return "", "", []
    try:
        doc = lxml_html.fromstring(raw_html)
    except Exception:
        cleaned = re.sub(r"<[^>]+>", " ", raw_html)
        return "", re.sub(r"\s+", " ", cleaned).strip()[:8000], []

    title_nodes = doc.xpath("//title/text()")
    title = title_nodes[0].strip() if title_nodes else ""

    # 先提取链接
    links: list[dict[str, str]] = []
    seen_href: set[str] = set()
    for a in doc.xpath("//a[@href]"):
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        abs_url = urljoin(base_url, href)
        if abs_url in seen_href or not abs_url.startswith(("http://", "https://")):
            continue
        seen_href.add(abs_url)
        label = " ".join(a.itertext()).strip()[:80]
        if label:
            links.append({"text": label, "url": abs_url})
        if len(links) >= 25:
            break

    # 移除脚本、样式、不可见节点
    for bad in doc.xpath("//script|//style|//noscript|//svg|//iframe"):
        parent = bad.getparent()
        if parent is not None:
            parent.remove(bad)

    raw_text = "\n".join(line.strip() for line in doc.text_content().splitlines() if line.strip())
    clean_text = re.sub(r"\n{3,}", "\n\n", raw_text)[:12000]
    return title, clean_text, links


def _capture_screenshot_sync(browser_exe: Path, url: str, out_png: Path) -> bool:
    cmd = [
        str(browser_exe),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        "--window-size=1280,820",
        f"--screenshot={out_png}",
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=18.0, check=False)
        return proc.returncode == 0 and out_png.is_file() and out_png.stat().st_size > 0
    except Exception:
        return False


@router.post("/fetch")
async def fetch_webpage(
    body: BrowserFetchBody,
    request: Request,
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """服务端抓取网页标题、正文与链接，判断 iframe 兼容性，并可选用本机 Chrome/Edge 拍真实截图。"""
    try:
        url = _normalize_http_url(body.url)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36"
    }
    parsed_host = (urlparse(url).hostname or "").lower()
    use_env_proxy = parsed_host not in ("127.0.0.1", "localhost", "::1")
    try:
        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=15.0,
            headers=headers,
            trust_env=use_env_proxy,
        ) as client:
            resp = await client.get(url)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"抓取网页失败：{type(exc).__name__}: {exc}",
        ) from exc

    final_url = str(resp.url)
    xfo = (resp.headers.get("x-frame-options") or "").lower()
    csp = (resp.headers.get("content-security-policy") or "").lower()
    iframe_blocked = ("deny" in xfo) or ("sameorigin" in xfo) or ("frame-ancestors 'none'" in csp) or ("frame-ancestors 'self'" in csp)

    ct = (resp.headers.get("content-type") or "").lower()
    if "html" in ct or not ct:
        title, text_content, links = _extract_readable_html(resp.text, final_url)
    else:
        title = final_url
        text_content = resp.text[:10000]
        links = []

    screenshot_url: Optional[str] = None
    if body.capture_screenshot:
        browser_exe = _detect_headless_browser()
        if browser_exe is not None:
            shots_dir = request.app.state.web_settings.resolved_browser_shots_dir
            shots_dir.mkdir(parents=True, exist_ok=True)
            shot_name = f"shot_{uuid.uuid4().hex[:12]}.png"
            out_png = (shots_dir / shot_name).resolve()
            ok = await asyncio.to_thread(_capture_screenshot_sync, browser_exe, final_url, out_png)
            if ok:
                screenshot_url = f"/api/browser/shot/{shot_name}"

    return {
        "status": "ok",
        "url": final_url,
        "http_status": resp.status_code,
        "title": title or final_url,
        "iframe_allowed": not iframe_blocked,
        "text_content": text_content,
        "links": links,
        "screenshot_url": screenshot_url,
    }


@router.get("/shot/{shot_name}")
def get_browser_screenshot(
    shot_name: str,
    request: Request,
    _user: dict[str, Any] = Depends(get_current_user),
) -> FileResponse:
    clean = Path(shot_name).name
    if clean != shot_name or ".." in shot_name:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="非法截图路径。")
    shots_dir = request.app.state.web_settings.resolved_browser_shots_dir
    target = (shots_dir / clean).resolve()
    try:
        target.relative_to(shots_dir)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="越权访问截图目录。") from exc
    if not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="截图不存在。")
    return FileResponse(str(target), media_type="image/png")
