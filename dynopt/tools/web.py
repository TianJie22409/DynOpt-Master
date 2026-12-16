"""实时联网搜索与网页正文读取工具（P1 核心工具，纯 Python + httpx，零强制额外依赖）。

多引擎自动级联策略（web_search）：
    1. 若环境变量配了 `TAVILY_API_KEY` -> 优先 Tavily Search REST API；
    2. 若配了 `BOCHA_API_KEY` -> 优先博查 Web Search API；
    3. 若配了 `SERPER_API_KEY` -> 优先 Serper Google Search API；
    4. 零配置免费回退：
       - `topic="academic"`：聚合 OpenAlex Works API 与 arXiv Atom API；
       - `topic="general"`：DuckDuckGo HTML 检索（失败或空结果时自动回退 Wikipedia + OpenAlex）。

安全边界（fetch_webpage）：
    - 仅允许 `http://` 与 `https://` 协议；
    - 拦截本机回环与内网保留地址（SSRF 防护）；
    - 自动剥离 script/style/nav/svg 噪声并返回干净标题与正文。
"""

from __future__ import annotations

import html
import ipaddress
import json
import os
import re
import socket
import urllib.parse
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from agents import function_tool
from dotenv import dotenv_values

from dynopt.config import get_settings


def _get_search_api_key(env_name: str) -> str:
    """按三层配置优先级读取搜索服务 API Key（os.environ > 本地 .env > 共享 .env）。"""
    direct = os.environ.get(env_name, "").strip()
    if direct:
        return direct
    try:
        cfg = get_settings()
        # loaded_env_files 按从低优先级到高优先级存储，倒序查找即保证本地 .env 覆盖共享 .env
        for env_path in reversed(cfg.loaded_env_files):
            if env_path.exists():
                val = (dotenv_values(env_path).get(env_name) or "").strip()
                if val:
                    return val
    except Exception:
        pass
    return ""

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36 DynOpt-Master/1.0"
)


class _CleanTextHTMLParser(HTMLParser):
    """零依赖轻量 HTML 标题与正文抽取器。"""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "iframe", "template"}
    _BLOCK_TAGS = {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "li", "tr", "br", "pre", "blockquote"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._in_title:
            self.title_parts.append(data)
        if self._skip_depth == 0:
            self.text_parts.append(data)

    def get_result(self) -> tuple[str, str]:
        title = re.sub(r"\s+", " ", html.unescape("".join(self.title_parts))).strip()
        raw_text = html.unescape("".join(self.text_parts))
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw_text.splitlines()]
        cleaned = "\n".join(ln for ln in lines if ln)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return title, cleaned


class _DuckDuckGoHTMLParser(HTMLParser):
    """解析 DuckDuckGo HTML 接口返回的结果标题、链接与摘要。"""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._cur_title: list[str] = []
        self._cur_url: str = ""
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = str(attr_map.get("class") or "")
        if tag == "a" and "result__a" in cls:
            self._in_link = True
            self._cur_title = []
            raw_href = str(attr_map.get("href") or "")
            self._cur_url = _unwrap_ddg_url(raw_href)
        elif tag in ("a", "div", "span") and "result__snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            title = re.sub(r"\s+", " ", html.unescape("".join(self._cur_title))).strip()
            if title and self._cur_url:
                self.results.append({"title": title, "url": self._cur_url, "snippet": ""})
        elif self._in_snippet and tag in ("a", "div", "span"):
            self._in_snippet = False
            snippet = re.sub(r"\s+", " ", html.unescape("".join(self._cur_snippet))).strip()
            if self.results and snippet and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


def _unwrap_ddg_url(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in (parsed.netloc or "") and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return qs["uddg"][0]
    return href


def _validate_public_http_url(url: str, *, allow_private: bool = False) -> str:
    """校验 URL 必须为合法 http/https 且默认拒绝访问内网与回环地址（SSRF 防护）。"""
    clean = (url or "").strip()
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"仅允许访问 http:// 或 https:// 网页，收到非法地址：{clean!r}")
    host = (parsed.hostname or "").strip().lower()
    if not allow_private:
        if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") or host.endswith(".local"):
            raise ValueError(f"安全拦截：禁止通过联网抓取工具访问本机回环地址 {host!r}。")
        try:
            ip_obj = ipaddress.ip_address(host)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
                raise ValueError(f"安全拦截：禁止访问私有或保留网段地址 {host!r}。")
        except ValueError as exc:
            if "安全拦截" in str(exc):
                raise
            # 域名尝试解析核对（离线或 DNS 异常时放行交给实际请求超时处理）
            try:
                resolved = socket.gethostbyname(host)
                ip_obj = ipaddress.ip_address(resolved)
                if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                    raise ValueError(f"安全拦截：域名 {host!r} 解析至内网地址 {resolved}。")
            except OSError:
                pass
    return clean


def _search_tavily(query: str, max_results: int, timeout: float = 15.0) -> list[dict[str, Any]]:
    api_key = _get_search_api_key("TAVILY_API_KEY")
    if not api_key:
        return []
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
                "include_answer": False,
            },
        )
        resp.raise_for_status()
        data = resp.json()
    return [
        {
            "title": str(it.get("title") or "").strip(),
            "url": str(it.get("url") or "").strip(),
            "snippet": str(it.get("content") or "")[:400].strip(),
            "source": "tavily",
        }
        for it in data.get("results", [])[:max_results]
    ]


def _search_bocha(query: str, max_results: int, timeout: float = 15.0) -> list[dict[str, Any]]:
    api_key = _get_search_api_key("BOCHA_API_KEY")
    if not api_key:
        return []
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.post(
            "https://api.bochaai.com/v1/web-search",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"query": query, "count": max_results, "summary": True},
        )
        resp.raise_for_status()
        data = resp.json()
    pages = (data.get("data") or {}).get("webPages", {}).get("value", [])
    return [
        {
            "title": str(it.get("name") or "").strip(),
            "url": str(it.get("url") or "").strip(),
            "snippet": str(it.get("summary") or it.get("snippet") or "")[:400].strip(),
            "source": "bocha",
        }
        for it in pages[:max_results]
    ]


def _search_serper(query: str, max_results: int, timeout: float = 15.0) -> list[dict[str, Any]]:
    api_key = _get_search_api_key("SERPER_API_KEY")
    if not api_key:
        return []
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": api_key},
            json={"q": query, "num": max_results},
        )
        resp.raise_for_status()
        data = resp.json()
    return [
        {
            "title": str(it.get("title") or "").strip(),
            "url": str(it.get("link") or "").strip(),
            "snippet": str(it.get("snippet") or "")[:400].strip(),
            "source": "serper",
        }
        for it in data.get("organic", [])[:max_results]
    ]


def _search_openalex(query: str, max_results: int, timeout: float = 15.0) -> list[dict[str, Any]]:
    with httpx.Client(timeout=timeout, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
        resp = client.get(
            "https://api.openalex.org/works",
            params={"search": query, "per-page": max_results},
        )
        resp.raise_for_status()
        data = resp.json()
    out: list[dict[str, Any]] = []
    for w in data.get("results", [])[:max_results]:
        title = str(w.get("display_name") or "").strip()
        year = w.get("publication_year")
        doi = w.get("doi") or ""
        loc = w.get("primary_location") or {}
        url = str(loc.get("landing_page_url") or doi or w.get("id") or "")
        authors = [
            str((a.get("author") or {}).get("display_name") or "")
            for a in (w.get("authorships") or [])[:4]
        ]
        venue = str(((loc.get("source") or {}).get("display_name")) or "")
        cites = w.get("cited_by_count", 0)
        snippet = f"Authors: {', '.join(a for a in authors if a)} | Year: {year} | Venue: {venue or 'Preprint'} | Citations: {cites}"
        if title:
            out.append({"title": title, "url": url, "snippet": snippet, "doi": doi, "source": "openalex"})
    return out


def _search_arxiv_atom(query: str, max_results: int, timeout: float = 15.0) -> list[dict[str, Any]]:
    with httpx.Client(timeout=timeout, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
        resp = client.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f"all:{query}", "start": 0, "max_results": max_results},
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    out: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns)[:max_results]:
        title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
        url = (entry.findtext("atom:id", "", ns) or "").strip()
        summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()[:360]
        published = (entry.findtext("atom:published", "", ns) or "")[:10]
        if title and url:
            out.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": f"[{published}] {summary}",
                    "source": "arxiv",
                }
            )
    return out


def _search_duckduckgo(query: str, max_results: int, timeout: float = 15.0) -> list[dict[str, Any]]:
    with httpx.Client(timeout=timeout, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
        resp = client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
        )
        resp.raise_for_status()
        parser = _DuckDuckGoHTMLParser()
        parser.feed(resp.text)
    return [
        {**item, "source": "duckduckgo"}
        for item in parser.results[:max_results]
    ]


def _search_wikipedia(query: str, max_results: int, timeout: float = 12.0) -> list[dict[str, Any]]:
    lang = "zh" if re.search(r"[\u4e00-\u9fff]", query) else "en"
    with httpx.Client(timeout=timeout, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
        resp = client.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_results,
                "format": "json",
            },
        )
        resp.raise_for_status()
        data = resp.json()
    out: list[dict[str, Any]] = []
    for item in (data.get("query") or {}).get("search", [])[:max_results]:
        title = str(item.get("title") or "").strip()
        snippet = re.sub(r"<[^>]+>", "", html.unescape(str(item.get("snippet") or ""))).strip()
        if title:
            out.append(
                {
                    "title": title,
                    "url": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                    "snippet": snippet,
                    "source": f"wikipedia-{lang}",
                }
            )
    return out


def run_web_search(
    query: str,
    *,
    max_results: int = 6,
    topic: Literal["general", "academic"] = "general",
) -> dict[str, Any]:
    """核心联网搜索调度器（自动按配置密钥与免费多引擎级联回退）。"""
    clean_q = (query or "").strip()
    if not clean_q:
        return {"status": "error", "message": "检索关键词不能为空。", "results": []}
    n = max(1, min(12, int(max_results)))
    errors: list[str] = []

    if topic == "academic":
        backends = [
            ("openalex", _search_openalex),
            ("arxiv", _search_arxiv_atom),
            ("tavily", _search_tavily),
            ("bocha", _search_bocha),
            ("serper", _search_serper),
            ("duckduckgo", _search_duckduckgo),
        ]
    else:
        backends = [
            ("tavily", _search_tavily),
            ("bocha", _search_bocha),
            ("serper", _search_serper),
            ("duckduckgo", _search_duckduckgo),
            ("wikipedia", _search_wikipedia),
            ("openalex", _search_openalex),
        ]

    for provider_name, fn in backends:
        try:
            items = fn(clean_q, n)
            if items:
                return {
                    "status": "ok",
                    "provider": provider_name,
                    "query": clean_q,
                    "topic": topic,
                    "count": len(items),
                    "results": items,
                }
        except Exception as exc:
            errors.append(f"{provider_name}: {type(exc).__name__}: {exc}")

    return {
        "status": "offline_or_empty",
        "provider": "none",
        "query": clean_q,
        "topic": topic,
        "count": 0,
        "results": [],
        "errors": errors[:4],
        "message": "当前网络不可达或未检索到结果（可在 .env 配置 TAVILY_API_KEY / BOCHA_API_KEY / SERPER_API_KEY 提升实时搜索稳定性）。",
    }


def fetch_webpage_content(url: str, *, max_chars: int = 8000, allow_private: bool = False) -> dict[str, Any]:
    """抓取指定公开 http/https 网页并提取干净标题与正文。"""
    safe_url = _validate_public_http_url(url, allow_private=allow_private)
    limit = max(500, min(30000, int(max_chars)))
    with httpx.Client(
        timeout=18.0,
        headers={"User-Agent": _USER_AGENT},
        follow_redirects=True,
        trust_env=not allow_private,
    ) as client:
        resp = client.get(safe_url)
        resp.raise_for_status()
        ctype = (resp.headers.get("content-type") or "").lower()
        final_url = str(resp.url)
        body = resp.text

    if "html" in ctype or "<html" in body[:500].lower():
        parser = _CleanTextHTMLParser()
        parser.feed(body)
        title, text = parser.get_result()
    else:
        title = final_url
        text = body.strip()

    truncated = len(text) > limit
    return {
        "status": "ok",
        "url": final_url,
        "title": title or final_url,
        "content_type": ctype,
        "truncated": truncated,
        "total_chars": len(text),
        "content": text[:limit],
    }


@function_tool(strict_mode=False)
def web_search(
    query: str,
    max_results: int = 6,
    topic: Literal["general", "academic"] = "general",
) -> str:
    """实时联网搜索最新科研论文、技术文档、开源代码库或报错解决方案。

    当本地文献库未收录、用户询问最新研究进展、库 API 用法或现实事件时调用。
    支持 `topic="general"`（通用网页检索）与 `topic="academic"`（优先 OpenAlex / arXiv 学术检索）。

    Args:
        query: 检索关键词（中英文皆可）。
        max_results: 返回结果条数（1~12，默认 6）。
        topic: 检索领域模式（general 或 academic）。

    Returns:
        包含结果标题、链接与摘要的 JSON 字符串。
    """
    return json.dumps(run_web_search(query, max_results=max_results, topic=topic), ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def fetch_webpage(url: str, max_chars: int = 8000) -> str:
    """读取指定公开 http/https 网页或 arXiv 摘要页的干净标题与正文内容。

    Args:
        url: 公开网页地址（必须以 http:// 或 https:// 开头）。
        max_chars: 最大返回正文字符数（默认 8000）。

    Returns:
        包含网页标题、最终 URL 与正文的 JSON 字符串。
    """
    try:
        data = fetch_webpage_content(url, max_chars=max_chars)
    except Exception as exc:
        data = {"status": "error", "url": url, "message": f"{type(exc).__name__}: {exc}"}
    return json.dumps(data, ensure_ascii=False, indent=2)
