"""Elsevier ScienceDirect 官方 API 检索与校园网订阅全文 XML 入库工具（纯 Python 内核，零 Web 依赖）。

核心设计（校园网合规 + 防封 IP + 直通本地 Hybrid RAG）：
    1. 严格仅调用 Elsevier 官方接口（`https://api.elsevier.com/content/search/sciencedirect` 与
       `https://api.elsevier.com/content/article/doi/{doi}?view=FULL`），绝不模拟爬虫或绕过验证码；
    2. 内置进程级请求节流（默认最小间隔 0.8s）与本地知识库去重检查（已入库文献直接返回本地记录，绝不重复拉取）；
    3. 默认 `trust_env=False` 直连校园网出口（避免本机 HTTP 代理将请求转发至海外 IP 导致校园订阅识别失败）；
       若遇到 TUN 全局代理拦截导致 403，返回清晰中文排障提示（指导将 `elsevier.com` 设为直连或填 `ELSEVIER_INSTTOKEN`）；
    4. 拉取官方全文 XML（XOCS / JATS）后解析标题、作者、期刊、年份、DOI、摘要与全部章节正文，
       按「论文标题空格命名」规范落盘至 `data/papers/<Title>.md` 并立即增量写入本地 Hybrid RAG（`knowledge.sqlite`），
       同时输出可直接用于 `refs.bib` 的核验 BibTeX。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import quote

import httpx
from agents import FunctionTool, function_tool

from dynopt.config import get_settings, mask_secret
from dynopt.hitl import HitlPolicy, make_sdk_needs_approval_hook
from dynopt.knowledge.retrieval import format_paper_title
from dynopt.knowledge.tools import get_default_knowledge_base
from dynopt.tools.academic import _escape_bib_val, _make_bibtex_key, _sanitize_filename_with_spaces

ELSEVIER_API_BASE = "https://api.elsevier.com"
_USER_AGENT = "DynOpt-Master/1.0 (Academic Non-Commercial TDM Research Client)"
_MIN_REQUEST_INTERVAL_SECONDS = 0.8

_RATE_LOCK = threading.Lock()
_LAST_REQUEST_MONOTONIC: float = 0.0

_DOI_EXTRACT_RE = re.compile(r"(10\.\d{4,9}/[^\s\"'<>?#]+)", re.IGNORECASE)
_PII_EXTRACT_RE = re.compile(r"\b(S[0-9X]{16}|B[0-9X]{16})\b", re.IGNORECASE)


def _throttle_elsevier_request() -> None:
    """线程安全礼貌限速：防止并发工具调用高频冲击 Elsevier 接口引发校园网 IP 风控。"""
    global _LAST_REQUEST_MONOTONIC
    min_gap = float(os.environ.get("DYNOPT_ELSEVIER_MIN_INTERVAL", str(_MIN_REQUEST_INTERVAL_SECONDS)) or 0.8)
    if min_gap <= 0:
        return
    with _RATE_LOCK:
        now = time.monotonic()
        wait = min_gap - (now - _LAST_REQUEST_MONOTONIC)
        if wait > 0:
            time.sleep(wait)
        _LAST_REQUEST_MONOTONIC = time.monotonic()


def _use_system_proxy_for_elsevier() -> bool:
    raw = (os.environ.get("ELSEVIER_USE_SYSTEM_PROXY") or "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def get_elsevier_provider_status() -> dict[str, Any]:
    """零网络调用返回 Elsevier 官方 API 配置状态（供看板与 + 菜单绿点展示，严格脱敏）。"""
    cfg = get_settings()
    key = cfg.resolved_elsevier_api_key
    inst = cfg.resolved_elsevier_insttoken
    return {
        "name": "elsevier_research",
        "display_name": "Elsevier ScienceDirect",
        "transport": "official_api",
        "enabled": bool(key),
        "connected": bool(key),
        "key_masked": mask_secret(key),
        "has_insttoken": bool(inst),
        "description": "校园网官方 ScienceDirect 检索与订阅全文 XML 直入本地 RAG",
        "error": None if key else "尚未在 .env 配置 ELSEVIER_API_KEY",
    }


def _build_elsevier_headers(*, accept: str = "application/json", content_type: Optional[str] = None) -> dict[str, str]:
    cfg = get_settings()
    api_key = cfg.resolved_elsevier_api_key
    if not api_key:
        raise RuntimeError(
            "未配置 ELSEVIER_API_KEY：请先在 https://dev.elsevier.com/ 免费申请 API Key 并写入项目根目录 .env。"
        )
    headers: dict[str, str] = {
        "X-ELS-APIKey": api_key,
        "Accept": accept,
        "User-Agent": _USER_AGENT,
    }
    inst = cfg.resolved_elsevier_insttoken
    if inst:
        headers["X-ELS-Insttoken"] = inst
    if content_type:
        headers["Content-Type"] = content_type
    return headers


def _diagnose_elsevier_http_error(resp: httpx.Response) -> dict[str, Any]:
    """将 Elsevier 401/403/429 响应转为精确可执行的中文诊断信息（绝不泄露明文密钥）。"""
    els_status = resp.headers.get("X-ELS-Status") or resp.headers.get("x-els-status") or ""
    code = resp.status_code
    body_preview = (resp.text or "").strip()[:260]
    if code in (401, 403):
        hint = (
            "Elsevier API Key 本身有效，但当前访问该资源被权限拦截（403 AUTHENTICATION_ERROR）。"
            "最常见原因：1) 电脑代理软件开启了全局或 TUN 模式，导致 api.elsevier.com 走了海外代理 IP 而非学校校园网 IP"
            "（请在代理规则中将 DOMAIN-SUFFIX,elsevier.com 与 DOMAIN-SUFFIX,sciencedirect.com 设为 DIRECT 直连）；"
            "2) 当前不在校园网且未开启学校 VPN，或未配置机构令牌 ELSEVIER_INSTTOKEN；"
            "3) 该目标期刊不在学校 ScienceDirect 订阅范围内。"
        )
    elif code == 429:
        hint = "触发 Elsevier 官方速率限额（HTTP 429），已自动停止继续请求以保护校园网 IP，请稍后再试。"
    elif code == 404:
        hint = "Elsevier 库中未找到该 DOI/PII 对应的文章（可能不是 Elsevier 旗下期刊，例如属于 IEEE / Springer / arXiv）。"
    else:
        hint = f"Elsevier 官方接口返回 HTTP {code}。"
    return {
        "status": "error",
        "http_status": code,
        "els_status": els_status,
        "diagnosis": hint,
        "raw_excerpt": body_preview,
    }


def _normalize_identifier(raw: str) -> tuple[Literal["doi", "pii"], str]:
    text = (raw or "").strip()
    if not text:
        raise ValueError("DOI 或 PII 不能为空。")
    m_doi = _DOI_EXTRACT_RE.search(text)
    if m_doi:
        return "doi", m_doi.group(1).rstrip(".,;)]}")
    m_pii = _PII_EXTRACT_RE.search(text)
    if m_pii:
        return "pii", m_pii.group(1).upper()
    raise ValueError(f"无法识别有效的 DOI（如 10.1016/...）或 ScienceDirect PII：{raw}")


def _build_article_bibtex(
    *,
    title: str,
    authors: list[str],
    journal: str,
    year: str,
    volume: str = "",
    pages: str = "",
    doi: str = "",
) -> tuple[str, str]:
    key = _make_bibtex_key(authors, year, title)
    lines = [
        f"@article{{{key},",
        f"  title = {{{_escape_bib_val(title)}}},",
    ]
    if authors:
        lines.append(f"  author = {{{_escape_bib_val(' and '.join(authors[:12]))}}},")
    if journal:
        lines.append(f"  journal = {{{_escape_bib_val(journal)}}},")
    if year:
        lines.append(f"  year = {{{_escape_bib_val(year)}}},")
    if volume:
        lines.append(f"  volume = {{{_escape_bib_val(volume)}}},")
    if pages:
        lines.append(f"  pages = {{{_escape_bib_val(pages)}}},")
    if doi:
        lines.append(f"  doi = {{{_escape_bib_val(doi)}}},")
    lines.append("}")
    return key, "\n".join(lines)


def _find_existing_local_doc(doi: str, title: str = "") -> Optional[dict[str, Any]]:
    """检查目标论文是否已在本地知识库入库（按规范化标题、路径或正文 DOI 匹配），避免重复请求 Elsevier。"""
    try:
        kb = get_default_knowledge_base()
        docs = kb.store.list_documents()
    except Exception:
        return None

    clean_doi = (doi or "").strip().lower()
    clean_title = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", format_paper_title(title or "").lower())
    for d in docs:
        cite_key = d.get("cite_key") if isinstance(d, dict) else getattr(d, "cite_key", "")
        src = str((d.get("source_path") if isinstance(d, dict) else getattr(d, "source_path", "")) or "")
        doc_title = str((d.get("title") if isinstance(d, dict) else getattr(d, "title", "")) or "")
        norm_doc_title = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", format_paper_title(doc_title).lower())
        if clean_title and norm_doc_title and clean_title == norm_doc_title:
            return {
                "cite_key": cite_key,
                "title": format_paper_title(doc_title),
                "source_path": src,
            }
        if clean_doi and clean_doi in src.lower():
            return {
                "cite_key": cite_key,
                "title": format_paper_title(doc_title),
                "source_path": src,
            }
        # 对由 Elsevier API 落盘的 .md 文献核查头部元数据中的 DOI（只读前 1KB，极快）
        if clean_doi and src.lower().endswith(".md"):
            try:
                p = Path(src)
                if p.is_file() and clean_doi in p.read_bytes()[:1200].decode("utf-8", errors="ignore").lower():
                    return {
                        "cite_key": cite_key,
                        "title": format_paper_title(doc_title),
                        "source_path": src,
                    }
            except Exception:
                pass
    return None


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _clean_inline_xml_text(elem: ET.Element) -> str:
    """将 Elsevier XML 段落元素递归展平为紧凑自然文本（保留上下标与公式内容，去除多余换行）。"""
    parts: list[str] = []
    if elem.text:
        parts.append(elem.text)
    for child in elem:
        cname = _local_tag(child.tag)
        if cname == "sup":
            inner = _clean_inline_xml_text(child).strip()
            if inner:
                parts.append(f"^{{{inner}}}")
        elif cname == "inf":
            inner = _clean_inline_xml_text(child).strip()
            if inner:
                parts.append(f"_{{{inner}}}")
        elif cname in ("cross-ref", "cross-refs"):
            inner = _clean_inline_xml_text(child).strip()
            if inner:
                parts.append(f"[{inner}]" if not inner.startswith("[") else inner)
        elif cname == "formula":
            inner = _clean_inline_xml_text(child).strip()
            if inner:
                parts.append(f" {inner} ")
        else:
            parts.append(_clean_inline_xml_text(child))
        if child.tail:
            parts.append(child.tail)
    text = "".join(parts)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _collect_sections_from_xml(node: ET.Element, *, depth: int = 2) -> list[tuple[int, str, list[str]]]:
    """递归解析 Elsevier `<ce:sections>` / `<ce:section>` 树，输出 `(heading_level, title, paragraphs)`。"""
    sections: list[tuple[int, str, list[str]]] = []
    for child in node:
        cname = _local_tag(child.tag)
        if cname == "section":
            sec_title = ""
            sec_label = ""
            paras: list[str] = []
            sub_sections: list[tuple[int, str, list[str]]] = []
            for sub in child:
                sname = _local_tag(sub.tag)
                if sname == "label":
                    sec_label = _clean_inline_xml_text(sub)
                elif sname == "section-title":
                    sec_title = _clean_inline_xml_text(sub)
                elif sname in ("para", "simple-para"):
                    ptxt = _clean_inline_xml_text(sub)
                    if ptxt:
                        paras.append(ptxt)
                elif sname == "section":
                    sub_sections.extend(_collect_sections_from_xml(child, depth=min(4, depth + 1)))
                    break
            full_heading = f"{sec_label} {sec_title}".strip() if sec_label and sec_title else (sec_title or sec_label)
            if full_heading or paras:
                sections.append((depth, full_heading or "Section", paras))
            if sub_sections:
                sections.extend(sub_sections)
        elif cname in ("sections", "body", "doc", "serial-item", "article", "converted-article", "originalText"):
            sections.extend(_collect_sections_from_xml(child, depth=depth))
    return sections


def parse_elsevier_article_xml(xml_bytes: bytes) -> dict[str, Any]:
    """将 Elsevier Article Retrieval API 返回的官方 XOCS/JATS XML 解析为结构化论文数据与 Markdown。"""
    root = ET.fromstring(xml_bytes)

    def _first_text(local_name: str) -> str:
        for el in root.iter():
            if _local_tag(el.tag) == local_name:
                txt = _clean_inline_xml_text(el)
                if txt:
                    return txt
        return ""

    title = _first_text("title")
    journal = _first_text("publicationName")
    cover_date = _first_text("coverDate")
    year_m = re.search(r"\b(19|20)\d{2}\b", cover_date)
    year = year_m.group(0) if year_m else ""
    volume = _first_text("volume")
    start_page = _first_text("startingPage")
    end_page = _first_text("endingPage")
    pages = f"{start_page}-{end_page}" if start_page and end_page else start_page
    doi = _first_text("doi")
    pii = _first_text("pii")
    open_access = _first_text("openaccess") in ("1", "true", "True")
    abstract = _first_text("description")

    # 作者列表（coredata 下可能有多个 <dc:creator>）
    authors: list[str] = []
    for el in root.iter():
        if _local_tag(el.tag) == "creator":
            name = _clean_inline_xml_text(el)
            if name and name not in authors:
                authors.append(name)

    # 关键词
    keywords: list[str] = []
    for el in root.iter():
        if _local_tag(el.tag) == "subject":
            kw = _clean_inline_xml_text(el)
            if kw and kw not in keywords:
                keywords.append(kw)

    # 全文正文分节解析（优先 <ce:sections>，兜底 <rawtext>）
    sections: list[tuple[int, str, list[str]]] = []
    for el in root.iter():
        if _local_tag(el.tag) == "sections":
            sections.extend(_collect_sections_from_xml(el, depth=2))
            break

    rawtext_fallback = ""
    if not sections:
        for el in root.iter():
            if _local_tag(el.tag) == "rawtext":
                rawtext_fallback = _clean_inline_xml_text(el)
                if rawtext_fallback:
                    break

    # 若 coredata 缺 abstract，尝试从 XML <ce:abstract> 补全
    if not abstract:
        for el in root.iter():
            if _local_tag(el.tag) == "abstract":
                abs_txt = _clean_inline_xml_text(el)
                if len(abs_txt) > 30:
                    abstract = abs_txt
                    break

    bib_key, bibtex = _build_article_bibtex(
        title=title or doi or pii,
        authors=authors,
        journal=journal,
        year=year,
        volume=volume,
        pages=pages,
        doi=doi,
    )

    body_char_count = sum(len(p) for _, _, ps in sections for p in ps) + len(rawtext_fallback)
    full_text_available = bool(sections and body_char_count >= 500) or len(rawtext_fallback) >= 800

    # 渲染成结构清晰、适配本地公式保护切块器与 BibTeX 溯源的 Markdown
    md_lines: list[str] = [
        f"# {title or doi or pii}",
        "",
        f"- Authors: {', '.join(authors) if authors else 'Unknown'}",
        f"- Journal: {journal or 'Elsevier ScienceDirect'}",
        f"- Year: {year or 'n.d.'}",
    ]
    if volume or pages:
        md_lines.append(f"- Volume/Pages: {volume}{(':' + pages) if pages else ''}")
    if doi:
        md_lines.append(f"- DOI: {doi}")
    if pii:
        md_lines.append(f"- PII: {pii}")
    if keywords:
        md_lines.append(f"- Keywords: {', '.join(keywords[:12])}")
    md_lines.append(f"- Source: Elsevier ScienceDirect Official API ({'Full Text XML' if full_text_available else 'Metadata/Abstract Only'})")
    md_lines.append("")
    if abstract:
        md_lines.extend(["## Abstract", "", abstract, ""])
    if sections:
        for level, heading, paras in sections:
            prefix = "#" * max(2, min(4, level))
            md_lines.append(f"{prefix} {heading}")
            md_lines.append("")
            for p in paras:
                md_lines.append(p)
                md_lines.append("")
    elif rawtext_fallback:
        md_lines.extend(["## Full Text", "", rawtext_fallback, ""])

    md_lines.extend(["## BibTeX", "", "```bibtex", bibtex, "```", ""])
    markdown_text = "\n".join(md_lines)

    return {
        "title": title,
        "display_title": f"《{format_paper_title(title)}》" if title else "",
        "authors": authors,
        "journal": journal,
        "year": year,
        "volume": volume,
        "pages": pages,
        "doi": doi,
        "pii": pii,
        "open_access": open_access,
        "keywords": keywords,
        "abstract": abstract,
        "section_count": len(sections),
        "body_char_count": body_char_count,
        "full_text_available": full_text_available,
        "bibtex_key": bib_key,
        "bibtex": bibtex,
        "markdown": markdown_text,
    }


def search_elsevier_papers_sync(
    query: str,
    *,
    journal_filter: Optional[str] = None,
    min_year: Optional[int] = None,
    limit: int = 8,
    open_access_only: bool = False,
) -> dict[str, Any]:
    """调用 Elsevier ScienceDirect 官方 Search API（支持期刊名、年份与 OA 过滤，带礼貌限速）。"""
    cleaned_q = (query or "").strip()
    if not cleaned_q:
        return {"status": "error", "message": "检索关键词不能为空。"}

    safe_limit = max(1, min(15, int(limit)))
    try:
        headers_put = _build_elsevier_headers(accept="application/json", content_type="application/json")
        headers_get = _build_elsevier_headers(accept="application/json")
    except RuntimeError as exc:
        return {"status": "error", "message": str(exc)}

    payload: dict[str, Any] = {
        "qs": cleaned_q,
        "display": {"show": safe_limit, "offset": 0},
    }
    if journal_filter and journal_filter.strip():
        payload["pub"] = journal_filter.strip()
    if min_year is not None and int(min_year) > 1900:
        payload["date"] = f"{int(min_year)}-2030"
    if open_access_only:
        payload["filters"] = {"openAccess": True}

    trust_env = _use_system_proxy_for_elsevier()
    raw_items: list[dict[str, Any]] = []
    total_found = 0
    used_endpoint = "sciencedirect_v2"

    try:
        with httpx.Client(timeout=20.0, trust_env=trust_env) as client:
            _throttle_elsevier_request()
            r = client.put(
                f"{ELSEVIER_API_BASE}/content/search/sciencedirect",
                json=payload,
                headers=headers_put,
            )
            if r.status_code == 200:
                body = r.json()
                total_found = int(body.get("resultsFound") or 0)
                for row in body.get("results") or []:
                    if not isinstance(row, dict):
                        continue
                    title = str(row.get("title") or "").strip()
                    authors_raw = row.get("authors") or []
                    authors: list[str] = []
                    for a in authors_raw:
                        if isinstance(a, dict) and a.get("name"):
                            authors.append(str(a["name"]).strip())
                        elif isinstance(a, str) and a.strip():
                            authors.append(a.strip())
                    pub = str(row.get("sourceTitle") or "").strip()
                    pub_date = str(row.get("publicationDate") or "").strip()
                    yr_m = re.search(r"\b(19|20)\d{2}\b", pub_date)
                    year = yr_m.group(0) if yr_m else ""
                    doi = str(row.get("doi") or "").strip()
                    pii = str(row.get("pii") or "").strip()
                    url = str(row.get("uri") or "").strip()
                    if not url and doi:
                        url = f"https://doi.org/{doi}"
                    pages_obj = row.get("pages") or {}
                    pages = ""
                    if isinstance(pages_obj, dict):
                        p1 = str(pages_obj.get("first") or "").strip()
                        p2 = str(pages_obj.get("last") or "").strip()
                        pages = f"{p1}-{p2}" if p1 and p2 else p1
                    volume = str(row.get("volumeIssue") or "").strip()
                    _, bibtex = _build_article_bibtex(
                        title=title or doi or pii,
                        authors=authors,
                        journal=pub,
                        year=year,
                        volume=volume,
                        pages=pages,
                        doi=doi,
                    )
                    existing = _find_existing_local_doc(doi, title)
                    raw_items.append(
                        {
                            "title": title,
                            "display_title": f"《{format_paper_title(title)}》" if title else "",
                            "authors": authors[:8],
                            "journal": pub,
                            "year": year,
                            "doi": doi,
                            "pii": pii,
                            "open_access": bool(row.get("openAccess")),
                            "url": url,
                            "already_in_local_kb": existing is not None,
                            "local_cite_key": existing.get("cite_key") if existing else None,
                            "bibtex": bibtex,
                        }
                    )
            else:
                # 若 v2 返回 403/404，尝试 v1 GET 兜底一次
                _throttle_elsevier_request()
                v1_q = cleaned_q
                if journal_filter and journal_filter.strip():
                    v1_q = f'{v1_q} AND pub-name("{journal_filter.strip()}")'
                r1 = client.get(
                    f"{ELSEVIER_API_BASE}/content/search/sciencedirect",
                    params={"query": v1_q, "count": safe_limit},
                    headers=headers_get,
                )
                if r1.status_code == 200:
                    used_endpoint = "sciencedirect_v1"
                    sr = r1.json().get("search-results", {})
                    total_found = int(sr.get("opensearch:totalResults") or 0)
                    for row in sr.get("entry") or []:
                        if not isinstance(row, dict) or row.get("error"):
                            continue
                        title = str(row.get("dc:title") or "").strip()
                        creator = str(row.get("dc:creator") or "").strip()
                        authors = [creator] if creator else []
                        pub = str(row.get("prism:publicationName") or "").strip()
                        pub_date = str(row.get("prism:coverDate") or "").strip()
                        yr_m = re.search(r"\b(19|20)\d{2}\b", pub_date)
                        year = yr_m.group(0) if yr_m else ""
                        if min_year is not None and year and int(year) < int(min_year):
                            continue
                        doi = str(row.get("prism:doi") or "").strip()
                        pii = str(row.get("pii") or "").strip()
                        teaser = str(row.get("prism:teaser") or "").strip()
                        _, bibtex = _build_article_bibtex(
                            title=title or doi or pii,
                            authors=authors,
                            journal=pub,
                            year=year,
                            doi=doi,
                        )
                        existing = _find_existing_local_doc(doi, title)
                        raw_items.append(
                            {
                                "title": title,
                                "display_title": f"《{format_paper_title(title)}》" if title else "",
                                "authors": authors,
                                "journal": pub,
                                "year": year,
                                "doi": doi,
                                "pii": pii,
                                "open_access": str(row.get("openaccess") or "") in ("1", "true", "True"),
                                "teaser": teaser[:400],
                                "url": f"https://doi.org/{doi}" if doi else "",
                                "already_in_local_kb": existing is not None,
                                "local_cite_key": existing.get("cite_key") if existing else None,
                                "bibtex": bibtex,
                            }
                        )
                else:
                    diag = _diagnose_elsevier_http_error(r)
                    diag["query"] = cleaned_q
                    diag["endpoint"] = "sciencedirect"
                    return diag
    except httpx.HTTPError as exc:
        return {
            "status": "error",
            "query": cleaned_q,
            "message": f"连接 Elsevier 官方接口失败：{type(exc).__name__}: {exc}",
        }

    return {
        "status": "ok",
        "provider": "elsevier_sciencedirect",
        "endpoint": used_endpoint,
        "query": cleaned_q,
        "journal_filter": journal_filter,
        "min_year": min_year,
        "total_found": total_found,
        "returned": len(raw_items),
        "results": raw_items,
        "next_step_hint": "挑出最相关的 1~3 篇后，可调用 fetch_and_ingest_elsevier_article(doi_or_pii=...) 按校园网订阅合法拉取全文 XML 并自动写入本地文献库。",
    }


def fetch_and_ingest_elsevier_article_sync(
    doi_or_pii: str,
    *,
    corpus_type: Literal["paper", "note", "textbook"] = "paper",
    papers_dir: Optional[Path] = None,
    force_refetch: bool = False,
) -> dict[str, Any]:
    """通过 Elsevier 官方 Article Retrieval API 拉取全文 XML，按标题命名落盘并立即入本地 Hybrid RAG。"""
    try:
        id_kind, clean_id = _normalize_identifier(doi_or_pii)
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}

    if not force_refetch and id_kind == "doi":
        existing = _find_existing_local_doc(clean_id)
        if existing is not None:
            return {
                "status": "already_indexed",
                "doi": clean_id,
                "cite_key": existing["cite_key"],
                "title": existing["title"],
                "display_title": f"《{existing['title']}》",
                "file_path": existing["source_path"],
                "message": "该论文已在本地科研文献库中，已跳过重复网络请求，可直接调用 search_research_literature 检索。",
            }

    try:
        headers = _build_elsevier_headers(accept="text/xml")
    except RuntimeError as exc:
        return {"status": "error", "message": str(exc)}

    encoded_id = quote(clean_id, safe="/")
    url = f"{ELSEVIER_API_BASE}/content/article/{id_kind}/{encoded_id}"
    trust_env = _use_system_proxy_for_elsevier()

    try:
        with httpx.Client(timeout=30.0, trust_env=trust_env) as client:
            _throttle_elsevier_request()
            resp = client.get(url, params={"view": "FULL"}, headers=headers)
    except httpx.HTTPError as exc:
        return {
            "status": "error",
            "identifier": clean_id,
            "message": f"请求 Elsevier 全文接口网络异常：{type(exc).__name__}: {exc}",
        }

    if resp.status_code != 200:
        diag = _diagnose_elsevier_http_error(resp)
        diag["identifier"] = clean_id
        diag["id_kind"] = id_kind
        return diag

    try:
        parsed = parse_elsevier_article_xml(resp.content)
    except ET.ParseError as exc:
        return {
            "status": "error",
            "identifier": clean_id,
            "message": f"Elsevier 返回的 XML 无法解析：{exc}",
        }

    # 按标题名再去重一次（防止同论文已用 PDF 形式存在本地库中）
    if not force_refetch and parsed.get("title"):
        existing_by_title = _find_existing_local_doc(parsed.get("doi") or clean_id, parsed["title"])
        if existing_by_title is not None:
            return {
                "status": "already_indexed",
                "doi": parsed.get("doi") or clean_id,
                "cite_key": existing_by_title["cite_key"],
                "title": existing_by_title["title"],
                "display_title": f"《{existing_by_title['title']}》",
                "file_path": existing_by_title["source_path"],
                "bibtex": parsed["bibtex"],
                "message": "本地科研文献库已有同名论文，已直接复用本地记录并附上核验 BibTeX。",
            }

    # 仅在确实拿到全文或足够完整摘要时落盘入库；若学校未订阅导致无正文，坦诚告知但仍返回 BibTeX 与摘要
    target_dir = (papers_dir or (get_settings().resolved_data_dir / "papers")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    fallback_name = re.sub(r"[^A-Za-z0-9]+", " ", clean_id).strip()
    safe_stem = _sanitize_filename_with_spaces(parsed.get("title") or "", fallback=fallback_name or "Elsevier Paper")
    md_path = target_dir / f"{safe_stem}.md"
    md_path.write_text(parsed["markdown"], encoding="utf-8")

    ingest_info: dict[str, Any] = {}
    try:
        kb = get_default_knowledge_base()
        ing = kb.ingest_file(
            md_path,
            corpus_type=corpus_type,
        )
        ingest_info = {
            "cite_key": ing.cite_key,
            "chunk_count": ing.chunk_count,
            "status": ing.status,
            "skipped": ing.status == "skipped_unchanged",
        }
    except Exception as exc:
        ingest_info = {"ingest_error": f"{type(exc).__name__}: {exc}"}

    return {
        "status": "ok" if parsed["full_text_available"] else "abstract_only",
        "full_text_available": parsed["full_text_available"],
        "title": parsed["title"],
        "display_title": parsed["display_title"],
        "authors": parsed["authors"][:10],
        "journal": parsed["journal"],
        "year": parsed["year"],
        "doi": parsed["doi"] or (clean_id if id_kind == "doi" else ""),
        "pii": parsed["pii"] or (clean_id if id_kind == "pii" else ""),
        "open_access": parsed["open_access"],
        "section_count": parsed["section_count"],
        "body_char_count": parsed["body_char_count"],
        "file_path": str(md_path),
        "bibtex_key": parsed["bibtex_key"],
        "bibtex": parsed["bibtex"],
        "rag_ingest": ingest_info,
        "note": (
            "已通过 Elsevier 官方 API 拉取全文 XML，按标题空格命名落盘并写入本地 Hybrid RAG 文献库。"
            if parsed["full_text_available"]
            else "已获取元数据与摘要并落盘入库，但该期刊当前未返回完整正文（可能未在学校订阅权限内）。"
        ),
    }


@function_tool(strict_mode=False)
def search_elsevier_literature(
    query: str,
    journal_filter: Optional[str] = None,
    min_year: Optional[int] = None,
    limit: int = 8,
    open_access_only: bool = False,
) -> str:
    """检索 Elsevier ScienceDirect 官方学术数据库（支持按目标期刊名、起始年份筛选并返回核验 BibTeX 与是否已在本地库）。

    Args:
        query: 英文科研检索词（如 "spacecraft rendezvous optimal control"、"impulsive control"）。
        journal_filter: 可选目标 Elsevier 期刊全称（如 "Advances in Space Research"、"Automatica"、"Acta Astronautica"）。
        min_year: 可选起始发表年份（如 2021）。
        limit: 返回条数（1~15，默认 8）。
        open_access_only: 是否仅返回 Open Access 论文（默认 False，校园网订阅下可查全库）。
    """
    res = search_elsevier_papers_sync(
        query,
        journal_filter=journal_filter,
        min_year=min_year,
        limit=limit,
        open_access_only=open_access_only,
    )
    return json.dumps(res, ensure_ascii=False, indent=2)


def make_fetch_elsevier_article_tool(hitl_policy: Optional[HitlPolicy] = None) -> FunctionTool:
    """创建受分级 HITL 保护的 Elsevier 官方全文 XML 拉取与本地 RAG 自动入库工具。"""
    pol = hitl_policy or HitlPolicy()

    @function_tool(
        name_override="fetch_and_ingest_elsevier_article",
        strict_mode=False,
        needs_approval=make_sdk_needs_approval_hook("fetch_and_ingest_elsevier_article", pol),
    )
    def _fetch_and_ingest_elsevier_article(
        doi_or_pii: str,
        corpus_type: Literal["paper", "note", "textbook"] = "paper",
    ) -> str:
        """通过 Elsevier 官方 Article Retrieval API 拉取校园网订阅全文 XML，按标题命名保存至 data/papers/ 并增量写入本地 Hybrid RAG。

        Args:
            doi_or_pii: Elsevier 论文 DOI（如 10.1016/j.asr.2025.01.001）或 ScienceDirect PII。
            corpus_type: 入库分仓（默认 paper）。
        """
        res = fetch_and_ingest_elsevier_article_sync(doi_or_pii, corpus_type=corpus_type)
        return json.dumps(res, ensure_ascii=False, indent=2)

    return _fetch_and_ingest_elsevier_article


__all__ = [
    "ELSEVIER_API_BASE",
    "fetch_and_ingest_elsevier_article_sync",
    "get_elsevier_provider_status",
    "make_fetch_elsevier_article_tool",
    "parse_elsevier_article_xml",
    "search_elsevier_literature",
    "search_elsevier_papers_sync",
]
