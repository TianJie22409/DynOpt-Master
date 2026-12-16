"""学术文献元数据核验（DOI / CrossRef / OpenAlex / arXiv）与 arXiv 一键下载入库工具（P2）。

核心价值：
    1. `verify_citation_doi`：核验真实 DOI、作者、年份、期刊并输出可信 BibTeX 与中文书名号引用，
       从源头消灭写论文时的幽灵引用；
    2. `download_and_ingest_arxiv`：按 arXiv 编号抓取官方元数据与 PDF，落盘至 `data/papers/`
       并立刻跑增量切块入本地 Hybrid RAG 文献库。
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional

import httpx
from agents import function_tool

from dynopt.config import get_settings
from dynopt.hitl import make_sdk_needs_approval_hook
from dynopt.knowledge.retrieval import format_paper_title
from dynopt.knowledge.tools import get_default_knowledge_base

_USER_AGENT = "DynOpt-Master/1.0 (Scientific Research Agent; mailto:dynopt@local)"
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>]+)", re.IGNORECASE)
_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:)?\b(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)\b",
    re.IGNORECASE,
)


def _normalize_arxiv_id(raw: str) -> Optional[str]:
    text = (raw or "").strip()
    m = _ARXIV_ID_RE.search(text)
    if not m:
        return None
    aid = m.group(1)
    return aid[:-4] if aid.lower().endswith(".pdf") else aid


def _sanitize_filename_with_spaces(title: str, fallback: str) -> str:
    clean = format_paper_title(title)
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip(" .")
    return clean[:120] if clean else fallback


def _make_bibtex_key(authors: list[str], year: Any, title: str) -> str:
    first_surname = "Paper"
    if authors:
        parts = re.findall(r"[A-Za-z]+", authors[0])
        if parts:
            first_surname = parts[-1]
    yr = str(year or "nd")
    words = [w for w in re.findall(r"[A-Za-z]{4,}", title) if w.lower() not in ("with", "from", "using", "based", "toward", "towards")]
    kw = words[0].capitalize() if words else "Work"
    return f"{first_surname}{yr}{kw}"


def _escape_bib_val(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "").replace("{", "").replace("}", "")).strip()
    for u, a in (("\u2013", "-"), ("\u2014", "-"), ("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"')):
        s = s.replace(u, a)
    for ch, rep in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(ch, rep)
    return s


def _build_bibtex(meta: dict[str, Any], *, key_override: Optional[str] = None) -> str:
    authors = meta.get("authors") or []
    title = _escape_bib_val(str(meta.get("title") or "Untitled"))
    year = meta.get("year") or ""
    venue = _escape_bib_val(str(meta.get("venue") or ""))
    volume = str(meta.get("volume") or "").strip()
    issue = str(meta.get("issue") or meta.get("number") or "").strip()
    pages = str(meta.get("pages") or "").strip()
    doi = str(meta.get("doi") or "").strip()
    arxiv_id = str(meta.get("arxiv_id") or "").strip()
    key = (key_override or "").strip() or _make_bibtex_key(authors, year, str(meta.get("title") or "Work"))
    entry_type = "article" if venue and "arxiv" not in venue.lower() else "misc"
    safe_authors = " and ".join(_escape_bib_val(a) for a in authors if a) if authors else "Unknown"
    lines = [
        f"@{entry_type}{{{key},",
        f"  title = {{{title}}},",
        f"  author = {{{safe_authors}}},",
    ]
    if year:
        lines.append(f"  year = {{{year}}},")
    if entry_type == "article" and venue:
        lines.append(f"  journal = {{{venue}}},")
    if volume:
        lines.append(f"  volume = {{{volume}}},")
    if issue:
        lines.append(f"  number = {{{issue}}},")
    if pages:
        lines.append(f"  pages = {{{pages}}},")
    if doi:
        lines.append(f"  doi = {{{doi}}},")
    if arxiv_id:
        lines.append(f"  eprint = {{{arxiv_id}}},")
        lines.append("  archivePrefix = {arXiv},")
    lines.append("}")
    return "\n".join(lines)


def _fetch_arxiv_metadata(arxiv_id: str, timeout: float = 15.0) -> Optional[dict[str, Any]]:
    with httpx.Client(timeout=timeout, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
        resp = client.get("https://export.arxiv.org/api/query", params={"id_list": arxiv_id})
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entry = root.find("atom:entry", ns)
    if entry is None:
        return None
    title = re.sub(r"\s+", " ", entry.findtext("atom:title", "", ns) or "").strip()
    if not title or title.lower() == "error":
        return None
    authors = [
        (a.findtext("atom:name", "", ns) or "").strip()
        for a in entry.findall("atom:author", ns)
    ]
    published = (entry.findtext("atom:published", "", ns) or "").strip()
    year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
    summary = re.sub(r"\s+", " ", entry.findtext("atom:summary", "", ns) or "").strip()
    url = (entry.findtext("atom:id", "", ns) or f"https://arxiv.org/abs/{arxiv_id}").strip()
    clean_title = format_paper_title(title)
    meta = {
        "source": "arxiv",
        "title": clean_title,
        "authors": [a for a in authors if a],
        "year": year,
        "venue": "arXiv",
        "doi": "",
        "arxiv_id": arxiv_id,
        "url": url,
        "abstract": summary[:600],
        "book_citation": f"《{clean_title}》（arXiv:{arxiv_id}，{year or 'preprint'}）",
    }
    meta["bibtex"] = _build_bibtex(meta)
    return meta


def _parse_crossref_item(item: dict[str, Any]) -> dict[str, Any]:
    titles = item.get("title") or []
    raw_title = str(titles[0] if titles else "").strip()
    clean_title = format_paper_title(raw_title)
    authors = []
    for a in (item.get("author") or [])[:10]:
        full = f"{a.get('given', '')} {a.get('family', '')}".strip()
        if full:
            authors.append(full)
    date_parts = (
        (item.get("published-print") or {}).get("date-parts")
        or (item.get("published-online") or {}).get("date-parts")
        or (item.get("issued") or {}).get("date-parts")
        or [[]]
    )
    year = date_parts[0][0] if date_parts and date_parts[0] else None
    container = item.get("container-title") or []
    venue = str(container[0] if container else "").strip()
    volume = str(item.get("volume") or "").strip()
    issue = str(item.get("issue") or "").strip()
    pages = str(item.get("page") or "").strip()
    doi = str(item.get("DOI") or "").strip()
    url = str(item.get("URL") or (f"https://doi.org/{doi}" if doi else "")).strip()
    meta = {
        "source": "crossref",
        "title": clean_title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "volume": volume,
        "issue": issue,
        "pages": pages,
        "doi": doi,
        "arxiv_id": "",
        "url": url,
        "book_citation": f"《{clean_title}》（{venue or 'DOI'}，{year or 'n.d.'}）",
    }
    meta["bibtex"] = _build_bibtex(meta)
    return meta


def verify_citation_metadata(query_or_doi: str, *, max_results: int = 3) -> dict[str, Any]:
    """核验 DOI、arXiv ID 或论文标题的真实官方元数据并生成 BibTeX。"""
    raw = (query_or_doi or "").strip()
    if not raw:
        return {"status": "error", "verified": False, "message": "请输入 DOI、arXiv 编号或论文标题。"}

    n = max(1, min(6, int(max_results)))
    errors: list[str] = []

    # 1. 精确 DOI 查询 CrossRef
    m_doi = _DOI_RE.search(raw)
    if m_doi:
        doi = m_doi.group(1).rstrip(".,;)")
        try:
            with httpx.Client(timeout=15.0, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
                resp = client.get(f"https://api.crossref.org/works/{doi}")
                resp.raise_for_status()
                item = (resp.json() or {}).get("message") or {}
            meta = _parse_crossref_item(item)
            return {"status": "ok", "verified": True, "query": raw, "matches": [meta]}
        except Exception as exc:
            errors.append(f"crossref_doi: {type(exc).__name__}: {exc}")

    # 2. 精确 arXiv ID 查询
    aid = _normalize_arxiv_id(raw)
    if aid and (len(raw) <= 64):
        try:
            meta = _fetch_arxiv_metadata(aid)
            if meta is not None:
                return {"status": "ok", "verified": True, "query": raw, "matches": [meta]}
        except Exception as exc:
            errors.append(f"arxiv_id: {type(exc).__name__}: {exc}")

    # 3. 标题检索 CrossRef -> OpenAlex 回退
    try:
        with httpx.Client(timeout=15.0, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
            resp = client.get(
                "https://api.crossref.org/works",
                params={"query.bibliographic": raw, "rows": n},
            )
            resp.raise_for_status()
            items = ((resp.json() or {}).get("message") or {}).get("items") or []
        matches = [_parse_crossref_item(it) for it in items[:n] if it.get("title")]
        if matches:
            return {"status": "ok", "verified": True, "query": raw, "matches": matches}
    except Exception as exc:
        errors.append(f"crossref_search: {type(exc).__name__}: {exc}")

    try:
        with httpx.Client(timeout=15.0, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
            resp = client.get("https://api.openalex.org/works", params={"search": raw, "per-page": n})
            resp.raise_for_status()
            works = (resp.json() or {}).get("results") or []
        matches = []
        for w in works[:n]:
            clean_title = format_paper_title(str(w.get("display_name") or ""))
            if not clean_title:
                continue
            authors = [str((a.get("author") or {}).get("display_name") or "") for a in (w.get("authorships") or [])[:8]]
            year = w.get("publication_year")
            doi_url = str(w.get("doi") or "")
            doi = doi_url.replace("https://doi.org/", "").strip()
            venue = str((((w.get("primary_location") or {}).get("source") or {}).get("display_name")) or "")
            biblio = w.get("biblio") or {}
            vol = str(biblio.get("volume") or "").strip()
            iss = str(biblio.get("issue") or "").strip()
            fp = str(biblio.get("first_page") or "").strip()
            lp = str(biblio.get("last_page") or "").strip()
            pages = f"{fp}-{lp}" if (fp and lp and fp != lp) else fp
            meta = {
                "source": "openalex",
                "title": clean_title,
                "authors": [a for a in authors if a],
                "year": year,
                "venue": venue,
                "volume": vol,
                "issue": iss,
                "pages": pages,
                "doi": doi,
                "arxiv_id": "",
                "url": doi_url or str(w.get("id") or ""),
                "cited_by_count": w.get("cited_by_count"),
                "book_citation": f"《{clean_title}》（{venue or 'OpenAlex'}，{year or 'n.d.'}）",
            }
            meta["bibtex"] = _build_bibtex(meta)
            matches.append(meta)
        if matches:
            return {"status": "ok", "verified": True, "query": raw, "matches": matches}
    except Exception as exc:
        errors.append(f"openalex: {type(exc).__name__}: {exc}")

    return {
        "status": "not_found_or_offline",
        "verified": False,
        "query": raw,
        "matches": [],
        "errors": errors,
        "message": "未能在线核验该文献元数据，严禁凭记忆编造 DOI 或 BibTeX。",
    }


def download_and_ingest_arxiv_paper(
    arxiv_id: str,
    *,
    ingest_to_rag: bool = True,
    target_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """下载指定 arXiv 论文官方 PDF 至本地文献目录，并自动切块入本地 Hybrid RAG 库。"""
    aid = _normalize_arxiv_id(arxiv_id)
    if not aid:
        return {"status": "error", "message": f"无法识别有效的 arXiv 编号：{arxiv_id!r}"}

    meta = _fetch_arxiv_metadata(aid)
    if meta is None:
        return {"status": "error", "message": f"未在 arXiv 找到编号为 {aid} 的论文。"}

    out_dir = (target_dir or (get_settings().resolved_data_dir / "papers")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _sanitize_filename_with_spaces(meta["title"], fallback=f"arXiv {aid}")
    pdf_path = out_dir / f"{stem}.pdf"

    pdf_url = f"https://arxiv.org/pdf/{aid}.pdf"
    with httpx.Client(timeout=60.0, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
        resp = client.get(pdf_url)
        resp.raise_for_status()
        content = resp.content
        if not content.startswith(b"%PDF"):
            return {"status": "error", "message": f"arXiv 返回内容不是有效 PDF（HTTP {resp.status_code}）。"}
        pdf_path.write_bytes(content)

    ingest_info: Optional[dict[str, Any]] = None
    if ingest_to_rag:
        kb = get_default_knowledge_base()
        res = kb.ingest_file(pdf_path, corpus_type="paper")
        ingest_info = res.model_dump(mode="json")

    return {
        "status": "ok",
        "arxiv_id": aid,
        "title": meta["title"],
        "book_citation": meta["book_citation"],
        "pdf_path": str(pdf_path),
        "bytes": len(content),
        "bibtex": meta["bibtex"],
        "rag_ingest": ingest_info,
    }


def _parse_openalex_work(w: dict[str, Any]) -> Optional[dict[str, Any]]:
    clean_title = format_paper_title(str(w.get("display_name") or ""))
    if not clean_title:
        return None
    authors = [
        str((a.get("author") or {}).get("display_name") or "")
        for a in (w.get("authorships") or [])[:10]
    ]
    year = w.get("publication_year")
    doi_url = str(w.get("doi") or "")
    doi = doi_url.replace("https://doi.org/", "").strip()
    venue = str((((w.get("primary_location") or {}).get("source") or {}).get("display_name")) or "").strip()
    biblio = w.get("biblio") or {}
    vol = str(biblio.get("volume") or "").strip()
    iss = str(biblio.get("issue") or "").strip()
    fp = str(biblio.get("first_page") or "").strip()
    lp = str(biblio.get("last_page") or "").strip()
    pages = f"{fp}-{lp}" if (fp and lp and fp != lp) else fp
    meta = {
        "source": "openalex",
        "title": clean_title,
        "authors": [a for a in authors if a],
        "year": year,
        "venue": venue,
        "volume": vol,
        "issue": iss,
        "pages": pages,
        "doi": doi,
        "arxiv_id": "",
        "url": doi_url or str(w.get("id") or ""),
        "cited_by_count": w.get("cited_by_count"),
        "book_citation": f"《{clean_title}》（{venue or 'OpenAlex'}，{year or 'n.d.'}）",
    }
    meta["bibtex"] = _build_bibtex(meta)
    return meta


def _search_arxiv_feed(query: str, *, min_year: Optional[int] = None, max_results: int = 8) -> list[dict[str, Any]]:
    with httpx.Client(timeout=15.0, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
        resp = client.get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max(1, min(20, int(max_results))),
                "sortBy": "relevance",
            },
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    results: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        title = re.sub(r"\s+", " ", entry.findtext("atom:title", "", ns) or "").strip()
        if not title or title.lower() == "error":
            continue
        published = (entry.findtext("atom:published", "", ns) or "").strip()
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        if min_year is not None and year is not None and year < min_year:
            continue
        authors = [
            (a.findtext("atom:name", "", ns) or "").strip()
            for a in entry.findall("atom:author", ns)
        ]
        url = (entry.findtext("atom:id", "", ns) or "").strip()
        aid = _normalize_arxiv_id(url) or ""
        summary = re.sub(r"\s+", " ", entry.findtext("atom:summary", "", ns) or "").strip()
        clean_title = format_paper_title(title)
        meta = {
            "source": "arxiv",
            "title": clean_title,
            "authors": [a for a in authors if a][:10],
            "year": year,
            "venue": "arXiv",
            "doi": "",
            "arxiv_id": aid,
            "url": url,
            "abstract": summary[:400],
            "book_citation": f"《{clean_title}》（arXiv:{aid or 'preprint'}，{year or 'preprint'}）",
        }
        meta["bibtex"] = _build_bibtex(meta)
        results.append(meta)
    return results


def search_academic_literature(
    query: str,
    *,
    journal_filter: str = "",
    min_year: Optional[int] = None,
    max_results: int = 10,
    sources: str = "all",
) -> dict[str, Any]:
    """多源联网学术检索（CrossRef / OpenAlex / arXiv / Google Scholar 网页发现），专用于补充近期前沿论文与目标期刊文献。

    每条结果均携带官方核验的标题、作者、年份、期刊、DOI 与可直接写入 `refs.bib` 的标准 BibTeX。
    """
    clean_q = (query or "").strip()
    clean_j = (journal_filter or "").strip()
    if not clean_q and not clean_j:
        return {"status": "error", "results": [], "message": "检索关键词 query 与目标期刊 journal_filter 不能同时为空。"}

    limit = max(1, min(25, int(max_results)))
    src_mode = (sources or "all").strip().lower()
    want_crossref = src_mode in ("all", "crossref", "journal")
    want_openalex = src_mode in ("all", "openalex", "scholar", "journal")
    want_arxiv = src_mode in ("all", "arxiv") and (not clean_j or "arxiv" in clean_j.lower())
    want_scholar_web = src_mode in ("scholar", "google_scholar")

    raw_items: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. CrossRef 官方期刊/DOI 库（支持精确 container-title 期刊过滤与近年过滤）
    if want_crossref:
        try:
            params: dict[str, Any] = {"rows": min(25, limit * 2)}
            if clean_q:
                params["query.bibliographic"] = clean_q
            if clean_j:
                params["query.container-title"] = clean_j
            if min_year is not None:
                params["filter"] = f"from-pub-date:{int(min_year)}-01-01"
            with httpx.Client(timeout=18.0, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
                resp = client.get("https://api.crossref.org/works", params=params)
                resp.raise_for_status()
                items = ((resp.json() or {}).get("message") or {}).get("items") or []
            for it in items:
                if not it.get("title"):
                    continue
                parsed = _parse_crossref_item(it)
                if min_year is not None and parsed.get("year") and int(parsed["year"]) < int(min_year):
                    continue
                raw_items.append(parsed)
        except Exception as exc:
            errors.append(f"crossref: {type(exc).__name__}: {exc}")

    # 2. OpenAlex 开放学术图谱（高覆盖、含被引数与期刊名，适合补足近期高引论文与目标期刊文献）
    if want_openalex:
        try:
            oa_query = f"{clean_q} {clean_j}".strip()
            oa_params: dict[str, Any] = {"search": oa_query, "per-page": min(25, limit * 2)}
            if min_year is not None:
                oa_params["filter"] = f"from_publication_date:{int(min_year)}-01-01"
            with httpx.Client(timeout=18.0, headers={"User-Agent": _USER_AGENT}, follow_redirects=True) as client:
                resp = client.get("https://api.openalex.org/works", params=oa_params)
                resp.raise_for_status()
                works = (resp.json() or {}).get("results") or []
            for w in works:
                parsed = _parse_openalex_work(w)
                if parsed is None:
                    continue
                if min_year is not None and parsed.get("year") and int(parsed["year"]) < int(min_year):
                    continue
                raw_items.append(parsed)
        except Exception as exc:
            errors.append(f"openalex: {type(exc).__name__}: {exc}")

    # 3. arXiv 最新预印本（未限定特定传统期刊时自动补充）
    if want_arxiv and clean_q:
        try:
            raw_items.extend(_search_arxiv_feed(clean_q, min_year=min_year, max_results=min(10, limit)))
        except Exception as exc:
            errors.append(f"arxiv: {type(exc).__name__}: {exc}")

    # 去重并按是否命中目标期刊 + 年份优先排序
    from dynopt.tools.paper import match_journal_name

    seen_keys: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for item in raw_items:
        doi_k = (item.get("doi") or "").strip().lower()
        title_k = re.sub(r"[^a-z0-9]+", "", (item.get("title") or "").lower())
        sig = doi_k or title_k
        if not sig or sig in seen_keys:
            continue
        seen_keys.add(sig)
        if clean_j:
            item["matches_target_journal"] = match_journal_name(str(item.get("venue") or ""), clean_j)
        deduped.append(item)

    if clean_j:
        # 严格优先展示命中目标期刊的论文
        deduped.sort(
            key=lambda it: (
                1 if it.get("matches_target_journal") else 0,
                int(it.get("year") or 0),
                int(it.get("cited_by_count") or 0),
            ),
            reverse=True,
        )

    final_results = deduped[:limit]
    scholar_web_hints: list[dict[str, Any]] = []
    if want_scholar_web or (not final_results):
        try:
            from dynopt.tools.web import run_web_search

            sq = f"{clean_q} {clean_j} {min_year or ''}".strip()
            ws_res = run_web_search(f"scholar {sq}", max_results=min(6, limit))
            scholar_web_hints = list(ws_res.get("results") or [])
        except Exception as exc:
            errors.append(f"scholar_web: {type(exc).__name__}: {exc}")

    target_hits = sum(1 for it in final_results if it.get("matches_target_journal")) if clean_j else 0
    return {
        "status": "ok" if (final_results or scholar_web_hints) else "empty_or_offline",
        "query": clean_q,
        "journal_filter": clean_j,
        "min_year": min_year,
        "count": len(final_results),
        "target_journal_match_count": target_hits,
        "results": final_results,
        "scholar_web_hints": scholar_web_hints,
        "errors": errors,
        "usage_note": (
            "每条 results 均含已核验的 bibtex，可直接传入 append_verified_bibtex 写入 refs.bib；"
            "若仅来自 scholar_web_hints，必须先调 verify_citation_doi 核验真实 DOI 再入 refs.bib。"
        ),
    }


@function_tool(strict_mode=False)
def search_academic_papers(
    query: str,
    journal_filter: str = "",
    min_year: Optional[int] = None,
    max_results: int = 10,
    sources: str = "all",
) -> str:
    """多源联网学术检索（CrossRef / OpenAlex / arXiv / Google Scholar 发现），用于补充近期相关论文与凑齐目标投稿期刊至少 8 篇相关引文。

    返回每篇论文的标题、作者、年份、期刊、DOI 与可直接写入 `refs.bib` 的标准 BibTeX。

    Args:
        query: 研究主题或英文学术关键词（例如 `"stochastic differential game impulse control stability"`）。
        journal_filter: 可选目标投稿期刊名称过滤（例如 `"Automatica"`、`"IEEE Transactions on Automatic Control"`、`"Acta Astronautica"`、`"Mathematics"`、`"Applied Mathematics and Optimization"`）。
        min_year: 可选起始发表年份（如 `2021`），用于定向检索近期相关论文。
        max_results: 最多返回的去重结果篇数（1~25，默认 10）。
        sources: 检索源范围：`all`（默认，联合 CrossRef + OpenAlex + arXiv）/ `crossref` / `openalex` / `arxiv` / `scholar`。
    """
    return json.dumps(
        search_academic_literature(
            query,
            journal_filter=journal_filter,
            min_year=min_year,
            max_results=max_results,
            sources=sources,
        ),
        ensure_ascii=False,
        indent=2,
    )


@function_tool(strict_mode=False)
def verify_citation_doi(query_or_doi: str, max_results: int = 3) -> str:
    """联网核验 DOI、arXiv 编号或论文标题的真实作者、年份、期刊并生成官方可信 BibTeX（防幽灵引用）。

    Args:
        query_or_doi: DOI（如 10.1109/...）、arXiv 编号（如 2401.12345）或论文英文/中文标题。
        max_results: 最多返回的候选核验条目数（1~6，默认 3）。
    """
    return json.dumps(verify_citation_metadata(query_or_doi, max_results=max_results), ensure_ascii=False, indent=2)


@function_tool(
    strict_mode=False,
    needs_approval=make_sdk_needs_approval_hook("download_and_ingest_arxiv"),
)
def download_and_ingest_arxiv(arxiv_id: str, ingest_to_rag: bool = True) -> str:
    """按 arXiv 编号下载官方 PDF 至本地文献库 `data/papers/`，并自动增量切块入 Hybrid RAG 供即时检索。

    Args:
        arxiv_id: arXiv 论文编号或链接（如 `2305.12345` 或 `https://arxiv.org/abs/2305.12345`）。
        ingest_to_rag: 下载后是否立即增量入库本地 RAG（默认 True）。
    """
    try:
        data = download_and_ingest_arxiv_paper(arxiv_id, ingest_to_rag=ingest_to_rag)
    except Exception as exc:
        data = {"status": "error", "arxiv_id": arxiv_id, "message": f"{type(exc).__name__}: {exc}"}
    return json.dumps(data, ensure_ascii=False, indent=2)
