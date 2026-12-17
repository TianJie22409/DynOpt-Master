"""内置 `academic-mcp` 多源学术检索 stdio MCP 服务端（基于 mcp 2.x MCPServer，桥接官方 academic-mcp 18 大学术源）。

设计目的：
    - 官方 PyPI `academic-mcp`（LinXueyuanStdio/academic-mcp）底层尚依赖 `mcp 1.x` 的 `FastMCP`，
      在现代 `mcp 2.x`（`MCPServer`）环境直接 `python -m academic_mcp` 会触发 `ModuleNotFoundError`；
    - 本模块在不降级 `mcp 2.x`、不修改第三方 `site-packages` 的前提下，直接复用已安装的
      `academic_mcp.sources.*` 全部 18 个官方学术检索适配器（arXiv / CrossRef / Semantic Scholar /
      PubMed / PMC / bioRxiv / medRxiv / Google Scholar / IACR / ScienceDirect / Scopus / Springer /
      IEEE / ACM / WoS / JSTOR / ResearchGate / CORE），通过标准 MCP stdio 协议暴露 4 个简洁扁平工具：
      1. `academic_list_sources`: 查看 18 个学术源及当前密钥就绪状态（绝不泄露明文 Key）
      2. `academic_paper_search`: 并发检索指定学术源（默认 `auto` 自动精选免费稳定与已配 Key 源）
      3. `academic_paper_download`: 下载论文 PDF 至 `data/academic_mcp_downloads/`（可选同步入本地 RAG）
      4. `academic_paper_read`: 读取并提取指定论文正文文本（带字符上限防撑爆上下文）
    - 同时强制将 `loguru` 重定向到 `stderr`，彻底杜绝 Windows stdio JSON-RPC 帧污染，并自动将项目
      `.env` 中的 `ELSEVIER_API_KEY` 桥接给 `SCIENCEDIRECT_API_KEY` / `SCOPUS_API_KEY`。

启动方式（通常由 `mcp_servers.json` 自动拉起）：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe -B -m dynopt.mcp_client.academic_server
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

from dotenv import dotenv_values
from mcp.server.mcpserver import MCPServer

# 必须在导入 academic_mcp 之前把 loguru 严格绑定到 stderr，避免任何日志落到 stdout 破坏 MCP stdio 协议
try:
    from loguru import logger as _loguru_logger

    _loguru_logger.remove()
    _loguru_logger.add(sys.stderr, level="ERROR")
except Exception:
    pass


SOURCE_SPECS: dict[str, dict[str, Any]] = {
    "arxiv": {"label": "arXiv", "requires_key": None, "default_auto": True, "download": True},
    "crossref": {"label": "CrossRef", "requires_key": None, "default_auto": True, "download": False},
    "semantic": {"label": "Semantic Scholar", "requires_key": "SEMANTIC_SCHOLAR_API_KEY", "key_optional": True, "default_auto": True, "download": True},
    "pubmed": {"label": "PubMed", "requires_key": None, "default_auto": False, "download": True},
    "pmc": {"label": "PubMed Central (PMC)", "requires_key": None, "default_auto": False, "download": True},
    "biorxiv": {"label": "bioRxiv", "requires_key": None, "default_auto": False, "download": True},
    "medrxiv": {"label": "medRxiv", "requires_key": None, "default_auto": False, "download": True},
    "google_scholar": {"label": "Google Scholar", "requires_key": None, "default_auto": False, "download": False},
    "iacr": {"label": "IACR ePrint", "requires_key": None, "default_auto": False, "download": True},
    "sciencedirect": {"label": "Elsevier ScienceDirect", "requires_key": "SCIENCEDIRECT_API_KEY", "default_auto": False, "download": False},
    "scopus": {"label": "Elsevier Scopus", "requires_key": "SCOPUS_API_KEY", "default_auto": False, "download": False},
    "springer": {"label": "Springer Nature", "requires_key": "SPRINGER_API_KEY", "default_auto": False, "download": False},
    "ieee": {"label": "IEEE Xplore", "requires_key": "IEEE_API_KEY", "default_auto": False, "download": False},
    "acm": {"label": "ACM Digital Library", "requires_key": None, "default_auto": False, "download": False},
    "wos": {"label": "Web of Science", "requires_key": "WOS_API_KEY", "default_auto": False, "download": False},
    "jstor": {"label": "JSTOR", "requires_key": None, "default_auto": False, "download": False},
    "researchgate": {"label": "ResearchGate", "requires_key": None, "default_auto": False, "download": False},
    "core": {"label": "CORE", "requires_key": "CORE_API_KEY", "default_auto": False, "download": False},
}

_SOURCE_ALIASES: dict[str, str] = {
    "s2": "semantic",
    "semantic_scholar": "semantic",
    "semanticscholar": "semantic",
    "scholar": "google_scholar",
    "googlescholar": "google_scholar",
    "gs": "google_scholar",
    "elsevier": "sciencedirect",
    "sd": "sciencedirect",
    "ieeexplore": "ieee",
    "ieee_xplore": "ieee",
}

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _bootstrap_env_keys() -> None:
    """安全加载项目 `.env` 中的学术 API 密钥，并将 `ELSEVIER_API_KEY` 自动桥接给 ScienceDirect/Scopus。"""
    env_file = _PROJECT_ROOT / ".env"
    if env_file.is_file():
        try:
            vals = dotenv_values(env_file)
            for k in (
                "ELSEVIER_API_KEY",
                "SCIENCEDIRECT_API_KEY",
                "SCOPUS_API_KEY",
                "IEEE_API_KEY",
                "SPRINGER_API_KEY",
                "SEMANTIC_SCHOLAR_API_KEY",
                "CORE_API_KEY",
                "WOS_API_KEY",
                "ACADEMIC_MCP_DOWNLOAD_PATH",
                "ACADEMIC_MCP_ENABLED_SOURCES",
                "ACADEMIC_MCP_DISABLED_SOURCES",
            ):
                v = vals.get(k)
                if v and not os.environ.get(k):
                    os.environ[k] = str(v).strip()
        except Exception:
            pass

    els = os.environ.get("ELSEVIER_API_KEY", "").strip()
    if els:
        os.environ.setdefault("SCIENCEDIRECT_API_KEY", els)
        os.environ.setdefault("SCOPUS_API_KEY", els)


def _resolve_download_dir() -> Path:
    raw = os.environ.get("ACADEMIC_MCP_DOWNLOAD_PATH", "").strip()
    if raw:
        p = Path(raw).expanduser().resolve()
    else:
        p = (_PROJECT_ROOT / "data" / "academic_mcp_downloads").resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_searchers() -> tuple[dict[str, Any], Optional[str]]:
    """延迟加载已安装的 `academic-mcp` 全部 18 个检索适配器，缺失时返回可读报错信息。"""
    _bootstrap_env_keys()
    try:
        from academic_mcp.sources.acm import ACMSearcher
        from academic_mcp.sources.arxiv import ArxivSearcher
        from academic_mcp.sources.biorxiv import BioRxivSearcher
        from academic_mcp.sources.core import CORESearcher
        from academic_mcp.sources.crossref import CrossRefSearcher
        from academic_mcp.sources.google_scholar import GoogleScholarSearcher
        from academic_mcp.sources.iacr import IACRSearcher
        from academic_mcp.sources.ieee import IEEESearcher
        from academic_mcp.sources.jstor import JSTORSearcher
        from academic_mcp.sources.medrxiv import MedRxivSearcher
        from academic_mcp.sources.pmc import PMCSearcher
        from academic_mcp.sources.pubmed import PubMedSearcher
        from academic_mcp.sources.researchgate import ResearchGateSearcher
        from academic_mcp.sources.sciencedirect import ScienceDirectSearcher
        from academic_mcp.sources.scopus import ScopusSearcher
        from academic_mcp.sources.semantic import SemanticSearcher
        from academic_mcp.sources.springer import SpringerSearcher
        from academic_mcp.sources.wos import WOSSearcher
    except ImportError as exc:
        return {}, f"未安装 academic-mcp 包（请运行 pip install academic-mcp）：{exc}"

    all_map: dict[str, Any] = {
        "arxiv": ArxivSearcher(),
        "pubmed": PubMedSearcher(),
        "pmc": PMCSearcher(),
        "biorxiv": BioRxivSearcher(),
        "medrxiv": MedRxivSearcher(),
        "google_scholar": GoogleScholarSearcher(),
        "iacr": IACRSearcher(),
        "semantic": SemanticSearcher(),
        "crossref": CrossRefSearcher(),
        "sciencedirect": ScienceDirectSearcher(),
        "springer": SpringerSearcher(),
        "ieee": IEEESearcher(),
        "scopus": ScopusSearcher(),
        "acm": ACMSearcher(),
        "wos": WOSSearcher(),
        "jstor": JSTORSearcher(),
        "researchgate": ResearchGateSearcher(),
        "core": CORESearcher(),
    }

    enabled_str = os.environ.get("ACADEMIC_MCP_ENABLED_SOURCES", "").strip()
    disabled_str = os.environ.get("ACADEMIC_MCP_DISABLED_SOURCES", "").strip()
    if enabled_str:
        allow = {_normalize_source_name(s) for s in enabled_str.split(",") if s.strip()}
        return {k: v for k, v in all_map.items() if k in allow}, None
    if disabled_str:
        deny = {_normalize_source_name(s) for s in disabled_str.split(",") if s.strip()}
        return {k: v for k, v in all_map.items() if k not in deny}, None
    return all_map, None


def _normalize_source_name(name: str) -> str:
    clean = (name or "").strip().lower().replace("-", "_")
    return _SOURCE_ALIASES.get(clean, clean)


def _select_sources(raw_sources: str, available: dict[str, Any]) -> tuple[list[str], list[str]]:
    """解析用户/模型请求的学术源列表；'auto' 或空串自动精选免费高稳源 + 已配 Key 出版商源。"""
    clean = (raw_sources or "").strip().lower()
    if not clean or clean == "auto":
        picked = [k for k in ("crossref", "semantic", "arxiv") if k in available]
        for keyed_src, env_var in (
            ("sciencedirect", "SCIENCEDIRECT_API_KEY"),
            ("ieee", "IEEE_API_KEY"),
            ("springer", "SPRINGER_API_KEY"),
        ):
            if keyed_src in available and os.environ.get(env_var, "").strip():
                picked.append(keyed_src)
        return picked or list(available.keys())[:3], []

    if clean == "all":
        return list(available.keys()), []

    selected: list[str] = []
    invalid: list[str] = []
    for part in re.split(r"[,;\s]+", clean):
        if not part:
            continue
        norm = _normalize_source_name(part)
        if norm in available:
            if norm not in selected:
                selected.append(norm)
        else:
            invalid.append(part)
    return selected, invalid


def _serialize_paper(paper: Any, default_source: str) -> dict[str, Any]:
    """将 academic_mcp.types.Paper 对象转为紧凑 JSON 字典，避免单条结果过长。"""
    pub = getattr(paper, "published_date", None)
    pub_str = ""
    if pub is not None:
        try:
            pub_str = pub.strftime("%Y-%m-%d")
        except Exception:
            pub_str = str(pub)[:10]

    authors_raw = getattr(paper, "authors", None) or []
    authors = [str(a).strip() for a in authors_raw if str(a).strip()][:8]
    abstract = re.sub(r"\s+", " ", str(getattr(paper, "abstract", "") or "")).strip()
    extra = getattr(paper, "extra", None)
    venue = ""
    if isinstance(extra, dict):
        venue = str(extra.get("publication") or extra.get("journal") or extra.get("venue") or "").strip()

    return {
        "source": str(getattr(paper, "source", "") or default_source),
        "paper_id": str(getattr(paper, "paper_id", "") or ""),
        "title": re.sub(r"\s+", " ", str(getattr(paper, "title", "") or "")).strip(),
        "authors": authors,
        "published_date": pub_str,
        "venue": venue,
        "doi": str(getattr(paper, "doi", "") or "").strip(),
        "citations": int(getattr(paper, "citations", 0) or 0),
        "url": str(getattr(paper, "url", "") or "").strip(),
        "pdf_url": str(getattr(paper, "pdf_url", "") or "").strip(),
        "abstract": abstract[:700],
    }


def _deduplicate_papers(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_dois: set[str] = set()
    seen_titles: set[str] = set()
    out: list[dict[str, Any]] = []
    for p in papers:
        doi = p.get("doi", "").lower().strip()
        title_key = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", p.get("title", "").lower())
        if doi and doi in seen_dois:
            continue
        if title_key and len(title_key) >= 12 and title_key in seen_titles:
            continue
        if doi:
            seen_dois.add(doi)
        if title_key and len(title_key) >= 12:
            seen_titles.add(title_key)
        out.append(p)
    return out


_SEARCHERS_CACHE: Optional[dict[str, Any]] = None
_SEARCHERS_ERR: Optional[str] = None


def _get_searchers() -> tuple[dict[str, Any], Optional[str]]:
    global _SEARCHERS_CACHE, _SEARCHERS_ERR
    if _SEARCHERS_CACHE is None and _SEARCHERS_ERR is None:
        _SEARCHERS_CACHE, _SEARCHERS_ERR = _load_searchers()
    return _SEARCHERS_CACHE or {}, _SEARCHERS_ERR


mcp_server = MCPServer("academic_mcp")


@mcp_server.tool()
async def academic_list_sources() -> str:
    """List all 18 academic platforms supported by academic-mcp and whether their optional API keys are configured."""
    searchers, err = _get_searchers()
    if err:
        return json.dumps({"status": "error", "message": err}, ensure_ascii=False)

    items: list[dict[str, Any]] = []
    for name in sorted(searchers.keys()):
        spec = SOURCE_SPECS.get(name, {})
        key_env = spec.get("requires_key")
        key_opt = bool(spec.get("key_optional", False))
        key_present = bool(os.environ.get(key_env, "").strip()) if key_env else True
        ready = True if (not key_env or key_opt or key_present) else False
        items.append(
            {
                "source": name,
                "label": spec.get("label", name),
                "ready": ready,
                "requires_api_key": key_env if (key_env and not key_opt) else None,
                "optional_api_key": key_env if (key_env and key_opt) else None,
                "api_key_configured": key_present if key_env else None,
                "supports_pdf_download": bool(spec.get("download", False)),
            }
        )
    return json.dumps(
        {
            "status": "ok",
            "download_dir": str(_resolve_download_dir()),
            "total_sources": len(items),
            "ready_sources": [i["source"] for i in items if i["ready"]],
            "sources": items,
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp_server.tool()
async def academic_paper_search(
    query: str,
    sources: str = "auto",
    max_results: int = 5,
    year: str = "",
) -> str:
    """Search academic papers concurrently across multiple platforms via academic-mcp.

    Args:
        query: English or Chinese search keywords (1-500 chars), e.g. 'spacecraft rendezvous optimal control'.
        sources: Comma-separated source names or 'auto' (default 'auto' queries CrossRef, Semantic Scholar, arXiv,
            plus any keyed publisher such as ScienceDirect/IEEE/Springer). Full list: arxiv, crossref, semantic,
            pubmed, pmc, biorxiv, medrxiv, google_scholar, iacr, sciencedirect, scopus, springer, ieee, acm,
            wos, jstor, researchgate, core.
        max_results: Max results per source (1 to 15, default 5).
        year: Optional year filter (used by Semantic Scholar, e.g. '2023', '2020-2026', '2022-').
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return json.dumps({"status": "error", "message": "query cannot be empty"}, ensure_ascii=False)

    searchers, err = _get_searchers()
    if err:
        return json.dumps({"status": "error", "message": err}, ensure_ascii=False)

    picked, invalid = _select_sources(sources, searchers)
    if not picked:
        return json.dumps(
            {
                "status": "error",
                "message": f"未匹配到有效学术源：{invalid}。可用源：{', '.join(sorted(searchers.keys()))}",
            },
            ensure_ascii=False,
        )

    safe_max = max(1, min(15, int(max_results)))
    clean_year = (year or "").strip() or None

    async def _run_one(src_name: str) -> tuple[str, list[dict[str, Any]], Optional[str]]:
        searcher = searchers[src_name]
        spec = SOURCE_SPECS.get(src_name, {})
        req_key = spec.get("requires_key")
        if req_key and not spec.get("key_optional") and not os.environ.get(req_key, "").strip():
            return src_name, [], f"missing_api_key ({req_key})"

        def _invoke() -> list[Any]:
            if src_name == "semantic":
                return searcher.search(clean_q, year=clean_year, max_results=safe_max)
            if src_name == "iacr":
                return searcher.search(clean_q, max_results=safe_max, fetch_details=True)
            return searcher.search(clean_q, max_results=safe_max)

        try:
            raw_list = await asyncio.wait_for(asyncio.to_thread(_invoke), timeout=15.0)
            out_items: list[dict[str, Any]] = []
            for item in raw_list or []:
                if item is None or (isinstance(item, dict) and "error" in item):
                    continue
                ser = _serialize_paper(item, src_name)
                if ser["title"]:
                    out_items.append(ser)
            return src_name, out_items, None
        except asyncio.TimeoutError:
            return src_name, [], "timeout (15s)"
        except Exception as exc:
            return src_name, [], f"{type(exc).__name__}: {exc}"

    results = await asyncio.gather(*[_run_one(s) for s in picked])
    all_papers: list[dict[str, Any]] = []
    source_summary: dict[str, Any] = {}
    for src_name, items, s_err in results:
        if s_err:
            source_summary[src_name] = {"count": 0, "error": s_err}
        else:
            source_summary[src_name] = {"count": len(items)}
            all_papers.extend(items)

    deduped = _deduplicate_papers(all_papers)
    return json.dumps(
        {
            "status": "ok",
            "query": clean_q,
            "sources_queried": picked,
            "ignored_sources": invalid,
            "source_summary": source_summary,
            "total_unique": len(deduped),
            "papers": deduped[:40],
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp_server.tool()
async def academic_paper_download(
    source: str,
    paper_id: str,
    ingest_to_rag: bool = False,
) -> str:
    """Download a paper PDF via academic-mcp into the local downloads directory.

    Args:
        source: Source platform name (e.g. 'arxiv', 'pubmed', 'biorxiv', 'medrxiv', 'iacr', 'semantic').
        paper_id: Paper identifier for that platform (e.g. arXiv ID '2306.04542', PMID '32790614',
            or Semantic Scholar 'DOI:10.18653/v1/N18-3011').
        ingest_to_rag: If True, automatically ingest the downloaded PDF into DynOpt-Master's local Hybrid RAG.
    """
    searchers, err = _get_searchers()
    if err:
        return json.dumps({"status": "error", "message": err}, ensure_ascii=False)

    src_name = _normalize_source_name(source)
    clean_id = (paper_id or "").strip()
    if src_name not in searchers:
        return json.dumps(
            {"status": "error", "message": f"未知学术源 '{source}'。可用源：{', '.join(sorted(searchers.keys()))}"},
            ensure_ascii=False,
        )
    if not clean_id:
        return json.dumps({"status": "error", "message": "paper_id cannot be empty"}, ensure_ascii=False)

    save_dir = _resolve_download_dir()
    searcher = searchers[src_name]
    try:
        saved = await asyncio.wait_for(
            asyncio.to_thread(searcher.download_pdf, clean_id, str(save_dir)),
            timeout=45.0,
        )
    except Exception as exc:
        return json.dumps(
            {"status": "error", "source": src_name, "paper_id": clean_id, "message": f"{type(exc).__name__}: {exc}"},
            ensure_ascii=False,
        )

    saved_str = str(saved or "").strip()
    saved_path = Path(saved_str).resolve() if saved_str and Path(saved_str).exists() else None
    result: dict[str, Any] = {
        "status": "ok" if saved_path and saved_path.is_file() else "warning",
        "source": src_name,
        "paper_id": clean_id,
        "file_path": str(saved_path) if saved_path else saved_str,
    }

    if ingest_to_rag and saved_path and saved_path.is_file():
        try:
            from dynopt.knowledge.tools import get_default_knowledge_base

            rec = get_default_knowledge_base().ingest_file(saved_path, corpus_type="paper")
            result["rag_ingested"] = True
            result["rag_doc_id"] = getattr(rec, "doc_id", None)
        except Exception as exc:
            result["rag_ingested"] = False
            result["rag_error"] = f"{type(exc).__name__}: {exc}"

    return json.dumps(result, ensure_ascii=False, indent=2)


@mcp_server.tool()
async def academic_paper_read(
    source: str,
    paper_id: str,
    max_chars: int = 12000,
) -> str:
    """Download (if needed) and extract readable text from a paper via academic-mcp.

    Args:
        source: Source platform name (e.g. 'arxiv', 'pubmed', 'biorxiv', 'medrxiv', 'iacr', 'semantic', 'crossref').
        paper_id: Paper identifier for that platform.
        max_chars: Maximum characters of extracted text to return (1000 to 30000, default 12000).
    """
    searchers, err = _get_searchers()
    if err:
        return json.dumps({"status": "error", "message": err}, ensure_ascii=False)

    src_name = _normalize_source_name(source)
    clean_id = (paper_id or "").strip()
    if src_name not in searchers:
        return json.dumps(
            {"status": "error", "message": f"未知学术源 '{source}'。可用源：{', '.join(sorted(searchers.keys()))}"},
            ensure_ascii=False,
        )
    if not clean_id:
        return json.dumps({"status": "error", "message": "paper_id cannot be empty"}, ensure_ascii=False)

    save_dir = _resolve_download_dir()
    limit = max(1000, min(30000, int(max_chars)))
    searcher = searchers[src_name]
    try:
        text = await asyncio.wait_for(
            asyncio.to_thread(searcher.read_paper, clean_id, str(save_dir)),
            timeout=60.0,
        )
    except Exception as exc:
        return json.dumps(
            {"status": "error", "source": src_name, "paper_id": clean_id, "message": f"{type(exc).__name__}: {exc}"},
            ensure_ascii=False,
        )

    raw_text = str(text or "").strip()
    return json.dumps(
        {
            "status": "ok",
            "source": src_name,
            "paper_id": clean_id,
            "total_chars": len(raw_text),
            "truncated": len(raw_text) > limit,
            "content": raw_text[:limit],
        },
        ensure_ascii=False,
        indent=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="DynOpt-Master academic-mcp stdio server (mcp 2.x)")
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
        help="MCP transport mode (default: stdio)",
    )
    args = parser.parse_args()
    mcp_server.run(transport=args.transport)


if __name__ == "__main__":
    main()
