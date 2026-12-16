"""内置标准本地 stdio arXiv 科研论文检索 MCP 服务端（基于官方 mcp 2.x MCPServer）。

设计目的：
    无需安装 Node.js / uvx，也不需要任何第三方收费密钥，直接用本机 `MyPytorch` Python
    通过标准 MCP stdio 协议接入公开免费的 arXiv Atom API，向 DynOpt-Master 暴露两个工具：
    - `search_arxiv_papers`: 按关键词与可选学科分类（如 math.OC / cs.LG / math.AP）检索最新论文
    - `fetch_arxiv_paper_by_id`: 按 arXiv ID 精确拉取单篇论文元数据、作者、分类与摘要

启动方式（通常由 `mcp_servers.json` 自动拉起）：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe -B -m dynopt.mcp_client.arxiv_server
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}

mcp_server = MCPServer("arxiv_research")


def _clean_ws(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def parse_arxiv_atom_feed(xml_text: str) -> list[dict[str, Any]]:
    """确定性解析 arXiv Atom XML 响应为紧凑科研论文元数据列表。"""
    root = ET.fromstring(xml_text)
    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        raw_id = _clean_ws(entry.findtext("atom:id", default="", namespaces=_ATOM_NS))
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else raw_id
        title = _clean_ws(entry.findtext("atom:title", default="", namespaces=_ATOM_NS))
        summary = _clean_ws(entry.findtext("atom:summary", default="", namespaces=_ATOM_NS))
        published = _clean_ws(entry.findtext("atom:published", default="", namespaces=_ATOM_NS))[:10]
        updated = _clean_ws(entry.findtext("atom:updated", default="", namespaces=_ATOM_NS))[:10]
        authors = [
            _clean_ws(a.findtext("atom:name", default="", namespaces=_ATOM_NS))
            for a in entry.findall("atom:author", _ATOM_NS)
        ]
        categories = [
            c.attrib.get("term", "")
            for c in entry.findall("atom:category", _ATOM_NS)
            if c.attrib.get("term")
        ]
        pdf_url = ""
        for link in entry.findall("atom:link", _ATOM_NS):
            if link.attrib.get("title") == "pdf":
                pdf_url = link.attrib.get("href", "")
                break
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        if title:
            papers.append(
                {
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "authors": authors[:8],
                    "published": published,
                    "updated": updated,
                    "categories": categories,
                    "summary": summary[:900],
                    "abs_url": raw_id,
                    "pdf_url": pdf_url,
                }
            )
    return papers


@mcp_server.tool()
async def search_arxiv_papers(
    query: str,
    max_results: int = 5,
    category: str = "",
    sort_by: str = "relevance",
) -> str:
    """Search scientific preprints on arXiv by keywords and optional subject category.

    Args:
        query: Search query string, e.g. 'mean field games HJB' or 'PINN optimal control'.
        max_results: Maximum number of papers to return (1 to 10, default 5).
        category: Optional arXiv category filter such as 'math.OC', 'cs.LG', 'math.AP'.
        sort_by: Sort criterion: 'relevance', 'lastUpdatedDate', or 'submittedDate'.
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return json.dumps({"status": "error", "message": "query cannot be empty"}, ensure_ascii=False)

    safe_max = max(1, min(10, int(max_results)))
    safe_sort = sort_by if sort_by in ("relevance", "lastUpdatedDate", "submittedDate") else "relevance"

    search_expr = f"all:{clean_q}"
    if category and category.strip():
        search_expr = f"cat:{category.strip()} AND ({search_expr})"

    params = {
        "search_query": search_expr,
        "start": 0,
        "max_results": safe_max,
        "sortBy": safe_sort,
        "sortOrder": "descending",
    }
    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(
                _ARXIV_API_URL,
                params=params,
                headers={"User-Agent": "DynOpt-Master-MCP/0.1 (research-client)"},
            )
            resp.raise_for_status()
        papers = parse_arxiv_atom_feed(resp.text)
        return json.dumps(
            {
                "status": "ok",
                "query": clean_q,
                "category": category.strip() or None,
                "count": len(papers),
                "papers": papers,
            },
            ensure_ascii=False,
            indent=2,
        )
    except Exception as exc:
        return json.dumps(
            {"status": "error", "message": f"{type(exc).__name__}: {exc}"},
            ensure_ascii=False,
        )


@mcp_server.tool()
async def fetch_arxiv_paper_by_id(arxiv_id: str) -> str:
    """Fetch exact metadata, authors, categories, and abstract for a single arXiv paper ID.

    Args:
        arxiv_id: arXiv identifier such as '2306.04542' or '1707.02568'.
    """
    clean_id = re.sub(r"^arxiv:\s*", "", (arxiv_id or "").strip(), flags=re.IGNORECASE)
    if not clean_id:
        return json.dumps({"status": "error", "message": "arxiv_id cannot be empty"}, ensure_ascii=False)

    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            resp = await client.get(
                _ARXIV_API_URL,
                params={"id_list": clean_id},
                headers={"User-Agent": "DynOpt-Master-MCP/0.1 (research-client)"},
            )
            resp.raise_for_status()
        papers = parse_arxiv_atom_feed(resp.text)
        if not papers:
            return json.dumps({"status": "not_found", "arxiv_id": clean_id}, ensure_ascii=False)
        return json.dumps({"status": "ok", "paper": papers[0]}, ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps(
            {"status": "error", "message": f"{type(exc).__name__}: {exc}"},
            ensure_ascii=False,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="DynOpt-Master local arXiv MCP server")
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
