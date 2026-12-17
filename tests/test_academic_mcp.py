"""零 Token 全链路测试：Academic MCP（18 学术源 stdio MCP 桥接、选源路由、去重、opt-in 隔离与前端构建验证）。"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.routers.chats import _select_active_mcp_servers_for_app
from dynopt.agents.common import (
    MCP_DISPLAY_LABELS,
    normalize_enabled_mcps,
    render_runtime_mode_block,
)
from dynopt.config import load_settings
from dynopt.context import RunState
from dynopt.mcp_client import ResearchMCPManager, load_mcp_config
from dynopt.mcp_client.academic_server import (
    _deduplicate_papers,
    _select_sources,
    _serialize_paper,
)


def test_mcp_servers_json_contains_academic_mcp() -> None:
    settings = load_settings()
    cfg = load_mcp_config(settings.project_root / "mcp_servers.json", settings=settings)
    by_name = {s.name: s for s in cfg.servers}
    assert "academic_mcp" in by_name
    entry = by_name["academic_mcp"]
    assert entry.transport == "stdio"
    assert entry.enabled is True
    assert "dynopt.mcp_client.academic_server" in entry.args
    assert entry.env.get("ACADEMIC_MCP_DOWNLOAD_PATH", "").endswith("academic_mcp_downloads")


def test_academic_mcp_alias_normalization_and_runtime_prompt() -> None:
    assert normalize_enabled_mcps(["academic", "academic-mcp", "academic_research"]) == ["academic_mcp"]
    assert MCP_DISPLAY_LABELS["academic_mcp"] == "Academic MCP"

    st_on = RunState(session_id="test_ac_on")
    st_on.enabled_mcps = ["academic_mcp"]
    st_on.retrieval_scope_controlled = True
    blk_on = render_runtime_mode_block(st_on)
    assert "Academic MCP" in blk_on
    assert "academic_paper_search" in blk_on

    st_off = RunState(session_id="test_ac_off")
    st_off.enabled_mcps = []
    st_off.retrieval_scope_controlled = True
    blk_off = render_runtime_mode_block(st_off)
    assert "仅本地科研文献库" in blk_off
    assert "Academic MCP" in blk_off


def test_academic_mcp_source_selection_and_deduplication(monkeypatch) -> None:
    monkeypatch.delenv("SCIENCEDIRECT_API_KEY", raising=False)
    monkeypatch.delenv("IEEE_API_KEY", raising=False)
    monkeypatch.delenv("SPRINGER_API_KEY", raising=False)

    avail = {k: object() for k in ("arxiv", "crossref", "semantic", "sciencedirect", "ieee", "springer", "google_scholar")}
    picked_auto, inv_auto = _select_sources("auto", avail)
    assert picked_auto == ["crossref", "semantic", "arxiv"]
    assert inv_auto == []

    monkeypatch.setenv("SCIENCEDIRECT_API_KEY", "dummy-key")
    picked_keyed, _ = _select_sources("auto", avail)
    assert "sciencedirect" in picked_keyed

    picked_custom, inv_custom = _select_sources("s2, scholar, elsevier, unknown_db", avail)
    assert picked_custom == ["semantic", "google_scholar", "sciencedirect"]
    assert inv_custom == ["unknown_db"]

    @dataclass
    class FakePaper:
        source: str
        paper_id: str
        title: str
        authors: list[str]
        abstract: str
        doi: str
        published_date: datetime
        url: str
        pdf_url: str
        citations: int = 12
        extra: dict[str, Any] | None = None

    p1 = _serialize_paper(
        FakePaper(
            source="crossref",
            paper_id="10.1016/j.asr.2025.01.001",
            title="Optimal Impulsive Rendezvous Control",
            authors=["Alice Zhang", "Bob Li"],
            abstract="Fuel-optimal trajectory design.",
            doi="10.1016/j.asr.2025.01.001",
            published_date=datetime(2025, 1, 15),
            url="https://doi.org/10.1016/j.asr.2025.01.001",
            pdf_url="",
            extra={"publication": "Advances in Space Research"},
        ),
        "crossref",
    )
    p2 = dict(p1, source="semantic")  # duplicate DOI
    p3 = dict(p1, doi="", title="Optimal Impulsive Rendezvous Control!")  # duplicate normalized title
    deduped = _deduplicate_papers([p1, p2, p3])
    assert len(deduped) == 1
    assert deduped[0]["venue"] == "Advances in Space Research"


def test_chat_router_strictly_isolates_academic_mcp_opt_in() -> None:
    fake_arxiv = SimpleNamespace(name="arxiv_research")
    fake_academic = SimpleNamespace(name="academic_mcp")
    fake_app = SimpleNamespace(state=SimpleNamespace(mcp_servers=[fake_arxiv, fake_academic]))

    # Default unchecked: nothing selected
    sel0, conn0, miss0 = _select_active_mcp_servers_for_app(fake_app, [])
    assert sel0 == [] and conn0 == [] and miss0 == []

    # Only academic_mcp checked: strictly isolates academic_mcp
    sel1, conn1, miss1 = _select_active_mcp_servers_for_app(fake_app, ["academic-mcp"])
    assert sel1 == [fake_academic]
    assert conn1 == ["academic_mcp"]
    assert miss1 == []


def test_real_stdio_handshake_and_list_sources_zero_token() -> None:
    """真实本地 stdio MCP 协议握手（零外网请求、零 Token），验证 4 个工具与 18 个学术源就绪清单。"""
    settings = load_settings()
    full_cfg = load_mcp_config(settings.project_root / "mcp_servers.json", settings=settings)
    ac_only = type(full_cfg)(servers=[s for s in full_cfg.servers if s.name == "academic_mcp"])
    assert len(ac_only.servers) == 1

    async def _probe() -> tuple[dict[str, Any], dict[str, Any]]:
        async with ResearchMCPManager(ac_only, connect_timeout_seconds=20.0) as mgr:
            assert len(mgr.statuses) == 1
            st = mgr.statuses[0].model_dump()
            assert st["connected"] is True, st
            assert len(mgr.active_servers) == 1
            res = await mgr.active_servers[0].call_tool("academic_list_sources", {})
            payload = json.loads(res.content[0].text)
            return st, payload

    st, payload = asyncio.run(_probe())
    assert set(st["tool_names"]) == {
        "academic_list_sources",
        "academic_paper_search",
        "academic_paper_download",
        "academic_paper_read",
    }
    assert payload["status"] == "ok"
    assert payload["total_sources"] == 18
    assert "crossref" in payload["ready_sources"]
    assert "semantic" in payload["ready_sources"]
    assert "arxiv" in payload["ready_sources"]
    # Ensure no raw secret value from env is leaked in tool output
    import os

    raw_blob = json.dumps(payload, ensure_ascii=False)
    for env_k in ("ELSEVIER_API_KEY", "SCIENCEDIRECT_API_KEY", "SCOPUS_API_KEY", "IEEE_API_KEY", "SPRINGER_API_KEY"):
        secret_v = os.environ.get(env_k, "").strip()
        if len(secret_v) >= 8:
            assert secret_v not in raw_blob


def test_frontend_bundle_includes_academic_mcp_toggle() -> None:
    dist_dir = Path("E:/01DynOpt-Master/static/dist/assets")
    assert dist_dir.is_dir()
    js_blob = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in dist_dir.glob("*.js"))
    assert "academic_mcp" in js_blob
    assert "Academic MCP" in js_blob
