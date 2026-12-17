"""Elsevier ScienceDirect 官方 API 检索、全文 XML 入库与校园网隔离零 Token 测试。

覆盖验收项：
    1. 官方 XOCS/JATS 全文 XML 解析：提取标题、作者、期刊、年份、DOI、摘要、多级章节正文与核验 BibTeX；
    2. ScienceDirect Search v2 检索与 403 校园网/TUN 代理精准诊断（严禁泄露明文 API Key）；
    3. 全文 XML 按「空格标题名」落盘至隔离目录、自动写入隔离 Hybrid RAG，且二次调用命中本地去重零外网请求；
    4. `+` 菜单严格按需隔离（未勾选剥离工具、仅勾 arXiv 仍剥离 Elsevier、勾选 Elsevier 放行、Plan 模式仅留只读检索）与 HITL/MiniMax Schema 兼容；
    5. Dashboard 状态接口与前端构建产物脱敏暴露 `elsevier_research` 开关，真实 `data/*.sqlite` 全程零污染。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import WebSettings
from app.main import create_app
from dynopt.agents import build_research_team
from dynopt.agents.common import normalize_enabled_mcps
from dynopt.config import get_settings
from dynopt.hitl import HitlPolicy, evaluate_hitl_approval
from dynopt.knowledge import KnowledgeBase, KnowledgeStore, LocalLexicalReranker, set_default_knowledge_base
from dynopt.tools.elsevier import (
    fetch_and_ingest_elsevier_article_sync,
    get_elsevier_provider_status,
    parse_elsevier_article_xml,
    search_elsevier_papers_sync,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_SAMPLE_ELSEVIER_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<full-text-retrieval-response xmlns="http://www.elsevier.com/xml/svapi/article/dtd"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:prism="http://prismstandard.org/namespaces/basic/2.0/"
    xmlns:ce="http://www.elsevier.com/xml/common/dtd"
    xmlns:xocs="http://www.elsevier.com/xml/xocs/dtd">
  <coredata>
    <dc:title>Impulsive Optimal Rendezvous Control under Fuel Budget Constraints</dc:title>
    <dc:creator>Zhang, Wei</dc:creator>
    <dc:creator>Li, Ming</dc:creator>
    <prism:publicationName>Advances in Space Research</prism:publicationName>
    <prism:coverDate>2025-06-15</prism:coverDate>
    <prism:volume>75</prism:volume>
    <prism:startingPage>112</prism:startingPage>
    <prism:endingPage>128</prism:endingPage>
    <prism:doi>10.1016/j.asr.2025.03.042</prism:doi>
    <pii>S027311772500342X</pii>
    <openaccess>0</openaccess>
    <dc:description>We formulate a fuel-optimal multi-impulse spacecraft rendezvous control scheme using quasi-variational inequalities and parameterized action reinforcement learning.</dc:description>
  </coredata>
  <originalText>
    <xocs:doc>
      <ce:sections>
        <ce:section>
          <ce:label>1</ce:label>
          <ce:section-title>Introduction</ce:section-title>
          <ce:para>Autonomous spacecraft rendezvous requires precise terminal accuracy with strict delta-v fuel budgets. Prior work relies on fixed impulse schedules, whereas our method optimizes both discrete maneuver timing and continuous thrust vector u<ce:inf>k</ce:inf> in R<ce:sup>3</ce:sup> simultaneously.</ce:para>
          <ce:para>We benchmark on circular low-Earth-orbit Clohessy-Wiltshire dynamics and demonstrate 18.4 percent fuel reduction with zero terminal constraint violation across 500 Monte Carlo trials.</ce:para>
        </ce:section>
        <ce:section>
          <ce:label>2</ce:label>
          <ce:section-title>Hybrid Impulsive Optimal Control Formulation</ce:section-title>
          <ce:para>Let x(t) denote the relative Hill-frame state vector and let the intervention operator M apply instantaneous velocity impulses delta-v at optimal switching instants tau<ce:inf>i</ce:inf>. The value function satisfies a coupled HJB-QVI system whose verification theorem guarantees global optimality under bounded disturbance energy.</ce:para>
        </ce:section>
      </ce:sections>
    </xocs:doc>
  </originalText>
</full-text-retrieval-response>
"""


def _snapshot_real_data() -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    for rel in ("data/knowledge.sqlite", "data/memory.sqlite", "data/app.sqlite"):
        p = PROJECT_ROOT / rel
        if p.is_file():
            st = p.stat()
            snap[rel] = (st.st_size, st.st_mtime_ns)
    return snap


def test_elsevier_xml_parser_extracts_full_text_sections_and_bibtex() -> None:
    """官方 XOCS/JATS 全文 XML 应准确提取元数据、多节正文、上下标与标准 BibTeX。"""
    parsed = parse_elsevier_article_xml(_SAMPLE_ELSEVIER_XML)
    assert parsed["full_text_available"] is True
    assert parsed["title"] == "Impulsive Optimal Rendezvous Control under Fuel Budget Constraints"
    assert parsed["display_title"] == "《Impulsive Optimal Rendezvous Control under Fuel Budget Constraints》"
    assert parsed["authors"] == ["Zhang, Wei", "Li, Ming"]
    assert parsed["journal"] == "Advances in Space Research"
    assert parsed["year"] == "2025"
    assert parsed["doi"] == "10.1016/j.asr.2025.03.042"
    assert parsed["section_count"] == 2
    assert "u_{k}" in parsed["markdown"]
    assert "R^{3}" in parsed["markdown"]
    assert "## 1 Introduction" in parsed["markdown"]
    assert "## 2 Hybrid Impulsive Optimal Control Formulation" in parsed["markdown"]
    assert "@article{" in parsed["bibtex"]
    assert "10.1016/j.asr.2025.03.042" in parsed["bibtex"]


def test_elsevier_search_v2_and_campus_403_diagnosis(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验 ScienceDirect v2 检索解析与 403 TUN/校园网排障诊断（不泄露明文 Key）。"""
    monkeypatch.setenv("ELSEVIER_API_KEY", "dummy_secret_elsevier_key_998877")
    monkeypatch.setenv("DYNOPT_ELSEVIER_MIN_INTERVAL", "0")
    get_settings.cache_clear()
    try:
        def _fake_put_ok(self, url, **kwargs):
            assert kwargs["headers"]["X-ELS-APIKey"] == "dummy_secret_elsevier_key_998877"
            assert kwargs["json"]["pub"] == "Advances in Space Research"
            return httpx.Response(
                200,
                json={
                    "resultsFound": 42,
                    "results": [
                        {
                            "title": "Impulsive Optimal Rendezvous Control",
                            "authors": [{"name": "Wei Zhang"}, {"name": "Ming Li"}],
                            "sourceTitle": "Advances in Space Research",
                            "publicationDate": "2025-05-01",
                            "doi": "10.1016/j.asr.2025.03.042",
                            "pii": "S027311772500342X",
                            "openAccess": False,
                            "volumeIssue": "75",
                            "pages": {"first": "112", "last": "128"},
                        }
                    ],
                },
            )

        monkeypatch.setattr(httpx.Client, "put", _fake_put_ok)
        res = search_elsevier_papers_sync(
            "impulsive rendezvous",
            journal_filter="Advances in Space Research",
            min_year=2023,
            limit=5,
        )
        assert res["status"] == "ok"
        assert res["total_found"] == 42
        assert len(res["results"]) == 1
        assert res["results"][0]["doi"] == "10.1016/j.asr.2025.03.042"
        assert "《Impulsive Optimal Rendezvous Control》" == res["results"][0]["display_title"]
        assert "dummy_secret_elsevier_key_998877" not in str(res)

        # 模拟 403 AUTHENTICATION_ERROR（例如代理软件 TUN 模式接管导致非校园网 IP）
        def _fake_403(self, url, **kwargs):
            return httpx.Response(
                403,
                headers={"X-ELS-Status": "AUTHENTICATION_ERROR - Requestor configuration settings insufficient"},
                text='{"service-error":{"status":{"statusCode":"AUTHENTICATION_ERROR"}}}',
            )

        monkeypatch.setattr(httpx.Client, "put", _fake_403)
        monkeypatch.setattr(httpx.Client, "get", _fake_403)
        err = search_elsevier_papers_sync("impulsive rendezvous")
        assert err["status"] == "error"
        assert err["http_status"] == 403
        assert "DIRECT" in err["diagnosis"]
        assert "dummy_secret_elsevier_key_998877" not in str(err)
    finally:
        get_settings.cache_clear()


def test_elsevier_fetch_ingests_title_named_markdown_and_deduplicates_local_kb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """全文 XML 按标题空格命名落盘并入隔离 RAG，再次拉取同一 DOI 直接命中去重零外网请求。"""
    before_real = _snapshot_real_data()
    monkeypatch.setenv("ELSEVIER_API_KEY", "dummy_secret_elsevier_key_123456")
    monkeypatch.setenv("DYNOPT_ELSEVIER_MIN_INTERVAL", "0")
    get_settings.cache_clear()

    iso_kb = KnowledgeBase(
        store=KnowledgeStore(tmp_path / "knowledge.sqlite"),
        embedding_client=None,
        rerank_client=LocalLexicalReranker(),
    )
    set_default_knowledge_base(iso_kb)
    papers_dir = tmp_path / "papers"
    http_calls = 0

    def _fake_get_xml(self, url, **kwargs):
        nonlocal http_calls
        http_calls += 1
        assert "10.1016/j.asr.2025.03.042" in url
        return httpx.Response(200, content=_SAMPLE_ELSEVIER_XML, headers={"Content-Type": "text/xml"})

    monkeypatch.setattr(httpx.Client, "get", _fake_get_xml)
    try:
        first = fetch_and_ingest_elsevier_article_sync(
            "https://doi.org/10.1016/j.asr.2025.03.042",
            papers_dir=papers_dir,
        )
        assert first["status"] == "ok"
        assert first["full_text_available"] is True
        assert http_calls == 1
        saved_file = Path(first["file_path"])
        assert saved_file.is_file()
        assert saved_file.name == "Impulsive Optimal Rendezvous Control under Fuel Budget Constraints.md"
        assert "_" not in saved_file.stem
        assert first["rag_ingest"]["chunk_count"] >= 1

        # 从隔离本地 RAG 能直接检索到正文里的 HJB-QVI 内容
        hit = iso_kb.search("Clohessy-Wiltshire HJB-QVI impulse", top_k=3)
        assert hit.grounded is True
        assert len(hit.hits) >= 1

        # 再次拉取同一篇必须直接命中本地库去重，不再发任何 HTTP 请求
        second = fetch_and_ingest_elsevier_article_sync(
            "10.1016/j.asr.2025.03.042",
            papers_dir=papers_dir,
        )
        assert second["status"] == "already_indexed"
        assert http_calls == 1
    finally:
        set_default_knowledge_base(None)
        get_settings.cache_clear()

    assert _snapshot_real_data() == before_real, "测试意外污染了真实 data/*.sqlite！"


def test_elsevier_scope_isolation_hitl_plan_mode_and_minimax_schema() -> None:
    """校验 Elsevier 严格按需开关、Plan 只读隔离、HITL 审批与 MiniMax 非 strict Schema 铁律。"""
    assert normalize_enabled_mcps(["elsevier", "sciencedirect", "arxiv"]) == [
        "elsevier_research",
        "arxiv_research",
    ]

    # 1. 仅本地库：剥离全部 Elsevier 工具
    team_local = build_research_team(local_literature_only=True, enabled_mcps=[])
    for ag in (team_local.coordinator, team_local.formulator, team_local.paper_writer):
        names = {getattr(t, "name", "") for t in ag.tools}
        assert "search_elsevier_literature" not in names
        assert "fetch_and_ingest_elsevier_article" not in names

    # 2. 仅勾 arXiv 未勾 Elsevier：仍严格剥离 Elsevier 工具
    team_arxiv_only = build_research_team(local_literature_only=False, enabled_mcps=["arxiv_research"])
    coord_arxiv_names = {getattr(t, "name", "") for t in team_arxiv_only.coordinator.tools}
    assert "search_elsevier_literature" not in coord_arxiv_names
    assert "fetch_and_ingest_elsevier_article" not in coord_arxiv_names

    # 3. 显式勾选 Elsevier：三个核心角色均挂载且严格遵守 MiniMax ASCII + non-strict 铁律
    team_els = build_research_team(local_literature_only=False, enabled_mcps=["elsevier_research"])
    for ag in (team_els.coordinator, team_els.formulator, team_els.paper_writer):
        tool_map = {getattr(t, "name", ""): t for t in ag.tools}
        assert "search_elsevier_literature" in tool_map
        assert "fetch_and_ingest_elsevier_article" in tool_map
        for tn in ("search_elsevier_literature", "fetch_and_ingest_elsevier_article"):
            assert tn.isascii()
            assert getattr(tool_map[tn], "strict_json_schema", False) is False

    # 4. Plan 只读模式 + 勾选 Elsevier：允许只读检索，屏蔽落盘入库
    team_plan_els = build_research_team(
        local_literature_only=False,
        execution_mode="plan",
        enabled_mcps=["elsevier_research"],
    )
    plan_names = {getattr(t, "name", "") for t in team_plan_els.coordinator.tools}
    assert "search_elsevier_literature" in plan_names
    assert "fetch_and_ingest_elsevier_article" not in plan_names

    # 5. HITL request_review 要求审批，default 放行
    req_rev = evaluate_hitl_approval(
        "fetch_and_ingest_elsevier_article",
        {"doi_or_pii": "10.1016/j.asr.2025.03.042"},
        policy=HitlPolicy(permission_mode="request_review"),
    )
    assert req_rev is not None and req_rev.risk_level == "medium"
    req_def = evaluate_hitl_approval(
        "fetch_and_ingest_elsevier_article",
        {"doi_or_pii": "10.1016/j.asr.2025.03.042"},
        policy=HitlPolicy(permission_mode="default"),
    )
    assert req_def is None


def test_dashboard_and_frontend_bundle_expose_elsevier_toggle_without_key_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """看板返回脱敏后的 elsevier_research 在线状态，前端构建包包含 Elsevier 开关。"""
    raw_secret = "99887766554433221100aabbccddeeff"
    monkeypatch.setenv("ELSEVIER_API_KEY", raw_secret)
    get_settings.cache_clear()
    try:
        st = get_elsevier_provider_status()
        assert st["connected"] is True
        assert st["key_masked"] == "9988****eeff"
        assert raw_secret not in str(st)

        data_dir = tmp_path / "data"
        runs_dir = tmp_path / "runs"
        ws_dir = tmp_path / "ws"
        for d in (data_dir, runs_dir, ws_dir, data_dir / "papers"):
            d.mkdir(parents=True, exist_ok=True)
        ws = WebSettings(
            host="127.0.0.1",
            port=8002,
            app_db_path=data_dir / "app.sqlite",
            runs_dir=runs_dir,
            data_dir=data_dir,
            papers_upload_dir=data_dir / "papers",
            default_workspace_root=ws_dir,
            static_dir=PROJECT_ROOT / "static",
            session_secret="elsevier_dashboard_test_secret",
            require_auth=False,
        )
        app = create_app(web_settings=ws)
        client = TestClient(app)
        ov = client.get("/api/dashboard/overview").json()
        assert raw_secret not in str(ov)
        els_entries = [m for m in ov["mcp_servers"] if m.get("name") == "elsevier_research"]
        assert len(els_entries) == 1
        assert els_entries[0]["connected"] is True

        html = client.get("/").text
        import re

        js_all = "".join(client.get(src).text for src in re.findall(r'<script[^>]+src="(/static/[^"]+)"', html))
        assert "elsevier_research" in js_all
        assert "Elsevier ScienceDirect" in js_all
    finally:
        get_settings.cache_clear()
