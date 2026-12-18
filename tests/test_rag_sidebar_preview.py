"""文献 RAG 已入库文献点击右侧栏阅读功能零 Token 端到端测试。

覆盖验收项：
    1. `/api/knowledge/documents` 与 `/api/knowledge/search` 返回真实 `source_path` 与 `file_exists`；
    2. 通过返回的 `source_path` 调用 `/api/files/preview` 与 `/api/files/raw` 可正常返回阅读器元数据与原文件内容；
    3. 外部目录已入库 RAG 文献允许在右侧栏只读预览，同时同目录未入库文件仍受 Path-Jail 403 严格拦截；
    4. 前端生产打包产物包含 RAG 文献点击右侧阅读相关交互代码；
    5. 真实 `data/*.sqlite` 全程零污染。
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import WebSettings
from app.main import create_app
from dynopt.knowledge import (
    KnowledgeBase,
    KnowledgeStore,
    LocalLexicalReranker,
    set_default_knowledge_base,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _snapshot_real_data() -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    for rel in ("data/knowledge.sqlite", "data/memory.sqlite", "data/app.sqlite"):
        p = PROJECT_ROOT / rel
        if p.is_file():
            st = p.stat()
            snap[rel] = (st.st_size, st.st_mtime_ns)
    return snap


def _build_isolated_settings(tmp_path: Path) -> WebSettings:
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs"
    papers_dir = data_dir / "papers"
    data_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    papers_dir.mkdir(parents=True, exist_ok=True)
    return WebSettings(
        host="127.0.0.1",
        port=8002,
        app_db_path=data_dir / "app.sqlite",
        runs_dir=runs_dir,
        data_dir=data_dir,
        papers_upload_dir=papers_dir,
        static_dir=PROJECT_ROOT / "static",
        session_secret="unit_test_secret_rag_sidebar_preview",
    )


def test_rag_documents_and_search_hits_open_in_right_sidebar(tmp_path: Path) -> None:
    before_real = _snapshot_real_data()
    ws = _build_isolated_settings(tmp_path)

    iso_kb = KnowledgeBase(
        store=KnowledgeStore(ws.data_dir / "knowledge.sqlite"),
        embedding_client=None,
        rerank_client=LocalLexicalReranker(),
    )
    set_default_knowledge_base(iso_kb)

    try:
        app = create_app(web_settings=ws)
        client = TestClient(app)

        assert client.post("/api/auth/register", json={"username": "reader1", "password": "secret123"}).status_code == 200

        # 1. 通过 RAG 上传接口入库一篇 Markdown 文献
        md_bytes = (
            b"# Hamilton-Jacobi-Isaacs Control Notes\n\n"
            b"We analyze saddle-point equilibrium in two-player zero-sum differential games.\n"
        )
        r_up = client.post(
            "/api/knowledge/upload",
            files={"file": ("hji_notes.md", md_bytes, "text/markdown")},
            data={"corpus_type": "paper"},
        )
        assert r_up.status_code == 200, r_up.text

        # 2. 额外从外部目录直接入库一篇文献，并放一个未入库同目录文件验证 Path-Jail 仍生效
        ext_dir = tmp_path / "external_papers"
        ext_dir.mkdir(parents=True, exist_ok=True)
        ext_indexed = ext_dir / "external_mfg_paper.md"
        ext_indexed.write_text(
            "# External Mean-Field Game Study\n\nCoupled HJB and Fokker-Planck PDE optimality.\n",
            encoding="utf-8",
        )
        ext_secret = ext_dir / "unindexed_private.md"
        ext_secret.write_text("private notes not in rag", encoding="utf-8")
        iso_kb.ingest_file(ext_indexed, corpus_type="paper", force=True)

        # 3. 校验 /api/knowledge/documents 返回 source_path 与 file_exists
        r_docs = client.get("/api/knowledge/documents")
        assert r_docs.status_code == 200
        docs = r_docs.json()["documents"]
        assert len(docs) == 2
        by_key = {d["cite_key"]: d for d in docs}
        assert "hji_notes" in by_key
        assert "external_mfg_paper" in by_key
        assert by_key["hji_notes"]["file_exists"] is True
        assert by_key["external_mfg_paper"]["file_exists"] is True

        # 4. 点击已入库文献（站内 + 外部已入库）均可直接通过右侧栏预览接口打开
        for ck in ("hji_notes", "external_mfg_paper"):
            src_path = by_key[ck]["source_path"]
            r_prev = client.get("/api/files/preview", params={"target": src_path})
            assert r_prev.status_code == 200, r_prev.text
            prev_data = r_prev.json()
            assert prev_data["viewer_kind"] == "markdown"
            assert Path(prev_data["path"]).resolve() == Path(src_path).resolve()
            r_raw = client.get("/api/files/raw", params={"path": src_path})
            assert r_raw.status_code == 200

        # 5. 同外部目录下未入库的文件仍必须被 Path-Jail 403 拦截
        r_deny = client.get("/api/files/preview", params={"target": str(ext_secret)})
        assert r_deny.status_code == 403

        # 6. 混合检索命中也携带 source_path，支持一键定位右侧阅读
        r_search = client.post(
            "/api/knowledge/search",
            json={"query": "two-player zero-sum differential games", "top_k": 3},
        )
        assert r_search.status_code == 200
        hits = r_search.json()["hits"]
        assert len(hits) >= 1
        assert hits[0]["source_path"] == by_key["hji_notes"]["source_path"]
    finally:
        set_default_knowledge_base(None)

    assert _snapshot_real_data() == before_real, "单元测试意外修改了真实 data/ 数据文件！"


def test_frontend_bundle_contains_rag_click_to_read_tokens() -> None:
    dist_assets = PROJECT_ROOT / "static" / "dist" / "assets"
    js_files = sorted(dist_assets.glob("index-*.js"))
    assert js_files, "未找到前端构建产物 static/dist/assets/index-*.js"
    bundle = js_files[-1].read_text(encoding="utf-8")
    for token in ("点击任意文献在右侧栏打开阅读", "右侧阅读", "阅读中", "筛选标题 / Cite Key..."):
        assert token in bundle, f"前端构建产物缺少预期交互标记: {token}"
