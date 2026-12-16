"""第 2 关零 Token 隔离单元测试：科研文献 Formula-Aware Hybrid RAG 全链路校验。

工程铁律：
    - 全程在 pytest `tmp_path` 中运行，绝不触碰或污染真实的 `data/knowledge.sqlite`；
    - 使用可控的假 Embedding/Rerank 客户端与离线降级器，0 网络请求、0 Token 消耗。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import numpy as np
import pytest
from agents import FunctionTool
from agents.tool_context import ToolContext

from dynopt.knowledge import (
    DEFAULT_SCORE_THRESHOLD,
    KnowledgeBase,
    KnowledgeStore,
    LocalLexicalReranker,
    chunk_document,
    list_indexed_literature,
    parse_document,
    search_research_literature,
    set_default_knowledge_base,
)


# ============================================================================
# 测试专用假向量与假重排客户端（0 Token，可精确构造语义/低分场景）
# ============================================================================


class _KeywordVectorEmbeddingClient:
    """确定性假 Embedding 客户端：将不同科研主题映射到正交的 4 维向量空间，用于验证语义召回。"""

    def __init__(self) -> None:
        self.calls: int = 0

    @property
    def model_name(self) -> str:
        return "fake-bge-m3-4d"

    @property
    def is_available(self) -> bool:
        return True

    def embed_texts(self, texts: list[str]) -> Optional[np.ndarray]:
        self.calls += 1
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            # 维度 0: MFG / FPK 质量守恒主题（中英文跨语种映射到同一维度！）
            d0 = 1.0 if any(k in low for k in ("fpk", "mass conservation", "群体概率质量", "mean-field")) else 0.0
            # 维度 1: HJI / Isaacs 零和博弈主题
            d1 = 1.0 if any(k in low for k in ("isaacs", "conjugate", "hji", "共轭点", "零和")) else 0.0
            # 维度 2: PINN 排障主题
            d2 = 1.0 if any(k in low for k in ("ansatz", "causal", "塌缩", "rad")) else 0.0
            # 维度 3: 其他兜底维度
            d3 = 0.05
            vecs.append([d0, d1, d2, d3])
        return np.asarray(vecs, dtype=np.float32)


class _ConstantLowScoreReranker:
    """用于强制测试 0.05 防幻觉硬闸门：对所有候选返回低于 0.05 的置信分。"""

    def __init__(self, fixed_score: float = 0.02) -> None:
        self.fixed_score = fixed_score

    @property
    def model_name(self) -> str:
        return "fake-low-reranker"

    @property
    def is_available(self) -> bool:
        return True

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        return [(i, self.fixed_score) for i in range(min(top_n, len(documents)))]


class _SemanticTopicReranker:
    """结合主题向量与词法重合打分的假精排器（让跨语种语义命中获得高分、无关问句得 0.01）。"""

    def __init__(self, emb: _KeywordVectorEmbeddingClient) -> None:
        self._emb = emb

    @property
    def model_name(self) -> str:
        return "fake-bge-reranker-v2-m3"

    @property
    def is_available(self) -> bool:
        return True

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        q_vec = self._emb.embed_texts([query])[0]
        d_mat = self._emb.embed_texts(documents)
        # 若查询完全不在任何已知主题维度上，返回极低分 0.01（触发 0.05 闸门）
        if float(np.sum(q_vec[:3])) == 0.0:
            return [(i, 0.01) for i in range(min(top_n, len(documents)))]
        q_norm = np.linalg.norm(q_vec) + 1e-12
        d_norms = np.linalg.norm(d_mat, axis=1) + 1e-12
        sims = (d_mat @ q_vec) / (d_norms * q_norm)
        pairs = [(i, float(max(0.0, sims[i]))) for i in range(len(documents))]
        pairs.sort(key=lambda p: p[1], reverse=True)
        return pairs[:top_n]


def _create_two_column_pdf(pdf_path: Path) -> Path:
    """使用 PyMuPDF 动态生成真实双栏 2 页学术 PDF，验证阅读顺序与页码保留。"""
    doc = fitz.open()

    # 第 1 页：顶部通栏标题 + 左栏（2 段）+ 右栏（2 段）
    page1 = doc.new_page(width=595, height=842)
    page1.insert_textbox(
        fitz.Rect(50, 40, 545, 95),
        "Two-Player Zero-Sum HJI Differential Games and Conjugate Points",
        fontsize=14,
    )
    page1.insert_textbox(
        fitz.Rect(50, 120, 280, 260),
        "1. Introduction\nLEFT_COL_MARKER_1 defines the attenuation level gamma > 0 for H-infinity control.",
        fontsize=10,
    )
    page1.insert_textbox(
        fitz.Rect(50, 280, 280, 420),
        "LEFT_COL_MARKER_2 explains why left column paragraphs must finish before right column begins.",
        fontsize=10,
    )
    page1.insert_textbox(
        fitz.Rect(315, 120, 545, 260),
        "2. Isaacs Saddle Condition\nRIGHT_COL_MARKER_1 presents the HJI PDE and saddle condition min_u max_d H = max_d min_u H.",
        fontsize=10,
    )
    page1.insert_textbox(
        fitz.Rect(315, 280, 545, 420),
        "RIGHT_COL_MARKER_2 shows the Riccati finite escape time when gamma drops below critical gamma_star.",
        fontsize=10,
    )

    # 第 2 页：单栏/双栏后续定理，验证页码 P.2
    page2 = doc.new_page(width=595, height=842)
    page2.insert_textbox(
        fitz.Rect(50, 60, 545, 220),
        "3. Conjugate Point Criterion\nPAGE2_THEOREM_MARKER: When gamma < gamma_star = 1.414, the DRE blows up in finite time.",
        fontsize=10,
    )

    doc.save(pdf_path)
    doc.close()
    return pdf_path


# ============================================================================
# 1. 双栏 PDF 解析顺序与页码保留测试
# ============================================================================


def test_dual_column_pdf_reading_order_and_page_numbers(tmp_path: Path) -> None:
    """验证 PyMuPDF 双栏解析严格遵循「通栏 -> 左栏全部 -> 右栏全部」，绝不左右串行。"""
    pdf_path = _create_two_column_pdf(tmp_path / "hji_two_col.pdf")
    parsed = parse_document(pdf_path, corpus_type="paper", cite_key="Basar1995_HJI")

    assert parsed.file_type == "pdf"
    assert parsed.cite_key == "Basar1995_HJI"

    p1_text = "\n".join(s.text for s in parsed.sections if s.page_num == 1)
    p2_text = "\n".join(s.text for s in parsed.sections if s.page_num == 2)

    assert "LEFT_COL_MARKER_1" in p1_text
    assert "LEFT_COL_MARKER_2" in p1_text
    assert "RIGHT_COL_MARKER_1" in p1_text
    assert "RIGHT_COL_MARKER_2" in p1_text
    assert "PAGE2_THEOREM_MARKER" in p2_text

    # 关键断言：左栏两段必须在右栏第一段之前完整出现
    assert p1_text.index("LEFT_COL_MARKER_1") < p1_text.index("LEFT_COL_MARKER_2")
    assert p1_text.index("LEFT_COL_MARKER_2") < p1_text.index("RIGHT_COL_MARKER_1")
    assert p1_text.index("RIGHT_COL_MARKER_1") < p1_text.index("RIGHT_COL_MARKER_2")


# ============================================================================
# 2. 公式与定理原子保护切块测试（绝不拦腰截断）
# ============================================================================


def test_formula_and_theorem_atomic_chunking_never_splits_mid_equation(tmp_path: Path) -> None:
    """在刻意收紧 chunk_size 时，验证公式与嵌套定理环境仍然 100% 完整不被拦腰截断。"""
    tex_path = tmp_path / "mfg_atomic.tex"
    tex_content = r"""\documentclass{article}
\title{Atomic Formula Protection Test}
\begin{document}
\section{Coupled System}
First introductory paragraph explaining notation: here $\nu > 0$ is the diffusion volatility and $\kappa > 0$ is the crowd congestion weight. This prose intentionally carries enough words so the chunker must flush before the next theorem block.

\begin{assumption}[Monotonicity]
The coupling operator $F(x, m) = \kappa m$ satisfies strict monotonicity across all probability densities:
\begin{equation}
\int_{\Omega} (F(x, m_1) - F(x, m_2))(m_1(x) - m_2(x))\,dx \ge 0.
\end{equation}
\end{assumption}

Another bridging paragraph describing the coupled HJB and FPK partial differential equations on the domain $\Omega$.

$$
\partial_t m + \nabla_x \cdot \Big(m \cdot \big(a x - \frac{b^2}{2r}\nabla_x V\big)\Big) - \frac{\nu^2}{2}\Delta m = 0
$$

Final concluding remarks about numerical discretization and stability.
\end{document}
"""
    tex_path.write_text(tex_content, encoding="utf-8")

    parsed = parse_document(tex_path, corpus_type="paper", cite_key="TestMFG2026")
    # 故意把 chunk_size 设小（260 字符），逼迫普通切块器一定会切碎公式，检验我们的原子保护
    chunks = chunk_document(parsed, chunk_size=260, chunk_overlap=60)

    assert len(chunks) >= 3

    # 1. 每个切块中的 \begin{assumption} 与 \end{assumption}、\begin{equation} 与 \end{equation} 必须成对闭合
    for ch in chunks:
        assert ch.text.count(r"\begin{assumption}") == ch.text.count(r"\end{assumption}")
        assert ch.text.count(r"\begin{equation}") == ch.text.count(r"\end{equation}")
        assert ch.text.count("$$") % 2 == 0

    # 2. 确认完整定理和完整 $$...$$ 公式都原封不动落在某一个切块中，且面包屑记录了 Assumption
    assumption_chunks = [c for c in chunks if r"\begin{assumption}" in c.text]
    assert len(assumption_chunks) == 1
    assert r"\begin{equation}" in assumption_chunks[0].text
    assert r"\end{equation}" in assumption_chunks[0].text
    assert "Assumption" in assumption_chunks[0].section_path
    assert assumption_chunks[0].has_formula is True

    fpk_chunks = [c for c in chunks if r"\frac{\nu^2}{2}\Delta m = 0" in c.text]
    assert len(fpk_chunks) == 1
    assert fpk_chunks[0].text.count("$$") == 2


# ============================================================================
# 3. SQLite WAL + float32 BLOB 往返与 SHA-256 增量去重测试
# ============================================================================


def test_sqlite_wal_float32_blob_roundtrip_and_incremental_dedup(tmp_path: Path) -> None:
    """验证 SQLite 开启 WAL 模式、float32 向量 BLOB 精准往返，以及未修改文件自动跳过重复入库。"""
    db_path = tmp_path / "knowledge.sqlite"
    emb_client = _KeywordVectorEmbeddingClient()
    kb = KnowledgeBase(
        store=KnowledgeStore(db_path),
        embedding_client=emb_client,
        rerank_client=_SemanticTopicReranker(emb_client),
    )

    assert kb.store.get_journal_mode() == "wal"

    note = tmp_path / "mfg_note.md"
    note.write_text("# MFG Conservation\n\nFokker-Planck mass conservation requires integral m dx = 1.\n", encoding="utf-8")

    # 第一次入库：应执行解析与向量化
    r1 = kb.ingest_file(note, corpus_type="canonical_system", cite_key="MFG_Card")
    assert r1.status == "ingested"
    assert r1.used_dense_vectors is True
    assert emb_client.calls == 1

    # 验证 BLOB 还原后的 float32 向量维度与数值
    stored_chunks = kb.store.fetch_chunks(cite_keys=["MFG_Card"])
    assert len(stored_chunks) == 1
    assert stored_chunks[0].embedding is not None
    assert stored_chunks[0].embedding.dtype == np.float32
    assert stored_chunks[0].embedding.shape == (4,)

    # 第二次不改文件直接同步：应命中 SHA-256 去重跳过，绝不再调 Embedding
    r2 = kb.ingest_file(note, corpus_type="canonical_system", cite_key="MFG_Card")
    assert r2.status == "skipped_unchanged"
    assert emb_client.calls == 1

    # 修改文件内容后再入库：应自动检测哈希变化并更新
    note.write_text("# MFG Conservation\n\nUpdated note: mass conservation and non-negativity m >= 0.\n", encoding="utf-8")
    r3 = kb.ingest_file(note, corpus_type="canonical_system", cite_key="MFG_Card")
    assert r3.status == "ingested"
    assert emb_client.calls == 2


# ============================================================================
# 4. Hybrid RAG（BM25 + 向量 + RRF + Rerank + 相邻窗口 + 分仓过滤 + 0.05 闸门）
# ============================================================================


def test_hybrid_rag_semantic_recall_neighbor_context_and_citation_format(tmp_path: Path) -> None:
    """验证跨语种向量召回、相邻窗口补全前文符号定义、以及标准 `[cite_key | 章节 | P.页码]` 溯源。"""
    db_path = tmp_path / "knowledge.sqlite"
    emb_client = _KeywordVectorEmbeddingClient()
    kb = KnowledgeBase(
        store=KnowledgeStore(db_path),
        embedding_client=emb_client,
        rerank_client=_SemanticTopicReranker(emb_client),
        chunk_size=260,
        chunk_overlap=40,
    )

    # 构造带前后相邻块的文献：chunk 0 定义符号 nu，chunk 1 放核心英文 FPK 质量守恒公式
    doc_path = tmp_path / "lasry_demo.tex"
    doc_path.write_text(
        r"""\documentclass{article}
\title{MFG Density Study}
\begin{document}
\section{Notation}
SYMBOL_DEF_ANCHOR: Throughout this work, the positive scalar $\nu$ denotes the idiosyncratic noise volatility, and $\kappa$ is the congestion coefficient.

\section{Conservation Law}
\begin{equation}
\partial_t m + \nabla_x \cdot (m f^*) - \frac{\nu^2}{2}\Delta m = 0, \qquad \int m(x, t)\,dx = 1.
\end{equation}
This Fokker-Planck mass conservation law guarantees probability normalization along mean-field trajectories.
\end{document}
""",
        encoding="utf-8",
    )
    pdf_path = _create_two_column_pdf(tmp_path / "hji_demo.pdf")

    kb.ingest_file(doc_path, corpus_type="paper", cite_key="Lasry2007")
    kb.ingest_file(pdf_path, corpus_type="paper", cite_key="Basar1995")

    # 1. 用纯中文语义问“群体概率质量守恒”，测试向量路召回英文 FPK 块并自动带上相邻块里的符号定义！
    resp_mfg = kb.search("群体概率质量守恒", top_k=2, neighbor_window=1)
    assert resp_mfg.grounded is True
    assert resp_mfg.used_dense_retrieval is True
    assert resp_mfg.top_score >= DEFAULT_SCORE_THRESHOLD
    top_hit = resp_mfg.hits[0]
    assert top_hit.cite_key == "Lasry2007"
    assert top_hit.citation.startswith("《Lasry2007》（") and top_hit.citation.endswith("，P.source）")
    assert "_" not in top_hit.citation
    assert "SYMBOL_DEF_ANCHOR" in top_hit.prev_context

    # 2. 查询 PDF 第 2 页共轭点，验证 PDF 溯源格式精确包含 P.2 且使用书名号
    resp_hji = kb.search("conjugate point gamma_star 1.414", top_k=2)
    assert resp_hji.grounded is True
    assert any(h.cite_key == "Basar1995" and "《Basar1995》" in h.citation and "P.2）" in h.citation for h in resp_hji.hits)


def test_corpus_type_filtering_and_005_anti_hallucination_gate(tmp_path: Path) -> None:
    """验证三类语料分仓过滤与 0.05 防幻觉硬闸门（线上低分 + 离线词法降级均能如实拒答）。"""
    db_path = tmp_path / "knowledge.sqlite"

    # 准备三类不同语料
    p_file = tmp_path / "paper1.md"
    p_file.write_text("# HJB Paper\n\nHamilton-Jacobi-Bellman viscosity solution theorem.\n", encoding="utf-8")
    c_file = tmp_path / "canonical1.md"
    c_file.write_text("# LQR Standard\n\nLinear quadratic regulator solve_continuous_are anchor.\n", encoding="utf-8")
    pit_file = tmp_path / "pitfall1.md"
    pit_file.write_text("# PINN Collapse Fix\n\nHard boundary ansatz V = Phi + (T-t)*N fixes zero collapse.\n", encoding="utf-8")

    # 场景 A：离线无 Key 模式（纯 BM25 + LocalLexicalReranker）
    kb_offline = KnowledgeBase(
        store=KnowledgeStore(db_path),
        embedding_client=None,
        rerank_client=LocalLexicalReranker(),
    )
    kb_offline.ingest_file(p_file, corpus_type="paper", cite_key="P1")
    kb_offline.ingest_file(c_file, corpus_type="canonical_system", cite_key="C1")
    kb_offline.ingest_file(pit_file, corpus_type="pitfall_card", cite_key="PIT1")

    # 分仓过滤：只查 pitfall_card 应只返回 PIT1
    resp_pit = kb_offline.search("PINN zero collapse hard boundary ansatz", corpus_type="pitfall_card")
    assert resp_pit.grounded is True
    assert all(h.corpus_type == "pitfall_card" for h in resp_pit.hits)
    assert resp_pit.hits[0].cite_key == "PIT1"

    # 库外完全无关问题 -> 离线模式必须触发 0.05 闸门拒答
    resp_ood_offline = kb_offline.search("红烧肉怎么炒糖色才能肥而不腻")
    assert resp_ood_offline.grounded is False
    assert resp_ood_offline.hits == []
    assert resp_ood_offline.refusal_reason is not None
    assert "0.05" in resp_ood_offline.refusal_reason

    # 场景 B：有向量召回但 Cross-Encoder 精排打分 0.02 < 0.05 -> 仍必须被 0.05 硬闸门拦截拒答
    emb_client = _KeywordVectorEmbeddingClient()
    kb_low_rerank = KnowledgeBase(
        store=KnowledgeStore(tmp_path / "low_gate.sqlite"),
        embedding_client=emb_client,
        rerank_client=_ConstantLowScoreReranker(fixed_score=0.02),
    )
    kb_low_rerank.ingest_file(p_file, corpus_type="paper", cite_key="P1")
    resp_gate = kb_low_rerank.search("M-theory Calabi-Yau string compactification")
    assert resp_gate.grounded is False
    assert resp_gate.top_score == pytest.approx(0.02)
    assert resp_gate.hits == []
    assert "0.05" in (resp_gate.refusal_reason or "")


# ============================================================================
# 5. 批量目录同步 + @function_tool MiniMax 兼容铁律测试
# ============================================================================


def test_sync_directories_and_rag_function_tools_minimax_rules(tmp_path: Path) -> None:
    """验证目录增量同步 `--sync` 与 RAG 工具满足 MiniMax 兼容铁律，且全程隔离不碰真实 data/。"""
    # 构造临时三仓目录树
    (tmp_path / "papers").mkdir(parents=True)
    (tmp_path / "knowledge" / "canonical").mkdir(parents=True)
    (tmp_path / "knowledge" / "pitfalls").mkdir(parents=True)

    (tmp_path / "papers" / "sample_mfg.md").write_text(
        "# Sample MFG\n\nMean-field games couple HJB and FPK with diffusion nu.\n", encoding="utf-8"
    )
    (tmp_path / "knowledge" / "canonical" / "lqr.md").write_text(
        "# LQR Benchmark\n\nStandard quadratic LQR has u* = -b*lam/r.\n", encoding="utf-8"
    )
    (tmp_path / "knowledge" / "pitfalls" / "ito.md").write_text(
        "# Ito Pitfall\n\nNever omit 1/2 in Tr(sigma*sigma^T*Hessian(V)).\n", encoding="utf-8"
    )

    kb = KnowledgeBase(
        store=KnowledgeStore(tmp_path / "knowledge.sqlite"),
        embedding_client=None,
        rerank_client=LocalLexicalReranker(),
    )

    first_sync = kb.sync_directories(tmp_path)
    assert len(first_sync) == 3
    assert all(r.status == "ingested" for r in first_sync)
    assert {r.corpus_type for r in first_sync} == {"paper", "canonical_system", "pitfall_card"}

    second_sync = kb.sync_directories(tmp_path)
    assert all(r.status == "skipped_unchanged" for r in second_sync)

    # 校验两个 @function_tool 的 MiniMax 兼容铁律
    for tool in (search_research_literature, list_indexed_literature):
        assert isinstance(tool, FunctionTool)
        assert tool.strict_json_schema is False
        assert tool.name.isascii()

    # 注入临时隔离知识库并零 Token 测试两个工具调用
    set_default_knowledge_base(kb)
    try:
        list_ctx = ToolContext(
            context=None,
            tool_name=list_indexed_literature.name,
            tool_call_id="call_list_test",
            tool_arguments="{}",
        )
        list_out = json.loads(asyncio.run(list_indexed_literature.on_invoke_tool(list_ctx, "{}")))
        assert list_out["total_documents"] == 3

        search_args = json.dumps({"query": "Ito Tr sigma Hessian 1/2", "corpus_type": "pitfall_card"})
        search_ctx = ToolContext(
            context=None,
            tool_name=search_research_literature.name,
            tool_call_id="call_search_test",
            tool_arguments=search_args,
        )
        search_out = json.loads(
            asyncio.run(search_research_literature.on_invoke_tool(search_ctx, search_args))
        )
        assert search_out["grounded"] is True
        assert search_out["hits"][0]["cite_key"] == "ito"
    finally:
        set_default_knowledge_base(None)


def test_cross_filename_content_hash_dedup_and_rename_relocation(tmp_path: Path) -> None:
    """验证跨文件名 SHA-256 内容去重（重复副本不重复调 Embedding）及论文规范重命名后零成本原地更新元数据。"""
    from dynopt.knowledge.parsers import sanitize_paper_title_filename

    embedder = _KeywordVectorEmbeddingClient()
    kb = KnowledgeBase(
        store=KnowledgeStore(tmp_path / "dedup.sqlite"),
        embedding_client=embedder,
        rerank_client=LocalLexicalReranker(),
    )

    p_old = tmp_path / "01_IJCAI2025_Mean_Field_Games.md"
    content = "# Mean Field Games and Control\n\nCoupled HJB and Fokker-Planck equations ensure equilibrium.\n"
    p_old.write_text(content, encoding="utf-8")

    r1 = kb.ingest_file(p_old, corpus_type="paper")
    assert r1.status == "ingested" and embedder.calls == 1

    # 同内容拷贝为干净空格标题文件 -> 应命中内容哈希去重（embedder.calls 不增加）且优先把路径/标题升级为干净空格版
    p_clean = tmp_path / f"{sanitize_paper_title_filename('Mean Field Games: Control & HJB')}.md"
    assert "_" not in p_clean.name
    p_clean.write_text(content, encoding="utf-8")

    r2 = kb.ingest_file(p_clean, corpus_type="paper")
    assert r2.status == "skipped_unchanged"
    assert embedder.calls == 1
    docs = kb.list_documents()
    assert len(docs) == 1
    assert Path(docs[0].source_path).resolve() == p_clean.resolve()

    # 再把原文件重命名并删除旧路径 -> 同样 0 Embedding 调用并更新路径
    p_renamed = tmp_path / "Mean Field Games Revisited.md"
    p_clean.rename(p_renamed)
    r3 = kb.ingest_file(p_renamed, corpus_type="paper")
    assert r3.status == "skipped_unchanged"
    assert embedder.calls == 1
    assert Path(kb.list_documents()[0].source_path).resolve() == p_renamed.resolve()


def test_pdf_clean_title_extraction_opening_chunks_and_dedup_preserves_title(tmp_path: Path) -> None:
    """验证 PDF 解析自动跳过期刊页眉提取真实标题、跨文件名去重不把标题覆盖为数字编号，以及首页切块快速读取。"""
    # 1. PMLR 风格 PDF：页眉为小字 Proceedings，下方为大字真实标题
    pmlr_pdf = tmp_path / "pmlr_paper.pdf"
    doc_p = fitz.open()
    pg = doc_p.new_page(width=595, height=842)
    pg.insert_textbox(fitz.Rect(50, 40, 545, 70), "Proceedings of Machine Learning Research vol 195:1-25, 2023", fontsize=9)
    pg.insert_textbox(fitz.Rect(50, 95, 545, 160), "Optimal Bandit Algorithms under Safety Constraints", fontsize=16)
    pg.insert_textbox(fitz.Rect(50, 190, 545, 320), "1. Introduction\nWe study safe bandit optimization.", fontsize=10)
    doc_p.save(pmlr_pdf)
    doc_p.close()

    parsed_pmlr = parse_document(pmlr_pdf, corpus_type="paper")
    assert "Optimal Bandit Algorithms" in parsed_pmlr.title
    assert "Proceedings of Machine Learning Research" not in parsed_pmlr.title

    # 2. 数字编号 PDF（13.pdf）入库及跨文件名去重时保留 PDF 真实标题，不被覆盖成 "13"
    embedder = _KeywordVectorEmbeddingClient()
    kb = KnowledgeBase(
        store=KnowledgeStore(tmp_path / "titles.sqlite"),
        embedding_client=embedder,
        rerank_client=LocalLexicalReranker(),
    )
    orig_pdf = tmp_path / "old_name_with_underscores.pdf"
    doc13 = fitz.open()
    doc13.set_metadata({"title": "Reinforcement learning-based multi-impulse rendezvous approach for satellite constellation reconfiguration"})
    p13 = doc13.new_page()
    p13.insert_text((50, 70), "Research paper\nReinforcement learning-based multi-impulse rendezvous approach for satellite constellation reconfiguration")
    doc13.save(orig_pdf)
    doc13.close()

    kb.ingest_file(orig_pdf, corpus_type="paper")
    num_pdf = tmp_path / "13.pdf"
    orig_pdf.rename(num_pdf)
    kb.ingest_file(num_pdf, corpus_type="paper")

    docs = kb.list_documents()
    assert len(docs) == 1
    assert "Reinforcement learning-based multi-impulse rendezvous" in docs[0].title
    assert docs[0].title != "13"

    # 3. 验证 fetch_opening_chunks 快速返回首页切块
    opening = kb.store.fetch_opening_chunks(max_chunk_index=1)
    assert len(opening) >= 1
    assert any("constellation reconfiguration" in row[5] for row in opening)
