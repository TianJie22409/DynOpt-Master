"""科研文献 Hybrid RAG 检索管线与增量入库服务（第 2 关核心模块）。

完整检索流水线（严格对齐 README 第 6.1 节）：
    Query
      ├── 稀疏路：Okapi BM25（中英文 + 数学/算法符号友好分词）
      ├── 稠密路：bge-m3 1024 维余弦相似度（NumPy 矩阵向量化计算）
      ▼
    RRF 倒数排名融合（k=60，免归一化，天然抗量纲差异）
      ▼
    bge-reranker-v2-m3 交叉编码精排（无 Key 时优雅降级为本地词法重排）
      ▼
    0.05 防幻觉硬闸门（最高分 < 0.05 直接判 grounded=False 如实拒答）
      ▼
    相邻窗口上下文扩展（chunk_index ± 1 补全符号定义）+ 强制 [cite_key | 章节 | P.页码] 溯源
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from dynopt.config import Settings, get_settings
from dynopt.knowledge.chunking import chunk_document
from dynopt.knowledge.embeddings import (
    EmbeddingClient,
    RerankClient,
    SiliconFlowEmbeddingClient,
    SiliconFlowRerankClient,
    scientific_tokenize,
)
from dynopt.knowledge.parsers import (
    SUPPORTED_EXTENSIONS,
    CorpusType,
    compute_file_sha256,
    derive_default_cite_key,
    extract_clean_pdf_title,
    parse_document,
)
from dynopt.knowledge.store import KnowledgeStore, StoredChunk, StoredDocumentSummary

# README 第 6.1 节规定的防幻觉硬闸门阈值
DEFAULT_SCORE_THRESHOLD = 0.05
DEFAULT_RRF_K = 60


class IngestResult(BaseModel):
    """单篇文献入库结果报告。"""

    cite_key: str
    title: str
    source_path: str
    corpus_type: CorpusType
    status: Literal["ingested", "skipped_unchanged", "error"]
    chunk_count: int
    embedding_model: str
    used_dense_vectors: bool
    error_message: Optional[str] = None


class RetrievalHit(BaseModel):
    """单条通过 0.05 闸门的带溯源检索命中结果。"""

    chunk_id: str
    cite_key: str
    corpus_type: CorpusType
    section_path: str
    page_num: Optional[int] = None
    citation: str = Field(description="标准学术引用标签：《论文标题》（章节，P.页码），标题中下划线统一转为空格")
    rerank_score: float = Field(description="精排置信度分数（须 >= score_threshold）")
    rrf_score: float = Field(description="BM25 + 向量 RRF 融合分数")
    bm25_rank: Optional[int] = Field(default=None, description="BM25 稀疏检索名次（1-based）")
    vector_rank: Optional[int] = Field(default=None, description="向量语义检索名次（1-based）")
    has_formula: bool = False
    text: str = Field(description="命中切块完整正文（公式与定理不被截断）")
    prev_context: str = Field(default="", description="前相邻切块摘录（用于补全符号定义）")
    next_context: str = Field(default="", description="后相邻切块摘录（用于补全推导下文）")


class RetrievalResponse(BaseModel):
    """Hybrid RAG 检索总响应（含防幻觉闸门判定与拒答信号）。"""

    query: str
    grounded: bool = Field(description="是否通过置信度闸门；False 表示库中无相关依据，必须如实拒答")
    score_threshold: float = DEFAULT_SCORE_THRESHOLD
    top_score: float = 0.0
    used_dense_retrieval: bool = False
    reranker_model: str = ""
    total_candidates: int = 0
    refusal_reason: Optional[str] = Field(
        default=None,
        description="当 grounded=False 时给出的明确拒答理由",
    )
    hits: list[RetrievalHit] = Field(default_factory=list)


def format_paper_title(raw_title_or_key: str) -> str:
    """将文献文件名或 cite_key 中的下划线替换为空格并规范空白，便于在书名号《...》中自然阅读。"""
    text = str(raw_title_or_key or "").strip()
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def format_citation(cite_key: str, section_path: str, page_num: Optional[int]) -> str:
    """按统一科研溯源格式输出书名号引用标签：《文献名》（章节，P.页码），不使用方括号或下划线。"""
    clean_title = format_paper_title(cite_key)
    clean_section = format_paper_title(section_path) if section_path else ""
    page_tag = f"P.{page_num}" if page_num is not None else "P.source"
    if clean_section:
        return f"《{clean_title}》（{clean_section}，{page_tag}）"
    return f"《{clean_title}》（{page_tag}）"


def _bm25_rank(
    query: str,
    chunks: list[StoredChunk],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[int, float]]:
    """纯 Python Okapi BM25 稀疏检索打分，返回按分值降序排列的 `(chunk_list_idx, score)`。"""
    query_tokens = scientific_tokenize(query)
    if not query_tokens or not chunks:
        return []

    tokenized_docs = [scientific_tokenize(c.text + " " + c.section_path + " " + c.cite_key) for c in chunks]
    num_docs = len(tokenized_docs)
    doc_lens = [len(toks) for toks in tokenized_docs]
    avgdl = (sum(doc_lens) / num_docs) if num_docs > 0 else 1.0
    if avgdl <= 0:
        avgdl = 1.0

    # 统计文档频率 DF
    df: Counter[str] = Counter()
    tf_list: list[Counter[str]] = []
    for toks in tokenized_docs:
        tf = Counter(toks)
        tf_list.append(tf)
        for term in tf:
            df[term] += 1

    unique_q_terms = list(dict.fromkeys(query_tokens))
    scored: list[tuple[int, float]] = []

    for idx, (tf, dl) in enumerate(zip(tf_list, doc_lens)):
        score = 0.0
        for term in unique_q_terms:
            freq = tf.get(term, 0)
            if freq <= 0:
                continue
            n_q = df.get(term, 0)
            # 标准 Robertson-Sparck Jones 平滑 IDF（保证恒非负）
            idf = math.log(1.0 + (num_docs - n_q + 0.5) / (n_q + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            score += idf * (freq * (k1 + 1.0)) / denom
        if score > 0.0:
            scored.append((idx, score))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def _vector_rank(
    query_vec: Optional[np.ndarray],
    chunks: list[StoredChunk],
) -> list[tuple[int, float]]:
    """向量化 NumPy 余弦相似度召回，返回按相似度降序排列的 `(chunk_list_idx, cosine_sim)`。"""
    if query_vec is None or not chunks:
        return []

    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    q_norm = float(np.linalg.norm(q))
    if q_norm <= 1e-12:
        return []
    q_unit = q / q_norm

    valid_indices: list[int] = []
    vectors: list[np.ndarray] = []
    for idx, chunk in enumerate(chunks):
        if chunk.embedding is not None and chunk.embedding.size == q_unit.size:
            valid_indices.append(idx)
            vectors.append(chunk.embedding)

    if not vectors:
        return []

    mat = np.vstack(vectors)  # (M, dim), float32
    norms = np.linalg.norm(mat, axis=1)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    sims = (mat @ q_unit) / safe_norms

    scored = [(valid_indices[i], float(sims[i])) for i in range(len(valid_indices))]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def _rrf_fuse(
    bm25_ranked: list[tuple[int, float]],
    vector_ranked: list[tuple[int, float]],
    *,
    rrf_k: int = DEFAULT_RRF_K,
) -> tuple[list[tuple[int, float]], dict[int, int], dict[int, int]]:
    """倒数排名融合 RRF（免归一化，将 BM25 与向量两路名次稳健融合成统一排序）。"""
    bm25_rank_map: dict[int, int] = {idx: rank for rank, (idx, _) in enumerate(bm25_ranked, start=1)}
    vec_rank_map: dict[int, int] = {idx: rank for rank, (idx, _) in enumerate(vector_ranked, start=1)}

    all_ids = set(bm25_rank_map.keys()) | set(vec_rank_map.keys())
    fused: list[tuple[int, float]] = []
    for idx in all_ids:
        score = 0.0
        if idx in bm25_rank_map:
            score += 1.0 / (rrf_k + bm25_rank_map[idx])
        if idx in vec_rank_map:
            score += 1.0 / (rrf_k + vec_rank_map[idx])
        fused.append((idx, score))

    fused.sort(key=lambda pair: pair[1], reverse=True)
    return fused, bm25_rank_map, vec_rank_map


def _trim_neighbor(text: str, *, from_end: bool, max_chars: int = 420) -> str:
    """温和裁剪相邻窗口摘录，保留靠近命中切块那一端的符号定义上下文。"""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return ("..." + cleaned[-max_chars:]) if from_end else (cleaned[:max_chars] + "...")


@dataclass
class _SearchIndexCache:
    """面向数万切块大文献库的内存检索缓存（按数据库状态签名自动失效，实现毫秒级反复检索）。"""

    cache_key: tuple
    chunks: list[StoredChunk]
    tf_list: list[Counter[str]]
    df: Counter[str]
    doc_lens: list[int]
    avgdl: float
    valid_vec_indices: list[int]
    unit_vec_matrix: Optional[np.ndarray]


def _build_search_index(cache_key: tuple, chunks: list[StoredChunk]) -> _SearchIndexCache:
    """一次性预计算 BM25 词频表与 L2 归一化向量矩阵，大幅加速 10,000+ 切块检索。"""
    df: Counter[str] = Counter()
    tf_list: list[Counter[str]] = []
    doc_lens: list[int] = []
    valid_vec_indices: list[int] = []
    vectors: list[np.ndarray] = []

    for idx, c in enumerate(chunks):
        toks = scientific_tokenize(c.text + " " + c.section_path + " " + c.cite_key)
        tf = Counter(toks)
        tf_list.append(tf)
        doc_lens.append(len(toks))
        for term in tf:
            df[term] += 1
        if c.embedding is not None and c.embedding.size > 0:
            valid_vec_indices.append(idx)
            vectors.append(c.embedding)

    num_docs = len(chunks)
    avgdl = (sum(doc_lens) / num_docs) if num_docs > 0 else 1.0
    if avgdl <= 0:
        avgdl = 1.0

    unit_mat: Optional[np.ndarray] = None
    if vectors:
        # 仅保留维度一致的向量（防混用不同维度模型）
        dim = vectors[0].size
        aligned_idx: list[int] = []
        aligned_vecs: list[np.ndarray] = []
        for vi, vec in zip(valid_vec_indices, vectors):
            if vec.size == dim:
                aligned_idx.append(vi)
                aligned_vecs.append(vec)
        valid_vec_indices = aligned_idx
        if aligned_vecs:
            mat = np.vstack(aligned_vecs).astype(np.float32, copy=False)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            unit_mat = mat / np.where(norms > 1e-12, norms, 1.0)

    return _SearchIndexCache(
        cache_key=cache_key,
        chunks=chunks,
        tf_list=tf_list,
        df=df,
        doc_lens=doc_lens,
        avgdl=avgdl,
        valid_vec_indices=valid_vec_indices,
        unit_vec_matrix=unit_mat,
    )


def _bm25_rank_from_index(
    query: str,
    index: _SearchIndexCache,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[int, float]]:
    """基于预计算词频索引的快速 Okapi BM25 稀疏检索。"""
    query_tokens = scientific_tokenize(query)
    num_docs = len(index.chunks)
    if not query_tokens or num_docs == 0:
        return []

    unique_q_terms = list(dict.fromkeys(query_tokens))
    idfs = {
        term: math.log(1.0 + (num_docs - index.df.get(term, 0) + 0.5) / (index.df.get(term, 0) + 0.5))
        for term in unique_q_terms
    }
    scored: list[tuple[int, float]] = []
    avgdl = index.avgdl

    for idx, (tf, dl) in enumerate(zip(index.tf_list, index.doc_lens)):
        score = 0.0
        for term in unique_q_terms:
            freq = tf.get(term, 0)
            if freq <= 0:
                continue
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            score += idfs[term] * (freq * (k1 + 1.0)) / denom
        if score > 0.0:
            scored.append((idx, score))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def _vector_rank_from_index(
    query_vec: Optional[np.ndarray],
    index: _SearchIndexCache,
) -> list[tuple[int, float]]:
    """基于预归一化 float32 矩阵的单次矩阵乘法余弦相似度召回（3 万切块约 15ms）。"""
    if query_vec is None or index.unit_vec_matrix is None:
        return []

    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    if q.size != index.unit_vec_matrix.shape[1]:
        return []
    q_norm = float(np.linalg.norm(q))
    if q_norm <= 1e-12:
        return []
    sims = index.unit_vec_matrix @ (q / q_norm)
    order = np.argsort(-sims)
    return [(index.valid_vec_indices[int(pos)], float(sims[int(pos)])) for pos in order]


class KnowledgeBase:
    """DynOpt-Master 科研文献知识库总入口（集解析、原子切块、增量同步与 Hybrid 检索于一体）。"""

    def __init__(
        self,
        store: KnowledgeStore,
        *,
        embedding_client: Optional[EmbeddingClient] = None,
        rerank_client: Optional[RerankClient] = None,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> None:
        self.store = store
        self.embedding_client = embedding_client
        self.rerank_client = rerank_client
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._index_cache: Optional[_SearchIndexCache] = None

    @classmethod
    def from_settings(
        cls,
        settings: Optional[Settings] = None,
        *,
        db_path: Optional[Path | str] = None,
    ) -> KnowledgeBase:
        """从三层配置中心构建默认知识库（自动连接硅基流动 bge-m3 + bge-reranker-v2-m3）。"""
        cfg = settings or get_settings()
        resolved_db = Path(db_path) if db_path is not None else (cfg.resolved_data_dir / "knowledge.sqlite")
        return cls(
            store=KnowledgeStore(resolved_db),
            embedding_client=SiliconFlowEmbeddingClient.from_settings(cfg),
            rerank_client=SiliconFlowRerankClient.from_settings(cfg),
        )

    def ingest_file(
        self,
        path: Path | str,
        *,
        corpus_type: CorpusType = "paper",
        cite_key: Optional[str] = None,
        force: bool = False,
    ) -> IngestResult:
        """解析、公式保护切块、向量化并入库单篇文献（默认启用 SHA-256 增量去重）。"""
        file_path = Path(path)
        resolved_key = cite_key or derive_default_cite_key(file_path)
        content_hash = compute_file_sha256(file_path)
        active_emb_model = (
            self.embedding_client.model_name
            if (self.embedding_client is not None and self.embedding_client.is_available)
            else "none"
        )

        if not force and not self.store.needs_ingest(resolved_key, content_hash, active_emb_model):
            existing = next(
                (d for d in self.store.list_documents() if d.cite_key == resolved_key),
                None,
            )
            return IngestResult(
                cite_key=resolved_key,
                title=existing.title if existing else file_path.stem,
                source_path=str(file_path.resolve()),
                corpus_type=corpus_type,
                status="skipped_unchanged",
                chunk_count=existing.chunk_count if existing else 0,
                embedding_model=existing.embedding_model if existing else active_emb_model,
                used_dense_vectors=bool(existing and existing.embedding_dim > 0),
            )

        # 跨文件名内容哈希去重：同一篇论文改名或存在重复副本时，直接复用已有向量不重复调 Embedding API
        if not force:
            dup_doc = self.store.find_document_by_hash(content_hash, corpus_type, active_emb_model)
            if dup_doc is not None:
                old_exists = Path(dup_doc.source_path).is_file()
                prefer_new_meta = (not old_exists) or ("_" in Path(dup_doc.source_path).stem and "_" not in file_path.stem)
                final_key = dup_doc.cite_key
                final_title = dup_doc.title
                final_path = dup_doc.source_path
                if prefer_new_meta:
                    clean_title = format_paper_title(file_path.stem)
                    if file_path.suffix.lower() == ".pdf":
                        extracted = extract_clean_pdf_title(file_path)
                        if extracted and extracted.strip() and not extracted.strip().isdigit():
                            clean_title = extracted.strip()
                    if clean_title.strip().isdigit() and dup_doc.title and not dup_doc.title.strip().isdigit():
                        clean_title = dup_doc.title
                    self.store.relocate_document_metadata(
                        dup_doc.cite_key,
                        new_cite_key=resolved_key,
                        new_title=clean_title,
                        new_source_path=str(file_path.resolve()),
                    )
                    self._index_cache = None
                    final_key = resolved_key
                    final_title = clean_title
                    final_path = str(file_path.resolve())
                return IngestResult(
                    cite_key=final_key,
                    title=final_title,
                    source_path=final_path,
                    corpus_type=corpus_type,
                    status="skipped_unchanged",
                    chunk_count=dup_doc.chunk_count,
                    embedding_model=dup_doc.embedding_model,
                    used_dense_vectors=dup_doc.embedding_dim > 0,
                )

        doc = parse_document(file_path, corpus_type=corpus_type, cite_key=resolved_key)
        chunks = chunk_document(
            doc,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        embeddings: Optional[np.ndarray] = None
        used_model = "none"
        if chunks and self.embedding_client is not None and self.embedding_client.is_available:
            # 向量化时拼接章节面包屑 + 正文，让向量同时感知“在哪一节”与“写了什么”
            texts_to_embed = [f"[{c.cite_key} | {c.section_path}]\n{c.text}" for c in chunks]
            embeddings = self.embedding_client.embed_texts(texts_to_embed)
            if embeddings is not None:
                used_model = self.embedding_client.model_name

        count = self.store.upsert_document(
            doc,
            chunks,
            embeddings,
            embedding_model=used_model,
        )
        return IngestResult(
            cite_key=doc.cite_key,
            title=doc.title,
            source_path=doc.source_path,
            corpus_type=doc.corpus_type,
            status="ingested",
            chunk_count=count,
            embedding_model=used_model,
            used_dense_vectors=embeddings is not None,
        )

    def sync_directories(
        self,
        data_dir: Optional[Path | str] = None,
        *,
        force: bool = False,
        on_progress: Optional[Callable[[int, int, IngestResult], None]] = None,
    ) -> list[IngestResult]:
        """一键增量扫描三类标准科研语料目录并同步入库（支持实时进度回调与单篇异常容错）。

        目录映射规则：
            - `data/papers/`              -> corpus_type="paper"
            - `data/knowledge/canonical/` -> corpus_type="canonical_system"
            - `data/knowledge/pitfalls/`  -> corpus_type="pitfall_card"
        """
        base = Path(data_dir) if data_dir is not None else get_settings().resolved_data_dir
        folder_map: list[tuple[Path, CorpusType]] = [
            (base / "papers", "paper"),
            (base / "knowledge" / "canonical", "canonical_system"),
            (base / "knowledge" / "pitfalls", "pitfall_card"),
        ]

        # 先收集待扫描清单，便于准确汇报 `[当前/总数]` 进度
        pending_files: list[tuple[Path, CorpusType]] = []
        for folder, corpus_type in folder_map:
            if not folder.is_dir():
                continue
            for file_path in sorted(folder.rglob("*")):
                if not file_path.is_file():
                    continue
                if file_path.name.startswith(".") or file_path.name.startswith("_"):
                    continue
                if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                pending_files.append((file_path, corpus_type))

        total = len(pending_files)
        results: list[IngestResult] = []
        for idx, (file_path, corpus_type) in enumerate(pending_files, start=1):
            try:
                res = self.ingest_file(file_path, corpus_type=corpus_type, force=force)
            except Exception as exc:
                res = IngestResult(
                    cite_key=derive_default_cite_key(file_path),
                    title=file_path.stem,
                    source_path=str(file_path.resolve()),
                    corpus_type=corpus_type,
                    status="error",
                    chunk_count=0,
                    embedding_model="none",
                    used_dense_vectors=False,
                    error_message=f"{type(exc).__name__}: {exc}",
                )
            results.append(res)
            if on_progress is not None:
                on_progress(idx, total, res)
        return results

    def list_documents(
        self,
        corpus_type: Optional[CorpusType] = None,
    ) -> list[StoredDocumentSummary]:
        """列出当前知识库已入库的全部文献。"""
        return self.store.list_documents(corpus_type=corpus_type)

    def _get_or_build_index(
        self,
        *,
        corpus_type: Optional[CorpusType],
        cite_keys: Optional[list[str]],
    ) -> _SearchIndexCache:
        sig = self.store.get_state_signature()
        cache_key = (corpus_type, tuple(cite_keys) if cite_keys else None, sig)
        if self._index_cache is not None and self._index_cache.cache_key == cache_key:
            return self._index_cache
        chunks = self.store.fetch_chunks(corpus_type=corpus_type, cite_keys=cite_keys)
        self._index_cache = _build_search_index(cache_key, chunks)
        return self._index_cache

    def search(
        self,
        query: str,
        *,
        top_k: int = 4,
        corpus_type: Optional[CorpusType] = None,
        cite_keys: Optional[list[str]] = None,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        neighbor_window: int = 1,
        rerank_candidates: int = 15,
    ) -> RetrievalResponse:
        """执行完整 Hybrid RAG 检索（BM25 + 向量 -> RRF -> Rerank -> 0.05 闸门 -> 相邻窗口扩展）。"""
        cleaned_query = query.strip()
        if not cleaned_query:
            return RetrievalResponse(
                query=query,
                grounded=False,
                score_threshold=score_threshold,
                refusal_reason="检索词为空，请提供明确的科研问题或关键词。",
            )

        index = self._get_or_build_index(corpus_type=corpus_type, cite_keys=cite_keys)
        candidates = index.chunks
        if not candidates:
            return RetrievalResponse(
                query=cleaned_query,
                grounded=False,
                score_threshold=score_threshold,
                refusal_reason="当前文献知识库为空（或所选分仓暂无文献），请先导入论文或笔记后再检索。",
            )

        # 第 1 路：BM25 稀疏关键词召回（使用预计算词频缓存）
        bm25_ranked = _bm25_rank_from_index(cleaned_query, index)

        # 第 2 路：bge-m3 稠密语义向量召回（使用预归一化 float32 矩阵缓存）
        vector_ranked: list[tuple[int, float]] = []
        used_dense = False
        if (
            index.unit_vec_matrix is not None
            and self.embedding_client is not None
            and self.embedding_client.is_available
        ):
            q_mat = self.embedding_client.embed_texts([cleaned_query])
            if q_mat is not None and q_mat.shape[0] == 1:
                vector_ranked = _vector_rank_from_index(q_mat[0], index)
                used_dense = bool(vector_ranked)

        # RRF 倒数排名融合
        fused, bm25_rank_map, vec_rank_map = _rrf_fuse(bm25_ranked, vector_ranked)
        if not fused:
            return RetrievalResponse(
                query=cleaned_query,
                grounded=False,
                score_threshold=score_threshold,
                top_score=0.0,
                used_dense_retrieval=used_dense,
                reranker_model=self.rerank_client.model_name if self.rerank_client else "none",
                total_candidates=len(candidates),
                refusal_reason=(
                    f"文献库中未检索到与问题匹配的内容（得分 0.0000 < 阈值 {score_threshold}），"
                    "请如实告知用户文献库暂无相关依据，严禁编造引用。"
                ),
            )

        shortlist = fused[: max(top_k, rerank_candidates)]
        shortlist_chunks = [candidates[idx] for idx, _ in shortlist]
        rrf_score_map = {idx: score for idx, score in shortlist}

        # 精排打分（优先硅基流动 bge-reranker-v2-m3，离线自动降级 LocalLexicalReranker）
        if self.rerank_client is not None:
            reranker_name = self.rerank_client.model_name
            rerank_inputs = [
                f"[{c.cite_key} | {c.section_path}]\n{c.text}" for c in shortlist_chunks
            ]
            reranked_local = self.rerank_client.rerank(
                cleaned_query,
                rerank_inputs,
                top_n=len(shortlist_chunks),
            )
            scored_pairs = [
                (shortlist[local_pos][0], float(rel_score))
                for local_pos, rel_score in reranked_local
                if 0 <= local_pos < len(shortlist)
            ]
        else:
            reranker_name = "rrf-only"
            scored_pairs = shortlist

        top_score = scored_pairs[0][1] if scored_pairs else 0.0

        # 0.05 防幻觉硬闸门：过滤低于阈值的所有片段
        passing = [(idx, sc) for idx, sc in scored_pairs if sc >= score_threshold][:top_k]
        if not passing:
            return RetrievalResponse(
                query=cleaned_query,
                grounded=False,
                score_threshold=score_threshold,
                top_score=round(top_score, 6),
                used_dense_retrieval=used_dense,
                reranker_model=reranker_name,
                total_candidates=len(candidates),
                refusal_reason=(
                    f"文献库最高相关置信度为 {top_score:.4f}，低于防幻觉硬闸门 ({score_threshold})。"
                    "请如实向用户说明当前文献库未收录该主题的相关依据，严禁凭记忆编造文献出处。"
                ),
            )

        # 相邻窗口上下文扩展 + 强制标准学术引用格式化
        doc_title_map = {d.doc_id: d.title for d in self.store.list_documents(corpus_type=corpus_type)}
        hits: list[RetrievalHit] = []
        for idx, rel_score in passing:
            chunk = candidates[idx]
            prev_chunks, next_chunks = self.store.get_neighbor_chunks(
                chunk.doc_id,
                chunk.chunk_index,
                window=neighbor_window,
            )
            prev_ctx = (
                _trim_neighbor("\n\n".join(c.text for c in prev_chunks), from_end=True)
                if prev_chunks
                else ""
            )
            next_ctx = (
                _trim_neighbor("\n\n".join(c.text for c in next_chunks), from_end=False)
                if next_chunks
                else ""
            )
            display_key = chunk.cite_key
            if chunk.cite_key.strip().isdigit():
                real_title = (doc_title_map.get(chunk.doc_id) or "").strip()
                if real_title and not real_title.isdigit():
                    display_key = real_title
            hits.append(
                RetrievalHit(
                    chunk_id=chunk.chunk_id,
                    cite_key=chunk.cite_key,
                    corpus_type=chunk.corpus_type,
                    section_path=chunk.section_path,
                    page_num=chunk.page_num,
                    citation=format_citation(display_key, chunk.section_path, chunk.page_num),
                    rerank_score=round(rel_score, 6),
                    rrf_score=round(rrf_score_map.get(idx, 0.0), 6),
                    bm25_rank=bm25_rank_map.get(idx),
                    vector_rank=vec_rank_map.get(idx),
                    has_formula=chunk.has_formula,
                    text=chunk.text,
                    prev_context=prev_ctx,
                    next_context=next_ctx,
                )
            )

        return RetrievalResponse(
            query=cleaned_query,
            grounded=True,
            score_threshold=score_threshold,
            top_score=round(top_score, 6),
            used_dense_retrieval=used_dense,
            reranker_model=reranker_name,
            total_candidates=len(candidates),
            hits=hits,
        )
