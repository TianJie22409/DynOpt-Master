"""零向量库科研知识存储层（SQLite WAL + float32 BLOB）。

设计思路：
    对个人科研文献库（几十到几百篇论文、数万个切块），单文件 SQLite 配合 WAL 并发模式
    与 NumPy `float32` 二进制向量（BLOB），无需安装 Docker / Milvus / Qdrant 等外部服务，
    同时具备事务一致性、元数据分仓过滤、SHA-256 增量去重与相邻切块回捞能力。
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from dynopt.knowledge.chunking import DocumentChunk
from dynopt.knowledge.parsers import CorpusType, ParsedDocument


@dataclass
class StoredDocumentSummary:
    """数据库中已入库文献的元数据摘要。"""

    doc_id: str
    cite_key: str
    title: str
    source_path: str
    corpus_type: CorpusType
    file_type: str
    content_hash: str
    embedding_model: str
    embedding_dim: int
    chunk_count: int
    updated_at: str


@dataclass
class StoredChunk:
    """从 SQLite 读出的切块及其可选 float32 稠密向量。"""

    chunk_id: str
    doc_id: str
    cite_key: str
    corpus_type: CorpusType
    chunk_index: int
    section_path: str
    page_num: Optional[int]
    text: str
    char_len: int
    has_formula: bool
    embedding: Optional[np.ndarray]


def encode_vector(vec: np.ndarray) -> bytes:
    """将一维向量转为紧凑的 float32 二进制字节串存入 SQLite BLOB。"""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    return arr.tobytes()


def decode_vector(blob: Optional[bytes], expected_dim: int = 0) -> Optional[np.ndarray]:
    """将 SQLite BLOB 还原为 float32 NumPy 向量。"""
    if not blob:
        return None
    arr = np.frombuffer(blob, dtype=np.float32).copy()
    if expected_dim > 0 and arr.size != expected_dim:
        return None
    return arr


class KnowledgeStore:
    """基于 SQLite WAL 模式的单文件科研文献存储引擎。"""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """创建带 WAL 与外键约束的短生命周期连接，避免 Windows 下句柄残留锁文件。"""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    cite_key TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    corpus_type TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    embedding_model TEXT NOT NULL DEFAULT 'none',
                    embedding_dim INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    cite_key TEXT NOT NULL,
                    corpus_type TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    section_path TEXT NOT NULL,
                    page_num INTEGER,
                    text TEXT NOT NULL,
                    char_len INTEGER NOT NULL,
                    has_formula INTEGER NOT NULL DEFAULT 0,
                    embedding BLOB,
                    embedding_dim INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_order
                    ON chunks (doc_id, chunk_index);
                CREATE INDEX IF NOT EXISTS idx_chunks_corpus
                    ON chunks (corpus_type);
                CREATE INDEX IF NOT EXISTS idx_chunks_cite_key
                    ON chunks (cite_key);
                """
            )

    def get_journal_mode(self) -> str:
        """返回当前 SQLite 日志模式（用于验证 WAL 模式已开启）。"""
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def get_state_signature(self) -> tuple[int, int, str]:
        """返回数据库当前状态签名 `(文档数, 切块总数, 最新更新时间)`，供检索内存缓存精准失效。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(chunk_count), 0), COALESCE(MAX(updated_at), '') FROM documents;"
            ).fetchone()
            return (int(row[0]), int(row[1]), str(row[2])) if row else (0, 0, "")

    def needs_ingest(
        self,
        cite_key: str,
        content_hash: str,
        embedding_model: str,
    ) -> bool:
        """判断文献是否需要重新解析与入库（增量同步核心去重逻辑）。

        触发重入库的三种情形：
            1. 文献尚未入库；
            2. 文件内容 SHA-256 哈希已变化；
            3. 之前在无向量离线模式下入库（embedding_model='none'），现在已有可用向量模型。
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT content_hash, embedding_model FROM documents WHERE cite_key = ?;",
                (cite_key,),
            ).fetchone()
            if row is None:
                return True
            if row["content_hash"] != content_hash:
                return True
            if row["embedding_model"] == "none" and embedding_model != "none":
                return True
            return False

    def find_document_by_hash(
        self,
        content_hash: str,
        corpus_type: CorpusType,
        embedding_model: str,
    ) -> Optional[StoredDocumentSummary]:
        """按文件内容 SHA-256 跨文件名查找已入库文献（避免改名或重复副本反复调用 Embedding）。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, cite_key, title, source_path, corpus_type, file_type,
                       content_hash, embedding_model, embedding_dim, chunk_count, updated_at
                FROM documents
                WHERE content_hash = ? AND corpus_type = ?
                ORDER BY embedding_dim DESC, updated_at DESC;
                """,
                (content_hash, corpus_type),
            ).fetchall()
            for r in rows:
                if embedding_model != "none" and r["embedding_model"] == "none":
                    continue
                return StoredDocumentSummary(
                    doc_id=r["doc_id"],
                    cite_key=r["cite_key"],
                    title=r["title"],
                    source_path=r["source_path"],
                    corpus_type=r["corpus_type"],
                    file_type=r["file_type"],
                    content_hash=r["content_hash"],
                    embedding_model=r["embedding_model"],
                    embedding_dim=int(r["embedding_dim"]),
                    chunk_count=int(r["chunk_count"]),
                    updated_at=r["updated_at"],
                )
            return None

    def relocate_document_metadata(
        self,
        old_cite_key: str,
        *,
        new_cite_key: str,
        new_title: str,
        new_source_path: str,
    ) -> bool:
        """文件规范重命名后，零向量化成本原地更新 documents/chunks 的路径、标题与引用键。"""
        now_iso = datetime.now(timezone.utc).isoformat()
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=OFF;")
            cur_row = conn.execute(
                "SELECT doc_id FROM documents WHERE cite_key = ?;", (old_cite_key,)
            ).fetchone()
            if cur_row is None:
                return False
            if new_cite_key != old_cite_key:
                clash = conn.execute(
                    "SELECT 1 FROM documents WHERE cite_key = ?;", (new_cite_key,)
                ).fetchone()
                if clash is not None:
                    # 仅更新 source_path 与 title，保持原 cite_key 避免唯一约束冲突
                    new_cite_key = old_cite_key
            conn.execute(
                """
                UPDATE documents
                SET doc_id = ?, cite_key = ?, title = ?, source_path = ?, updated_at = ?
                WHERE cite_key = ?;
                """,
                (new_cite_key, new_cite_key, new_title, new_source_path, now_iso, old_cite_key),
            )
            if new_cite_key != old_cite_key:
                conn.execute(
                    """
                    UPDATE chunks
                    SET doc_id = ?, cite_key = ?,
                        chunk_id = ? || '::c' || printf('%04d', chunk_index)
                    WHERE cite_key = ?;
                    """,
                    (new_cite_key, new_cite_key, new_cite_key, old_cite_key),
                )
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def upsert_document(
        self,
        doc: ParsedDocument,
        chunks: list[DocumentChunk],
        embeddings: Optional[np.ndarray] = None,
        *,
        embedding_model: str = "none",
    ) -> int:
        """原子事务写入或更新整篇文献及其全部切块与 float32 向量。"""
        now_iso = datetime.now(timezone.utc).isoformat()
        emb_dim = 0
        if embeddings is not None and len(chunks) > 0:
            if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
                raise ValueError(
                    f"向量矩阵形状 {embeddings.shape} 与切块数量 ({len(chunks)}) 不匹配"
                )
            emb_dim = int(embeddings.shape[1])
        else:
            embedding_model = "none"

        with self._connect() as conn:
            # 利用外键 ON DELETE CASCADE 先清理旧切块，再一次性写入新切块
            conn.execute("DELETE FROM documents WHERE cite_key = ?;", (doc.cite_key,))
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, cite_key, title, source_path, corpus_type, file_type,
                    content_hash, embedding_model, embedding_dim, chunk_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    doc.cite_key,
                    doc.cite_key,
                    doc.title,
                    doc.source_path,
                    doc.corpus_type,
                    doc.file_type,
                    doc.content_hash,
                    embedding_model,
                    emb_dim,
                    len(chunks),
                    now_iso,
                ),
            )

            rows = []
            for idx, chunk in enumerate(chunks):
                blob = encode_vector(embeddings[idx]) if embeddings is not None else None
                rows.append(
                    (
                        chunk.chunk_id,
                        doc.cite_key,
                        chunk.cite_key,
                        chunk.corpus_type,
                        chunk.chunk_index,
                        chunk.section_path,
                        chunk.page_num,
                        chunk.text,
                        chunk.char_len,
                        1 if chunk.has_formula else 0,
                        blob,
                        emb_dim,
                    )
                )

            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, cite_key, corpus_type, chunk_index,
                    section_path, page_num, text, char_len, has_formula,
                    embedding, embedding_dim
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows,
            )

        return len(chunks)

    def delete_document(self, cite_key: str) -> bool:
        """按 cite_key 删除整篇文献及其关联切块。"""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE cite_key = ?;", (cite_key,))
            return cur.rowcount > 0

    def list_documents(
        self,
        corpus_type: Optional[CorpusType] = None,
    ) -> list[StoredDocumentSummary]:
        """列出知识库中已入库的文献摘要，支持按语料分仓过滤。"""
        sql = "SELECT * FROM documents"
        params: list[str] = []
        if corpus_type is not None:
            sql += " WHERE corpus_type = ?"
            params.append(corpus_type)
        sql += " ORDER BY corpus_type, cite_key;"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [
                StoredDocumentSummary(
                    doc_id=row["doc_id"],
                    cite_key=row["cite_key"],
                    title=row["title"],
                    source_path=row["source_path"],
                    corpus_type=row["corpus_type"],
                    file_type=row["file_type"],
                    content_hash=row["content_hash"],
                    embedding_model=row["embedding_model"],
                    embedding_dim=int(row["embedding_dim"]),
                    chunk_count=int(row["chunk_count"]),
                    updated_at=row["updated_at"],
                )
                for row in rows
            ]

    def fetch_chunks(
        self,
        *,
        corpus_type: Optional[CorpusType] = None,
        cite_keys: Optional[list[str]] = None,
    ) -> list[StoredChunk]:
        """读取候选检索切块（支持按语料分仓与指定 cite_key 列表过滤）。"""
        clauses: list[str] = []
        params: list[str] = []
        if corpus_type is not None:
            clauses.append("corpus_type = ?")
            params.append(corpus_type)
        if cite_keys:
            placeholders = ",".join("?" for _ in cite_keys)
            clauses.append(f"cite_key IN ({placeholders})")
            params.extend(cite_keys)

        sql = "SELECT * FROM chunks"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY doc_id, chunk_index;"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def fetch_opening_chunks(
        self,
        *,
        max_chunk_index: int = 2,
        corpus_type: Optional[CorpusType] = None,
    ) -> list[tuple[str, str, str, Optional[int], int, str]]:
        """读取每篇文献前若干切块的纯文本（跳过向量 BLOB），用于首页真实标题快速反查。"""
        clauses = ["chunk_index <= ?"]
        params: list[object] = [max(0, int(max_chunk_index))]
        if corpus_type is not None:
            clauses.append("corpus_type = ?")
            params.append(corpus_type)

        sql = (
            "SELECT doc_id, cite_key, section_path, page_num, chunk_index, text "
            "FROM chunks WHERE " + " AND ".join(clauses) + " ORDER BY doc_id, chunk_index;"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [
                (
                    str(r["doc_id"]),
                    str(r["cite_key"]),
                    str(r["section_path"]),
                    int(r["page_num"]) if r["page_num"] is not None else None,
                    int(r["chunk_index"]),
                    str(r["text"]),
                )
                for r in rows
            ]

    def get_neighbor_chunks(
        self,
        doc_id: str,
        chunk_index: int,
        *,
        window: int = 1,
    ) -> tuple[list[StoredChunk], list[StoredChunk]]:
        """回捞同文档前后相邻窗口切块（用于补全命中公式前后文的符号定义）。"""
        if window <= 0:
            return [], []

        low = max(0, chunk_index - window)
        high = chunk_index + window
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chunks
                WHERE doc_id = ? AND chunk_index BETWEEN ? AND ? AND chunk_index != ?
                ORDER BY chunk_index;
                """,
                (doc_id, low, high, chunk_index),
            ).fetchall()

        prev_chunks: list[StoredChunk] = []
        next_chunks: list[StoredChunk] = []
        for row in rows:
            item = self._row_to_chunk(row)
            if item.chunk_index < chunk_index:
                prev_chunks.append(item)
            else:
                next_chunks.append(item)
        return prev_chunks, next_chunks

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> StoredChunk:
        return StoredChunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            cite_key=row["cite_key"],
            corpus_type=row["corpus_type"],
            chunk_index=int(row["chunk_index"]),
            section_path=row["section_path"],
            page_num=int(row["page_num"]) if row["page_num"] is not None else None,
            text=row["text"],
            char_len=int(row["char_len"]),
            has_formula=bool(row["has_formula"]),
            embedding=decode_vector(row["embedding"], int(row["embedding_dim"])),
        )
