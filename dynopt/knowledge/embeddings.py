"""科研文献向量化（bge-m3）与交叉编码精排（bge-reranker-v2-m3）客户端 + 离线降级器。

工程设计说明（对齐 README 第 3 节与第 6.1 节）：
    1. 独立使用 `EMBEDDING_*`（自动回退读取共享 `.env` 的 `SILICONFLOW_*`），
       因为 MiniMax embeddings 接口非 OpenAI 标准格式；
    2. 通过 Protocol 抽象 `EmbeddingClient` 与 `RerankClient`，
       单元测试可注入假客户端实现 0 Token 全链路验证；
    3. 当无 Key 或网络异常时，自动优雅降级为纯 BM25 + 本地词法重叠重排，绝不崩溃。
"""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Protocol

import httpx
import numpy as np

from dynopt.config import Settings, get_settings

logger = logging.getLogger(__name__)

# 科研双语分词正则：同时捕获英文/公式标识符（如 HJB, DOP853, L6-01, V_xx）与中文汉字
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*|\d+(?:\.\d+)?")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")

# 极简中英文高频停用词（过滤纯虚词，避免干扰本地重排打分）
_STOPWORDS: set[str] = {
    "the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "is", "are", "was", "were",
    "be", "by", "with", "as", "at", "from", "that", "this", "it", "we", "can", "what", "how",
    "的", "了", "在", "是", "和", "与", "中", "对", "请", "问", "什么", "怎么", "如何", "吗", "呢", "一下",
}


def scientific_tokenize(text: str, *, include_cjk_unigrams: bool = True) -> list[str]:
    """中英文 + 数学符号友好的零依赖科研分词器（BM25 与本地重排共用）。

    策略：
        - 英文单词与数学/算法标识符（如 `HJB`, `FPK`, `bge-m3`, `DOP853`, `nu`, `sigma`）
          统一转小写保留完整 token；
        - 连续中文片段提取相邻 2-gram（如 `平均场博弈` -> `平均`, `均场`, `场博`, `博弈`），
          并可选补充单字，无需额外安装 `jieba` 即可获得极佳中文术语召回率。
    """
    tokens: list[str] = []
    for m in _LATIN_TOKEN_RE.finditer(text):
        tok = m.group(0).lower()
        if len(tok) >= 1 and tok not in _STOPWORDS:
            tokens.append(tok)

    for m in _CJK_SPAN_RE.finditer(text):
        span = m.group(0)
        # 提取 2-gram 词对，精准命中中文专业词组
        if len(span) >= 2:
            for i in range(len(span) - 1):
                bg = span[i : i + 2]
                if bg not in _STOPWORDS:
                    tokens.append(bg)
        if include_cjk_unigrams:
            for ch in span:
                if ch not in _STOPWORDS:
                    tokens.append(ch)

    return tokens


class EmbeddingClient(Protocol):
    """稠密向量化客户端抽象协议（便于单元测试注入 Mock 实现）。"""

    @property
    def model_name(self) -> str: ...

    @property
    def is_available(self) -> bool: ...

    def embed_texts(self, texts: list[str]) -> Optional[np.ndarray]: ...


class RerankClient(Protocol):
    """精排客户端抽象协议（返回 [(doc_index, relevance_score), ...]，分值范围 0~1）。"""

    @property
    def model_name(self) -> str: ...

    @property
    def is_available(self) -> bool: ...

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[tuple[int, float]]: ...


class SiliconFlowEmbeddingClient:
    """硅基流动 OpenAI 兼容 Embeddings 客户端（默认 `BAAI/bge-m3`，1024 维）。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: Optional[str],
        model: str = "BAAI/bge-m3",
        timeout: float = 60.0,
        batch_size: int = 32,
        max_retries: int = 5,
        max_workers: int = 3,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = (api_key or "").strip() or None
        self._model = model
        self._timeout = timeout
        self._batch_size = max(1, batch_size)
        self._max_retries = max(1, max_retries)
        self._max_workers = max(1, max_workers)

    @classmethod
    def from_settings(cls, settings: Optional[Settings] = None) -> SiliconFlowEmbeddingClient:
        cfg = settings or get_settings()
        return cls(
            base_url=cfg.resolved_embedding_base_url,
            api_key=cfg.resolved_embedding_api_key,
            model=cfg.embedding_model,
        )

    @property
    def model_name(self) -> str:
        return self._model if self.is_available else "none"

    @property
    def is_available(self) -> bool:
        return self._api_key is not None

    def _embed_single_batch(
        self,
        url: str,
        headers: dict[str, str],
        batch_texts: list[str],
    ) -> list[list[float]]:
        """带指数退避重试与超长文本自适应截断的单批向量请求。"""
        max_chars = 5000
        last_exc: Exception | None = None

        for attempt in range(self._max_retries):
            cleaned = [t[:max_chars] if t and t.strip() else " " for t in batch_texts]
            try:
                with httpx.Client(timeout=self._timeout) as client:
                    resp = client.post(
                        url,
                        headers=headers,
                        json={
                            "model": self._model,
                            "input": cleaned,
                            "encoding_format": "float",
                        },
                    )
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait_s = min(30.0, 1.5 * (2**attempt))
                    logger.warning(
                        "Embeddings 接口返回 HTTP %s，%.1fs 后第 %d 次重试...",
                        resp.status_code,
                        wait_s,
                        attempt + 1,
                    )
                    time.sleep(wait_s)
                    continue
                if resp.status_code in (400, 413) and max_chars > 1200:
                    # 偶发高密度 LaTeX/特殊字符超出模型 token 上限时，收缩单块字符上限重试
                    max_chars = max(1200, max_chars // 2)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                data = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
                if len(data) != len(cleaned):
                    raise ValueError(
                        f"Embeddings 返回条数 ({len(data)}) 与请求 ({len(cleaned)}) 不一致"
                    )
                return [item["embedding"] for item in data]
            except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_exc = exc
                wait_s = min(30.0, 1.5 * (2**attempt))
                logger.warning("Embeddings 网络抖动 (%s)，%.1fs 后重试...", exc, wait_s)
                time.sleep(wait_s)
            except Exception as exc:
                last_exc = exc
                break

        raise RuntimeError(f"单批 Embeddings 请求连续失败: {last_exc}")

    def embed_texts(self, texts: list[str]) -> Optional[np.ndarray]:
        """分批调用 `/embeddings` 接口返回 `(N, dim)` 的 float32 矩阵；无 Key 或异常时降级返回 None。"""
        if not texts or not self.is_available:
            return None

        url = f"{self._base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        batches = [
            texts[start : start + self._batch_size]
            for start in range(0, len(texts), self._batch_size)
        ]

        try:
            all_vectors: list[list[float]] = []
            if len(batches) == 1 or self._max_workers == 1:
                for batch in batches:
                    all_vectors.extend(self._embed_single_batch(url, headers, batch))
            else:
                # 温和并发加速百页专著入库，同时严格按原始批次顺序拼接结果
                with ThreadPoolExecutor(max_workers=min(self._max_workers, len(batches))) as pool:
                    futures = [
                        pool.submit(self._embed_single_batch, url, headers, batch)
                        for batch in batches
                    ]
                    for fut in futures:
                        all_vectors.extend(fut.result())
            return np.asarray(all_vectors, dtype=np.float32)
        except Exception as exc:
            logger.warning("Embedding 服务调用失败，自动降级为纯 BM25 模式: %s", exc)
            return None


class LocalLexicalReranker:
    """零依赖离线本地重排器（无 Key 或断网时的平滑降级兜底，仍能触发 0.05 防幻觉闸门）。"""

    @property
    def model_name(self) -> str:
        return "local-lexical-fallback"

    @property
    def is_available(self) -> bool:
        return True

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[tuple[int, float]]:
        if not documents:
            return []

        # 使用 2-gram + 英文词项做高精度匹配（跳过容易误撞的单汉字）
        q_tokens = set(scientific_tokenize(query, include_cjk_unigrams=False))
        if not q_tokens:
            q_tokens = set(scientific_tokenize(query, include_cjk_unigrams=True))
        if not q_tokens:
            return [(i, 0.0) for i in range(min(top_n, len(documents)))]

        scored: list[tuple[int, float]] = []
        q_lower = query.strip().lower()
        for idx, doc in enumerate(documents):
            d_tokens = set(scientific_tokenize(doc, include_cjk_unigrams=False))
            if not d_tokens:
                d_tokens = set(scientific_tokenize(doc, include_cjk_unigrams=True))
            overlap = q_tokens & d_tokens
            if not overlap:
                score = 0.0
            else:
                coverage = len(overlap) / len(q_tokens)
                # 若整段短语直接命中，给予额外置信度加成
                phrase_bonus = 0.15 if (len(q_lower) >= 4 and q_lower in doc.lower()) else 0.0
                score = min(1.0, coverage * 0.85 + phrase_bonus)
            scored.append((idx, float(score)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_n]


class SiliconFlowRerankClient:
    """硅基流动交叉编码精排客户端（默认 `BAAI/bge-reranker-v2-m3`），异常自动回退本地重排。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: Optional[str],
        model: str = "BAAI/bge-reranker-v2-m3",
        timeout: float = 45.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = (api_key or "").strip() or None
        self._model = model
        self._timeout = timeout
        self._fallback = LocalLexicalReranker()

    @classmethod
    def from_settings(cls, settings: Optional[Settings] = None) -> SiliconFlowRerankClient:
        cfg = settings or get_settings()
        return cls(
            base_url=cfg.resolved_embedding_base_url,
            api_key=cfg.resolved_embedding_api_key,
            model=cfg.rerank_model,
        )

    @property
    def model_name(self) -> str:
        return self._model if self.is_available else self._fallback.model_name

    @property
    def is_available(self) -> bool:
        return self._api_key is not None

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        if not self.is_available:
            return self._fallback.rerank(query, documents, top_n)

        url = f"{self._base_url}/rerank"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    url,
                    headers=headers,
                    json={
                        "model": self._model,
                        "query": query,
                        "documents": [d[:6000] for d in documents],
                        "top_n": min(top_n, len(documents)),
                        "return_documents": False,
                    },
                )
                resp.raise_for_status()
                payload = resp.json()
                results = payload.get("results", [])
                parsed = [
                    (int(item["index"]), float(item["relevance_score"]))
                    for item in results
                    if "index" in item and "relevance_score" in item
                ]
                parsed.sort(key=lambda pair: pair[1], reverse=True)
                return parsed[:top_n]
        except Exception as exc:
            logger.warning("Rerank 服务调用失败，自动降级为本地词法重排: %s", exc)
            return self._fallback.rerank(query, documents, top_n)
