"""科研文献 Hybrid RAG 的 `@function_tool(strict_mode=False)` Agent 工具封装。

严格遵守 MiniMax 兼容铁律：
    - 全部工具均设 `strict_mode=False`；
    - 工具名为纯英文 ASCII（`search_research_literature`、`list_indexed_literature`）；
    - 支持通过 `set_default_knowledge_base()` 注入临时隔离知识库，确保自动化测试 0 污染真实 `data/`。
"""

from __future__ import annotations

import json
from typing import Literal, Optional

from agents import function_tool

from dynopt.knowledge.retrieval import DEFAULT_SCORE_THRESHOLD, KnowledgeBase

# 可覆盖的默认知识库实例（生产环境延迟绑定 data/knowledge.sqlite，测试时可注入 tmp_path 实例）
_ACTIVE_KB: Optional[KnowledgeBase] = None


def set_default_knowledge_base(kb: Optional[KnowledgeBase]) -> None:
    """设置或重置当前工具层使用的 KnowledgeBase 实例（用于测试隔离或切换数据库路径）。"""
    global _ACTIVE_KB
    _ACTIVE_KB = kb


def get_default_knowledge_base() -> KnowledgeBase:
    """获取当前生效的知识库实例（首次调用时从三层配置中心自动初始化）。"""
    global _ACTIVE_KB
    if _ACTIVE_KB is None:
        _ACTIVE_KB = KnowledgeBase.from_settings()
    return _ACTIVE_KB


@function_tool(strict_mode=False)
def search_research_literature(
    query: str,
    corpus_type: Optional[Literal["paper", "canonical_system", "pitfall_card"]] = None,
    top_k: int = 4,
    include_neighbors: bool = True,
) -> str:
    """在本地科研文献库（论文 PDF/.tex、经典算例卡、排障经验卡）中执行 Hybrid RAG 检索。

    检索流程：BM25 + bge-m3 向量召回 -> RRF 融合 -> bge-reranker-v2-m3 精排 -> 0.05 防幻觉硬闸门。
    返回每条命中片段的书名号学术引用 `《论文标题》（章节，P.页码）` 与前后相邻符号定义上下文。
    当返回 `grounded: false` 时，必须如实向用户说明库中无相关依据，严禁编造文献内容或引用！

    Args:
        query: 科研检索问题或专业术语（支持中英文与数学公式关键词）。
        corpus_type: 可选语料分仓过滤（paper / canonical_system / pitfall_card），留空检索全库。
        top_k: 返回的最相关证据条数（建议 3~5）。
        include_neighbors: 是否自动附带前后相邻切块以补全公式符号定义（默认 True）。

    Returns:
        结构化 JSON 字符串，包含 grounded、top_score、refusal_reason 与带溯源标签的 hits 列表。
    """
    kb = get_default_knowledge_base()
    safe_top_k = max(1, min(10, int(top_k)))
    response = kb.search(
        query,
        top_k=safe_top_k,
        corpus_type=corpus_type,
        score_threshold=DEFAULT_SCORE_THRESHOLD,
        neighbor_window=1 if include_neighbors else 0,
    )
    return json.dumps(response.model_dump(mode="json"), ensure_ascii=False, indent=2)


@function_tool(strict_mode=False)
def list_indexed_literature(
    corpus_type: Optional[Literal["paper", "canonical_system", "pitfall_card"]] = None,
    query: Optional[str] = None,
    limit: int = 40,
    offset: int = 0,
) -> str:
    """分页/关键词查看本地科研文献知识库已入库清单（默认最多返回 40 条，避免百篇以上全量倒出撑爆上下文）。

    Args:
        corpus_type: 可选语料分仓过滤（paper / canonical_system / pitfall_card），留空列出全库。
        query: 可选标题或 cite_key 关键词过滤（不区分大小写，如期刊名、方法名或作者姓氏）。
        limit: 单次最多返回条目数（默认 40，上限 120）。
        offset: 分页偏移量（默认 0）。

    Returns:
        包含总文献数、匹配数、分页切片与截断提示的紧凑 JSON 字符串。
    """
    kb = get_default_knowledge_base()
    all_docs = kb.list_documents(corpus_type=corpus_type)
    total_all = len(all_docs)

    q_clean = (query or "").strip().lower()
    if q_clean:
        tokens = [t for t in q_clean.split() if t]
        filtered = [
            d
            for d in all_docs
            if all(
                tok in (d.title or "").lower() or tok in (d.cite_key or "").lower()
                for tok in tokens
            )
        ]
    else:
        filtered = all_docs

    safe_limit = max(1, min(120, int(limit)))
    safe_offset = max(0, int(offset))
    page = filtered[safe_offset : safe_offset + safe_limit]
    truncated = (safe_offset + len(page)) < len(filtered)

    payload: dict[str, object] = {
        "total_documents": total_all,
        "matched_documents": len(filtered),
        "returned_documents": len(page),
        "offset": safe_offset,
        "limit": safe_limit,
        "truncated": truncated,
        "documents": [
            {
                "cite_key": d.cite_key,
                "title": d.title,
                "corpus_type": d.corpus_type,
                "file_type": d.file_type,
                "chunk_count": d.chunk_count,
                "embedding_model": d.embedding_model,
            }
            for d in page
        ],
    }
    if truncated:
        payload["hint"] = (
            f"库内共 {len(filtered)} 篇匹配文献，本次仅返回前 {len(page)} 篇以避免撑爆上下文。"
            "查主题或同期刊论文请优先用 search_research_literature，或传 query 关键词过滤，切勿盲目翻页拉取全库。"
        )
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":") if len(page) > 15 else None)
