"""DynOpt-Master 科研文献 Formula-Aware Hybrid RAG 核心包（第 2 关）。"""

from dynopt.knowledge.chunking import DocumentChunk, chunk_document
from dynopt.knowledge.embeddings import (
    EmbeddingClient,
    LocalLexicalReranker,
    RerankClient,
    SiliconFlowEmbeddingClient,
    SiliconFlowRerankClient,
    scientific_tokenize,
)
from dynopt.knowledge.parsers import (
    CorpusType,
    ParsedDocument,
    ParsedSection,
    parse_document,
)
from dynopt.knowledge.retrieval import (
    DEFAULT_RRF_K,
    DEFAULT_SCORE_THRESHOLD,
    IngestResult,
    KnowledgeBase,
    RetrievalHit,
    RetrievalResponse,
    format_citation,
)
from dynopt.knowledge.store import KnowledgeStore, StoredChunk, StoredDocumentSummary
from dynopt.knowledge.tools import (
    get_default_knowledge_base,
    list_indexed_literature,
    search_research_literature,
    set_default_knowledge_base,
)

__all__ = [
    "CorpusType",
    "ParsedSection",
    "ParsedDocument",
    "parse_document",
    "DocumentChunk",
    "chunk_document",
    "KnowledgeStore",
    "StoredChunk",
    "StoredDocumentSummary",
    "EmbeddingClient",
    "RerankClient",
    "SiliconFlowEmbeddingClient",
    "SiliconFlowRerankClient",
    "LocalLexicalReranker",
    "scientific_tokenize",
    "DEFAULT_SCORE_THRESHOLD",
    "DEFAULT_RRF_K",
    "IngestResult",
    "RetrievalHit",
    "RetrievalResponse",
    "KnowledgeBase",
    "format_citation",
    "get_default_knowledge_base",
    "set_default_knowledge_base",
    "search_research_literature",
    "list_indexed_literature",
]
