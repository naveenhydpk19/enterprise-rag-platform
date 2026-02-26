"""
Hybrid retrieval combining dense vector search (OpenSearch ANN)
with sparse BM25 — then reranking with Cohere.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

# Optional production imports — not required in local mode
try:
    import cohere
except ImportError:
    cohere = None
try:
    from langchain_community.vectorstores import OpenSearchVectorSearch
    from opensearchpy import OpenSearch
except ImportError:
    OpenSearchVectorSearch = None
    OpenSearch = None

logger = logging.getLogger(__name__)


@dataclass
class HybridSearchConfig:
    index_name: str
    top_k: int = 10
    rerank_top_n: int = 4
    # alpha=1.0 → pure dense, alpha=0.0 → pure BM25
    hybrid_alpha: float = 0.6
    min_score: float = 0.0


class HybridRetriever:
    """
    Combines OpenSearch ANN (kNN) with BM25 lexical search.
    Results are merged via reciprocal rank fusion then reranked
    with Cohere rerank-english-v3.0.
    """

    def __init__(
        self,
        os_client: OpenSearch,
        vector_store: OpenSearchVectorSearch,
        cohere_client: cohere.Client,
        config: HybridSearchConfig,
    ):
        self.os_client = os_client
        self.vector_store = vector_store
        self.cohere_client = cohere_client
        self.config = config

    # ------------------------------------------------------------------ #
    #  Public interface                                                    #
    # ------------------------------------------------------------------ #

    def _get_relevant_documents(self, query: str) -> List[Document]:
        dense_docs = self._dense_search(query)
        sparse_docs = self._bm25_search(query)
        merged = self._reciprocal_rank_fusion(dense_docs, sparse_docs)
        reranked = self._rerank(query, merged)
        return reranked[: self.config.rerank_top_n]

    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        return self._get_relevant_documents(query)

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _dense_search(self, query: str) -> List[Document]:
        """kNN vector search via OpenSearch ANN index."""
        try:
            docs = self.vector_store.similarity_search(
                query,
                k=self.config.top_k,
            )
            logger.debug("Dense search returned %d docs", len(docs))
            return docs
        except Exception:
            logger.exception("Dense search failed for query: %s", query[:80])
            return []

    def _bm25_search(self, query: str) -> List[Document]:
        """BM25 lexical search against the text field."""
        body = {
            "size": self.config.top_k,
            "query": {
                "match": {
                    "text": {
                        "query": query,
                        "operator": "or",
                    }
                }
            },
            "_source": ["text", "metadata"],
        }
        try:
            resp = self.os_client.search(index=self.config.index_name, body=body)
            docs = []
            for hit in resp["hits"]["hits"]:
                if hit["_score"] < self.config.min_score:
                    continue
                docs.append(
                    Document(
                        page_content=hit["_source"]["text"],
                        metadata=hit["_source"].get("metadata", {}),
                    )
                )
            logger.debug("BM25 search returned %d docs", len(docs))
            return docs
        except Exception:
            logger.exception("BM25 search failed")
            return []

    def _reciprocal_rank_fusion(
        self,
        dense: List[Document],
        sparse: List[Document],
        k: int = 60,
    ) -> List[Document]:
        """
        RRF score = sum(1 / (k + rank_i)) across result lists.
        Deduplication is by page_content hash.
        """
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for rank, doc in enumerate(dense, start=1):
            key = hash(doc.page_content)
            scores[key] = scores.get(key, 0.0) + self.config.hybrid_alpha / (k + rank)
            doc_map[key] = doc

        for rank, doc in enumerate(sparse, start=1):
            key = hash(doc.page_content)
            scores[key] = scores.get(key, 0.0) + (1 - self.config.hybrid_alpha) / (k + rank)
            doc_map[key] = doc

        sorted_keys = sorted(scores, key=scores.__getitem__, reverse=True)
        return [doc_map[k] for k in sorted_keys[: self.config.top_k]]

    def _rerank(self, query: str, docs: List[Document]) -> List[Document]:
        """Rerank with Cohere rerank-english-v3.0."""
        if not docs:
            return docs
        try:
            result = self.cohere_client.rerank(
                query=query,
                documents=[d.page_content for d in docs],
                model="rerank-english-v3.0",
                top_n=min(self.config.rerank_top_n, len(docs)),
            )
            return [docs[r.index] for r in result.results]
        except Exception:
            logger.warning("Reranking failed, returning fused results without rerank")
            return docs
