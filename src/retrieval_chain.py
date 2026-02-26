"""
Retrieval chain with hybrid BM25 + dense vector search.
Supports OpenSearch and pgvector backends.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from langchain.schema import Document
from langchain.embeddings import BedrockEmbeddings
from langchain.vectorstores import OpenSearchVectorSearch
from rank_bm25 import BM25Okapi
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class RetrievalConfig:
    top_k: int = 5
    bm25_weight: float = 0.3
    dense_weight: float = 0.7
    score_threshold: float = 0.6
    embedding_model: str = "amazon.titan-embed-text-v1"


class HybridRetriever:
    """
    Hybrid retriever combining BM25 sparse retrieval and
    dense vector similarity for improved recall and precision.
    """

    def __init__(
        self,
        opensearch_url: str,
        index_name: str,
        config: Optional[RetrievalConfig] = None,
        region: str = "us-east-1",
    ):
        self.config = config or RetrievalConfig()
        self.index_name = index_name

        self.embeddings = BedrockEmbeddings(
            model_id=self.config.embedding_model,
            region_name=region,
        )
        self.vectorstore = OpenSearchVectorSearch(
            opensearch_url=opensearch_url,
            index_name=index_name,
            embedding_function=self.embeddings,
        )
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: List[Document] = []

    def index_documents(self, documents: List[Document]) -> None:
        """Index documents into both OpenSearch and BM25."""
        logger.info(f"Indexing {len(documents)} documents into {self.index_name}")

        # Dense index via OpenSearch
        self.vectorstore.add_documents(documents)

        # Sparse BM25 index (in-memory)
        tokenized = [doc.page_content.lower().split() for doc in documents]
        self._bm25 = BM25Okapi(tokenized)
        self._bm25_docs = documents

        logger.info("Indexing complete.")

    def retrieve(self, query: str) -> List[Document]:
        """
        Run hybrid retrieval: combine BM25 and dense scores
        using weighted reciprocal rank fusion.
        """
        top_k = self.config.top_k * 2  # over-fetch before reranking

        # Dense retrieval
        dense_results = self.vectorstore.similarity_search_with_score(query, k=top_k)
        dense_docs = {doc.page_content: (doc, score) for doc, score in dense_results}

        # BM25 retrieval
        bm25_scores: Dict[str, float] = {}
        if self._bm25 is not None:
            tokens = query.lower().split()
            raw_scores = self._bm25.get_scores(tokens)
            top_indices = np.argsort(raw_scores)[::-1][:top_k]
            for idx in top_indices:
                doc = self._bm25_docs[idx]
                bm25_scores[doc.page_content] = float(raw_scores[idx])

        # Weighted score fusion
        fused: Dict[str, float] = {}
        for content, (doc, score) in dense_docs.items():
            fused[content] = self.config.dense_weight * float(score)

        max_bm25 = max(bm25_scores.values(), default=1.0)
        for content, score in bm25_scores.items():
            normalized = score / max_bm25
            fused[content] = fused.get(content, 0.0) + self.config.bm25_weight * normalized

        # Sort and filter by threshold
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        results = []
        for content, score in ranked[: self.config.top_k]:
            if score >= self.config.score_threshold:
                if content in dense_docs:
                    results.append(dense_docs[content][0])

        logger.info(f"Retrieved {len(results)} docs for query: '{query[:60]}...'")
        return results
