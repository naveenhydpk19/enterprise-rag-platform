"""
Mock providers for local development — no AWS, no Cohere, no OpenSearch needed.
Swap these in by running with --local flag or setting LOCAL_MODE=true.
"""
from __future__ import annotations

import json
import math
import random
import re
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document


# ── Mock Embeddings ──────────────────────────────────────────────
class MockEmbeddings:
    """Deterministic fake embeddings using character frequency vectors."""

    def __init__(self, dim: int = 64):
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for i, ch in enumerate(text.lower()):
            vec[ord(ch) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


# ── In-Memory Vector Store ───────────────────────────────────────
class InMemoryVectorStore:
    """
    Simple cosine-similarity vector store — no external dependencies.
    Drop-in replacement for OpenSearchVectorSearch in local mode.
    """

    def __init__(self, embeddings: MockEmbeddings):
        self.embeddings = embeddings
        self.docs: List[Document] = []
        self.vectors: List[List[float]] = []

    def add_documents(self, docs: List[Document]) -> None:
        texts = [d.page_content for d in docs]
        vecs = self.embeddings.embed_documents(texts)
        self.docs.extend(docs)
        self.vectors.extend(vecs)

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        if not self.docs:
            return []
        q_vec = self.embeddings.embed_query(query)
        scores = [self._cosine(q_vec, v) for v in self.vectors]
        top_k = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.docs[i] for i in top_k]

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1e-9
        nb = math.sqrt(sum(x * x for x in b)) or 1e-9
        return dot / (na * nb)


# ── Mock OpenSearch client (BM25 simulation) ─────────────────────
class MockOpenSearchClient:
    """Simulates OpenSearch BM25 search using simple TF scoring."""

    def __init__(self, vector_store: InMemoryVectorStore):
        self.vector_store = vector_store

    def search(self, index: str, body: Dict) -> Dict:
        query_text = ""
        try:
            query_text = body["query"]["match"]["text"]["query"]
        except (KeyError, TypeError):
            pass

        results = self.vector_store.similarity_search(query_text, k=10)
        hits = []
        for i, doc in enumerate(results):
            score = 1.0 / (i + 1)  # mock BM25 score
            hits.append({
                "_score": score,
                "_source": {
                    "text": doc.page_content,
                    "metadata": doc.metadata,
                },
            })
        return {"hits": {"hits": hits}}


# ── Mock LLM ─────────────────────────────────────────────────────
class MockLLM:
    """Returns templated answers based on retrieved context."""

    def invoke(self, prompt: Any) -> str:
        prompt_str = str(prompt)
        sources = re.findall(r"\[Source \d+\]: (.{0,120})", prompt_str)
        question_match = re.search(r"Question: (.+)", prompt_str)
        question = question_match.group(1).strip() if question_match else "your question"

        if sources:
            context_snippet = sources[0][:100]
            return (
                f"Based on the provided context, here is what I found regarding '{question}':\n\n"
                f"{context_snippet}...\n\n"
                f"(This is a local mock response. In production, an LLM would synthesise "
                f"all {len(sources)} retrieved sources into a coherent answer.)"
            )
        return (
            f"I could not find relevant context to answer '{question}'. "
            f"Please check that documents have been ingested."
        )

    def stream(self, prompt: Any):
        response = self.invoke(prompt)
        for word in response.split():
            yield word + " "

    async def astream(self, prompt: Any):
        for chunk in self.stream(prompt):
            yield chunk


# ── Mock Cohere Reranker ─────────────────────────────────────────
class MockCohereClient:
    """Deterministic reranker — scores by query-term overlap."""

    def rerank(self, query: str, documents: List[str], model: str, top_n: int):
        query_terms = set(query.lower().split())

        class Result:
            def __init__(self, index, score):
                self.index = index
                self.relevance_score = score

        scored = []
        for i, doc in enumerate(documents):
            doc_terms = set(doc.lower().split())
            overlap = len(query_terms & doc_terms)
            scored.append(Result(i, overlap / (len(query_terms) + 1)))

        scored.sort(key=lambda r: r.relevance_score, reverse=True)
        return type("RerankResponse", (), {"results": scored[:top_n]})()
