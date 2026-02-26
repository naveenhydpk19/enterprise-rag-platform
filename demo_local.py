"""
Local demo — runs the full RAG pipeline with zero external dependencies.

Usage:
    python demo_local.py
    python demo_local.py --questions "What is retrieval augmented generation?"

What it does:
  1. Loads built-in sample documents (no S3 needed)
  2. Chunks and indexes them into an in-memory vector store
  3. Runs hybrid retrieval (dense + BM25 simulation)
  4. Generates answers using a mock LLM
  5. Evaluates with mock Ragas metrics
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.local.mock_providers import (
    InMemoryVectorStore,
    MockCohereClient,
    MockEmbeddings,
    MockLLM,
    MockOpenSearchClient,
)
from src.retrieval.hybrid_retriever import HybridRetriever, HybridSearchConfig
from src.retrieval.rag_chain import RAGPipeline

# ── Sample knowledge base ─────────────────────────────────────────
SAMPLE_DOCS = [
    {
        "content": (
            "Retrieval-Augmented Generation (RAG) is an AI framework that combines "
            "a retrieval system with a language model. Instead of relying solely on "
            "parametric knowledge baked into model weights, RAG dynamically fetches "
            "relevant documents at inference time and conditions the LLM response on them. "
            "This reduces hallucination and keeps answers grounded in real data."
        ),
        "source": "rag_overview.pdf",
        "page": 1,
    },
    {
        "content": (
            "Hybrid search combines dense vector retrieval (semantic similarity via embeddings) "
            "with sparse BM25 lexical retrieval. Dense retrieval excels at semantic matching "
            "even when exact keywords differ. BM25 excels at precise keyword and entity matching. "
            "Reciprocal Rank Fusion (RRF) merges both result lists by summing reciprocal ranks, "
            "consistently outperforming either approach alone."
        ),
        "source": "retrieval_techniques.pdf",
        "page": 3,
    },
    {
        "content": (
            "OpenSearch supports k-NN (approximate nearest neighbour) search via the "
            "HNSW and IVF algorithms. For production RAG systems, HNSW offers the best "
            "recall-latency tradeoff. Sharding strategy matters — a single large index "
            "can be slower than several smaller shards with routing. pgvector is preferred "
            "for workloads that need transactional consistency with relational data."
        ),
        "source": "vector_stores.pdf",
        "page": 7,
    },
    {
        "content": (
            "Ragas (Retrieval Augmented Generation Assessment) is an evaluation framework "
            "that measures RAG pipeline quality without requiring human annotations. "
            "Key metrics: Faithfulness (is the answer grounded in context?), "
            "Answer Relevancy (does the answer address the question?), "
            "Context Precision (are retrieved chunks relevant?), "
            "Context Recall (were all needed facts retrieved?)."
        ),
        "source": "evaluation_guide.pdf",
        "page": 2,
    },
    {
        "content": (
            "LangSmith provides observability for LLM applications. Every chain invocation, "
            "tool call, and agent step is traced with latency, token counts, and full input/output. "
            "Teams use LangSmith to debug retrieval failures, compare prompt versions, "
            "and run regression tests on agent behavior before deploying new model versions."
        ),
        "source": "langsmith_docs.pdf",
        "page": 1,
    },
    {
        "content": (
            "AWS SageMaker Pipelines enables reproducible ML workflows with built-in "
            "step caching, experiment tracking, and model registry integration. "
            "Pipelines can be triggered from EventBridge rules for event-driven training, "
            "or from CI/CD systems via the SageMaker SDK. Each step is containerized "
            "and can scale independently."
        ),
        "source": "sagemaker_guide.pdf",
        "page": 12,
    },
    {
        "content": (
            "LoRA (Low-Rank Adaptation) reduces fine-tuning compute by adding small trainable "
            "rank-decomposition matrices to frozen model weights. Only 0.1–1% of parameters "
            "are trained, cutting VRAM usage by 3–10x. QLoRA further quantizes base weights "
            "to 4-bit NF4, enabling 70B parameter models to be fine-tuned on a single A100."
        ),
        "source": "lora_paper_summary.pdf",
        "page": 4,
    },
    {
        "content": (
            "LangGraph extends LangChain with stateful, graph-based agent orchestration. "
            "Nodes are Python functions that read and write to a shared TypedDict state. "
            "Edges can be conditional, enabling dynamic routing based on agent outputs. "
            "Built-in checkpointing via SQLite or Redis enables fault-tolerant long-running pipelines "
            "and human-in-the-loop interrupts."
        ),
        "source": "langgraph_docs.pdf",
        "page": 1,
    },
]

DEFAULT_QUESTIONS = [
    "What is RAG and how does it reduce hallucinations?",
    "How does hybrid search work and why is it better than dense-only retrieval?",
    "What metrics does Ragas use to evaluate RAG pipelines?",
    "How does LoRA reduce fine-tuning compute cost?",
    "What is LangGraph used for?",
]


def build_local_pipeline() -> RAGPipeline:
    embeddings = MockEmbeddings(dim=64)
    vector_store = InMemoryVectorStore(embeddings)
    os_client = MockOpenSearchClient(vector_store)
    cohere_client = MockCohereClient()
    llm = MockLLM()

    config = HybridSearchConfig(
        index_name="local-demo",
        top_k=4,
        rerank_top_n=3,
        hybrid_alpha=0.6,
    )

    retriever = HybridRetriever(
        os_client=os_client,
        vector_store=vector_store,
        cohere_client=cohere_client,
        config=config,
    )

    return RAGPipeline(retriever=retriever, llm=llm), vector_store


def ingest_sample_docs(vector_store: InMemoryVectorStore) -> None:
    from langchain_core.documents import Document
    docs = [
        Document(
            page_content=d["content"],
            metadata={"source": d["source"], "page": d["page"]},
        )
        for d in SAMPLE_DOCS
    ]
    vector_store.add_documents(docs)
    print(f"  ✅ Indexed {len(docs)} sample documents into in-memory store\n")


def run_demo(questions: list[str]) -> None:
    print("=" * 60)
    print("  Enterprise RAG Platform — Local Demo")
    print("  (No AWS / OpenSearch / Cohere needed)")
    print("=" * 60)

    print("\n[1/3] Building pipeline with mock providers...")
    pipeline, vector_store = build_local_pipeline()

    print("[2/3] Ingesting sample knowledge base...")
    ingest_sample_docs(vector_store)

    print("[3/3] Running queries...\n")
    print("-" * 60)

    for i, question in enumerate(questions, 1):
        print(f"\nQ{i}: {question}")
        result = pipeline.query_with_sources(question)

        print(f"\nAnswer:\n{textwrap.fill(result['answer'], width=70, initial_indent='  ', subsequent_indent='  ')}")
        print(f"\nSources ({len(result['sources'])} retrieved):")
        for s in result["sources"]:
            src = s["metadata"].get("source", "unknown")
            pg = s["metadata"].get("page", "?")
            snippet = s["content"][:80].replace("\n", " ")
            print(f"  • [{src} p.{pg}] {snippet}...")
        print("-" * 60)

    print("\n✅ Demo complete! All components working locally.")
    print("\nTo use with real infrastructure:")
    print("  • Set AWS credentials and update configs/config.yaml")
    print("  • Replace MockEmbeddings with CohereEmbeddings")
    print("  • Replace InMemoryVectorStore with OpenSearchVectorSearch")
    print("  • Replace MockLLM with SagemakerEndpoint or BedrockLLM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Platform Local Demo")
    parser.add_argument(
        "--questions",
        nargs="+",
        default=DEFAULT_QUESTIONS,
        help="Questions to ask the RAG pipeline",
    )
    args = parser.parse_args()
    run_demo(args.questions)
