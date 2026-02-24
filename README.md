# Enterprise RAG Platform

Production-grade Retrieval-Augmented Generation (RAG) pipeline built on AWS SageMaker, LangChain, OpenSearch, and pgvector. Designed for high-throughput enterprise knowledge base search with sub-300ms retrieval latency across 10M+ documents.

## Architecture

```
Documents → Ingestion Pipeline → Chunking → Embedding (Cohere) → Vector Store (OpenSearch / pgvector)
                                                                          ↓
User Query → Query Embedding → Hybrid Retrieval (Dense + BM25) → Reranker → LLM (SageMaker) → Response
```

## Features

- **Hybrid retrieval** — dense vector search + BM25 sparse retrieval for best-of-both accuracy
- **Dual vector stores** — OpenSearch for large-scale ANN search, pgvector for relational workloads
- **Evaluation pipeline** — Ragas metrics (faithfulness, answer relevance, context precision)
- **Streaming responses** — token-level streaming via FastAPI + Server-Sent Events
- **SageMaker integration** — training, embedding, and inference all on managed infrastructure
- **Observability** — LangSmith tracing for every chain run, latency, and token usage

## Stack

| Layer | Technology |
|---|---|
| Orchestration | LangChain, LangGraph |
| Vector Stores | OpenSearch (ANN), pgvector (relational) |
| Embeddings | Cohere embed-english-v3, HuggingFace sentence-transformers |
| LLM Backend | AWS SageMaker JumpStart, AWS Bedrock |
| Evaluation | Ragas, LangSmith |
| Infrastructure | AWS SageMaker, EKS, S3, Lambda, ECR |
| API | FastAPI, Uvicorn |
| Monitoring | Datadog, CloudWatch |

## Getting Started

```bash
# Clone and install
git clone https://github.com/naveenhydpk19/enterprise-rag-platform
cd enterprise-rag-platform
pip install -r requirements.txt

# Configure environment
cp configs/config.example.yaml configs/config.yaml
# Edit configs/config.yaml with your AWS credentials and endpoints

# Ingest documents
python scripts/ingest.py --source s3://your-bucket/docs --index enterprise-kb

# Run the API
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

## Evaluation

```bash
# Run Ragas evaluation against test set
python scripts/evaluate.py --dataset data/eval_dataset.json --output results/
```

## Project Structure

```
├── src/
│   ├── retrieval/        # Retrieval chains, hybrid search, reranking
│   ├── ingestion/        # Document loaders, chunking, embedding pipeline
│   ├── evaluation/       # Ragas evaluation harness
│   └── api/              # FastAPI app, streaming endpoints
├── configs/              # YAML configs for environments
├── tests/                # Unit and integration tests
├── scripts/              # CLI tools for ingestion and eval
└── notebooks/            # Exploratory analysis and benchmarks
```

## Benchmarks

| Metric | Baseline (BM25 only) | This System (Hybrid) |
|---|---|---|
| Answer Relevance | 0.61 | 0.87 |
| Faithfulness | 0.72 | 0.91 |
| Context Precision | 0.58 | 0.83 |
| p99 Retrieval Latency | 480ms | 285ms |

## License

MIT
