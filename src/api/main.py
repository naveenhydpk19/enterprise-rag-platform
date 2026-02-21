"""
FastAPI application — REST + streaming SSE endpoints for the RAG pipeline.
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Pipeline is initialised at startup via lifespan
_pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialise heavy resources once at startup."""
    global _pipeline
    from src.api.dependencies import build_pipeline
    _pipeline = build_pipeline()
    logger.info("RAG pipeline ready")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Enterprise RAG Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Request / Response models ────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    stream: bool = False


class QueryResponse(BaseModel):
    answer: str
    sources: list
    latency_ms: float


# ── Endpoints ────────────────────────────────────────────────────

@app.get("/healthz")
async def health():
    return {"status": "ok", "pipeline": _pipeline is not None}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")

    if req.stream:
        async def token_stream():
            async for chunk in _pipeline.astream(req.question):
                yield f"data: {chunk}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(token_stream(), media_type="text/event-stream")

    t0 = time.perf_counter()
    result = _pipeline.query_with_sources(req.question)
    latency_ms = (time.perf_counter() - t0) * 1000

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        latency_ms=round(latency_ms, 2),
    )


@app.post("/ingest")
async def ingest(bucket: str, prefix: str):
    """Trigger S3 ingestion job (async in prod — sync here for simplicity)."""
    from src.api.dependencies import build_ingestion_pipeline
    pipeline = build_ingestion_pipeline()
    count = pipeline.ingest_from_s3(bucket, prefix)
    return {"indexed_chunks": count}
