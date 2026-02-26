"""
Document ingestion pipeline — load → split → embed → index.
Supports S3, local files, and Confluence sources.
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import List, Optional

import boto3
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    ConfluenceLoader,
    DirectoryLoader,
    PyPDFLoader,
    S3FileLoader,
)
from langchain_community.vectorstores import OpenSearchVectorSearch
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    Loads documents from various sources, chunks them, generates
    embeddings, and upserts into OpenSearch (ANN) + pgvector.
    """

    def __init__(
        self,
        vector_store: OpenSearchVectorSearch,
        embeddings,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        batch_size: int = 96,
    ):
        self.vector_store = vector_store
        self.embeddings = embeddings
        self.batch_size = batch_size
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ------------------------------------------------------------------ #

    def ingest_from_s3(self, bucket: str, prefix: str) -> int:
        """Ingest all PDF/text documents from an S3 prefix."""
        s3 = boto3.client("s3")
        paginator = s3.get_paginator("list_objects_v2")
        docs: List[Document] = []

        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if not key.endswith((".pdf", ".txt", ".md")):
                    continue
                try:
                    loader = S3FileLoader(bucket, key)
                    docs.extend(loader.load())
                    logger.debug("Loaded s3://%s/%s", bucket, key)
                except Exception:
                    logger.warning("Failed to load s3://%s/%s", bucket, key, exc_info=True)

        return self._process_and_index(docs)

    def ingest_from_directory(self, path: str) -> int:
        """Ingest from a local directory (useful for dev/testing)."""
        loader = DirectoryLoader(path, glob="**/*.{pdf,txt,md}", show_progress=True)
        docs = loader.load()
        return self._process_and_index(docs)

    # ------------------------------------------------------------------ #

    def _process_and_index(self, docs: List[Document]) -> int:
        if not docs:
            logger.warning("No documents to ingest")
            return 0

        chunks = self.splitter.split_documents(docs)
        logger.info("Split %d docs into %d chunks", len(docs), len(chunks))

        # Deduplicate by content hash
        seen: set[str] = set()
        unique_chunks: List[Document] = []
        for chunk in chunks:
            h = hashlib.md5(chunk.page_content.encode()).hexdigest()
            if h not in seen:
                seen.add(h)
                unique_chunks.append(chunk)

        logger.info("Unique chunks after dedup: %d", len(unique_chunks))
        self._batch_upsert(unique_chunks)
        return len(unique_chunks)

    def _batch_upsert(self, chunks: List[Document]) -> None:
        total = len(chunks)
        for i in range(0, total, self.batch_size):
            batch = chunks[i : i + self.batch_size]
            start = time.perf_counter()
            self.vector_store.add_documents(batch)
            elapsed = time.perf_counter() - start
            logger.info(
                "Indexed batch %d/%d (%d docs) in %.2fs",
                i // self.batch_size + 1,
                -(-total // self.batch_size),
                len(batch),
                elapsed,
            )
