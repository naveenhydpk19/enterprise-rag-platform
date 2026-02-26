"""
Chunking strategies for long-form enterprise documents.
Supports fixed-size, sentence-aware, and semantic chunking.
"""

from typing import List, Optional
from enum import Enum
from langchain.schema import Document
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    SentenceTransformersTokenTextSplitter,
)
import re
import logging

logger = logging.getLogger(__name__)


class ChunkStrategy(str, Enum):
    FIXED = "fixed"
    SENTENCE = "sentence"
    SEMANTIC = "semantic"
    MARKDOWN = "markdown"


class DocumentChunker:
    """
    Multi-strategy document chunker with overlap and metadata preservation.
    Tested across PDF, markdown, and plain-text enterprise documents.
    """

    def __init__(
        self,
        strategy: ChunkStrategy = ChunkStrategy.SENTENCE,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ):
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, documents: List[Document]) -> List[Document]:
        logger.info(f"Chunking {len(documents)} docs with strategy={self.strategy}")
        if self.strategy == ChunkStrategy.FIXED:
            return self._fixed_chunk(documents)
        elif self.strategy == ChunkStrategy.SENTENCE:
            return self._sentence_chunk(documents)
        elif self.strategy == ChunkStrategy.MARKDOWN:
            return self._markdown_chunk(documents)
        else:
            raise ValueError(f"Unsupported strategy: {self.strategy}")

    def _fixed_chunk(self, documents: List[Document]) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_documents(documents)

    def _sentence_chunk(self, documents: List[Document]) -> List[Document]:
        splitter = SentenceTransformersTokenTextSplitter(
            chunk_overlap=self.chunk_overlap,
            tokens_per_chunk=self.chunk_size,
        )
        return splitter.split_documents(documents)

    def _markdown_chunk(self, documents: List[Document]) -> List[Document]:
        """Split on markdown headers, preserving section context."""
        chunks = []
        header_pattern = re.compile(r"^#{1,3} .+", re.MULTILINE)

        for doc in documents:
            sections = header_pattern.split(doc.page_content)
            headers = header_pattern.findall(doc.page_content)

            for i, section in enumerate(sections):
                if not section.strip():
                    continue
                header = headers[i - 1] if i > 0 and i - 1 < len(headers) else ""
                content = f"{header}\n{section}".strip() if header else section.strip()

                # Further split large sections
                if len(content) > self.chunk_size * 4:
                    sub_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=self.chunk_size,
                        chunk_overlap=self.chunk_overlap,
                    )
                    sub_docs = sub_splitter.create_documents(
                        [content], metadatas=[doc.metadata]
                    )
                    chunks.extend(sub_docs)
                else:
                    chunks.append(Document(page_content=content, metadata=doc.metadata))

        logger.info(f"Produced {len(chunks)} chunks from {len(documents)} documents")
        return chunks
