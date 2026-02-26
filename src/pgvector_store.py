"""
pgvector backend for RAG pipeline.
Uses psycopg2 + pgvector extension for PostgreSQL-based vector storage.
"""

from typing import List, Optional, Tuple
from langchain.schema import Document
from langchain.embeddings.base import Embeddings
import psycopg2
import psycopg2.extras
import numpy as np
import json
import logging
import uuid

logger = logging.getLogger(__name__)


class PgVectorStore:
    """
    Lightweight pgvector wrapper supporting upsert, similarity search,
    and metadata filtering for enterprise RAG workloads.
    """

    def __init__(
        self,
        connection_string: str,
        embeddings: Embeddings,
        table_name: str = "document_embeddings",
        vector_dim: int = 1536,
    ):
        self.conn_str = connection_string
        self.embeddings = embeddings
        self.table_name = table_name
        self.vector_dim = vector_dim
        self._init_table()

    def _get_conn(self):
        return psycopg2.connect(self.conn_str)

    def _init_table(self) -> None:
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {self.table_name} (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        content TEXT NOT NULL,
                        metadata JSONB,
                        embedding vector({self.vector_dim}),
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    );
                """)
                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS {self.table_name}_embedding_idx
                    ON {self.table_name}
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100);
                """)
                conn.commit()
        logger.info(f"Initialized table '{self.table_name}' with ivfflat index.")

    def add_documents(self, documents: List[Document], batch_size: int = 100) -> None:
        """Embed and upsert documents in batches."""
        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            texts = [doc.page_content for doc in batch]
            embeddings = self.embeddings.embed_documents(texts)

            with self._get_conn() as conn:
                with conn.cursor() as cur:
                    records = [
                        (
                            str(uuid.uuid4()),
                            doc.page_content,
                            json.dumps(doc.metadata),
                            embeddings[j],
                        )
                        for j, doc in enumerate(batch)
                    ]
                    psycopg2.extras.execute_values(
                        cur,
                        f"""
                        INSERT INTO {self.table_name} (id, content, metadata, embedding)
                        VALUES %s
                        ON CONFLICT (id) DO UPDATE SET
                            content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding,
                            metadata = EXCLUDED.metadata;
                        """,
                        records,
                        template="(%s, %s, %s::jsonb, %s::vector)",
                    )
                    conn.commit()
            logger.info(f"Upserted batch {i // batch_size + 1}: {len(batch)} docs")

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        metadata_filter: Optional[dict] = None,
    ) -> List[Tuple[Document, float]]:
        """Return top-k documents with cosine similarity scores."""
        query_embedding = self.embeddings.embed_query(query)

        filter_clause = ""
        filter_params: list = []
        if metadata_filter:
            conditions = [f"metadata->>{repr(k)} = %s" for k in metadata_filter]
            filter_clause = "WHERE " + " AND ".join(conditions)
            filter_params = list(metadata_filter.values())

        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT content, metadata,
                           1 - (embedding <=> %s::vector) AS score
                    FROM {self.table_name}
                    {filter_clause}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    [query_embedding] + filter_params + [query_embedding, k],
                )
                rows = cur.fetchall()

        results = []
        for content, metadata, score in rows:
            doc = Document(page_content=content, metadata=metadata or {})
            results.append((doc, float(score)))

        return results
