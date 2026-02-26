"""Tests for hybrid retrieval chain."""

import pytest
from unittest.mock import MagicMock, patch
from langchain.schema import Document
from src.retrieval_chain import HybridRetriever, RetrievalConfig


@pytest.fixture
def mock_retriever():
    with patch("src.retrieval_chain.BedrockEmbeddings"), \
         patch("src.retrieval_chain.OpenSearchVectorSearch"):
        config = RetrievalConfig(top_k=3, score_threshold=0.5)
        retriever = HybridRetriever(
            opensearch_url="http://localhost:9200",
            index_name="test_index",
            config=config,
        )
        return retriever


def test_index_documents(mock_retriever):
    docs = [
        Document(page_content="AWS SageMaker provides managed ML infrastructure"),
        Document(page_content="LangChain enables LLM application development"),
        Document(page_content="RAG combines retrieval with generation for better answers"),
    ]
    mock_retriever.vectorstore.add_documents = MagicMock()
    mock_retriever.index_documents(docs)
    assert mock_retriever._bm25 is not None
    assert len(mock_retriever._bm25_docs) == 3


def test_bm25_scoring(mock_retriever):
    docs = [
        Document(page_content="machine learning model training pipeline"),
        Document(page_content="retrieval augmented generation with opensearch"),
        Document(page_content="kubernetes deployment and scaling"),
    ]
    mock_retriever.vectorstore.add_documents = MagicMock()
    mock_retriever.index_documents(docs)
    assert mock_retriever._bm25 is not None

    from rank_bm25 import BM25Okapi
    tokens = ["retrieval", "opensearch"]
    scores = mock_retriever._bm25.get_scores(tokens)
    assert scores[1] > scores[0]  # doc 1 should score highest


def test_retrieval_empty_results(mock_retriever):
    mock_retriever.vectorstore.similarity_search_with_score = MagicMock(return_value=[])
    results = mock_retriever.retrieve("some query")
    assert results == []


def test_retrieval_config_defaults():
    config = RetrievalConfig()
    assert config.top_k == 5
    assert config.bm25_weight + config.dense_weight == pytest.approx(1.0)
    assert 0.0 <= config.score_threshold <= 1.0
