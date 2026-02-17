"""
Main RAG chain — query → retrieve → generate with streaming support.
Uses LangChain LCEL pipeline with LangSmith tracing built in.
"""
from __future__ import annotations

import logging
from typing import AsyncIterator, Iterator

from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough, RunnableSerializable
from langchain_community.llms.sagemaker_endpoint import SagemakerEndpoint
from langsmith import traceable

from src.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a helpful enterprise knowledge assistant.
Use ONLY the context provided to answer the question.
If the context does not contain enough information, say so — do not fabricate answers.

Context:
{context}
"""

_HUMAN_PROMPT = "Question: {question}"


def _format_docs(docs) -> str:
    return "\n\n---\n\n".join(
        f"[Source {i+1}]: {d.page_content}" for i, d in enumerate(docs)
    )


def build_rag_chain(
    retriever: HybridRetriever,
    llm: SagemakerEndpoint,
) -> RunnableSerializable:
    """
    Builds the LCEL RAG chain:
      question → retrieve → format → prompt → llm → parse
    """
    prompt = ChatPromptTemplate.from_messages(
        [("system", _SYSTEM_PROMPT), ("human", _HUMAN_PROMPT)]
    )

    chain = (
        {
            "context": retriever | _format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, llm: SagemakerEndpoint):
        self.retriever = retriever
        self.chain = build_rag_chain(retriever, llm)

    @traceable(name="rag-query")
    def query(self, question: str) -> str:
        logger.info("RAG query: %s", question[:120])
        return self.chain.invoke(question)

    @traceable(name="rag-stream")
    def stream(self, question: str) -> Iterator[str]:
        for chunk in self.chain.stream(question):
            yield chunk

    async def astream(self, question: str) -> AsyncIterator[str]:
        async for chunk in self.chain.astream(question):
            yield chunk

    def query_with_sources(self, question: str) -> dict:
        docs = self.retriever.get_relevant_documents(question)
        answer = self.chain.invoke(question)
        return {
            "answer": answer,
            "sources": [
                {"content": d.page_content[:300], "metadata": d.metadata}
                for d in docs
            ],
        }
