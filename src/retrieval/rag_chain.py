"""
Main RAG chain — query → retrieve → generate with streaming support.
Works in both local (mock) mode and production (SageMaker/Bedrock) mode.
"""
from __future__ import annotations

import logging
from typing import AsyncIterator, Dict, Iterator, List

from langchain_core.documents import Document

try:
    from langchain.prompts import ChatPromptTemplate
    from langchain.schema import StrOutputParser
    from langchain.schema.runnable import RunnablePassthrough
    from langsmith import traceable
except ImportError:
    traceable = lambda **kw: (lambda f: f)

try:
    from langchain_community.llms.sagemaker_endpoint import SagemakerEndpoint
except ImportError:
    SagemakerEndpoint = object

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are a helpful enterprise knowledge assistant.
Use ONLY the context provided to answer the question.
If the context does not contain enough information, say so — do not fabricate answers.

Context:
{context}
"""

_HUMAN_PROMPT = "Question: {question}"


def _format_docs(docs: List[Document]) -> str:
    return "\n\n---\n\n".join(
        f"[Source {i+1}]: {d.page_content}" for i, d in enumerate(docs)
    )


class RAGPipeline:
    """
    Works in two modes:
      - Local mode: llm is a MockLLM (has .invoke(str) -> str)
      - Production mode: llm is SagemakerEndpoint / BedrockLLM (LCEL compatible)
    """

    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self._is_mock = hasattr(llm, '__class__') and 'Mock' in llm.__class__.__name__

    def _build_prompt(self, question: str, docs: List[Document]) -> str:
        context = _format_docs(docs)
        return f"{_SYSTEM_PROMPT.format(context=context)}\n{_HUMAN_PROMPT.format(question=question)}"

    def query(self, question: str) -> str:
        docs = self.retriever._get_relevant_documents(question)
        prompt = self._build_prompt(question, docs)
        return self.llm.invoke(prompt)

    def stream(self, question: str) -> Iterator[str]:
        docs = self.retriever._get_relevant_documents(question)
        prompt = self._build_prompt(question, docs)
        if hasattr(self.llm, 'stream'):
            yield from self.llm.stream(prompt)
        else:
            yield self.llm.invoke(prompt)

    async def astream(self, question: str) -> AsyncIterator[str]:
        docs = self.retriever._get_relevant_documents(question)
        prompt = self._build_prompt(question, docs)
        if hasattr(self.llm, 'astream'):
            async for chunk in self.llm.astream(prompt):
                yield chunk
        else:
            yield self.llm.invoke(prompt)

    def query_with_sources(self, question: str) -> Dict:
        docs = self.retriever._get_relevant_documents(question)
        prompt = self._build_prompt(question, docs)
        answer = self.llm.invoke(prompt)
        return {
            "answer": answer,
            "sources": [
                {"content": d.page_content[:300], "metadata": d.metadata}
                for d in docs
            ],
        }
