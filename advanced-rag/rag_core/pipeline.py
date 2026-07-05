"""End-to-end Advanced RAG pipeline (LangChain orchestration).

Wires together: PII masking → history-aware question condensation → hybrid
retrieval (dense + BM25 + Graph-RAG, RRF-fused, cross-encoder re-ranked, hard
metadata filtering) → grounded generation with Llama → conversation memory
update. The FastAPI layer in ``app/`` only translates HTTP to these calls.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableLambda

from rag_core.chunking.parent_child import ParentChildChunker, default_child_splitter
from rag_core.chunking.semantic import SemanticChunker
from rag_core.config import Settings, get_settings
from rag_core.embeddings import FastEmbedEmbeddings
from rag_core.llm import build_chat_model, message_text
from rag_core.memory.conversation import ConversationMemory
from rag_core.privacy.pii import PIIMasker
from rag_core.prompts.templates import ANSWER_PROMPT, CONDENSE_QUESTION_PROMPT
from rag_core.retrieval.bm25 import BM25Index
from rag_core.retrieval.filters import MetadataFilter
from rag_core.retrieval.hybrid import HybridRetriever
from rag_core.retrieval.reranker import CrossEncoderReranker
from rag_core.retrieval.types import RetrievalResult
from rag_core.retrieval.vector import QdrantVectorIndex
from rag_core.stores.docstore import SQLiteDocStore

logger = logging.getLogger(__name__)

_SOURCE_META_KEYS = ("title", "doc_type", "department", "source")


@dataclass
class IngestStats:
    documents: int = 0
    parents: int = 0
    children: int = 0
    graph_chunks: int = 0
    graph_failures: int = 0


@dataclass
class AnswerResult:
    answer: str
    standalone_question: str
    sources: list[dict] = field(default_factory=list)
    graph_facts: list[str] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

        # Shared services
        self.embedder = FastEmbedEmbeddings(self.settings.embedding_model)
        self.docstore = SQLiteDocStore(self.settings.docstore_path)
        self.memory = ConversationMemory(
            max_turns=self.settings.memory_max_turns,
            ttl_seconds=self.settings.memory_ttl_seconds,
        )
        self.pii = PIIMasker(enabled=self.settings.pii_masking_enabled)

        # Chunking: semantic children inside fixed-size parents
        if self.settings.semantic_chunking_enabled:
            child_splitter: Any = SemanticChunker(
                self.embedder,
                breakpoint_percentile=self.settings.semantic_breakpoint_percentile,
                min_chunk_chars=self.settings.semantic_min_chunk_chars,
                max_chunk_chars=self.settings.child_chunk_size * 2,
            )
        else:
            child_splitter = default_child_splitter(
                self.settings.child_chunk_size, self.settings.child_chunk_overlap
            )
        self.chunker = ParentChildChunker(
            child_splitter=child_splitter,
            parent_chunk_size=self.settings.parent_chunk_size,
            parent_chunk_overlap=self.settings.parent_chunk_overlap,
        )

        # Retrieval channels
        self.vector_index = QdrantVectorIndex(self.settings)
        self.bm25_index = BM25Index()
        self.bm25_index.rebuild(self.docstore.iter_children())
        self.graph = None
        if self.settings.graph_enabled:
            from rag_core.retrieval.graph import GraphRAG, Neo4jGraphStore

            self.graph = GraphRAG(
                Neo4jGraphStore(self.settings),
                build_chat_model(self.settings, temperature=0.0),
            )
        self.reranker = (
            CrossEncoderReranker(self.settings.reranker_model)
            if self.settings.rerank_enabled
            else None
        )
        self.retriever = HybridRetriever(
            settings=self.settings,
            embedder=self.embedder,
            vector_index=self.vector_index,
            bm25_index=self.bm25_index,
            docstore=self.docstore,
            graph=self.graph,
            reranker=self.reranker,
        )

        # LCEL chains
        llm = build_chat_model(self.settings)
        utility_llm = build_chat_model(self.settings, temperature=0.0)
        to_text = RunnableLambda(message_text)
        self._condense_chain = CONDENSE_QUESTION_PROMPT | utility_llm | to_text
        self._answer_chain = ANSWER_PROMPT | llm | to_text
        self._answer_llm_chain = ANSWER_PROMPT | llm  # for token streaming

    # ------------------------------------------------------------------ ingest

    def ingest(self, documents: list[Document]) -> IngestStats:
        stats = IngestStats(documents=len(documents))
        parents, children = self.chunker.split(documents)
        stats.parents = self.docstore.add_parents(parents)
        stats.children = self.docstore.add_children(children)

        vectors = self.embedder.embed_documents([c.page_content for c in children])
        self.vector_index.upsert(children, vectors)
        self.bm25_index.rebuild(self.docstore.iter_children())

        if self.graph is not None:
            for parent in parents:
                if self.graph.ingest(parent):
                    stats.graph_chunks += 1
                else:
                    stats.graph_failures += 1
        return stats

    # ------------------------------------------------------------------ answer

    async def _prepare(
        self,
        question: str,
        session_id: str,
        metadata_filter: MetadataFilter | None,
    ) -> tuple[str, list[BaseMessage], str, RetrievalResult, str]:
        masked_question = self.pii.mask(question)
        history = self.memory.get_messages(session_id)

        standalone = masked_question
        if history:
            standalone = (
                await self._condense_chain.ainvoke(
                    {"history": history, "question": masked_question}
                )
            ).strip() or masked_question

        retrieval = self.retriever.retrieve(standalone, metadata_filter)
        context = self._format_context(retrieval)
        return masked_question, history, standalone, retrieval, context

    async def answer(
        self,
        question: str,
        session_id: str = "default",
        metadata_filter: MetadataFilter | None = None,
    ) -> AnswerResult:
        masked_question, history, standalone, retrieval, context = await self._prepare(
            question, session_id, metadata_filter
        )
        answer = await self._answer_chain.ainvoke(
            {"history": history, "context": context, "question": masked_question}
        )
        answer = self.pii.mask(answer)
        self._remember(session_id, masked_question, answer)
        return self._build_result(answer, standalone, retrieval)

    async def stream_answer(
        self,
        question: str,
        session_id: str = "default",
        metadata_filter: MetadataFilter | None = None,
    ) -> AsyncIterator[dict]:
        """Yield ``sources`` → ``delta``* → ``done`` events for SSE streaming.

        The final ``done`` event carries the PII-masked full answer; clients
        should replace the accumulated deltas with it so output masking holds
        even when a PII value spans two stream chunks.
        """
        masked_question, history, standalone, retrieval, context = await self._prepare(
            question, session_id, metadata_filter
        )
        yield {
            "type": "sources",
            "standalone_question": standalone,
            "sources": self._source_dicts(retrieval.documents),
            "graph_facts": retrieval.graph_facts,
        }

        parts: list[str] = []
        async for chunk in self._answer_llm_chain.astream(
            {"history": history, "context": context, "question": masked_question}
        ):
            delta = message_text(chunk)
            if delta:
                parts.append(delta)
                yield {"type": "delta", "text": delta}

        answer = self.pii.mask("".join(parts))
        self._remember(session_id, masked_question, answer)
        yield {"type": "done", "answer": answer, "session_id": session_id}

    # ------------------------------------------------------------------ helpers

    def _remember(self, session_id: str, question: str, answer: str) -> None:
        self.memory.append(session_id, "user", question)
        self.memory.append(session_id, "assistant", answer)

    def _build_result(
        self, answer: str, standalone: str, retrieval: RetrievalResult
    ) -> AnswerResult:
        return AnswerResult(
            answer=answer,
            standalone_question=standalone,
            sources=self._source_dicts(retrieval.documents),
            graph_facts=retrieval.graph_facts,
            contexts=[doc.page_content for doc in retrieval.documents],
        )

    @staticmethod
    def _source_dicts(documents: list[Document]) -> list[dict]:
        sources = []
        for i, doc in enumerate(documents, start=1):
            sources.append(
                {
                    "tag": f"S{i}",
                    "snippet": doc.page_content[:300],
                    "metadata": {
                        k: v
                        for k, v in doc.metadata.items()
                        if k in (*_SOURCE_META_KEYS, "fused_score", "rerank_score")
                    },
                }
            )
        return sources

    def _format_context(self, retrieval: RetrievalResult) -> str:
        if not retrieval.documents and not retrieval.graph_facts:
            return "(no relevant documents found)"
        blocks: list[str] = []
        for i, doc in enumerate(retrieval.documents, start=1):
            descriptor = ", ".join(
                f"{key}={doc.metadata[key]}"
                for key in _SOURCE_META_KEYS
                if key in doc.metadata
            )
            content = self.pii.mask(doc.page_content)
            blocks.append(f"[S{i}] ({descriptor})\n{content}")
        context = "\n\n".join(blocks)
        if retrieval.graph_facts:
            facts = "\n".join(f"- {fact}" for fact in retrieval.graph_facts)
            context += f"\n\nKnowledge-graph facts:\n{facts}"
        return context
