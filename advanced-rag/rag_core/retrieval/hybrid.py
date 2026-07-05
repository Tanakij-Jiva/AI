"""Hybrid retrieval: dense (Qdrant) + sparse (BM25) + Graph-RAG (Neo4j),
fused with Reciprocal Rank Fusion, resolved child→parent, then re-ranked by a
cross-encoder.

RRF fuses on *rank*, not raw scores, so channels with incomparable score
scales (cosine similarity vs BM25 vs graph support counts) combine cleanly. A
parent that surfaces in several channels accumulates score across them and
rises — the core of hybrid recall.
"""

from __future__ import annotations

from collections import Counter
from typing import Protocol, Sequence

from langchain_core.documents import Document

from rag_core.config import Settings
from rag_core.retrieval.filters import MetadataFilter
from rag_core.retrieval.types import GraphHit, RetrievalResult, ScoredChunk
from rag_core.stores.docstore import SQLiteDocStore


class ChunkSearcher(Protocol):
    def search(
        self, query: object, top_k: int, metadata_filter: MetadataFilter | None = None
    ) -> list[ScoredChunk]: ...


class HybridRetriever:
    def __init__(
        self,
        *,
        settings: Settings,
        embedder,
        vector_index,
        bm25_index,
        docstore: SQLiteDocStore,
        graph=None,
        reranker=None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.vector_index = vector_index
        self.bm25_index = bm25_index
        self.docstore = docstore
        self.graph = graph
        self.reranker = reranker

    @staticmethod
    def rrf_fuse(
        rankings: Sequence[Sequence[str]], k: int = 60
    ) -> list[tuple[str, float]]:
        """Reciprocal Rank Fusion: score(id) = Σ_channels 1 / (k + rank)."""
        scores: dict[str, float] = {}
        for ranking in rankings:
            for rank, item_id in enumerate(ranking, start=1):
                scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
        return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)

    @staticmethod
    def _parent_ranking(chunks: list[ScoredChunk]) -> list[str]:
        """Deduplicate child hits into an ordered parent ranking."""
        seen: list[str] = []
        for chunk in chunks:
            if chunk.parent_id and chunk.parent_id not in seen:
                seen.append(chunk.parent_id)
        return seen

    @staticmethod
    def _graph_ranking(hits: list[GraphHit]) -> list[str]:
        """Rank parents by how many graph facts they support."""
        support: Counter[str] = Counter()
        for hit in hits:
            for parent_id in hit.parent_ids:
                support[parent_id] += 1
        return [parent_id for parent_id, _ in support.most_common()]

    def retrieve(
        self, question: str, metadata_filter: MetadataFilter | None = None
    ) -> RetrievalResult:
        query_vector = self.embedder.embed_query(question)
        dense_hits = self.vector_index.search(
            query_vector, self.settings.dense_top_k, metadata_filter
        )
        sparse_hits = self.bm25_index.search(
            question, self.settings.bm25_top_k, metadata_filter
        )
        graph_hits: list[GraphHit] = []
        if self.graph is not None and self.settings.graph_enabled:
            graph_hits = self.graph.retrieve(question, self.settings.graph_top_k)

        fused = self.rrf_fuse(
            [
                self._parent_ranking(dense_hits),
                self._parent_ranking(sparse_hits),
                self._graph_ranking(graph_hits),
            ],
            k=self.settings.rrf_k,
        )

        parents = self.docstore.get_parents([parent_id for parent_id, _ in fused])
        documents: list[Document] = []
        allowed_parents: set[str] = set()
        for parent_id, fused_score in fused:
            parent = parents.get(parent_id)
            if parent is None:
                continue
            # Final hard-filter enforcement: the graph channel has no metadata
            # pushdown, so re-check every fused parent before it can reach the
            # prompt.
            if metadata_filter and not metadata_filter.matches(parent.metadata):
                continue
            allowed_parents.add(parent_id)
            documents.append(
                Document(
                    page_content=parent.page_content,
                    metadata={**parent.metadata, "fused_score": fused_score},
                )
            )

        if self.reranker is not None and self.settings.rerank_enabled:
            documents = self.reranker.rerank(
                question, documents, self.settings.final_top_n
            )
        else:
            documents = documents[: self.settings.final_top_n]

        graph_facts = [
            hit.fact
            for hit in graph_hits
            if not metadata_filter
            or not hit.parent_ids
            or any(pid in allowed_parents for pid in hit.parent_ids)
        ]
        return RetrievalResult(documents=documents, graph_facts=graph_facts)
