from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.documents import Document


@dataclass(frozen=True)
class ScoredChunk:
    """A child-chunk hit from one retrieval channel (dense / bm25)."""

    chunk_id: str
    parent_id: str
    text: str
    metadata: dict
    score: float
    source: str  # "dense" | "bm25"


@dataclass(frozen=True)
class GraphHit:
    """A knowledge-graph fact supporting the query, linked to source chunks."""

    fact: str
    parent_ids: tuple[str, ...]
    score: float = 1.0


@dataclass
class RetrievalResult:
    documents: list[Document] = field(default_factory=list)
    graph_facts: list[str] = field(default_factory=list)
