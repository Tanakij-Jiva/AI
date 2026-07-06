"""Sparse (lexical) retrieval channel: BM25 over child chunks.

Complements dense retrieval for exact-term queries — error codes, product
names, acronyms — where embedding similarity underperforms. Hard metadata
filters are enforced python-side before ranking is truncated.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from rag_core.retrieval.filters import MetadataFilter
from rag_core.retrieval.types import ScoredChunk
from rag_core.stores.docstore import ChildRecord

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    def __init__(self) -> None:
        self._records: list[ChildRecord] = []
        self._bm25: Any = None

    def rebuild(self, records: Iterable[ChildRecord]) -> int:
        """Rebuild the index from the docstore's child corpus.

        rank-bm25 has no incremental update, so ingestion rebuilds from the
        persisted corpus — acceptable at internal-documentation scale; swap in
        Qdrant sparse vectors or OpenSearch for larger corpora.
        """
        from rank_bm25 import BM25Okapi

        self._records = list(records)
        corpus = [tokenize(record.text) for record in self._records]
        self._bm25 = BM25Okapi(corpus) if corpus else None
        return len(self._records)

    def search(
        self,
        query: str,
        top_k: int,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[ScoredChunk]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        scored = sorted(
            zip(self._records, scores), key=lambda pair: pair[1], reverse=True
        )
        hits: list[ScoredChunk] = []
        for record, score in scored:
            if score <= 0:
                break
            if metadata_filter and not metadata_filter.matches(record.metadata):
                continue
            hits.append(
                ScoredChunk(
                    chunk_id=record.chunk_id,
                    parent_id=record.parent_id,
                    text=record.text,
                    metadata=record.metadata,
                    score=float(score),
                    source="bm25",
                )
            )
            if len(hits) >= top_k:
                break
        return hits
