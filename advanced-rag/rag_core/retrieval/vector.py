"""Dense (semantic) retrieval channel backed by Qdrant.

Child chunks are indexed; hard metadata filters are pushed down into the ANN
search itself via Qdrant payload filters, so out-of-scope points are excluded
server-side rather than post-filtered.
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from rag_core.config import Settings
from rag_core.retrieval.filters import MetadataFilter
from rag_core.retrieval.types import ScoredChunk


class QdrantVectorIndex:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any = None

    @property
    def client(self) -> Any:
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(
                url=self._settings.qdrant_url,
                api_key=self._settings.qdrant_api_key,
            )
        return self._client

    def ensure_collection(self) -> None:
        from qdrant_client import models as qm

        if not self.client.collection_exists(self._settings.qdrant_collection):
            self.client.create_collection(
                collection_name=self._settings.qdrant_collection,
                vectors_config=qm.VectorParams(
                    size=self._settings.embedding_dim,
                    distance=qm.Distance.COSINE,
                ),
            )

    def upsert(self, children: list[Document], vectors: list[list[float]]) -> int:
        from qdrant_client import models as qm

        self.ensure_collection()
        points = [
            qm.PointStruct(
                id=doc.metadata["chunk_id"],
                vector=vector,
                payload={
                    "text": doc.page_content,
                    "parent_id": doc.metadata["parent_id"],
                    "metadata": doc.metadata,
                },
            )
            for doc, vector in zip(children, vectors)
        ]
        if points:
            self.client.upsert(
                collection_name=self._settings.qdrant_collection, points=points
            )
        return len(points)

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        metadata_filter: MetadataFilter | None = None,
    ) -> list[ScoredChunk]:
        self.ensure_collection()
        query_filter = metadata_filter.to_qdrant() if metadata_filter else None
        response = self.client.query_points(
            collection_name=self._settings.qdrant_collection,
            query=query_vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )
        hits: list[ScoredChunk] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                ScoredChunk(
                    chunk_id=str(point.id),
                    parent_id=str(payload.get("parent_id", "")),
                    text=str(payload.get("text", "")),
                    metadata=dict(payload.get("metadata", {})),
                    score=float(point.score or 0.0),
                    source="dense",
                )
            )
        return hits
