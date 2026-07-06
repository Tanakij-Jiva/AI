"""Hard metadata filtering.

Filters are enforced *inside* Qdrant (payload filter on the ANN search), again
python-side on BM25 hits, and finally re-checked on the fused parent documents
— so a document outside the caller's scope (department, doc_type, access
level, date range) can never reach the prompt through any retrieval channel.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RangeCondition(BaseModel):
    gte: float | None = None
    lte: float | None = None


class MetadataFilter(BaseModel):
    equals: dict[str, Any] = Field(default_factory=dict)
    any_of: dict[str, list[Any]] = Field(default_factory=dict)
    ranges: dict[str, RangeCondition] = Field(default_factory=dict)

    def is_empty(self) -> bool:
        return not (self.equals or self.any_of or self.ranges)

    def matches(self, metadata: dict) -> bool:
        """Python-side enforcement, used for BM25 hits and fused parents."""
        for key, expected in self.equals.items():
            if metadata.get(key) != expected:
                return False
        for key, allowed in self.any_of.items():
            if metadata.get(key) not in allowed:
                return False
        for key, condition in self.ranges.items():
            value = metadata.get(key)
            if not isinstance(value, (int, float)):
                return False
            if condition.gte is not None and value < condition.gte:
                return False
            if condition.lte is not None and value > condition.lte:
                return False
        return True

    def to_qdrant(self) -> Any:
        """Build the equivalent Qdrant payload filter (server-side enforcement)."""
        if self.is_empty():
            return None
        from qdrant_client import models as qm

        must: list[Any] = []
        for key, expected in self.equals.items():
            must.append(
                qm.FieldCondition(key=f"metadata.{key}", match=qm.MatchValue(value=expected))
            )
        for key, allowed in self.any_of.items():
            must.append(
                qm.FieldCondition(key=f"metadata.{key}", match=qm.MatchAny(any=allowed))
            )
        for key, condition in self.ranges.items():
            must.append(
                qm.FieldCondition(
                    key=f"metadata.{key}",
                    range=qm.Range(gte=condition.gte, lte=condition.lte),
                )
            )
        return qm.Filter(must=must)
