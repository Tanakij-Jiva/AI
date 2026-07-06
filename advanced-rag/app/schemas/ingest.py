from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentIn(BaseModel):
    content: str = Field(min_length=1)
    metadata: dict = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1)


class IngestResponse(BaseModel):
    documents: int
    parents: int
    children: int
    graph_chunks: int
    graph_failures: int
