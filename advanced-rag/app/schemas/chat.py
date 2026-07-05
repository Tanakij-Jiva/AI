from __future__ import annotations

from pydantic import BaseModel, Field

from rag_core.retrieval.filters import MetadataFilter


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str = "default"
    filters: MetadataFilter | None = None
    stream: bool = False


class SourceOut(BaseModel):
    tag: str
    snippet: str
    metadata: dict = Field(default_factory=dict)


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    standalone_question: str
    sources: list[SourceOut] = Field(default_factory=list)
    graph_facts: list[str] = Field(default_factory=list)


class HistoryTurnOut(BaseModel):
    role: str
    content: str
    timestamp: float


class HistoryResponse(BaseModel):
    session_id: str
    turns: list[HistoryTurnOut] = Field(default_factory=list)
