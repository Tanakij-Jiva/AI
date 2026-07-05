from __future__ import annotations

from pydantic import BaseModel, Field

from rag_core.retrieval.filters import MetadataFilter


class EvalSampleIn(BaseModel):
    question: str = Field(min_length=1)
    ground_truth: str | None = None


class EvaluationRequest(BaseModel):
    samples: list[EvalSampleIn] = Field(min_length=1)
    filters: MetadataFilter | None = None


class EvaluationResponse(BaseModel):
    aggregate: dict[str, float] = Field(default_factory=dict)
    per_sample: list[dict] = Field(default_factory=list)
