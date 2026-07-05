from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_pipeline
from app.schemas.evaluation import EvaluationRequest, EvaluationResponse

router = APIRouter(tags=["evaluation"])


@router.post("/evaluate", response_model=EvaluationResponse)
async def evaluate(request: EvaluationRequest, pipeline: Any = Depends(get_pipeline)):
    """Answer each sample through the live pipeline, then score the
    (question, contexts, answer) triples with RAGAS — context precision,
    faithfulness, and answer relevancy."""
    from rag_core.evaluation.ragas_eval import (
        EvalSample,
        RagasNotInstalledError,
        evaluate_samples,
    )

    samples: list[EvalSample] = []
    for sample_in in request.samples:
        result = await pipeline.answer(
            sample_in.question,
            session_id=f"eval::{hash(sample_in.question)}",
            metadata_filter=request.filters,
        )
        samples.append(
            EvalSample(
                question=sample_in.question,
                answer=result.answer,
                contexts=result.contexts,
                ground_truth=sample_in.ground_truth,
            )
        )

    try:
        scores = evaluate_samples(samples)
    except RagasNotInstalledError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return EvaluationResponse(**scores)
