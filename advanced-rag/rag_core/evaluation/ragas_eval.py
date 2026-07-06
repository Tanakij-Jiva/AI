"""RAGAS evaluation harness.

Captures the three scores that define RAG quality:

- **context precision** — is the retrieval stack (chunking + hybrid search +
  re-ranking) putting relevant chunks at the top?
- **faithfulness** — is the generated answer grounded in the retrieved
  context (the hallucination metric)?
- **answer relevancy** — does the answer actually address the question?

The judge LLM is the same locally-served Llama model (temperature 0) wrapped
for LangChain, and embeddings are the same fastembed model used at retrieval
time, so evaluation runs fully self-hosted.

``ragas`` is an optional extra (``pip install "advanced-rag[eval]"``) because
of its heavy dependency tree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag_core.config import Settings, get_settings
from rag_core.embeddings import FastEmbedEmbeddings
from rag_core.llm import build_chat_model


class RagasNotInstalledError(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            "ragas is not installed. Install the evaluation extra with: "
            'pip install "advanced-rag[eval]"'
        )


@dataclass
class EvalSample:
    question: str
    answer: str
    contexts: list[str] = field(default_factory=list)
    ground_truth: str | None = None


def evaluate_samples(
    samples: list[EvalSample], settings: Settings | None = None
) -> dict[str, Any]:
    """Score answered samples with RAGAS; returns aggregate and per-sample scores."""
    settings = settings or get_settings()
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            AnswerRelevancy,
            Faithfulness,
            LLMContextPrecisionWithoutReference,
        )
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise RagasNotInstalledError() from exc

    judge = LangchainLLMWrapper(build_chat_model(settings, temperature=0.0))
    embeddings = LangchainEmbeddingsWrapper(
        FastEmbedEmbeddings(settings.embedding_model)
    )
    metrics = [
        LLMContextPrecisionWithoutReference(llm=judge),
        Faithfulness(llm=judge),
        AnswerRelevancy(llm=judge, embeddings=embeddings),
    ]

    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": sample.question,
                "response": sample.answer,
                "retrieved_contexts": sample.contexts,
                **(
                    {"reference": sample.ground_truth}
                    if sample.ground_truth
                    else {}
                ),
            }
            for sample in samples
        ]
    )
    result = evaluate(dataset=dataset, metrics=metrics)
    per_sample = result.to_pandas().to_dict(orient="records")
    aggregate = {
        metric: float(sum(scores) / len(scores))
        for metric, scores in _collect_scores(per_sample).items()
        if scores
    }
    return {"aggregate": aggregate, "per_sample": per_sample}


def _collect_scores(per_sample: list[dict]) -> dict[str, list[float]]:
    numeric: dict[str, list[float]] = {}
    for row in per_sample:
        for key, value in row.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric.setdefault(key, []).append(float(value))
    return numeric
