"""Cross-encoder re-ranking.

The bi-encoder (embedding) stage optimizes recall; the cross-encoder scores
each (query, document) pair jointly and reorders the fused candidates so the
few chunks that actually answer the question reach the prompt — the main
precision lever after retrieval.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def rerank(self, query: str, documents: list[Document], top_n: int) -> list[Document]:
        if not documents:
            return []
        try:
            model = self._ensure_model()
        except Exception:
            logger.exception(
                "cross-encoder unavailable; falling back to fusion order"
            )
            return documents[:top_n]

        passages = [doc.page_content[:2000] for doc in documents]
        scores = list(model.rerank(query, passages))
        ranked = sorted(zip(documents, scores), key=lambda pair: pair[1], reverse=True)
        out: list[Document] = []
        for doc, score in ranked[:top_n]:
            doc.metadata["rerank_score"] = float(score)
            out.append(doc)
        return out
