from __future__ import annotations

from typing import Any

from langchain_core.embeddings import Embeddings


class FastEmbedEmbeddings(Embeddings):
    """Local ONNX embeddings via fastembed — no GPU or torch required.

    The heavy runtime is imported lazily so the module stays importable in
    environments (tests, CI) that never embed anything.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_model()
        return [[float(x) for x in vector] for vector in model.embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        model = self._ensure_model()
        # query_embed applies the model's recommended query prefix (bge models).
        if hasattr(model, "query_embed"):
            vector = next(iter(model.query_embed(text)))
            return [float(x) for x in vector]
        return self.embed_documents([text])[0]
