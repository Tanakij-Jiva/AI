"""Semantic chunking: split text where the *meaning* shifts, not at a fixed
character count.

Consecutive sentence windows are embedded and the cosine distance between
neighbours is computed; a breakpoint is placed wherever the distance exceeds a
percentile threshold of all distances in the document. This keeps each chunk
topically coherent, which measurably improves context precision because a
retrieved chunk is about one thing instead of straddling two topics.
"""

from __future__ import annotations

import math
import re
from typing import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_BOUNDARY.split(text) if part.strip()]


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    return 1.0 - dot / (norm_a * norm_b)


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[int(rank)]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


class SemanticChunker:
    def __init__(
        self,
        embeddings: Embeddings,
        *,
        breakpoint_percentile: float = 90.0,
        buffer_size: int = 1,
        min_chunk_chars: int = 120,
        max_chunk_chars: int = 2000,
    ) -> None:
        self.embeddings = embeddings
        self.breakpoint_percentile = breakpoint_percentile
        self.buffer_size = buffer_size
        self.min_chunk_chars = min_chunk_chars
        self.max_chunk_chars = max_chunk_chars

    def split_text(self, text: str) -> list[str]:
        sentences = split_sentences(text)
        if len(sentences) <= 1:
            stripped = text.strip()
            return [stripped] if stripped else []

        # Each sentence is embedded with a small buffer of neighbours so the
        # distance signal reflects local topic drift rather than sentence noise.
        windows = [
            " ".join(sentences[max(0, i - self.buffer_size) : i + self.buffer_size + 1])
            for i in range(len(sentences))
        ]
        vectors = self.embeddings.embed_documents(windows)
        distances = [
            cosine_distance(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)
        ]
        threshold = percentile(distances, self.breakpoint_percentile)
        breakpoints = {i for i, d in enumerate(distances) if d > threshold}

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        for i, sentence in enumerate(sentences):
            current.append(sentence)
            current_len += len(sentence) + 1
            at_breakpoint = i in breakpoints
            too_long = current_len >= self.max_chunk_chars
            if at_breakpoint or too_long:
                chunks.append(" ".join(current))
                current, current_len = [], 0
        if current:
            chunks.append(" ".join(current))

        return self._merge_small(chunks)

    def _merge_small(self, chunks: list[str]) -> list[str]:
        merged: list[str] = []
        for chunk in chunks:
            if merged and len(chunk) < self.min_chunk_chars:
                merged[-1] = f"{merged[-1]} {chunk}"
            else:
                merged.append(chunk)
        return merged

    def split_documents(self, documents: list[Document]) -> list[Document]:
        out: list[Document] = []
        for doc in documents:
            for chunk in self.split_text(doc.page_content):
                out.append(Document(page_content=chunk, metadata=dict(doc.metadata)))
        return out
