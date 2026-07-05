from __future__ import annotations

import threading
from typing import Any

_pipeline: Any = None
_lock = threading.Lock()


def get_pipeline() -> Any:
    """Lazily build the singleton RAGPipeline.

    Imported lazily so the API process starts (and /health responds) without
    the vector DB, graph DB, or embedding runtime being reachable; the first
    chat/ingest request pays the construction cost instead.
    """
    global _pipeline
    if _pipeline is None:
        with _lock:
            if _pipeline is None:
                from rag_core.pipeline import RAGPipeline

                _pipeline = RAGPipeline()
    return _pipeline
