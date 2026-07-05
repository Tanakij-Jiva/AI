from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat, evaluate, health, ingest


def create_app() -> FastAPI:
    app = FastAPI(
        title="Advanced RAG API",
        description=(
            "Enterprise Advanced RAG: hybrid retrieval (Qdrant + BM25 + Neo4j "
            "Graph-RAG) with cross-encoder re-ranking, semantic & parent-child "
            "chunking, hard metadata filtering, multi-turn memory, PII masking, "
            "and RAGAS evaluation. Generation runs on locally-served Llama 3 "
            "(8B/70B via Ollama) orchestrated with LangChain."
        ),
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # tighten for real deployments
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")
    app.include_router(ingest.router, prefix="/api")
    app.include_router(evaluate.router, prefix="/api")
    return app


app = create_app()
