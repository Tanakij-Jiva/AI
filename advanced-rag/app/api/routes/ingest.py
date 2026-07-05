from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from langchain_core.documents import Document

from app.dependencies import get_pipeline
from app.schemas.ingest import IngestRequest, IngestResponse

router = APIRouter(tags=["ingest"])


@router.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest, pipeline: Any = Depends(get_pipeline)):
    documents = [
        Document(page_content=doc.content, metadata=doc.metadata)
        for doc in request.documents
    ]
    stats = pipeline.ingest(documents)
    return IngestResponse(
        documents=stats.documents,
        parents=stats.parents,
        children=stats.children,
        graph_chunks=stats.graph_chunks,
        graph_failures=stats.graph_failures,
    )
