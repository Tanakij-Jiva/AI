from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.dependencies import get_pipeline
from app.schemas.chat import ChatRequest, ChatResponse, HistoryResponse, HistoryTurnOut

router = APIRouter(tags=["chat"])


@router.post("/chat")
async def chat(request: ChatRequest, pipeline: Any = Depends(get_pipeline)):
    if request.stream:
        async def event_stream():
            async for event in pipeline.stream_answer(
                request.question,
                session_id=request.session_id,
                metadata_filter=request.filters,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    result = await pipeline.answer(
        request.question,
        session_id=request.session_id,
        metadata_filter=request.filters,
    )
    return ChatResponse(
        answer=result.answer,
        session_id=request.session_id,
        standalone_question=result.standalone_question,
        sources=result.sources,
        graph_facts=result.graph_facts,
    )


@router.get("/chat/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str, pipeline: Any = Depends(get_pipeline)):
    turns = [
        HistoryTurnOut(role=t.role, content=t.content, timestamp=t.timestamp)
        for t in pipeline.memory.get_turns(session_id)
    ]
    return HistoryResponse(session_id=session_id, turns=turns)


@router.delete("/chat/history/{session_id}")
async def clear_history(session_id: str, pipeline: Any = Depends(get_pipeline)):
    pipeline.memory.clear(session_id)
    return {"session_id": session_id, "cleared": True}
