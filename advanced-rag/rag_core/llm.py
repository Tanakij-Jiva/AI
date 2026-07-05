from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rag_core.config import Settings, get_settings

if TYPE_CHECKING:  # pragma: no cover - typing only
    from langchain_core.messages import BaseMessage
    from langchain_ollama import ChatOllama


def build_chat_model(
    settings: Settings | None = None,
    *,
    temperature: float | None = None,
) -> "ChatOllama":
    """Build the Llama chat model used by all LangChain chains.

    Llama 3.x is served by Ollama (self-hosted, OpenAI-key-free). The default
    is ``llama3.1:8b`` for commodity hardware; switch to the 70B tier
    (``llama3.3:70b``) with a single ``RAG_LLM_MODEL`` override — no code
    changes. Utility chains (question condensation, graph extraction,
    evaluation) pass ``temperature=0.0`` for deterministic structured output.
    """
    from langchain_ollama import ChatOllama

    settings = settings or get_settings()
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature if temperature is None else temperature,
        num_ctx=settings.llm_num_ctx,
        num_predict=settings.max_tokens,
    )


def message_text(message: "BaseMessage | Any") -> str:
    """Extract plain text from a chat message or stream chunk.

    ChatOllama returns string content, but LangChain message content is
    formally ``str | list[blocks]`` — handling both keeps every chain robust
    if the serving backend or model family changes.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in (None, "text"):
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)
