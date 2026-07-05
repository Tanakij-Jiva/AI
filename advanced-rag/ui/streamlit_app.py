"""Chat UI for the Advanced RAG API.

Multi-turn sessions are kept server-side by the API's conversation memory;
this client just holds the session_id and renders the transcript, retrieved
sources, and knowledge-graph facts. PII in your messages is masked by the
backend before storage or generation.
"""

from __future__ import annotations

import json
import os
import uuid

import requests
import streamlit as st

API_URL = os.environ.get("RAG_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Advanced RAG Assistant", page_icon="📚", layout="wide")
st.title("📚 Advanced RAG Assistant")
st.caption(
    "Hybrid retrieval (Qdrant + BM25 + Neo4j Graph-RAG) · cross-encoder re-ranking · "
    "Llama 3 via Ollama · PII masked automatically"
)

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "transcript" not in st.session_state:
    st.session_state.transcript = []

with st.sidebar:
    st.header("Hard metadata filters")
    department = st.text_input("department (exact match)")
    doc_types = st.text_input("doc_type (comma-separated any-of)")
    st.divider()
    if st.button("New session"):
        requests.delete(
            f"{API_URL}/api/chat/history/{st.session_state.session_id}", timeout=10
        )
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.transcript = []
        st.rerun()
    st.caption(f"session: `{st.session_state.session_id[:8]}…`")


def build_filters() -> dict | None:
    filters: dict = {"equals": {}, "any_of": {}}
    if department.strip():
        filters["equals"]["department"] = department.strip()
    if doc_types.strip():
        filters["any_of"]["doc_type"] = [t.strip() for t in doc_types.split(",") if t.strip()]
    if not filters["equals"] and not filters["any_of"]:
        return None
    return filters


for turn in st.session_state.transcript:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("sources"):
            with st.expander("Sources & graph facts"):
                for source in turn["sources"]:
                    st.markdown(f"**[{source['tag']}]** `{source['metadata']}`")
                    st.text(source["snippet"])
                for fact in turn.get("graph_facts", []):
                    st.markdown(f"- 🕸 {fact}")

if question := st.chat_input("Ask about the knowledge base…"):
    st.session_state.transcript.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    payload = {
        "question": question,
        "session_id": st.session_state.session_id,
        "filters": build_filters(),
        "stream": True,
    }
    with st.chat_message("assistant"):
        placeholder = st.empty()
        answer_parts: list[str] = []
        sources: list[dict] = []
        graph_facts: list[str] = []
        final_answer = ""
        try:
            with requests.post(
                f"{API_URL}/api/chat", json=payload, stream=True, timeout=300
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    event = json.loads(line[len("data: ") :])
                    if event["type"] == "sources":
                        sources = event["sources"]
                        graph_facts = event["graph_facts"]
                    elif event["type"] == "delta":
                        answer_parts.append(event["text"])
                        placeholder.markdown("".join(answer_parts) + "▌")
                    elif event["type"] == "done":
                        final_answer = event["answer"]
        except requests.RequestException as exc:
            final_answer = f"⚠️ API error: {exc}"

        final_answer = final_answer or "".join(answer_parts)
        placeholder.markdown(final_answer)
        if sources or graph_facts:
            with st.expander("Sources & graph facts"):
                for source in sources:
                    st.markdown(f"**[{source['tag']}]** `{source['metadata']}`")
                    st.text(source["snippet"])
                for fact in graph_facts:
                    st.markdown(f"- 🕸 {fact}")

    st.session_state.transcript.append(
        {
            "role": "assistant",
            "content": final_answer,
            "sources": sources,
            "graph_facts": graph_facts,
        }
    )
