# Scalable Advanced RAG Architecture

Enterprise-grade Advanced RAG pipeline with a clean separation between the
**API service layer (FastAPI)** and the **core LLM orchestration layer
(LangChain)**. Generation runs on **self-hosted Llama 3 via Ollama** — 8B by
default, 70B with a single config change — so no data leaves your
infrastructure.

```
                      ┌────────────────────────── app/ (FastAPI service layer) ─┐
  Streamlit UI ──────►│  /api/chat  /api/ingest  /api/evaluate  /api/health     │
                      └───────────────┬──────────────────────────────────────────┘
                                      │
                      ┌───────────────▼── rag_core/ (LangChain orchestration) ──┐
   ingest:  docs ──► parent-child + semantic chunking ──► index                 │
                                      │                                         │
   query:   PII masking ──► condense w/ memory ──► HYBRID RETRIEVAL             │
                                      │      ┌──────────────┬──────────────┐    │
                                      │   Qdrant dense    BM25 sparse   Neo4j   │
                                      │   (+ hard payload (post-filter) Graph-  │
                                      │      filters)                   RAG     │
                                      │      └──────┬───────┴──────┬─────┘      │
                                      │      Reciprocal Rank Fusion             │
                                      │             │                           │
                                      │      child → parent resolution          │
                                      │             │                           │
                                      │      cross-encoder re-ranking           │
                                      │             │                           │
                                      │   grounded prompt ──► Llama 3 (Ollama)  │
                                      │             │                           │
                                      │   PII-masked answer + [S#] citations    │
                                      └─────────────────────────────────────────┘
```

## What's implemented

| Capability | Where | Notes |
|---|---|---|
| API / orchestration separation | `app/` vs `rag_core/` | FastAPI is transport-only; all logic is reusable LangChain code |
| Semantic chunking | `rag_core/chunking/semantic.py` | Embedding-distance breakpoints at a percentile threshold — chunks stay topically coherent |
| Parent-child chunking | `rag_core/chunking/parent_child.py` | Small children are indexed (precision), large parents are generated from (context) |
| Dense retrieval | `rag_core/retrieval/vector.py` | Qdrant, cosine ANN, **hard metadata filters pushed into the search** |
| Sparse retrieval | `rag_core/retrieval/bm25.py` | BM25 for exact-term queries (codes, acronyms, names) |
| Graph-RAG | `rag_core/retrieval/graph.py` | LLM-extracted (entity)-[predicate]->(entity) triples in Neo4j with chunk provenance; answers relationship/multi-hop questions |
| Hybrid fusion | `rag_core/retrieval/hybrid.py` | Reciprocal Rank Fusion across the three channels, child→parent resolution, final hard-filter re-check |
| Cross-encoder re-ranking | `rag_core/retrieval/reranker.py` | fastembed ONNX cross-encoder reorders fused candidates before the prompt |
| Hallucination mitigation | `rag_core/prompts/templates.py` | Context-scoped grounded prompt, mandatory `[S#]` citations, explicit "not in the knowledge base" refusal |
| Multi-turn memory | `rag_core/memory/conversation.py` | Per-session turn arrays with sliding window + TTL; history-aware question condensation |
| PII masking | `rag_core/privacy/pii.py` | Email / phone / SSN / credit-card (Luhn-validated) / IP masked on input, context, and output |
| RAGAS evaluation | `rag_core/evaluation/ragas_eval.py` | Context precision, faithfulness, answer relevancy — judged by the same local Llama |
| Production UI | `ui/streamlit_app.py` | Streaming chat with sources, graph facts, filters, session management |

## LLM

Llama 3 served by [Ollama](https://ollama.com) through LangChain's
`ChatOllama` — fully self-hosted, no API keys.

| Tier | Model | Set with |
|---|---|---|
| Default (commodity hardware) | `llama3.1:8b` | `RAG_LLM_MODEL=llama3.1:8b` |
| High quality (GPU host) | `llama3.3:70b` | `RAG_LLM_MODEL=llama3.3:70b` |

Embeddings (`BAAI/bge-small-en-v1.5`) and the cross-encoder re-ranker run
locally via fastembed (ONNX, CPU-friendly) — the whole stack works air-gapped.

## Quick start

```bash
# 1. Start the stack (Ollama, Qdrant, Neo4j, API, UI)
docker compose up -d --build

# 2. Pull the model into Ollama (once)
docker compose exec ollama ollama pull llama3.1:8b
#   or: docker compose exec ollama ollama pull llama3.3:70b

# 3. Ingest the sample knowledge base
python scripts/ingest_sample.py --api http://localhost:8000

# 4. Chat
open http://localhost:8501           # Streamlit UI
open http://localhost:8000/docs      # OpenAPI
```

Local development without Docker:

```bash
pip install -e ".[dev,ui]"
cp .env.example .env                 # point at your Ollama/Qdrant/Neo4j
uvicorn app.main:app --reload        # API on :8000
streamlit run ui/streamlit_app.py    # UI on :8501
```

## API examples

Ingest:

```bash
curl -s localhost:8000/api/ingest -H 'content-type: application/json' -d '{
  "documents": [{
    "content": "All remote access goes through the corporate VPN...",
    "metadata": {"title": "VPN Policy", "doc_type": "policy", "department": "it-security"}
  }]
}'
```

Chat with hard metadata filtering (scoped to `it-security` policies only —
documents outside the filter can never reach the prompt via any retrieval
channel):

```bash
curl -s localhost:8000/api/chat -H 'content-type: application/json' -d '{
  "question": "Do contractors get VPN access, and for how long?",
  "session_id": "demo",
  "filters": {"equals": {"department": "it-security"}, "any_of": {"doc_type": ["policy"]}}
}'
```

Multi-turn follow-up (the pipeline condenses "how do they renew it?" into a
standalone query using session memory):

```bash
curl -s localhost:8000/api/chat -H 'content-type: application/json' \
  -d '{"question": "And how do they renew it?", "session_id": "demo"}'
```

Set `"stream": true` for Server-Sent Events (`sources` → `delta`* → `done`).

## Evaluation (RAGAS)

```bash
pip install -e ".[eval]"
curl -s localhost:8000/api/evaluate -H 'content-type: application/json' -d '{
  "samples": [
    {"question": "How long do contractor VPN accounts last?",
     "ground_truth": "Contractor VPN accounts expire after 90 days."}
  ]
}'
```

Each sample is answered through the live pipeline, then the
(question, retrieved contexts, answer) triple is scored on:

- **context precision** — retrieval stack quality (chunking + hybrid search + re-ranking)
- **faithfulness** — answer grounded in retrieved context (the hallucination metric)
- **answer relevancy** — answer addresses the question

## Design notes

- **Why hybrid?** Dense vectors capture paraphrase, BM25 captures exact terms,
  the graph captures relationships spanning chunks. RRF fuses on rank, so the
  three incomparable score scales combine cleanly, and anything surfaced by
  multiple channels rises.
- **Why parent-child?** Matching small chunks maximizes retrieval precision;
  generating from their parents gives the LLM enough surrounding context to
  answer correctly.
- **Hard filtering is enforced three times**: inside Qdrant's ANN search,
  python-side on BM25 hits, and again on fused parents (the graph channel has
  no native metadata pushdown) — an out-of-scope document cannot leak into the
  prompt.
- **PII is masked at every boundary**: user input before memory/logging/LLM,
  retrieved context before prompting, and the final answer before it leaves
  the API.

## Tests

Pure unit tests, no services required:

```bash
pip install -r requirements-test.txt
pytest -q
```

Covers RRF fusion, semantic chunking (with fake embeddings), parent-child
integrity, BM25 + hard filters, metadata filter semantics, conversation-memory
windowing/TTL, PII masking, the SQLite docstore, and API startup.

## Project layout

```
advanced-rag/
├── app/                  # FastAPI service layer (transport only)
│   ├── api/routes/       # chat, ingest, evaluate, health
│   └── schemas/          # request/response models
├── rag_core/             # LangChain orchestration core
│   ├── chunking/         # semantic + parent-child
│   ├── retrieval/        # vector (Qdrant), bm25, graph (Neo4j), hybrid RRF, reranker, filters
│   ├── memory/           # multi-turn conversation memory
│   ├── privacy/          # PII masking
│   ├── prompts/          # grounded/context-aware templates
│   ├── evaluation/       # RAGAS harness
│   ├── stores/           # SQLite parent/child docstore
│   └── pipeline.py       # end-to-end wiring
├── ui/streamlit_app.py   # production chat UI
├── scripts/              # sample-data ingestion
├── data/sample_docs/     # demo knowledge base
└── tests/                # service-free unit tests
```
