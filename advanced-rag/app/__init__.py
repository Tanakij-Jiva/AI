"""FastAPI service layer — HTTP transport only.

All retrieval/generation logic lives in ``rag_core``; this package translates
requests into pipeline calls and results back into JSON/SSE.
"""
