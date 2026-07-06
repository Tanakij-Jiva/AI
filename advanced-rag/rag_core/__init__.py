"""Core LLM orchestration layer (LangChain) for the Advanced RAG pipeline.

Deliberately decoupled from the API service layer in ``app/`` so retrieval,
chunking, memory, privacy and evaluation logic can be reused from batch jobs,
notebooks, and evaluation harnesses without FastAPI.
"""
