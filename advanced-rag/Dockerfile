FROM python:3.12-slim

WORKDIR /srv/advanced-rag

COPY pyproject.toml README.md ./
COPY app ./app
COPY rag_core ./rag_core
COPY ui ./ui
COPY scripts ./scripts
COPY data/sample_docs ./data/sample_docs

RUN pip install --no-cache-dir ".[ui]"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
