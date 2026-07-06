from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint_without_backends():
    """The service layer must start and answer /health without any backing
    services (Ollama, Qdrant, Neo4j) — the pipeline is built lazily."""
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_openapi_lists_core_routes():
    client = TestClient(app)
    paths = client.get("/openapi.json").json()["paths"]
    for route in ("/api/chat", "/api/ingest", "/api/evaluate", "/api/health"):
        assert route in paths
