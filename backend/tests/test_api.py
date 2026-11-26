from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_root_and_health() -> None:
    assert client.get("/").status_code == 200
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_status_does_not_claim_ai_is_ready() -> None:
    response = client.get("/api/v1/status")
    assert response.status_code == 200
    assert response.json()["ai_services"] == "not_configured"
