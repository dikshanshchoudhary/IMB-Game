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


def test_model_registry_endpoint_does_not_invent_models() -> None:
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    assert "models" in response.json()
    assert response.json()["active_model"] is None


def test_detection_health_requires_api_key() -> None:
    assert client.get("/api/v1/detection/health").status_code == 401
    response = client.get("/api/v1/detection/health", headers={"X-IMB-API-Key": "development-only-inference-key"})
    assert response.status_code == 200
    assert response.json()["model_available"] is False
