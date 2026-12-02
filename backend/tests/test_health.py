"""Unit and integration tests for service health, metadata, and class listing."""

from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def test_health_endpoint():
    """Verify /api/health responds with healthy status."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "timestamp" in data
    assert data["service"] == "DermAI Backend"


def test_classes_endpoint():
    """Verify /api/classes lists all 7 HAM10000 diagnostic categories."""
    response = client.get("/api/classes")
    assert response.status_code == 200
    data = response.json()
    assert "classes" in data
    assert len(data["classes"]) == 7
    codes = [item["code"] for item in data["classes"]]
    assert "mel" in codes
    assert "nv" in codes
    assert "bcc" in codes
    assert "akiec" in codes
    assert "bkl" in codes
    assert "df" in codes
    assert "vasc" in codes


def test_model_status_endpoint():
    """Verify /api/model/status returns structured status report."""
    response = client.get("/api/model/status")
    assert response.status_code == 200
    data = response.json()
    assert "is_loaded" in data
    assert "model_name" in data
    assert "supported_classes" in data
    assert "message" in data
