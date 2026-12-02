"""Integration tests for local prediction history database and endpoints."""

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.database.connection import SessionLocal
from backend.app.database.repository import AnalysisRepository, init_db

client = TestClient(app)


def test_history_crud_flow():
    """Verify storing, retrieving, and deleting analysis records."""
    init_db()
    db = SessionLocal()

    try:
        # 1. Create a dummy record directly via repository
        dummy_data = {
            "analysis_id": "test-uuid-12345",
            "timestamp": "2026-10-28T00:00:00Z",
            "predicted_class": "nv",
            "predicted_class_name": "Melanocytic nevi",
            "confidence_score": 0.885,
            "top_predictions": [
                {"class_code": "nv", "class_name": "Melanocytic nevi", "probability": 0.885, "percentage": 88.5}
            ],
            "class_probabilities": {"nv": 0.885, "mel": 0.115},
            "image_quality": {
                "quality_status": "Good",
                "blur_score": 145.2,
                "brightness_score": 128.5,
                "resolution": [600, 450],
                "quality_messages": ["Sharp image"],
                "accepted_for_analysis": True
            },
            "inference_time_ms": 42.5,
            "model_version": "MobileNetV3-v1",
            "explainability": {
                "overlay_base64": "data:image/jpeg;base64,mockdata",
                "target_layer": "Features"
            }
        }

        created = AnalysisRepository.create_record(db, dummy_data)
        assert created.analysis_id == "test-uuid-12345"

        # 2. List recent history via API
        response = client.get("/api/history")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] >= 1
        ids = [item["analysis_id"] for item in data["items"]]
        assert "test-uuid-12345" in ids

        # 3. Retrieve specific record by ID
        get_resp = client.get("/api/history/test-uuid-12345")
        assert get_resp.status_code == 200
        record_data = get_resp.json()
        assert record_data["analysis_id"] == "test-uuid-12345"
        assert record_data["predicted_class"] == "nv"
        assert record_data["has_gradcam"] is True

        # 4. Delete record by ID
        del_resp = client.delete("/api/history/test-uuid-12345")
        assert del_resp.status_code == 200

        # 5. Verify deletion
        not_found_resp = client.get("/api/history/test-uuid-12345")
        assert not_found_resp.status_code == 404

    finally:
        db.close()
