"""
Unit and integration tests for DermAI real-time notification system:
1. POST /notifications/ and /api/notifications/ (creation)
2. GET /notifications/ (JWT protection, user scoping, newest-first ordering)
3. PATCH /notifications/{id}/read (ownership enforcement, mark single read)
4. PATCH /notifications/read-all (bulk mark read for current user only)
5. Automatic review_complete notification on clinician review
6. Automatic risk_alert notification to all clinicians on HIGH risk patient case
"""

import io
from datetime import datetime, timedelta, timezone
from PIL import Image as PILImage
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.models.case import Case
from app.models.image import Image
from app.models.patient import Patient
from app.models.notification import Notification, NotificationType
from app.models.user import User, UserRole
from app.services.auth_service import hash_password, create_access_token
from app.services.inference import inference_service
from app.services.storage_service import storage_service


def _create_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    PILImage.new("RGB", (256, 256), color=(180, 120, 100)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def notif_users(db_session: Session):
    """Creates a patient, two clinicians, a case, and an image."""
    patient_user = User(
        email="notif_patient@example.com",
        password_hash=hash_password("PatientPass123!"),
        full_name="Alice Patient",
        role=UserRole.PATIENT,
    )
    clinician_1 = User(
        email="notif_doc1@example.com",
        password_hash=hash_password("DoctorPass123!"),
        full_name="Jane Smith",
        role=UserRole.CLINICIAN,
    )
    clinician_2 = User(
        email="notif_doc2@example.com",
        password_hash=hash_password("DoctorPass123!"),
        full_name="Dr. Robert Lee",
        role=UserRole.CLINICIAN,
    )
    db_session.add_all([patient_user, clinician_1, clinician_2])
    db_session.commit()
    db_session.refresh(patient_user)
    db_session.refresh(clinician_1)
    db_session.refresh(clinician_2)

    patient_record = Patient(age=42, gender="female", notes="Notification test patient")
    db_session.add(patient_record)
    db_session.commit()
    db_session.refresh(patient_record)

    case = Case(
        patient_id=patient_record.id,
        created_by=patient_user.id,
        body_location="Shoulder",
        status="submitted",
    )
    db_session.add(case)
    db_session.commit()
    db_session.refresh(case)

    image = Image(
        case_id=case.id,
        storage_key=f"cases/{case.id}/test_lesion.jpg",
        source="camera",
        quality_label="good",
    )
    db_session.add(image)
    db_session.commit()
    db_session.refresh(image)

    return {
        "patient": patient_user,
        "clinician_1": clinician_1,
        "clinician_2": clinician_2,
        "case": case,
        "image": image,
        "patient_token": create_access_token(
            {"sub": patient_user.email, "user_id": patient_user.id, "role": "patient"}
        ),
        "clinician_1_token": create_access_token(
            {"sub": clinician_1.email, "user_id": clinician_1.id, "role": "clinician"}
        ),
        "clinician_2_token": create_access_token(
            {"sub": clinician_2.email, "user_id": clinician_2.id, "role": "clinician"}
        ),
    }


def test_notifications_require_auth(client: TestClient):
    res = client.get("/notifications/")
    assert res.status_code == 401


def test_create_list_and_order_notifications(client: TestClient, notif_users, db_session: Session):
    p_token = notif_users["patient_token"]
    c1_token = notif_users["clinician_1_token"]
    patient = notif_users["patient"]
    case = notif_users["case"]

    # Create via /api/notifications/ endpoint
    res1 = client.post(
        "/api/notifications/",
        json={
            "user_id": patient.id,
            "case_id": case.id,
            "type": "system",
            "message": "Older notification",
        },
        headers={"Authorization": f"Bearer {c1_token}"},
    )
    assert res1.status_code == 201
    n1_id = res1.json()["id"]

    # Backdate first notification so ordering by created_at DESC is unambiguous
    n1 = db_session.query(Notification).filter(Notification.id == n1_id).first()
    n1.created_at = datetime.now(timezone.utc) - timedelta(hours=2)
    db_session.commit()

    # Create newer notification via /notifications/
    res2 = client.post(
        "/notifications/",
        json={
            "user_id": patient.id,
            "case_id": case.id,
            "type": "review_complete",
            "message": "Newer notification",
        },
        headers={"Authorization": f"Bearer {c1_token}"},
    )
    assert res2.status_code == 201

    # Fetch notifications for patient -> ordered newest first
    list_res = client.get("/api/notifications/", headers={"Authorization": f"Bearer {p_token}"})
    assert list_res.status_code == 200
    items = list_res.json()
    assert len(items) == 2
    assert items[0]["message"] == "Newer notification"
    assert items[1]["message"] == "Older notification"
    assert items[0]["is_read"] is False


def test_mark_read_and_read_all(client: TestClient, notif_users):
    p_token = notif_users["patient_token"]
    c1_token = notif_users["clinician_1_token"]
    patient = notif_users["patient"]
    clinician_1 = notif_users["clinician_1"]
    case = notif_users["case"]

    # Create 2 notifications for patient and 1 for clinician
    r1 = client.post(
        "/notifications/",
        json={"user_id": patient.id, "case_id": case.id, "type": "system", "message": "Msg 1"},
        headers={"Authorization": f"Bearer {c1_token}"},
    )
    r2 = client.post(
        "/notifications/",
        json={"user_id": patient.id, "case_id": case.id, "type": "system", "message": "Msg 2"},
        headers={"Authorization": f"Bearer {c1_token}"},
    )
    r_doc = client.post(
        "/notifications/",
        json={"user_id": clinician_1.id, "case_id": case.id, "type": "risk_alert", "message": "Doc Msg"},
        headers={"Authorization": f"Bearer {c1_token}"},
    )
    assert r1.status_code == 201 and r2.status_code == 201 and r_doc.status_code == 201

    doc_notif_id = r_doc.json()["id"]
    p_notif_id = r1.json()["id"]

    # Patient cannot mark clinician's notification as read
    forbidden = client.patch(
        f"/api/notifications/{doc_notif_id}/read",
        headers={"Authorization": f"Bearer {p_token}"},
    )
    assert forbidden.status_code == 403

    # Patient marks first notification as read
    mark_one = client.patch(
        f"/api/notifications/{p_notif_id}/read",
        headers={"Authorization": f"Bearer {p_token}"},
    )
    assert mark_one.status_code == 200
    assert mark_one.json()["is_read"] is True

    # Patient marks all remaining unread notifications as read
    mark_all = client.patch(
        "/api/notifications/read-all",
        headers={"Authorization": f"Bearer {p_token}"},
    )
    assert mark_all.status_code == 200
    assert mark_all.json()["updated"] == 1

    # Verify patient has 0 unread, clinician still has 1 unread
    p_list = client.get("/notifications/", headers={"Authorization": f"Bearer {p_token}"}).json()
    assert all(item["is_read"] is True for item in p_list)

    c_list = client.get("/notifications/", headers={"Authorization": f"Bearer {c1_token}"}).json()
    assert any(item["id"] == doc_notif_id and item["is_read"] is False for item in c_list)


def test_clinician_review_triggers_patient_notification(client: TestClient, notif_users):
    c1_token = notif_users["clinician_1_token"]
    p_token = notif_users["patient_token"]
    case = notif_users["case"]
    image = notif_users["image"]

    # Clinician (full_name="Jane Smith") reviews the image
    rev_res = client.post(
        f"/images/{image.id}/review",
        json={"notes": "Looks benign.", "confirmed_class": "nv", "overridden": False},
        headers={"Authorization": f"Bearer {c1_token}"},
    )
    assert rev_res.status_code == 200

    # Patient receives review_complete notification
    notifs = client.get("/notifications/", headers={"Authorization": f"Bearer {p_token}"}).json()
    assert len(notifs) == 1
    n = notifs[0]
    assert n["type"] == "review_complete"
    assert n["case_id"] == case.id
    assert f"Dr. Jane Smith has reviewed your Case #{case.id}" in n["message"]
    assert "Melanocytic Nevus" in n["message"]


def test_high_risk_patient_analysis_notifies_all_clinicians(client: TestClient, notif_users, monkeypatch):
    p_token = notif_users["patient_token"]
    c1_token = notif_users["clinician_1_token"]
    c2_token = notif_users["clinician_2_token"]
    case = notif_users["case"]
    image = notif_users["image"]

    dummy_bytes = _create_jpeg_bytes()
    monkeypatch.setattr(storage_service, "get_file", lambda key: dummy_bytes)

    def mock_high_risk_predict(image_input, run_segmentation=True, threshold=None, image_id=None):
        return {
            "predicted_class": "mel",
            "predicted_class_name": "Melanoma",
            "confidence": 0.92,
            "risk_level": "HIGH",
            "risk_color": "red",
            "risk_message": "Urgent dermatologist review recommended within 24 hours.",
            "urgency_days": 1,
            "top_n": [{"class": "mel", "label": "Melanoma", "probability": 0.92}],
            "probabilities": {"akiec": 0.01, "bcc": 0.02, "bkl": 0.02, "df": 0.01, "mel": 0.92, "nv": 0.01, "vasc": 0.01},
            "is_low_confidence": False,
            "warning": None,
            "demo_model": False,
            "model_version": "resnet50_test",
            "segmentation": None,
            "segmentation_overlay": None,
            "gradcam_key": None,
            "disclaimer": "AI-assisted analysis. Not a medical diagnosis.",
        }

    inference_service.set_mock_model(mock_high_risk_predict)
    try:
        res = client.post(
            f"/images/{image.id}/analyze",
            headers={"Authorization": f"Bearer {p_token}"},
        )
        assert res.status_code == 200
        assert res.json()["risk_level"] == "HIGH"
    finally:
        inference_service.reset_mock()

    # Both clinicians should receive the risk_alert notification
    expected_msg = f"High risk case #{case.id} requires urgent review"
    for token in (c1_token, c2_token):
        notifs = client.get("/notifications/", headers={"Authorization": f"Bearer {token}"}).json()
        assert any(
            n["type"] == "risk_alert" and n["case_id"] == case.id and n["message"] == expected_msg
            for n in notifs
        )
