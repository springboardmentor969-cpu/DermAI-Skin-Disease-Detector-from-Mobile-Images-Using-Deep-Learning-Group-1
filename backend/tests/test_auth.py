"""Unit and integration tests for Patient and Doctor Authentication."""

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.database.repository import init_db

client = TestClient(app)


def setup_module():
    """Ensure database and demo accounts are initialized."""
    init_db()


def test_login_demo_doctor_success():
    """Verify demo doctor can log in successfully."""
    payload = {
        "identifier": "doctor@dermai.org",
        "password": "doctor123",
        "role": "doctor"
    }
    response = client.post("/api/auth/login", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "token" in data
    assert data["user"]["role"] == "doctor"
    assert "Dr. Sarah Smith" in data["user"]["full_name"]


def test_login_demo_patient_success():
    """Verify demo patient can log in successfully."""
    payload = {
        "identifier": "patient@dermai.org",
        "password": "patient123",
        "role": "patient"
    }
    response = client.post("/api/auth/login", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "token" in data
    assert data["user"]["role"] == "patient"
    assert "Alex Johnson" in data["user"]["full_name"]


def test_login_wrong_password():
    """Verify login fails with wrong password."""
    payload = {
        "identifier": "doctor@dermai.org",
        "password": "incorrectpassword",
        "role": "doctor"
    }
    response = client.post("/api/auth/login", json=payload)
    assert response.status_code == 401
    assert "incorrect password" in response.json()["detail"].lower()


def test_login_role_mismatch():
    """Verify error when doctor tries to log in via patient portal."""
    payload = {
        "identifier": "doctor@dermai.org",
        "password": "doctor123",
        "role": "patient"  # Attempting to sign in with doctor creds through patient portal
    }
    response = client.post("/api/auth/login", json=payload)
    assert response.status_code == 403


def test_register_new_patient():
    """Verify registering a brand new patient."""
    import uuid
    uid = uuid.uuid4().hex[:6]
    payload = {
        "username": f"patient_{uid}",
        "email": f"patient_{uid}@example.com",
        "password": "securepass123",
        "role": "patient",
        "full_name": f"Test Patient {uid}",
    }
    response = client.post("/api/auth/register", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["user"]["username"] == f"patient_{uid}"
    assert data["user"]["role"] == "patient"
    assert data["user"]["medical_id"].startswith("PAT-")


def test_register_new_doctor():
    """Verify registering a brand new doctor with license ID."""
    import uuid
    uid = uuid.uuid4().hex[:6]
    payload = {
        "username": f"doc_{uid}",
        "email": f"doc_{uid}@hospital.org",
        "password": "doctorsecure123",
        "role": "doctor",
        "full_name": f"Dr. Taylor {uid}",
        "medical_id": f"LIC-MED-{uid}",
        "specialization": "Dermato-pathologist",
        "hospital": "City Memorial Hospital"
    }
    response = client.post("/api/auth/register", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["user"]["role"] == "doctor"
    assert data["user"]["medical_id"] == f"LIC-MED-{uid}"
    assert data["user"]["specialization"] == "Dermato-pathologist"


def test_get_demo_users():
    """Verify demo accounts endpoint lists both patient and doctor."""
    response = client.get("/api/auth/demo-users")
    assert response.status_code == 200
    accounts = response.json()["accounts"]
    roles = [a["role"] for a in accounts]
    assert "patient" in roles
    assert "doctor" in roles


def test_list_doctors():
    """Verify listing available doctors."""
    response = client.get("/api/doctors")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 1
    assert any("Sarah Smith" in doc["name"] for doc in data["doctors"])

