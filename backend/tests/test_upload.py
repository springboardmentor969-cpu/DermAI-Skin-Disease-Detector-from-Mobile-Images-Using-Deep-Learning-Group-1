"""Unit tests for image upload security and validation rules."""

import io
from PIL import Image
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def create_test_image_bytes(width: int = 224, height: int = 224, fmt: str = "JPEG") -> bytes:
    """Generate in-memory valid image bytes with sharp edges."""
    from PIL import ImageDraw
    img = Image.new("RGB", (width, height), color=(190, 160, 140))
    draw = ImageDraw.Draw(img)
    # Add contrast pattern so Laplacian variance detects sharp edges
    for i in range(20, min(width, height) - 20, 25):
        draw.rectangle([i, i, i + 15, i + 15], fill=(70, 40, 30), outline=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()



def test_upload_invalid_extension():
    """Verify non-image file extensions are rejected with HTTP 400."""
    files = {"image": ("malicious_script.sh", b"echo 'hack'", "text/x-sh")}
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 400
    assert "unsupported file format" in response.json()["detail"].lower()


def test_upload_empty_file():
    """Verify empty file uploads are rejected with HTTP 400."""
    files = {"image": ("empty.jpg", b"", "image/jpeg")}
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_upload_tiny_image_rejected():
    """Verify images below minimum dimension threshold (150x150) are rejected."""
    tiny_bytes = create_test_image_bytes(width=64, height=64)
    files = {"image": ("tiny.jpg", tiny_bytes, "image/jpeg")}
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 422
    assert "too small" in response.json()["detail"].lower()


def test_valid_image_quality_acceptance():
    """Verify standard valid image passes upload validation and quality heuristic."""
    valid_bytes = create_test_image_bytes(width=300, height=300)
    files = {"image": ("valid_lesion.jpg", valid_bytes, "image/jpeg")}
    response = client.post("/api/analyze", files=files)
    # Status code 200: upload accepted, quality analyzed
    assert response.status_code == 200
    data = response.json()
    assert "analysis_id" in data
    assert "image_quality" in data
    assert data["image_quality"]["quality_status"] in ["Good", "Review"]
