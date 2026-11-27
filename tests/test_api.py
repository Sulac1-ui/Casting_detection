import io 
import os
import pytest
from fastapi.testclient import TestClient
from app.main import app
from PIL import Image


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client

def make_dummy_image(format="PNG"):
    """Create a valid in-memory JPEG so tests work even without data/test/."""
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(128, 128, 128)).save(buf, format="JPEG")
    return buf.getvalue()

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert 0.0 < data["threshold"] < 1.0

def test_predict_valid_image(client):
    image_bytes = make_dummy_image()
    response = client.post(
        "/predict",
        files={"file": ("sample.jpg", image_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "sample.jpg"
    assert data["label"] in {"DEFECT", "NOT DEFECTED"}
    assert 0.0 <= data["probability"] <= 1.0
    assert data["latency_ms"] > 0

def test_predict_rejects_non_image(client):
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
    assert response.status_code == 400
    assert "Invalid file type" in response.json()["detail"]


def test_predict_rejects_corrupted_image(client):
    response = client.post(
        "/predict",
        files={"file": ("broken.jpg", b"not-real-jpeg-bytes", "image/jpeg")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Could not decode image file."