from fastapi.testclient import TestClient
from main import app
from pathlib import Path

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict():
    image_path = Path(__file__).parent / "image.jpg"
    with open(image_path, "rb") as f:
        response = client.post("/predict", files={"file": f})
    data = response.json()
    assert response.status_code == 200
    assert "class" in data
    assert "confidence" in data
    assert "top3" in data
    assert len(data["top3"]) == 3
    assert 0 <= data["confidence"] <= 1

def test_predict_invalid_file():
    files = {"file": ("fake.jpg", b"This is not picture", "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded file is not a valid image."