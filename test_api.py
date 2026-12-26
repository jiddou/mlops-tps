from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer
from api import app

client = TestClient(app)


def test_service():
    assert client.get("/health").status_code == 200
    sample = load_breast_cancer().data[0].tolist()
    response = client.post("/predict", json={"features": sample})
    print(response.json(), response.elapsed.total_seconds(), "secondes")
    assert response.status_code == 200
    result = response.json()
    assert result["label"] == ["malignant", "benign"][result["prediction"]]
    assert .5 <= result["probability"] <= 1
    assert client.post("/predict", json={"features": [1]}).status_code == 422
    assert "prediction_seconds_count" in client.get("/metrics").text
