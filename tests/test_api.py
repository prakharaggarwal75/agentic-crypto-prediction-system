from __future__ import annotations

from fastapi.testclient import TestClient

from agentic_crypto_prediction_system.api.main import app


client = TestClient(app)


def test_healthcheck() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_endpoint() -> None:
    response = client.post("/predict/BTC")
    assert response.status_code == 200
    payload = response.json()
    assert payload["asset"] == "BTC"
    assert "prediction" in payload
