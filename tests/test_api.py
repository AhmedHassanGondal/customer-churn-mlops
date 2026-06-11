"""API tests via FastAPI's TestClient (trains a quick model if needed)."""

import pytest
from fastapi.testclient import TestClient

from churn import config


@pytest.fixture(scope="module")
def client():
    if not config.MODEL_PATH.exists():
        from churn.train import train

        train(("logistic_regression",))
    from churn import api

    api._ARTIFACT = None
    return TestClient(api.app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_defaults(client):
    body = client.post("/predict", json={}).json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["churn"], bool)
    assert body["risk_band"] in {"low", "medium", "high"}


def test_predict_high_risk_profile(client):
    risky = {
        "tenure": 1,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.0,
        "TotalCharges": 95.0,
        "OnlineSecurity": "No",
        "TechSupport": "No",
    }
    resp = client.post("/predict", json=risky)
    assert resp.status_code == 200
    assert 0.0 <= resp.json()["churn_probability"] <= 1.0


def test_predict_validation_error(client):
    # negative tenure violates the schema constraint
    assert client.post("/predict", json={"tenure": -5}).status_code == 422
