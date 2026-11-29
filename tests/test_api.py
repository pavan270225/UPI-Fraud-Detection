"""Tests for the fraud detection API (src/api.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from starlette.testclient import TestClient
from api import app

client = TestClient(app)


def test_health_endpoint():
    """GET /health should return healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "upi-fraud-detection"


def test_predict_missing_features():
    """POST /predict without features should return 400."""
    response = client.post("/predict", json={"dataset": "ieee", "model": "lightgbm"})
    assert response.status_code == 400
    assert "error" in response.json()


def test_predict_invalid_json():
    """POST /predict with invalid JSON should return 400."""
    response = client.post(
        "/predict",
        content=b"not json",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400


def test_predict_nonexistent_model():
    """POST /predict with nonexistent model should return 404."""
    response = client.post(
        "/predict",
        json={"dataset": "ieee", "model": "nonexistent", "features": {"amount": 100}},
    )
    assert response.status_code == 404


def test_predict_ieee_cis_public_name_resolves():
    """Regression: the public name 'ieee-cis' must resolve to on-disk
    models/ieee_lightgbm.joblib instead of 404-ing on 'ieee-cis_lightgbm'."""
    response = client.post(
        "/predict",
        json={"dataset": "ieee-cis", "model": "lightgbm", "features": {"amount": 100}},
    )
    # 404 only if the trained model file itself is missing on this machine;
    # when present, the mapping must succeed.
    if response.status_code == 404:
        assert "ieee_lightgbm.joblib" in response.json()["error"]
    else:
        assert response.status_code == 200
        pred = response.json()["predictions"][0]
        assert 0.0 <= pred["fraud_score"] <= 1.0


def test_predict_single_record():
    """POST /predict with a single feature dict should return predictions."""
    response = client.post(
        "/predict",
        json={
            "dataset": "ieee",
            "model": "lightgbm",
            "features": {
                "TransactionAmt": 150.0,
                "card1": 12345,
                "card2": 100.0,
                "card3": 1.0,
                "card4": "visa",
                "card5": 50.0,
                "card6": "credit",
                "addr1": 100.0,
                "addr2": 5.0,
                "dist1": 500.0,
                "dist2": 10.0,
                "P_emaildomain": "gmail.com",
                "R_emaildomain": "yahoo.com",
                "ProductCD": "W",
            },
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 1
    pred = data["predictions"][0]
    assert "index" in pred
    assert "fraud_score" in pred
    assert "is_fraud" in pred
    assert 0.0 <= pred["fraud_score"] <= 1.0
    assert pred["is_fraud"] in (0, 1)


def test_predict_batch_records():
    """POST /predict with a list of feature dicts should return predictions for each."""
    response = client.post(
        "/predict",
        json={
            "dataset": "ieee",
            "model": "lightgbm",
            "features": [
                {"TransactionAmt": 150.0, "card1": 12345, "card4": "visa", "ProductCD": "W"},
                {"TransactionAmt": 500.0, "card1": 99999, "card4": "mastercard", "ProductCD": "C"},
            ],
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 2
    for i, pred in enumerate(data["predictions"]):
        assert pred["index"] == i
        assert "fraud_score" in pred
        assert "is_fraud" in pred
        assert 0.0 <= pred["fraud_score"] <= 1.0
        assert pred["is_fraud"] in (0, 1)


def test_predict_invalid_dataset():
    """POST /predict with unknown dataset should return 404."""
    response = client.post(
        "/predict",
        json={"dataset": "unknown", "model": "lightgbm", "features": {"amount": 100}},
    )
    assert response.status_code == 404


def test_predict_missing_model():
    """POST /predict with unknown model should return 404."""
    response = client.post(
        "/predict",
        json={"dataset": "ieee", "model": "unknown_model", "features": {"amount": 100}},
    )
    assert response.status_code == 404


def test_predict_paysim_dataset():
    """POST /predict with paysim dataset should work if model exists."""
    response = client.post(
        "/predict",
        json={
            "dataset": "paysim",
            "model": "lightgbm",
            "features": {
                "step": 100,
                "type": "PAYMENT",
                "amount": 100.0,
                "oldbalanceOrg": 1000.0,
                "newbalanceOrig": 900.0,
                "oldbalanceDest": 500.0,
                "newbalanceDest": 600.0,
            },
        },
    )
    # 404 if model doesn't exist, 200 if it does
    assert response.status_code in (200, 404)
    if response.status_code == 200:
        pred = response.json()["predictions"][0]
        assert 0.0 <= pred["fraud_score"] <= 1.0
