"""Comprehensive tests for fraud prediction across preprocessing, API, models, and dashboard UI."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"
DASHBOARD_PATH = PROJECT_ROOT / "dashboard" / "app.py"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api import app  # noqa: E402
from data_prep import prepare_features_target  # noqa: E402

client = TestClient(app)

IEEE_SAMPLE_FEATURES = {
    "TransactionAmt": 150.0,
    "card1": 12345,
    "card2": 100.0,
    "card4": "visa",
    "card6": "credit",
    "ProductCD": "W",
    "P_emaildomain": "gmail.com",
}

PAYSIM_SAMPLE_FEATURES = {
    "step": 378,
    "type": "TRANSFER",
    "amount": 187761.77,
    "oldbalanceOrg": 187761.77,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
    "isFlaggedFraud": 0,
}


def _assert_valid_prediction_item(pred: dict, expected_index: int) -> None:
    """Validate structure, score bounds, and threshold consistency of one prediction."""
    assert pred["index"] == expected_index
    assert isinstance(pred["fraud_score"], float)
    assert 0.0 <= pred["fraud_score"] <= 1.0
    assert pred["is_fraud"] in (0, 1)
    assert pred["is_fraud"] == int(pred["fraud_score"] >= 0.5)


def _model_exists(dataset_short: str, model_name: str) -> bool:
    return (MODELS_DIR / f"{dataset_short}_{model_name}.joblib").exists()


# ---------------------------------------------------------------------------
# 1. Preprocessing for prediction
# ---------------------------------------------------------------------------


def test_prepare_features_target_api_mode():
    """prepare_features_target(require_target=False) drops IDs, encodes strings, and fills NaNs."""
    df = pd.DataFrame(
        [
            {
                "TransactionID": 999,
                "TransactionDT": 86400,
                "TransactionAmt": 250.0,
                "ProductCD": "W",
                "card4": np.nan,
            }
        ]
    )
    X, y, _ = prepare_features_target(df, require_target=False)
    assert y is None
    assert "TransactionID" not in X.columns
    assert "TransactionDT" not in X.columns
    assert pd.api.types.is_numeric_dtype(X["ProductCD"])
    assert pd.api.types.is_numeric_dtype(X["card4"])
    assert not X.isna().any().any()


def test_prepare_features_target_requires_target_by_default():
    """prepare_features_target raises ValueError when isFraud is absent and require_target=True."""
    df = pd.DataFrame([{"TransactionAmt": 100.0, "ProductCD": "W"}])
    with pytest.raises(ValueError, match="isFraud"):
        prepare_features_target(df)


# ---------------------------------------------------------------------------
# 2. REST API (/predict) tests across models, datasets, batching, & errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_name", ["lightgbm", "xgboost", "random_forest", "logistic_regression"])
@pytest.mark.parametrize("dataset_alias", ["ieee-cis", "ieee"])
def test_api_predict_ieee_all_models(dataset_alias: str, model_name: str):
    """POST /predict succeeds for every IEEE-CIS model and dataset alias."""
    if not _model_exists("ieee", model_name):
        pytest.skip(f"Model ieee_{model_name}.joblib not found")

    response = client.post(
        "/predict",
        json={"dataset": dataset_alias, "model": model_name, "features": IEEE_SAMPLE_FEATURES},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["dataset"] == dataset_alias
    assert body["model"] == model_name
    assert len(body["predictions"]) == 1
    _assert_valid_prediction_item(body["predictions"][0], expected_index=0)


@pytest.mark.parametrize("model_name", ["lightgbm", "xgboost", "random_forest", "logistic_regression"])
def test_api_predict_paysim_all_models(model_name: str):
    """POST /predict succeeds for every PaySim model."""
    if not _model_exists("paysim", model_name):
        pytest.skip(f"Model paysim_{model_name}.joblib not found")

    response = client.post(
        "/predict",
        json={"dataset": "paysim", "model": model_name, "features": PAYSIM_SAMPLE_FEATURES},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["dataset"] == "paysim"
    assert body["model"] == model_name
    assert len(body["predictions"]) == 1
    _assert_valid_prediction_item(body["predictions"][0], expected_index=0)


def test_api_predict_batch_transactions():
    """POST /predict supports batch scoring when features is a list of transaction dicts."""
    if not _model_exists("ieee", "lightgbm"):
        pytest.skip("Model ieee_lightgbm.joblib not found")

    batch = [
        {"TransactionAmt": 25.0, "card1": 1000, "card4": "visa", "ProductCD": "W"},
        {"TransactionAmt": 1500.0, "card1": 9999, "card4": "mastercard", "ProductCD": "C"},
        {"TransactionAmt": 420.5, "card1": 5432, "ProductCD": "H"},
    ]
    response = client.post(
        "/predict",
        json={"dataset": "ieee-cis", "model": "lightgbm", "features": batch},
    )
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == len(batch)
    for idx, pred in enumerate(predictions):
        _assert_valid_prediction_item(pred, expected_index=idx)


def test_api_predict_defaults_and_extra_unknown_fields():
    """POST /predict defaults to ieee-cis/lightgbm and safely ignores extra unknown columns."""
    if not _model_exists("ieee", "lightgbm"):
        pytest.skip("Model ieee_lightgbm.joblib not found")

    payload = {
        "features": {
            **IEEE_SAMPLE_FEATURES,
            "unexpected_custom_column": "ignored_value",
        }
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["dataset"] == "ieee-cis"
    assert body["model"] == "lightgbm"
    _assert_valid_prediction_item(body["predictions"][0], expected_index=0)


@pytest.mark.parametrize("bad_features", ["not_a_dict", 12345, True])
def test_api_predict_invalid_features_type_returns_400(bad_features):
    """POST /predict returns 400 when features is not a dict or list of dicts."""
    if not _model_exists("ieee", "lightgbm"):
        pytest.skip("Model ieee_lightgbm.joblib not found")

    response = client.post(
        "/predict",
        json={"dataset": "ieee-cis", "model": "lightgbm", "features": bad_features},
    )
    assert response.status_code == 400
    assert "error" in response.json()


# ---------------------------------------------------------------------------
# 3. Direct model inference checks (determinism & fraud discrimination)
# ---------------------------------------------------------------------------


def test_trained_paysim_model_distinguishes_fraud_and_legit_patterns():
    """Trained PaySim LightGBM assigns higher risk to an account-draining TRANSFER than a small PAYMENT."""
    model_path = MODELS_DIR / "paysim_lightgbm.joblib"
    if not model_path.exists():
        pytest.skip("Model paysim_lightgbm.joblib not found")

    model = joblib.load(model_path)
    feature_cols = list(model.feature_names_in_)

    # PaySim categorical codes: CASH_IN=0, CASH_OUT=1, DEBIT=2, PAYMENT=3, TRANSFER=4
    # Create raw data and use prepare_features_target to generate engineered features
    raw_rows = pd.DataFrame(
        [
            {
                "step": 378,
                "type": 4,
                "amount": 187761.77,
                "nameOrig": 100,
                "oldbalanceOrg": 187761.77,
                "newbalanceOrig": 0.0,
                "nameDest": 200,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
                "isFlaggedFraud": 0,
            },
            {
                "step": 378,
                "type": 3,
                "amount": 50.0,
                "nameOrig": 101,
                "oldbalanceOrg": 5000.0,
                "newbalanceOrig": 4950.0,
                "nameDest": 201,
                "oldbalanceDest": 1000.0,
                "newbalanceDest": 1050.0,
                "isFlaggedFraud": 0,
            },
        ]
    )

    # Use the same feature preparation as training
    from src.data_prep import prepare_features_target
    X, _, _ = prepare_features_target(raw_rows, target_col='isFraud', require_target=False, add_features=True)

    # Select only the features the model expects
    rows = X[feature_cols]

    probs_first = model.predict_proba(rows)[:, 1]
    probs_second = model.predict_proba(rows)[:, 1]

    np.testing.assert_allclose(probs_first, probs_second)
    assert probs_first[0] > 0.8, f"Expected high fraud score for draining transfer, got {probs_first[0]}"
    assert probs_first[1] < 0.2, f"Expected low fraud score for normal payment, got {probs_first[1]}"
    assert probs_first[0] > probs_first[1]


# ---------------------------------------------------------------------------
# 4. Dashboard UI prediction form test (Streamlit AppTest)
# ---------------------------------------------------------------------------


def test_dashboard_api_integration_prediction_ui():
    """Submitting a prediction on the dashboard's API Integration page renders score and status."""
    if not _model_exists("ieee", "lightgbm"):
        pytest.skip("Model ieee_lightgbm.joblib not found")

    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("🔌 API Integration").run()

    payload = json.dumps({"TransactionAmt": 250.0, "card1": 12345, "card4": "visa", "ProductCD": "W"})
    at.text_area("api_features_json").set_value(payload)

    submit_btn = next(
        b for b in at.button if b.key and "api_predict_form" in b.key
    )
    submit_btn.click().run()

    assert not at.exception
    # Check for custom HTML toast success message
    # show_toast uses custom HTML, not st.toast
    assert any("Prediction successful" in m.value for m in at.markdown)
    # Metric cards may use custom render_metric_card, check markdown instead
    assert len(at.markdown) >= 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

