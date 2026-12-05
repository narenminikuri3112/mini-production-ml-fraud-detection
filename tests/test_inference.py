"""Integration tests for FastAPI inference endpoints, edge cases, and fallback mode."""

from pathlib import Path

from fastapi.testclient import TestClient

from serving.app import create_app


def _sample_txn(v14: float = 0.0, v17: float = 0.0, amount: float = 42.5) -> dict:
    payload = {"transaction_id": "test-txn-1", "Time": 50000.0, "Amount": amount}
    for i in range(1, 29):
        payload[f"V{i}"] = 0.0
    payload["V14"] = v14
    payload["V17"] = v17
    return payload


def test_health_and_primary_predict():
    app = create_app()
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_body = h.json()
        assert h_body["status"] == "healthy"
        assert h_body["model_loaded"] is True
        assert h_body["operating_mode"] == "primary_ml"

        r = client.post("/predict", json=_sample_txn())
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert body["scoring_mode"] == "primary_ml"
        assert body["transaction_id"] == "test-txn-1"


def test_batch_predict_and_metrics():
    app = create_app()
    with TestClient(app) as client:
        req = {"transactions": [_sample_txn(), _sample_txn(v14=-12.0, v17=-9.0, amount=1.0)]}
        r = client.post("/predict/batch", json=req)
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 2
        assert len(body["predictions"]) == 2

        m = client.get("/metrics")
        assert m.status_code == 200
        assert m.json()["total_transactions_scored"] >= 2


def test_missing_features_and_outliers_scored_gracefully():
    app = create_app()
    with TestClient(app) as client:
        txn = _sample_txn(amount=250000.0, v14=-35.0)
        txn["V3"] = None
        txn["V9"] = None
        r = client.post("/predict", json=txn)
        assert r.status_code == 200
        warnings = r.json()["warnings"]
        assert any("missing_features_imputed:2" in w for w in warnings)
        assert any("extreme_amount_outlier" in w for w in warnings)
        assert any("extreme_pca_outlier" in w for w in warnings)


def test_malformed_payload_returns_422():
    app = create_app()
    with TestClient(app) as client:
        bad = _sample_txn()
        bad["Amount"] = "invalid_string"
        r = client.post("/predict", json=bad)
        assert r.status_code == 422
        assert r.json()["error"] == "schema_validation_failed"


def test_fault_injection_triggers_heuristic_fallback():
    app = create_app()
    with TestClient(app) as client:
        r = client.post(
            "/predict",
            json=_sample_txn(v14=-10.0, v17=-8.0),
            headers={"X-Simulate-Model-Failure": "true"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["scoring_mode"] == "heuristic_fallback"
        assert "degraded_scoring_fallback_active" in body["warnings"]
        assert body["is_fraud"] is True


def test_missing_artifact_starts_in_degraded_fallback_mode():
    app = create_app(model_path=Path("artifacts/nonexistent_model.joblib"))
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert h.json()["operating_mode"] == "heuristic_fallback"

        r = client.post("/predict", json=_sample_txn(v14=-10.0, v17=-8.0))
        assert r.status_code == 200
        assert r.json()["scoring_mode"] == "heuristic_fallback"
