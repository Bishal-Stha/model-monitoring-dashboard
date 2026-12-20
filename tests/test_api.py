"""API and privacy-aware logging integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import db, main


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_file = tmp_path / "test_monitoring.db"
    monkeypatch.setenv("MONITOR_DB_PATH", str(db_file))
    db.init_db(db_file)
    with TestClient(main.app) as test_client:
        yield test_client


def test_empty_db_metrics_return_zeros_safely(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["total_logs"] == 0
    assert health.json()["is_mock_model"] is True

    summary = client.get("/metrics/summary")
    assert summary.status_code == 200
    data = summary.json()
    assert data["is_empty"] is True
    assert data["total_requests"] == 0
    assert data["error_rate"] == 0.0
    assert data["p50_latency_ms"] == 0.0
    assert data["p95_latency_ms"] == 0.0
    assert data["overall_psi"] == 0.0
    assert data["drift_status"] == "stable"

    ts = client.get("/metrics/timeseries")
    assert ts.status_code == 200
    assert ts.json()["points"] == []

    dist = client.get("/metrics/distribution")
    assert dist.status_code == 200
    assert dist.json()["sample_size"] == 0
    assert all(item["current"] == 0.0 for item in dist.json()["labels"])

    drift = client.get("/metrics/drift")
    assert drift.status_code == 200
    assert drift.json()["overall_psi"] == 0.0
    assert "convention" in drift.json()["thresholds"]["note"].lower()


def test_predict_never_stores_raw_text(client: TestClient, tmp_path: Path) -> None:
    secret_phrase = "SUPER_SECRET_USER_PII_TOKEN_987654"
    resp = client.post(
        "/predict",
        json={"text": f"Need invoice refund for {secret_phrase}", "is_simulated": False},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "billing"
    assert body["language_hint"] == "latin"
    assert body["log_recorded"] is True
    assert body["is_mock_model"] is True

    logs = db.fetch_logs()
    assert len(logs) == 1
    row = logs[0]
    assert row["input_length"] == len(f"Need invoice refund for {secret_phrase}")
    assert row["language_hint"] == "latin"
    assert len(row["input_hash"]) == 16
    assert row["is_simulated"] == 0

    # Confirm the raw text never appears anywhere in the SQLite file bytes.
    db_bytes = (tmp_path / "test_monitoring.db").read_bytes()
    assert secret_phrase.encode("utf-8") not in db_bytes


def test_predict_detects_devanagari_and_other_scripts(client: TestClient) -> None:
    r_ne = client.post("/predict", json={"text": "मेरो बिल र भुक्तानी बारे जानकारी"})
    assert r_ne.status_code == 200
    assert r_ne.json()["language_hint"] == "devanagari"
    assert r_ne.json()["label"] == "billing"

    r_other = client.post("/predict", json={"text": "12345 67890 !!!"})
    assert r_other.status_code == 200
    assert r_other.json()["language_hint"] == "other"


def test_logging_failure_does_not_break_predict(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_logger(**_kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(main, "log_prediction", broken_logger)
    resp = client.post("/predict", json={"text": "API server 502 error timeout"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "technical_support"
    assert body["log_recorded"] is False


def test_malformed_requests_increment_error_rate(client: TestClient) -> None:
    ok_resp = client.post("/predict", json={"text": "Track my shipped order delivery"})
    assert ok_resp.status_code == 200

    blank_resp = client.post("/predict", json={"text": "   "})
    assert blank_resp.status_code == 422

    missing_resp = client.post("/predict", json={})
    assert missing_resp.status_code == 422

    summary = client.get("/metrics/summary").json()
    assert summary["total_requests"] == 3
    assert summary["error_count"] == 2
    assert summary["error_rate"] == pytest.approx(2 / 3, abs=1e-3)


def test_normal_simulator_stays_stable_and_shifted_triggers_drift(
    client: TestClient,
) -> None:
    norm = client.post(
        "/simulate",
        json={"mode": "normal", "count": 120, "clear_existing": True, "seed": 42},
    )
    assert norm.status_code == 200
    norm_summary = norm.json()["summary"]
    assert norm_summary["simulated_requests"] == 120
    assert norm_summary["label_psi"] < 0.10
    assert norm_summary["confidence_psi"] < 0.10
    assert norm_summary["drift_status"] == "stable"

    shifted = client.post(
        "/simulate",
        json={"mode": "shifted", "count": 120, "clear_existing": True, "seed": 42},
    )
    assert shifted.status_code == 200
    shift_summary = shifted.json()["summary"]
    assert shift_summary["simulated_requests"] == 120
    assert shift_summary["label_psi"] > 0.20
    assert shift_summary["confidence_psi"] > 0.20
    assert shift_summary["drift_status"] == "significant"
    assert shift_summary["avg_input_length"] > norm_summary["avg_input_length"]
    assert shift_summary["avg_confidence"] < norm_summary["avg_confidence"]
    assert shift_summary["error_rate"] > norm_summary["error_rate"]

    # Timeseries endpoint returns non-empty chronological buckets.
    ts = client.get("/metrics/timeseries").json()
    assert len(ts["points"]) >= 1
    assert sum(p["requests"] for p in ts["points"]) == 120


def test_reset_clears_logs_but_keeps_reference_profiles(client: TestClient) -> None:
    client.post("/simulate", json={"mode": "normal", "count": 30, "clear_existing": True})
    reset = client.post("/reset")
    assert reset.status_code == 200
    assert reset.json()["deleted_rows"] == 30

    summary = client.get("/metrics/summary").json()
    assert summary["is_empty"] is True
    assert summary["total_requests"] == 0

    label_ref, conf_ref = db.fetch_reference_profiles()
    assert len(label_ref) == 5
    assert len(conf_ref) == 5
