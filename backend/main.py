"""FastAPI service exposing prediction, monitoring metrics, and traffic simulation."""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from backend.db import (
    clear_logs,
    compute_current_counts,
    fetch_logs,
    fetch_reference_profiles,
    init_db,
    log_prediction,
)
from backend.drift import (
    CONFIDENCE_BIN_LABELS,
    PSI_MODERATE_MAX,
    PSI_STABLE_MAX,
    classify_psi,
    compute_percentile,
    compute_psi_by_bucket,
)
from backend.model import LABELS, classify_intent
from backend.simulator import generate_batch_direct

logger = logging.getLogger("monitoring_api")


def _get_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Model Monitoring Dashboard API",
    version="1.0.0",
    description=(
        "Privacy-aware inference logging, Population Stability Index (PSI) drift "
        "detection, and simulated RouteOps traffic monitoring."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    is_simulated: bool = Field(default=False)

    @field_validator("text")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace")
        return value


class PredictResponse(BaseModel):
    label: str
    confidence: float
    model_version: str
    is_mock_model: bool
    latency_ms: float
    language_hint: str
    is_simulated: bool
    log_recorded: bool


class SimulateRequest(BaseModel):
    mode: Literal["normal", "shifted"] = "normal"
    count: int = Field(default=100, ge=10, le=500)
    clear_existing: bool = True
    seed: int | None = 42


def _safe_log_prediction(**kwargs: Any) -> bool:
    """Wrap logging so monitoring failures NEVER break predictions."""
    try:
        log_prediction(**kwargs)
        return True
    except Exception:
        logger.exception("Failed to write prediction log; continuing response.")
        return False


def _compute_drift_payload(logs: list[dict[str, Any]]) -> dict[str, Any]:
    label_ref, conf_ref = fetch_reference_profiles()
    label_counts, conf_counts = compute_current_counts(logs)
    sample_size = sum(label_counts.values())

    label_psi, label_breakdown = compute_psi_by_bucket(
        label_ref, label_counts, list(LABELS)
    )
    conf_psi, conf_breakdown = compute_psi_by_bucket(
        conf_ref, conf_counts, list(CONFIDENCE_BIN_LABELS)
    )

    overall_psi = round(max(label_psi, conf_psi), 6) if sample_size > 0 else 0.0
    label_status = classify_psi(label_psi) if sample_size > 0 else "stable"
    conf_status = classify_psi(conf_psi) if sample_size > 0 else "stable"
    overall_status = classify_psi(overall_psi) if sample_size > 0 else "stable"

    return {
        "label_psi": label_psi,
        "label_status": label_status,
        "label_breakdown": label_breakdown,
        "confidence_psi": conf_psi,
        "confidence_status": conf_status,
        "confidence_breakdown": conf_breakdown,
        "overall_psi": overall_psi,
        "overall_status": overall_status,
        "sample_size": sample_size,
        "thresholds": {
            "stable_max": PSI_STABLE_MAX,
            "moderate_max": PSI_MODERATE_MAX,
            "note": (
                "Thresholds (<0.10 stable, 0.10-0.20 moderate, >0.20 significant) "
                "are industry conventions, not statistical laws."
            ),
        },
    }


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Log malformed /predict requests as errors without storing raw text."""
    if request.url.path == "/predict":
        _safe_log_prediction(
            latency_ms=1.0,
            raw_text="",
            predicted_label="error",
            confidence=0.0,
            status_code=422,
            is_error=True,
            is_simulated=False,
        )
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        logs = fetch_logs()
        total = len(logs)
    except Exception:
        total = 0
    return {
        "status": "ok",
        "model_version": "routeops-mock-rules-v1",
        "is_mock_model": True,
        "total_logs": total,
        "db_path": os.getenv("MONITOR_DB_PATH", "monitoring.db"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    start = time.perf_counter()
    result = classify_intent(payload.text)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

    from backend.db import detect_language_hint

    lang_hint = detect_language_hint(payload.text)
    recorded = _safe_log_prediction(
        latency_ms=latency_ms,
        raw_text=payload.text,
        predicted_label=result.label,
        confidence=result.confidence,
        status_code=200,
        is_error=False,
        is_simulated=payload.is_simulated,
    )
    return PredictResponse(
        label=result.label,
        confidence=result.confidence,
        model_version=result.model_version,
        is_mock_model=result.is_mock_model,
        latency_ms=latency_ms,
        language_hint=lang_hint,
        is_simulated=payload.is_simulated,
        log_recorded=recorded,
    )


@app.get("/metrics/summary")
def metrics_summary() -> dict[str, Any]:
    logs = fetch_logs()
    total = len(logs)
    if total == 0:
        return {
            "total_requests": 0,
            "successful_requests": 0,
            "error_count": 0,
            "error_rate": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "avg_latency_ms": 0.0,
            "avg_input_length": 0.0,
            "avg_confidence": 0.0,
            "simulated_requests": 0,
            "language_counts": {"latin": 0, "devanagari": 0, "other": 0},
            "label_psi": 0.0,
            "confidence_psi": 0.0,
            "overall_psi": 0.0,
            "drift_status": "stable",
            "is_empty": True,
            "is_mock_model": True,
            "timezone_note": "Stored in UTC; display in Asia/Kathmandu (UTC+05:45).",
        }

    latencies = [float(r["latency_ms"]) for r in logs]
    ok_rows = [r for r in logs if not r["is_error"]]
    error_count = total - len(ok_rows)
    simulated_count = sum(1 for r in logs if r["is_simulated"])
    avg_len = sum(int(r["input_length"]) for r in ok_rows) / len(ok_rows) if ok_rows else 0.0
    avg_conf = (
        sum(float(r["confidence"]) for r in ok_rows) / len(ok_rows) if ok_rows else 0.0
    )

    lang_counts = {"latin": 0, "devanagari": 0, "other": 0}
    for r in ok_rows:
        hint = str(r.get("language_hint", "other"))
        lang_counts[hint if hint in lang_counts else "other"] += 1

    drift = _compute_drift_payload(logs)

    return {
        "total_requests": total,
        "successful_requests": len(ok_rows),
        "error_count": error_count,
        "error_rate": round(error_count / total, 4),
        "p50_latency_ms": round(compute_percentile(latencies, 50), 2),
        "p95_latency_ms": round(compute_percentile(latencies, 95), 2),
        "avg_latency_ms": round(sum(latencies) / total, 2),
        "avg_input_length": round(avg_len, 1),
        "avg_confidence": round(avg_conf, 4),
        "simulated_requests": simulated_count,
        "language_counts": lang_counts,
        "label_psi": drift["label_psi"],
        "confidence_psi": drift["confidence_psi"],
        "overall_psi": drift["overall_psi"],
        "drift_status": drift["overall_status"],
        "is_empty": False,
        "is_mock_model": True,
        "timezone_note": "Stored in UTC; display in Asia/Kathmandu (UTC+05:45).",
    }


@app.get("/metrics/timeseries")
def metrics_timeseries(bucket_seconds: int = 120) -> dict[str, Any]:
    """Return time-bucketed request counts, errors, and latency percentiles."""
    logs = fetch_logs()
    if not logs:
        return {"bucket_seconds": bucket_seconds, "points": []}

    bucket_size = max(10, min(3600, int(bucket_seconds)))
    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for row in logs:
        raw_ts = str(row["timestamp_utc"]).replace("Z", "+00:00")
        dt = datetime.fromisoformat(raw_ts).astimezone(timezone.utc)
        epoch_bucket = (int(dt.timestamp()) // bucket_size) * bucket_size
        buckets[epoch_bucket].append(row)

    points: list[dict[str, Any]] = []
    for epoch_bucket in sorted(buckets.keys()):
        rows = buckets[epoch_bucket]
        latencies = [float(r["latency_ms"]) for r in rows]
        errors = sum(1 for r in rows if r["is_error"])
        ts_utc = (
            datetime.fromtimestamp(epoch_bucket, tz=timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )
        points.append(
            {
                "timestamp_utc": ts_utc,
                "requests": len(rows),
                "errors": errors,
                "error_rate": round(errors / len(rows), 4),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
                "p50_latency_ms": round(compute_percentile(latencies, 50), 2),
                "p95_latency_ms": round(compute_percentile(latencies, 95), 2),
            }
        )

    return {"bucket_seconds": bucket_size, "points": points}


@app.get("/metrics/distribution")
def metrics_distribution() -> dict[str, Any]:
    logs = fetch_logs()
    label_ref, conf_ref = fetch_reference_profiles()
    label_counts, conf_counts = compute_current_counts(logs)
    sample_size = sum(label_counts.values())

    label_items = [
        {
            "bucket": label,
            "reference": round(float(label_ref.get(label, 0.0)), 4),
            "current": round(label_counts.get(label, 0) / sample_size, 4)
            if sample_size > 0
            else 0.0,
            "count": label_counts.get(label, 0),
        }
        for label in LABELS
    ]
    conf_items = [
        {
            "bucket": bin_label,
            "reference": round(float(conf_ref.get(bin_label, 0.0)), 4),
            "current": round(conf_counts.get(bin_label, 0) / sample_size, 4)
            if sample_size > 0
            else 0.0,
            "count": conf_counts.get(bin_label, 0),
        }
        for bin_label in CONFIDENCE_BIN_LABELS
    ]

    return {
        "labels": label_items,
        "confidence_bins": conf_items,
        "sample_size": sample_size,
    }


@app.get("/metrics/drift")
def metrics_drift() -> dict[str, Any]:
    logs = fetch_logs()
    return _compute_drift_payload(logs)


@app.post("/simulate")
def simulate(payload: SimulateRequest) -> dict[str, Any]:
    batch = generate_batch_direct(
        scenario=payload.mode,
        count=payload.count,
        clear_existing=payload.clear_existing,
        seed=payload.seed,
    )
    summary = metrics_summary()
    return {"simulation": batch, "summary": summary}


@app.post("/reset")
def reset_logs() -> dict[str, Any]:
    deleted = clear_logs()
    return {"deleted_rows": deleted, "status": "cleared"}
