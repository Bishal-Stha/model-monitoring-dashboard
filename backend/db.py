"""Privacy-aware SQLite storage for prediction logs and reference profiles.

PRIVACY GUARANTEE:
Raw input text is NEVER stored in the database. Each logged request only records:
- ``input_length``: character count of the input
- ``language_hint``: coarse Unicode script hint ("latin", "devanagari", "other")
- ``input_hash``: truncated SHA-256 hex digest (first 16 chars)
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.drift import CONFIDENCE_BIN_LABELS, confidence_to_bin
from backend.model import LABELS

DEFAULT_DB_PATH = os.getenv("MONITOR_DB_PATH", "monitoring.db")

# Reference distribution expected under normal RouteOps traffic.
DEFAULT_LABEL_REFERENCE: dict[str, float] = {
    "billing": 0.25,
    "technical_support": 0.25,
    "account_access": 0.20,
    "order_status": 0.25,
    "general": 0.05,
}

# Expected confidence bin proportions matching the deterministic mock classifier
# on clean normal RouteOps requests.
DEFAULT_CONFIDENCE_REFERENCE: dict[str, float] = {
    "0.0-0.2": 0.01,
    "0.2-0.4": 0.03,
    "0.4-0.6": 0.08,
    "0.6-0.8": 0.28,
    "0.8-1.0": 0.60,
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with 'Z' suffix."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def detect_language_hint(text: str) -> str:
    """Classify dominant script coarsely without storing or exposing text."""
    if not text:
        return "other"

    latin = 0
    devanagari = 0
    for ch in text:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            devanagari += 1
        elif (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A):
            latin += 1

    if devanagari > 0 and devanagari >= latin:
        return "devanagari"
    if latin > 0:
        return "latin"
    return "other"


def hash_input_text(text: str, length: int = 16) -> str:
    """Return a truncated SHA-256 hex digest of the input text."""
    digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
    return digest[:length]


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with row access by column name."""
    target = str(db_path or os.getenv("MONITOR_DB_PATH", DEFAULT_DB_PATH))
    conn = sqlite3.connect(target, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path | None = None) -> None:
    """Create schema tables and seed default reference profiles if absent."""
    target = Path(str(db_path or os.getenv("MONITOR_DB_PATH", DEFAULT_DB_PATH)))
    if target.parent and str(target.parent) != ".":
        target.parent.mkdir(parents=True, exist_ok=True)

    with get_connection(target) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                input_length INTEGER NOT NULL,
                language_hint TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                status_code INTEGER NOT NULL,
                is_error INTEGER NOT NULL,
                is_simulated INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_prediction_logs_ts
            ON prediction_logs(timestamp_utc)
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reference_profile (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_type TEXT NOT NULL,
                bucket TEXT NOT NULL,
                proportion REAL NOT NULL,
                updated_at_utc TEXT NOT NULL,
                UNIQUE(profile_type, bucket)
            )
            """
        )
        _seed_reference_profiles(conn)
        conn.commit()


def _seed_reference_profiles(conn: sqlite3.Connection) -> None:
    now = utc_now_iso()
    for label, prop in DEFAULT_LABEL_REFERENCE.items():
        conn.execute(
            """
            INSERT OR IGNORE INTO reference_profile (profile_type, bucket, proportion, updated_at_utc)
            VALUES ('label', ?, ?, ?)
            """,
            (label, prop, now),
        )
    for bucket, prop in DEFAULT_CONFIDENCE_REFERENCE.items():
        conn.execute(
            """
            INSERT OR IGNORE INTO reference_profile (profile_type, bucket, proportion, updated_at_utc)
            VALUES ('confidence_bin', ?, ?, ?)
            """,
            (bucket, prop, now),
        )


def log_prediction(
    *,
    latency_ms: float,
    raw_text: str,
    predicted_label: str,
    confidence: float,
    status_code: int = 200,
    is_error: bool = False,
    is_simulated: bool = False,
    timestamp_utc: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Persist metadata for one prediction WITHOUT storing ``raw_text``."""
    ts = timestamp_utc or utc_now_iso()
    input_length = len(raw_text)
    language_hint = detect_language_hint(raw_text)
    input_hash = hash_input_text(raw_text)

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_logs (
                timestamp_utc,
                latency_ms,
                input_length,
                language_hint,
                input_hash,
                predicted_label,
                confidence,
                status_code,
                is_error,
                is_simulated
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                round(float(latency_ms), 3),
                int(input_length),
                language_hint,
                input_hash,
                predicted_label,
                round(float(confidence), 4),
                int(status_code),
                1 if is_error else 0,
                1 if is_simulated else 0,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def fetch_reference_profiles(
    db_path: str | Path | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return ``(label_reference, confidence_reference)`` dicts from SQLite."""
    label_ref: dict[str, float] = {}
    conf_ref: dict[str, float] = {}

    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT profile_type, bucket, proportion FROM reference_profile"
        ).fetchall()

    for row in rows:
        if row["profile_type"] == "label":
            label_ref[row["bucket"]] = float(row["proportion"])
        elif row["profile_type"] == "confidence_bin":
            conf_ref[row["bucket"]] = float(row["proportion"])

    if not label_ref:
        label_ref = dict(DEFAULT_LABEL_REFERENCE)
    if not conf_ref:
        conf_ref = dict(DEFAULT_CONFIDENCE_REFERENCE)
    return label_ref, conf_ref


def fetch_logs(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Fetch all logged predictions ordered chronologically."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                timestamp_utc,
                latency_ms,
                input_length,
                language_hint,
                input_hash,
                predicted_label,
                confidence,
                status_code,
                is_error,
                is_simulated
            FROM prediction_logs
            ORDER BY timestamp_utc ASC, id ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def clear_logs(db_path: str | Path | None = None) -> int:
    """Delete all rows from prediction_logs while keeping reference_profile intact."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM prediction_logs")
        conn.commit()
        return int(cursor.rowcount)


def compute_current_counts(logs: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int]]:
    """Aggregate label counts and confidence-bin counts for successful predictions."""
    label_counts = {label: 0 for label in LABELS}
    conf_counts = {bucket: 0 for bucket in CONFIDENCE_BIN_LABELS}

    for row in logs:
        if row.get("is_error"):
            continue
        label = str(row.get("predicted_label", "general"))
        if label not in label_counts:
            label_counts[label] = 0
        label_counts[label] += 1

        bucket = confidence_to_bin(float(row.get("confidence", 0.0)))
        conf_counts[bucket] += 1

    return label_counts, conf_counts
