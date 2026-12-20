# model-monitoring-dashboard

A lightweight model monitoring dashboard built for demonstrating structured, privacy-aware inference logging, Population Stability Index (PSI) drift detection, simulated traffic replay, and a React + Recharts UI.

## What's built so far

- **Mock RouteOps intent classifier (`backend/model.py`)**: deterministic rule-based classifier returning an intent label (`billing`, `technical_support`, `account_access`, `order_status`, `general`) and confidence score. Explicitly labeled as a lightweight local classifier for monitoring demonstration, not a production ML model.
- **Privacy-aware SQLite logger (`backend/db.py`)**: stores `prediction_logs` and `reference_profile`. Raw user text is **never** written to disk—only `input_length`, a coarse script hint (`latin`, `devanagari`, `other`), and a truncated SHA-256 hash (`input_hash`).
- **Hand-rolled PSI drift & percentiles (`backend/drift.py`)**: implements `sum((cur - ref) * ln(cur / ref))` with epsilon clipping (`eps=1e-4`) and renormalization, plus exact linear-interpolation percentiles (`p50`, `p95`). Thresholds (`< 0.10` stable, `0.10–0.20` moderate, `> 0.20` significant) are documented as heuristic conventions, not laws.
- **FastAPI service (`backend/main.py`)**: exposes `POST /predict` (with logging wrapped in `try/except` so monitoring failures never break predictions), `GET /health`, `GET /metrics/summary`, `GET /metrics/timeseries`, `GET /metrics/distribution`, `GET /metrics/drift`, `POST /simulate`, and `POST /reset`.
- **Traffic simulator CLI (`backend/simulator.py`)**: generates `normal` or `shifted` batches (always tagged `is_simulated=1`) either directly into SQLite or over HTTP to `/predict`.
- **Test suite (`tests/`)**: `pytest -q` passes **17 tests** covering PSI stability and zero-bin handling, hand-computed percentiles vs. NumPy, empty-DB zero safety, privacy byte-level check (raw text never stored), resilient logging failure handling, malformed request error counting, and normal vs. shifted drift detection.

## Next steps

React + Vite + Recharts dashboard frontend, CI workflow, one-command start script, and final measured verification numbers in README.
