# model-monitoring-dashboard

A lightweight model monitoring dashboard built for demonstrating structured, privacy-aware inference logging, Population Stability Index (PSI) drift detection, simulated traffic replay, and a React + Recharts UI.

## What's built so far

- **Mock RouteOps intent classifier (`backend/model.py`)**: deterministic rule-based classifier returning an intent label (`billing`, `technical_support`, `account_access`, `order_status`, `general`) and confidence score. Explicitly labeled as a lightweight local classifier for monitoring demonstration, not a production ML model.
- **Privacy-aware SQLite logger (`backend/db.py`)**: stores `prediction_logs` and `reference_profile`. Raw user text is **never** written to disk—only `input_length`, a coarse script hint (`latin`, `devanagari`, `other`), and a truncated SHA-256 hash (`input_hash`).
- **Hand-rolled PSI drift & percentiles (`backend/drift.py`)**: implements `sum((cur - ref) * ln(cur / ref))` with epsilon clipping and renormalization, plus exact linear-interpolation percentiles (`p50`, `p95`). Thresholds (`< 0.10` stable, `0.10–0.20` moderate, `> 0.20` significant) are documented as heuristic conventions, not laws.

## Next steps

FastAPI endpoints, traffic simulator CLI, pytest suite, React + Recharts dashboard, CI workflow, and measured verification metrics.
