# model-monitoring-dashboard

A lightweight model monitoring dashboard built for demonstrating structured, privacy-aware inference logging, Population Stability Index (PSI) drift detection, simulated traffic replay, and a React + Recharts UI.

## Status

Work in progress — scaffolding complete. Upcoming milestones add the SQLite logger, PSI drift module, FastAPI service, traffic simulator, pytest suite, and React dashboard.

## Privacy note

Raw user text is never written to the monitoring database. Only input length, a rough script hint (`latin`, `devanagari`, or `other`), and a truncated SHA-256 hash are stored.

## Traffic note

All demo traffic is synthetic and explicitly tagged `is_simulated=1`.
