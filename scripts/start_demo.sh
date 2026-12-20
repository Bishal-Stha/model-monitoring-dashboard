#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-5173}"
SEED_SCENARIO="${SEED_SCENARIO:-normal}"
SEED_COUNT="${SEED_COUNT:-120}"
export MONITOR_DB_PATH="${MONITOR_DB_PATH:-${ROOT_DIR}/monitoring.db}"

cd "${ROOT_DIR}"

echo "[1/3] Initializing SQLite database at ${MONITOR_DB_PATH}..."
"${PYTHON_BIN}" -c "from backend.db import init_db; init_db()"

if [[ "${SEED_SCENARIO}" == "normal" || "${SEED_SCENARIO}" == "shifted" ]]; then
  echo "[2/3] Seeding ${SEED_COUNT} simulated '${SEED_SCENARIO}' requests (is_simulated=1)..."
  "${PYTHON_BIN}" -m backend.simulator \
    --scenario "${SEED_SCENARIO}" \
    --count "${SEED_COUNT}" \
    --reset \
    --db-path "${MONITOR_DB_PATH}"
else
  echo "[2/3] Skipping seed (SEED_SCENARIO=${SEED_SCENARIO}); starting with existing DB."
fi

cleanup() {
  echo ""
  echo "Stopping backend and frontend..."
  kill "${API_PID:-}" "${WEB_PID:-}" 2>/dev/null || true
  wait "${API_PID:-}" "${WEB_PID:-}" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

echo "[3/3] Starting FastAPI (:${API_PORT}) and Vite dashboard (:${WEB_PORT})..."
"${PYTHON_BIN}" -m uvicorn backend.main:app --host 0.0.0.0 --port "${API_PORT}" &
API_PID=$!

(
  cd "${ROOT_DIR}/frontend"
  VITE_API_BASE_URL="http://localhost:${API_PORT}" pnpm dev --port "${WEB_PORT}" --host 0.0.0.0
) &
WEB_PID=$!

echo ""
echo "Backend API:   http://localhost:${API_PORT}/docs"
echo "Dashboard UI:  http://localhost:${WEB_PORT}"
echo "Press Ctrl+C to stop both services."
echo ""

wait
