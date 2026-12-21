const API_BASE = (
  import.meta.env.VITE_API_URL ||
  import.meta.env.VITE_API_BASE_URL ||
  "http://localhost:8000"
).replace(/\/$/, "");

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`API ${response.status}: ${detail || response.statusText}`);
  }
  return response.json();
}

export function fetchDashboardData() {
  return Promise.all([
    request("/metrics/summary"),
    request("/metrics/timeseries"),
    request("/metrics/distribution"),
    request("/metrics/drift"),
  ]).then(([summary, timeseries, distribution, drift]) => ({
    summary,
    timeseries,
    distribution,
    drift,
  }));
}

export function runSimulation(mode, count = 120) {
  return request("/simulate", {
    method: "POST",
    body: JSON.stringify({ mode, count, clear_existing: true, seed: 42 }),
  });
}

export function resetLogs() {
  return request("/reset", {
    method: "POST",
  });
}

export function getApiBaseUrl() {
  return API_BASE;
}
