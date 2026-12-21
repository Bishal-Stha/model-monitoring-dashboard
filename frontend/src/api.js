import {
  demoFetchDashboardData,
  demoResetLogs,
  demoRunSimulation,
} from "./demoBackend.js";

const EXPLICIT_API_URL = (
  import.meta.env.VITE_API_URL ||
  import.meta.env.VITE_API_BASE_URL ||
  ""
)
  .trim()
  .replace(/\/$/, "");

const API_BASE = EXPLICIT_API_URL || "http://localhost:8000";

const IS_LOCALHOST =
  typeof window !== "undefined" &&
  (window.location.hostname === "localhost" ||
    window.location.hostname === "127.0.0.1");

let demoModeActive = !EXPLICIT_API_URL && !IS_LOCALHOST;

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

async function withDemoFallback(remoteCall, demoCall) {
  if (demoModeActive) {
    return demoCall();
  }
  try {
    return await remoteCall();
  } catch (err) {
    const isNetworkError =
      err instanceof TypeError || /failed to fetch|networkerror/i.test(err?.message || "");
    if (!EXPLICIT_API_URL && isNetworkError) {
      demoModeActive = true;
      return demoCall();
    }
    throw err;
  }
}

export function fetchDashboardData() {
  return withDemoFallback(
    () =>
      Promise.all([
        request("/metrics/summary"),
        request("/metrics/timeseries"),
        request("/metrics/distribution"),
        request("/metrics/drift"),
      ]).then(([summary, timeseries, distribution, drift]) => ({
        summary,
        timeseries,
        distribution,
        drift,
      })),
    () => demoFetchDashboardData()
  );
}

export function runSimulation(mode, count = 120) {
  return withDemoFallback(
    () =>
      request("/simulate", {
        method: "POST",
        body: JSON.stringify({ mode, count, clear_existing: true, seed: 42 }),
      }),
    () => demoRunSimulation(mode, count)
  );
}

export function resetLogs() {
  return withDemoFallback(
    () =>
      request("/reset", {
        method: "POST",
      }),
    () => demoResetLogs()
  );
}

export function getApiBaseUrl() {
  return API_BASE;
}

export function isDemoMode() {
  return demoModeActive;
}
