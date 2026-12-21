/**
 * Client-side browser simulation backend for Model Monitoring Dashboard.
 *
 * Activates automatically when VITE_API_URL is unset on non-localhost origins
 * (or when a local API request fails with a network error and VITE_API_URL is unset).
 * Implements real PSI drift math, linear-interpolation percentiles, time-bucketed
 * series, and localStorage persistence.
 */

const STORAGE_LOGS_KEY = "mmd_demo_logs_v1";
const STORAGE_INIT_KEY = "mmd_demo_initialized_v1";

export const LABELS = [
  "billing",
  "technical_support",
  "account_access",
  "order_status",
  "general",
];

export const CONFIDENCE_BIN_LABELS = [
  "0.0-0.2",
  "0.2-0.4",
  "0.4-0.6",
  "0.6-0.8",
  "0.8-1.0",
];

export const DEFAULT_LABEL_REFERENCE = {
  billing: 0.25,
  technical_support: 0.25,
  account_access: 0.20,
  order_status: 0.25,
  general: 0.05,
};

export const DEFAULT_CONFIDENCE_REFERENCE = {
  "0.0-0.2": 0.001,
  "0.2-0.4": 0.008,
  "0.4-0.6": 0.071,
  "0.6-0.8": 0.320,
  "0.8-1.0": 0.600,
};

const PSI_STABLE_MAX = 0.10;
const PSI_MODERATE_MAX = 0.20;

let memoryLogsFallback = null;
let memoryInitializedFallback = false;

function roundTo(value, decimals) {
  const factor = 10 ** decimals;
  return Math.round(Number(value) * factor) / factor;
}

function createRng(seed) {
  let state = (seed >>> 0) || 42;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pickWeighted(rng, items, weights) {
  const total = weights.reduce((acc, w) => acc + w, 0);
  let target = rng() * total;
  for (let i = 0; i < items.length; i += 1) {
    target -= weights[i];
    if (target <= 0) return items[i];
  }
  return items[items.length - 1];
}

function randomRange(rng, min, max) {
  return min + rng() * (max - min);
}

export function normalizeProportions(values, eps = 1e-4) {
  if (!values.length) return [];
  const clipped = values.map((v) => Math.max(Number(v) || 0, eps));
  const total = clipped.reduce((acc, v) => acc + v, 0);
  return clipped.map((v) => v / total);
}

export function computePsiByBucket(referenceMap, currentCounts, buckets, eps = 1e-4) {
  const expected = buckets.map((b) => Number(referenceMap[b] ?? 0));
  const actual = buckets.map((b) => Number(currentCounts[b] ?? 0));
  const actualSum = actual.reduce((acc, v) => acc + v, 0);

  if (actualSum === 0) {
    return {
      psi: 0,
      breakdown: buckets.map((b) => ({
        bucket: b,
        reference: roundTo(Number(referenceMap[b] ?? 0), 6),
        current: 0,
        contribution: 0,
      })),
    };
  }

  const refNorm = normalizeProportions(expected, eps);
  const curNorm = normalizeProportions(actual, eps);

  let totalPsi = 0;
  const breakdown = buckets.map((bucket, idx) => {
    const r = refNorm[idx];
    const c = curNorm[idx];
    const contrib = (c - r) * Math.log(c / r);
    totalPsi += contrib;
    return {
      bucket,
      reference: roundTo(r, 6),
      current: roundTo(c, 6),
      contribution: roundTo(contrib, 6),
    };
  });

  if (totalPsi < 0 && Math.abs(totalPsi) < 1e-12) {
    totalPsi = 0;
  }

  return {
    psi: roundTo(totalPsi, 6),
    breakdown,
  };
}

export function classifyPsi(psi) {
  if (psi < PSI_STABLE_MAX) return "stable";
  if (psi <= PSI_MODERATE_MAX) return "moderate";
  return "significant";
}

export function confidenceToBin(confidence) {
  const c = Math.max(0, Math.min(1, Number(confidence) || 0));
  if (c < 0.2) return CONFIDENCE_BIN_LABELS[0];
  if (c < 0.4) return CONFIDENCE_BIN_LABELS[1];
  if (c < 0.6) return CONFIDENCE_BIN_LABELS[2];
  if (c < 0.8) return CONFIDENCE_BIN_LABELS[3];
  return CONFIDENCE_BIN_LABELS[4];
}

export function computePercentile(values, percentile) {
  if (!values.length) return 0;
  const sorted = [...values].map(Number).sort((a, b) => a - b);
  if (sorted.length === 1) return sorted[0];

  const rank = (percentile / 100) * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  const frac = rank - lo;
  return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

function readLogs() {
  try {
    const raw = window.localStorage.getItem(STORAGE_LOGS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return memoryLogsFallback ?? [];
  }
}

function writeLogs(logs) {
  memoryLogsFallback = logs;
  try {
    window.localStorage.setItem(STORAGE_LOGS_KEY, JSON.stringify(logs));
    window.localStorage.setItem(STORAGE_INIT_KEY, "1");
    memoryInitializedFallback = true;
  } catch {
    memoryInitializedFallback = true;
  }
}

function isInitialized() {
  try {
    return window.localStorage.getItem(STORAGE_INIT_KEY) === "1" || memoryInitializedFallback;
  } catch {
    return memoryInitializedFallback;
  }
}

function generateSimulatedLogs(mode = "normal", count = 120, seed = 42) {
  const rng = createRng(seed ?? Date.now());
  const nowMs = Date.now();
  const totalSpanMs = 24 * 60 * 1000; // Spread across 24 minutes for rich time-series buckets
  const rows = [];

  for (let i = 0; i < count; i += 1) {
    const progress = count > 1 ? i / (count - 1) : 1;
    const jitterMs = Math.floor((rng() - 0.5) * 45000);
    const tsMs = nowMs - totalSpanMs * (1 - progress) + jitterMs;
    const timestampUtc = new Date(Math.min(tsMs, nowMs)).toISOString();

    if (mode === "shifted") {
      const isError = rng() < 0.125;
      if (isError) {
        rows.push({
          timestamp_utc: timestampUtc,
          latency_ms: roundTo(randomRange(rng, 2.0, 9.0), 2),
          input_length: 0,
          language_hint: "other",
          predicted_label: "error",
          confidence: 0,
          is_error: true,
          is_simulated: true,
        });
        continue;
      }

      const label = pickWeighted(
        rng,
        LABELS,
        [0.06, 0.38, 0.05, 0.03, 0.48]
      );
      const binChoice = pickWeighted(
        rng,
        CONFIDENCE_BIN_LABELS,
        [0.25, 0.45, 0.22, 0.08, 0.0]
      );
      const [minC, maxC] = binChoice.split("-").map(Number);
      const confidence = roundTo(randomRange(rng, minC + 0.01, maxC - 0.01), 4);
      const isTailLatency = rng() < 0.14;
      const latencyMs = roundTo(
        isTailLatency ? randomRange(rng, 130, 210) : randomRange(rng, 48, 98),
        2
      );
      const inputLength = Math.round(randomRange(rng, 240, 520));
      const languageHint = pickWeighted(
        rng,
        ["latin", "devanagari", "other"],
        [0.78, 0.04, 0.18]
      );

      rows.push({
        timestamp_utc: timestampUtc,
        latency_ms: latencyMs,
        input_length: inputLength,
        language_hint: languageHint,
        predicted_label: label,
        confidence,
        is_error: false,
        is_simulated: true,
      });
    } else {
      const label = pickWeighted(
        rng,
        LABELS,
        [0.25, 0.25, 0.20, 0.25, 0.05]
      );
      const binChoice = pickWeighted(
        rng,
        CONFIDENCE_BIN_LABELS,
        [0.001, 0.008, 0.071, 0.320, 0.600]
      );
      const [minC, maxC] = binChoice.split("-").map(Number);
      const confidence = roundTo(randomRange(rng, minC + 0.01, maxC - 0.01), 4);
      const isTailLatency = rng() < 0.08;
      const latencyMs = roundTo(
        isTailLatency ? randomRange(rng, 27, 36) : randomRange(rng, 14, 26),
        2
      );
      const inputLength = Math.round(randomRange(rng, 32, 78));
      const languageHint = pickWeighted(
        rng,
        ["latin", "devanagari", "other"],
        [0.90, 0.08, 0.02]
      );

      rows.push({
        timestamp_utc: timestampUtc,
        latency_ms: latencyMs,
        input_length: inputLength,
        language_hint: languageHint,
        predicted_label: label,
        confidence,
        is_error: false,
        is_simulated: true,
      });
    }
  }

  rows.sort((a, b) => a.timestamp_utc.localeCompare(b.timestamp_utc));
  return rows;
}

function ensureSeededLogs() {
  if (!isInitialized()) {
    const initial = generateSimulatedLogs("normal", 120, 42);
    writeLogs(initial);
    return initial;
  }
  return readLogs();
}

function computeCurrentCounts(logs) {
  const labelCounts = Object.fromEntries(LABELS.map((l) => [l, 0]));
  const confCounts = Object.fromEntries(CONFIDENCE_BIN_LABELS.map((b) => [b, 0]));

  for (const row of logs) {
    if (row.is_error) continue;
    if (row.predicted_label in labelCounts) {
      labelCounts[row.predicted_label] += 1;
    }
    const bin = confidenceToBin(row.confidence);
    confCounts[bin] += 1;
  }

  return { labelCounts, confCounts };
}

function computeDriftPayload(logs) {
  const { labelCounts, confCounts } = computeCurrentCounts(logs);
  const sampleSize = Object.values(labelCounts).reduce((acc, v) => acc + v, 0);

  const labelResult = computePsiByBucket(
    DEFAULT_LABEL_REFERENCE,
    labelCounts,
    LABELS
  );
  const confResult = computePsiByBucket(
    DEFAULT_CONFIDENCE_REFERENCE,
    confCounts,
    CONFIDENCE_BIN_LABELS
  );

  const overallPsi =
    sampleSize > 0 ? roundTo(Math.max(labelResult.psi, confResult.psi), 6) : 0;

  return {
    label_psi: labelResult.psi,
    label_status: sampleSize > 0 ? classifyPsi(labelResult.psi) : "stable",
    label_breakdown: labelResult.breakdown,
    confidence_psi: confResult.psi,
    confidence_status: sampleSize > 0 ? classifyPsi(confResult.psi) : "stable",
    confidence_breakdown: confResult.breakdown,
    overall_psi: overallPsi,
    overall_status: sampleSize > 0 ? classifyPsi(overallPsi) : "stable",
    sample_size: sampleSize,
    thresholds: {
      stable_max: PSI_STABLE_MAX,
      moderate_max: PSI_MODERATE_MAX,
      note: "Thresholds (<0.10 stable, 0.10-0.20 moderate, >0.20 significant) are conventions, not laws.",
    },
  };
}

function computeSummary(logs) {
  const total = logs.length;
  if (total === 0) {
    return {
      total_requests: 0,
      successful_requests: 0,
      error_count: 0,
      error_rate: 0,
      p50_latency_ms: 0,
      p95_latency_ms: 0,
      avg_latency_ms: 0,
      avg_input_length: 0,
      avg_confidence: 0,
      simulated_requests: 0,
      language_counts: { latin: 0, devanagari: 0, other: 0 },
      label_psi: 0,
      confidence_psi: 0,
      overall_psi: 0,
      drift_status: "stable",
      is_empty: true,
      is_mock_model: true,
    };
  }

  const latencies = logs.map((r) => Number(r.latency_ms));
  const okRows = logs.filter((r) => !r.is_error);
  const errorCount = total - okRows.length;
  const simulatedCount = logs.filter((r) => r.is_simulated).length;

  const avgLen = okRows.length
    ? okRows.reduce((acc, r) => acc + Number(r.input_length), 0) / okRows.length
    : 0;
  const avgConf = okRows.length
    ? okRows.reduce((acc, r) => acc + Number(r.confidence), 0) / okRows.length
    : 0;

  const langCounts = { latin: 0, devanagari: 0, other: 0 };
  for (const row of okRows) {
    const hint = row.language_hint;
    langCounts[hint in langCounts ? hint : "other"] += 1;
  }

  const drift = computeDriftPayload(logs);

  return {
    total_requests: total,
    successful_requests: okRows.length,
    error_count: errorCount,
    error_rate: roundTo(errorCount / total, 4),
    p50_latency_ms: roundTo(computePercentile(latencies, 50), 2),
    p95_latency_ms: roundTo(computePercentile(latencies, 95), 2),
    avg_latency_ms: roundTo(
      latencies.reduce((acc, v) => acc + v, 0) / total,
      2
    ),
    avg_input_length: roundTo(avgLen, 1),
    avg_confidence: roundTo(avgConf, 4),
    simulated_requests: simulatedCount,
    language_counts: langCounts,
    label_psi: drift.label_psi,
    confidence_psi: drift.confidence_psi,
    overall_psi: drift.overall_psi,
    drift_status: drift.overall_status,
    is_empty: false,
    is_mock_model: true,
  };
}

function computeTimeseries(logs, bucketSeconds = 120) {
  if (!logs.length) {
    return { bucket_seconds: bucketSeconds, points: [] };
  }

  const bucketSize = Math.max(10, Math.min(3600, bucketSeconds));
  const buckets = new Map();

  for (const row of logs) {
    const sec = Math.floor(new Date(row.timestamp_utc).getTime() / 1000);
    const epochBucket = Math.floor(sec / bucketSize) * bucketSize;
    if (!buckets.has(epochBucket)) buckets.set(epochBucket, []);
    buckets.get(epochBucket).push(row);
  }

  const points = [...buckets.keys()]
    .sort((a, b) => a - b)
    .map((epochBucket) => {
      const rows = buckets.get(epochBucket);
      const latencies = rows.map((r) => Number(r.latency_ms));
      const errors = rows.filter((r) => r.is_error).length;
      return {
        timestamp_utc: new Date(epochBucket * 1000).toISOString(),
        requests: rows.length,
        errors,
        error_rate: roundTo(errors / rows.length, 4),
        avg_latency_ms: roundTo(
          latencies.reduce((acc, v) => acc + v, 0) / latencies.length,
          2
        ),
        p50_latency_ms: roundTo(computePercentile(latencies, 50), 2),
        p95_latency_ms: roundTo(computePercentile(latencies, 95), 2),
      };
    });

  return { bucket_seconds: bucketSize, points };
}

function computeDistribution(logs) {
  const { labelCounts, confCounts } = computeCurrentCounts(logs);
  const sampleSize = Object.values(labelCounts).reduce((acc, v) => acc + v, 0);

  return {
    labels: LABELS.map((label) => ({
      bucket: label,
      reference: roundTo(DEFAULT_LABEL_REFERENCE[label] ?? 0, 4),
      current: sampleSize > 0 ? roundTo((labelCounts[label] ?? 0) / sampleSize, 4) : 0,
      count: labelCounts[label] ?? 0,
    })),
    confidence_bins: CONFIDENCE_BIN_LABELS.map((bin) => ({
      bucket: bin,
      reference: roundTo(DEFAULT_CONFIDENCE_REFERENCE[bin] ?? 0, 4),
      current: sampleSize > 0 ? roundTo((confCounts[bin] ?? 0) / sampleSize, 4) : 0,
      count: confCounts[bin] ?? 0,
    })),
    sample_size: sampleSize,
  };
}

export async function demoFetchDashboardData() {
  const logs = ensureSeededLogs();
  return {
    summary: computeSummary(logs),
    timeseries: computeTimeseries(logs),
    distribution: computeDistribution(logs),
    drift: computeDriftPayload(logs),
  };
}

export async function demoRunSimulation(mode = "normal", count = 120) {
  const seed = mode === "shifted" ? 137 : 42;
  const generated = generateSimulatedLogs(mode, count, seed);
  writeLogs(generated);
  const errors = generated.filter((r) => r.is_error).length;
  return {
    simulation: {
      mode,
      generated: generated.length,
      errors,
    },
    summary: computeSummary(generated),
  };
}

export async function demoResetLogs() {
  const existing = readLogs();
  const deleted = existing.length;
  writeLogs([]);
  return { deleted_rows: deleted, status: "cleared" };
}
