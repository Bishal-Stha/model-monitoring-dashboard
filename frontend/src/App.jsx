import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  fetchDashboardData,
  getApiBaseUrl,
  isDemoMode,
  resetLogs,
  runSimulation,
} from "./api.js";

const EMPTY_SUMMARY = {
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
};

const EMPTY_DISTRIBUTION = {
  labels: [],
  confidence_bins: [],
  sample_size: 0,
};

const EMPTY_DRIFT = {
  label_psi: 0,
  label_status: "stable",
  label_breakdown: [],
  confidence_psi: 0,
  confidence_status: "stable",
  confidence_breakdown: [],
  overall_psi: 0,
  overall_status: "stable",
  sample_size: 0,
  thresholds: {
    stable_max: 0.1,
    moderate_max: 0.2,
    note: "Thresholds (<0.10 stable, 0.10-0.20 moderate, >0.20 significant) are conventions, not laws.",
  },
};

const KATHMANDU_TIME_FORMAT = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kathmandu",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});

const KATHMANDU_STAMP_FORMAT = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Kathmandu",
  year: "numeric",
  month: "short",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});

function formatKathmanduTime(isoUtc) {
  if (!isoUtc) return "";
  const parsed = new Date(isoUtc);
  if (Number.isNaN(parsed.getTime())) return isoUtc;
  return KATHMANDU_TIME_FORMAT.format(parsed);
}

function formatPct(value) {
  return `${(Number(value || 0) * 100).toFixed(1)}%`;
}

function formatLabelName(raw) {
  return String(raw || "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function statusMeta(status) {
  if (status === "significant") return { label: "Significant", cls: "badge-danger" };
  if (status === "moderate") return { label: "Moderate", cls: "badge-warn" };
  return { label: "Stable", cls: "badge-ok" };
}

export default function App() {
  const [summary, setSummary] = useState(EMPTY_SUMMARY);
  const [timeseries, setTimeseries] = useState([]);
  const [distribution, setDistribution] = useState(EMPTY_DISTRIBUTION);
  const [drift, setDrift] = useState(EMPTY_DRIFT);
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);
  const [demoMode, setDemoMode] = useState(() => isDemoMode());

  const loadAll = useCallback(async (showSpinner = false) => {
    if (showSpinner) setLoading(true);
    setError("");
    try {
      const data = await fetchDashboardData();
      setDemoMode(isDemoMode());
      setSummary(data.summary || EMPTY_SUMMARY);
      setTimeseries(data.timeseries?.points || []);
      setDistribution(data.distribution || EMPTY_DISTRIBUTION);
      setDrift(data.drift || EMPTY_DRIFT);
      setLastUpdated(new Date());
    } catch (err) {
      setDemoMode(isDemoMode());
      setError(
        `Could not reach monitoring API at ${getApiBaseUrl()}. Start the FastAPI server and click Refresh. (${err.message})`
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll(true);
  }, [loadAll]);

  const handleSimulate = async (mode) => {
    setBusyAction(mode);
    setError("");
    setNotice("");
    try {
      const result = await runSimulation(mode, 120);
      await loadAll(false);
      const gen = result?.simulation?.generated ?? 120;
      const errCount = result?.simulation?.errors ?? 0;
      setNotice(
        `Generated ${gen} simulated ${mode} requests (${errCount} malformed errors, tagged is_simulated=1).`
      );
    } catch (err) {
      setError(`Simulation failed: ${err.message}`);
    } finally {
      setBusyAction("");
    }
  };

  const handleReset = async () => {
    setBusyAction("reset");
    setError("");
    setNotice("");
    try {
      const res = await resetLogs();
      await loadAll(false);
      setNotice(`Cleared ${res?.deleted_rows ?? 0} prediction log rows. Reference profiles kept.`);
    } catch (err) {
      setError(`Reset failed: ${err.message}`);
    } finally {
      setBusyAction("");
    }
  };

  const chartTimeseries = useMemo(
    () =>
      timeseries.map((pt) => ({
        ...pt,
        timeLabel: formatKathmanduTime(pt.timestamp_utc),
      })),
    [timeseries]
  );

  const labelChartData = useMemo(
    () =>
      (distribution.labels || []).map((item) => ({
        bucket: formatLabelName(item.bucket),
        referencePct: Number((item.reference * 100).toFixed(2)),
        currentPct: Number((item.current * 100).toFixed(2)),
        count: item.count,
      })),
    [distribution.labels]
  );

  const confChartData = useMemo(
    () =>
      (distribution.confidence_bins || []).map((item) => ({
        bucket: item.bucket,
        referencePct: Number((item.reference * 100).toFixed(2)),
        currentPct: Number((item.current * 100).toFixed(2)),
        count: item.count,
      })),
    [distribution.confidence_bins]
  );

  const driftStatus = statusMeta(summary.drift_status);
  const labelStatus = statusMeta(drift.label_status);
  const confStatus = statusMeta(drift.confidence_status);

  const tooltipStyle = {
    backgroundColor: "#0f172a",
    border: "1px solid #334155",
    borderRadius: "8px",
    color: "#e2e8f0",
    fontSize: "12px",
  };

  return (
    <div className="page">
      <header className="topbar">
        <div className="title-group">
          <div className="eyebrow-row">
            <span className="pill badge-sim">Simulated traffic</span>
            {demoMode && (
              <span className="pill badge-demo">Demo Mode (Browser Simulation)</span>
            )}
            <span className="pill badge-neutral">Mock RouteOps classifier</span>
            <span className="pill badge-neutral">Privacy-aware logging</span>
          </div>
          <h1>Model Monitoring Dashboard</h1>
          <p className="subtitle">
            Tracks structured inference metadata, latency percentiles, error rate, and
            Population Stability Index (PSI) drift against a reference baseline.
          </p>
        </div>

        <div className="controls">
          <button
            className="btn btn-primary"
            onClick={() => handleSimulate("normal")}
            disabled={Boolean(busyAction)}
          >
            {busyAction === "normal" ? "Running…" : "Simulate Normal"}
          </button>
          <button
            className="btn btn-danger"
            onClick={() => handleSimulate("shifted")}
            disabled={Boolean(busyAction)}
          >
            {busyAction === "shifted" ? "Running…" : "Simulate Shifted"}
          </button>
          <button
            className="btn btn-ghost"
            onClick={() => loadAll(false)}
            disabled={Boolean(busyAction)}
          >
            Refresh
          </button>
          <button
            className="btn btn-ghost"
            onClick={handleReset}
            disabled={Boolean(busyAction)}
          >
            {busyAction === "reset" ? "Clearing…" : "Reset Logs"}
          </button>
        </div>
      </header>

      {error && <div className="banner banner-error">{error}</div>}
      {notice && <div className="banner banner-info">{notice}</div>}

      {!loading && summary.is_empty && !error && (
        <div className="empty-state">
          <strong>No logged requests yet.</strong> All metrics safely default to zero.
          Click <em>Simulate Normal</em> to inspect a healthy baseline or{" "}
          <em>Simulate Shifted</em> to trigger a PSI drift alert.
        </div>
      )}

      <section className="kpi-grid">
        <article className="card kpi-card">
          <div className="kpi-label">Total Requests</div>
          <div className="kpi-value">{summary.total_requests.toLocaleString()}</div>
          <div className="kpi-sub">
            {summary.simulated_requests.toLocaleString()} simulated · avg len{" "}
            {summary.avg_input_length.toFixed(1)} chars
          </div>
        </article>

        <article className="card kpi-card">
          <div className="kpi-label">Latency (p50 / p95)</div>
          <div className="kpi-value">
            {summary.p50_latency_ms.toFixed(1)}
            <span className="kpi-sep"> / </span>
            {summary.p95_latency_ms.toFixed(1)}
            <span className="kpi-unit"> ms</span>
          </div>
          <div className="kpi-sub">
            Avg {summary.avg_latency_ms.toFixed(1)} ms · Avg conf{" "}
            {(summary.avg_confidence * 100).toFixed(1)}%
          </div>
        </article>

        <article className="card kpi-card">
          <div className="kpi-label">Error Rate</div>
          <div className="kpi-value">{formatPct(summary.error_rate)}</div>
          <div className="kpi-sub">
            {summary.error_count} malformed / failed of {summary.total_requests}
          </div>
        </article>

        <article className="card kpi-card kpi-drift">
          <div className="kpi-label-row">
            <span className="kpi-label">Drift Status (PSI)</span>
            <span className={`pill status-pill ${driftStatus.cls}`}>
              <span className="status-dot" aria-hidden="true" />
              {driftStatus.label}
            </span>
          </div>
          <div className="kpi-value">{summary.overall_psi.toFixed(4)}</div>
          <div className="kpi-sub">
            Label {summary.label_psi.toFixed(3)} · Conf {summary.confidence_psi.toFixed(3)}
          </div>
        </article>
      </section>

      <section className="chart-grid">
        <article className="card chart-card">
          <div className="card-header">
            <h2>Requests &amp; Errors Over Time</h2>
            <span className="card-meta">Times shown in Asia/Kathmandu (UTC+05:45)</span>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height={260}>
              <ComposedChart data={chartTimeseries}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="timeLabel" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="requests" name="Requests" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="errors" name="Errors" fill="#f43f5e" radius={[4, 4, 0, 0]} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </article>

        <article className="card chart-card">
          <div className="card-header">
            <h2>Latency Over Time (ms)</h2>
            <span className="card-meta">p50 &amp; p95 per bucket</span>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={chartTimeseries}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="timeLabel" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} unit="ms" />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Line
                  type="monotone"
                  dataKey="p50_latency_ms"
                  name="p50 (ms)"
                  stroke="#34d399"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="p95_latency_ms"
                  name="p95 (ms)"
                  stroke="#fbbf24"
                  strokeWidth={2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </article>

        <article className="card chart-card">
          <div className="card-header">
            <h2>Label Distribution (Ref vs Current)</h2>
            <span className={`pill ${labelStatus.cls}`}>
              Label PSI {drift.label_psi.toFixed(4)}
            </span>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={labelChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="bucket" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={12} unit="%" />
                <Tooltip
                  contentStyle={tooltipStyle}
                  formatter={(value) => `${Number(value).toFixed(2)}%`}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar
                  dataKey="referencePct"
                  name="Reference %"
                  fill="#475569"
                  radius={[4, 4, 0, 0]}
                />
                <Bar
                  dataKey="currentPct"
                  name="Current %"
                  fill="#38bdf8"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </article>

        <article className="card chart-card">
          <div className="card-header">
            <h2>Confidence Histogram (Ref vs Current)</h2>
            <span className={`pill ${confStatus.cls}`}>
              Conf PSI {drift.confidence_psi.toFixed(4)}
            </span>
          </div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={confChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="bucket" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} unit="%" />
                <Tooltip
                  contentStyle={tooltipStyle}
                  formatter={(value) => `${Number(value).toFixed(2)}%`}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar
                  dataKey="referencePct"
                  name="Reference %"
                  fill="#475569"
                  radius={[4, 4, 0, 0]}
                />
                <Bar
                  dataKey="currentPct"
                  name="Current %"
                  fill="#a78bfa"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </article>
      </section>

      <section className="card table-card">
        <div className="card-header">
          <h2>PSI Bucket Breakdown</h2>
          <span className="card-meta">
            &lt;0.10 stable · 0.10–0.20 moderate · &gt;0.20 significant (convention, not law)
          </span>
        </div>

        <div className="table-grid">
          <div>
            <h3 className="table-subtitle">Intent Labels</h3>
            <table>
              <thead>
                <tr>
                  <th>Label</th>
                  <th>Reference</th>
                  <th>Current</th>
                  <th>PSI Contrib</th>
                </tr>
              </thead>
              <tbody>
                {(drift.label_breakdown || []).map((row) => (
                  <tr key={row.bucket}>
                    <td>{formatLabelName(row.bucket)}</td>
                    <td className="num">{formatPct(row.reference)}</td>
                    <td className="num">{formatPct(row.current)}</td>
                    <td className="num">{Number(row.contribution).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div>
            <h3 className="table-subtitle">Confidence Bins</h3>
            <table>
              <thead>
                <tr>
                  <th>Bin</th>
                  <th>Reference</th>
                  <th>Current</th>
                  <th>PSI Contrib</th>
                </tr>
              </thead>
              <tbody>
                {(drift.confidence_breakdown || []).map((row) => (
                  <tr key={row.bucket}>
                    <td>{row.bucket}</td>
                    <td className="num">{formatPct(row.reference)}</td>
                    <td className="num">{formatPct(row.current)}</td>
                    <td className="num">{Number(row.contribution).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <footer className="footer">
        <div>
          <strong>Privacy guarantee:</strong> Raw input text is never logged. Only{" "}
          <code>input_length</code>, rough <code>language_hint</code> (latin:{" "}
          {summary.language_counts?.latin ?? 0}, devanagari:{" "}
          {summary.language_counts?.devanagari ?? 0}, other:{" "}
          {summary.language_counts?.other ?? 0}), and a truncated SHA-256 hash are stored.
        </div>
        <div className="footer-right">
          Stored in UTC · Displayed in <strong>Asia/Kathmandu</strong>
          {lastUpdated ? ` · Updated ${KATHMANDU_STAMP_FORMAT.format(lastUpdated)}` : ""}
        </div>
      </footer>
    </div>
  );
}
