import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, Play, RefreshCw, ShieldAlert } from "lucide-react";
import { apiClient } from "../api/client";
import { ProvenanceBadge, SeverityBadge, StatePanel } from "../components/Badges";
import type { Alert, AlertSeverity, DashboardSummary, ScenarioInfo } from "../types/skytrace";
import {
  formatSampleInline,
  formatWallClockHHMM,
} from "../utils/telemetry";

const CANONICAL_SCENARIO_NAMES = new Set([
  "01_night_loiter",
  "02_f150_repeat_entry",
  "03_normal_day",
]);

const SEVERITY_BAR_STYLES: Record<AlertSeverity, string> = {
  critical: "bg-rose-400",
  high: "bg-orange-400",
  medium: "bg-amber-400",
  low: "bg-sky-400",
};

function formatScenarioLabel(sc: ScenarioInfo, duplicateTitles: Set<string>): string {
  const cleanTitle = sc.title.trim();
  const disambiguator = duplicateTitles.has(cleanTitle) ? ` [${sc.scenario_name}]` : "";
  return `${cleanTitle}${disambiguator} (${sc.frame_count}f)`;
}

export function DashboardPage() {
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedScenario, setSelectedScenario] = useState("");
  const [runningScenario, setRunningScenario] = useState(false);
  const [runFeedback, setRunFeedback] = useState<string | null>(null);

  const loadSummary = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiClient.getDashboardSummary();
      setSummary(data);
      setSelectedScenario((prev) => {
        if (prev && data.available_scenarios.some((s) => s.scenario_name === prev)) {
          return prev;
        }
        const canonicalFirst = data.available_scenarios.find(
          (s) => s.group === "canonical" || CANONICAL_SCENARIO_NAMES.has(s.scenario_name)
        );
        return canonicalFirst?.scenario_name ?? data.available_scenarios[0]?.scenario_name ?? "";
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard summary");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSummary();
  }, [loadSummary]);

  async function handleRunScenario() {
    if (!selectedScenario) return;
    setRunningScenario(true);
    setRunFeedback(null);
    setError(null);
    try {
      const res = await apiClient.runScenario(selectedScenario);
      setRunFeedback(
        `Executed '${res.scenario_name}' as ${res.run.run_id}: ${res.frames_count} frames, ${res.observations_count} observations, ${res.events_count} events, ${res.alerts_created_count} alert(s) created${
          res.suppressed_alerts_count > 0
            ? ` (${res.suppressed_alerts_count} replay duplicate suppressed)`
            : ""
        }.`
      );
      await loadSummary();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Scenario execution failed");
    } finally {
      setRunningScenario(false);
    }
  }

  if (loading && !summary) {
    return (
      <StatePanel
        tone="loading"
        title="Loading Security Operations Overview"
        message="Fetching live patrol, frame, observation, event, and alert aggregates from SQLite..."
      />
    );
  }

  if (error && !summary) {
    return (
      <StatePanel
        tone="error"
        title="Unable to Reach SKYTRACE Backend"
        message={error}
        action={
          <button
            type="button"
            onClick={() => void loadSummary()}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            Retry Connection
          </button>
        }
      />
    );
  }

  if (!summary) return null;

  const stats = [
    { label: "Total Patrols", value: summary.total_patrols },
    { label: "Indexed Frames", value: summary.total_frames },
    { label: "Observations", value: summary.total_observations },
    { label: "Correlated Events", value: summary.total_events },
    { label: "Security Alerts", value: summary.total_alerts },
  ];

  const severities: AlertSeverity[] = ["critical", "high", "medium", "low"];
  const maxSev = Math.max(1, ...severities.map((s) => summary.severity_breakdown[s] ?? 0));
  const highCount = summary.severity_breakdown.high ?? 0;
  const mediumCount = summary.severity_breakdown.medium ?? 0;

  const canonicalScenarios = summary.available_scenarios.filter(
    (sc) => sc.group === "canonical" || CANONICAL_SCENARIO_NAMES.has(sc.scenario_name)
  );
  const evaluationScenarios = summary.available_scenarios.filter(
    (sc) => sc.group !== "canonical" && !CANONICAL_SCENARIO_NAMES.has(sc.scenario_name)
  );
  const titleCounts = new Map<string, number>();
  for (const sc of summary.available_scenarios) {
    const t = sc.title.trim();
    titleCounts.set(t, (titleCounts.get(t) ?? 0) + 1);
  }
  const duplicateTitles = new Set(
    [...titleCounts.entries()].filter(([, cnt]) => cnt > 1).map(([t]) => t)
  );

  const highAlerts = summary.recent_alerts.filter(
    (a) => a.severity === "critical" || a.severity === "high"
  );
  const mediumAlerts = summary.recent_alerts.filter(
    (a) => a.severity === "medium" || a.severity === "low"
  );

  function renderAlertRow(alert: Alert) {
    const incident = summary?.alert_incident_times?.[alert.alert_id];
    const incidentClock =
      formatWallClockHHMM(incident?.end_utc ?? incident?.start_utc) ?? "Clock: missing";
    const zoneName =
      incident?.zone_label ??
      (typeof alert.rule_trace.zone_label === "string" ? alert.rule_trace.zone_label : null);
    return (
      <div
        key={alert.alert_id}
        className="flex flex-wrap items-center justify-between gap-3 py-3"
      >
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <SeverityBadge severity={alert.severity} />
            <span className="font-mono text-xs font-semibold text-slate-100">
              {alert.rule_id}
            </span>
            {zoneName ? <ProvenanceBadge label={zoneName} /> : null}
            <span className="font-mono text-xs text-cyan-300">
              {incidentClock}
              {alert.rule_trace.trigger_timestamp_sec !== undefined
                ? ` (+${Number(alert.rule_trace.trigger_timestamp_sec).toFixed(1)}s)`
                : ""}
            </span>
            <span className="font-mono text-[11px] text-slate-400">{alert.run_id}</span>
          </div>
          <p className="text-xs leading-relaxed text-slate-300">
            {String(alert.rule_trace.explanation ?? "")}
          </p>
        </div>
        <div className="flex shrink-0 items-center gap-2 text-xs">
          {alert.suppressed_count > 0 ? (
            <span className="text-slate-400">+{alert.suppressed_count} suppressed</span>
          ) : null}
          <Link
            to={`/events/${encodeURIComponent(alert.event_id)}`}
            className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-cyan-300 hover:border-cyan-500/50 hover:bg-slate-800"
          >
            Investigate →
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">
            Security Operations Overview
          </h1>
          <p className="text-sm text-slate-400">
            Live database metrics across ingested drone patrols and security incidents.
          </p>
        </div>

        <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
          {summary.available_scenarios.length > 0 ? (
            <>
              <select
                aria-label="Simulated Scenario"
                value={selectedScenario}
                onChange={(e) => setSelectedScenario(e.target.value)}
                className="max-w-full flex-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm text-slate-100 focus:border-cyan-500 focus:outline-none sm:max-w-sm"
              >
                {canonicalScenarios.length > 0 ? (
                  <optgroup label="Canonical Scenarios">
                    {canonicalScenarios.map((sc) => (
                      <option key={sc.scenario_name} value={sc.scenario_name}>
                        {formatScenarioLabel(sc, duplicateTitles)}
                      </option>
                    ))}
                  </optgroup>
                ) : null}
                {evaluationScenarios.length > 0 ? (
                  <optgroup label="Edge Cases / Evaluation">
                    {evaluationScenarios.map((sc) => (
                      <option key={sc.scenario_name} value={sc.scenario_name}>
                        {formatScenarioLabel(sc, duplicateTitles)}
                      </option>
                    ))}
                  </optgroup>
                ) : null}
              </select>
              <button
                type="button"
                disabled={runningScenario || !selectedScenario}
                onClick={() => void handleRunScenario()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3 py-1.5 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                {runningScenario ? "Running..." : "Run Scenario"}
              </button>
            </>
          ) : null}
          <button
            type="button"
            disabled={loading}
            onClick={() => void loadSummary()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm text-slate-200 hover:bg-slate-800 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            {loading ? "Refreshing..." : "Refresh"}
          </button>
        </div>
      </div>

      {error ? (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-rose-500/40 bg-rose-950/30 px-4 py-2.5 text-sm text-rose-200">
          <span>{error}</span>
          <button
            type="button"
            onClick={() => void loadSummary()}
            className="rounded border border-rose-500/40 px-2.5 py-1 text-xs font-medium hover:bg-rose-900/40"
          >
            Retry
          </button>
        </div>
      ) : null}
      {runFeedback ? (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/30 px-4 py-2.5 text-sm text-emerald-200">
          {runFeedback}
        </div>
      ) : null}

      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
        {stats.map((st) => (
          <div
            key={st.label}
            className="rounded-xl border border-slate-800 bg-slate-900/70 p-4"
          >
            <div className="text-xs font-medium uppercase tracking-wider text-slate-400">
              {st.label}
            </div>
            <div className="mt-2 text-2xl font-bold tabular-nums text-slate-100">
              {st.value}
            </div>
          </div>
        ))}
      </div>

      {(() => {
        const latestRun = summary.recent_patrols[0];
        const latestTelemetry = latestRun
          ? summary.patrol_latest_telemetry?.[latestRun.run_id]
          : undefined;
        const telemetryQuality = latestRun
          ? summary.patrol_latest_telemetry_quality?.[latestRun.run_id] ?? "Unknown"
          : "Unknown";
        const telemetryOrigin =
          latestTelemetry?.data_origin ?? latestRun?.telemetry_origin ?? "none";
        const sourceLabel =
          telemetryOrigin === "simulated_telemetry"
            ? "SIMULATED TELEMETRY"
            : telemetryOrigin === "ingested_log"
              ? "INGESTED TELEMETRY"
              : "TELEMETRY SOURCE UNAVAILABLE";
        const gps =
          latestTelemetry?.lat != null && latestTelemetry.lon != null
            ? `${latestTelemetry.lat.toFixed(5)}, ${latestTelemetry.lon.toFixed(5)}`
            : "Unavailable";

        return (
          <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
                  Drone Operations Health
                </h2>
                {latestRun ? (
                  <p className="mt-1 font-mono text-[11px] text-slate-500">
                    Latest patrol: {latestRun.run_id}
                  </p>
                ) : null}
              </div>
              <span
                className={`rounded border px-2 py-0.5 text-[10px] font-semibold tracking-wider ${
                  telemetryOrigin === "simulated_telemetry"
                    ? "border-amber-500/40 bg-amber-500/10 text-amber-200"
                    : "border-slate-700 bg-slate-800 text-slate-300"
                }`}
              >
                {sourceLabel}
              </span>
            </div>

            <div className="mt-3 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4 lg:grid-cols-7">
              <div>
                <p className="text-slate-500">Battery</p>
                <p className="mt-1 font-mono text-slate-200">
                  {latestTelemetry?.battery_pct != null
                    ? `${latestTelemetry.battery_pct.toFixed(1)}%`
                    : "Unavailable"}
                </p>
              </div>
              <div>
                <p className="text-slate-500">GPS coordinates</p>
                <p className="mt-1 font-mono text-slate-200">{gps}</p>
              </div>
              <div>
                <p className="text-slate-500">Altitude</p>
                <p className="mt-1 font-mono text-slate-200">
                  {latestTelemetry?.alt_m != null
                    ? `${latestTelemetry.alt_m.toFixed(1)} m`
                    : "Unavailable"}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Speed</p>
                <p className="mt-1 font-mono text-slate-200">
                  {latestTelemetry?.speed_mps != null
                    ? `${latestTelemetry.speed_mps.toFixed(1)} m/s`
                    : "Unavailable"}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Heading</p>
                <p className="mt-1 font-mono text-slate-200">
                  {latestTelemetry?.heading_deg != null
                    ? `${latestTelemetry.heading_deg.toFixed(0)}°`
                    : "Unavailable"}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Telemetry quality</p>
                <p className="mt-1 font-mono capitalize text-slate-200">
                  {telemetryQuality}
                </p>
              </div>
              <div>
                <p className="text-slate-500">Telemetry timestamp</p>
                <p className="mt-1 font-mono text-slate-200">
                  {latestTelemetry
                    ? `T+${latestTelemetry.timestamp_sec.toFixed(1)}s`
                    : "Unavailable"}
                </p>
                <p className="text-[10px] text-slate-500">Patrol-relative</p>
              </div>
            </div>
            <p className="mt-3 text-[11px] text-slate-500">
              Recorded telemetry only; this is not a live drone or connection status.
            </p>
          </section>
        );
      })()}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
            Alert Severity Breakdown
          </h2>

          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-lg border border-orange-500/35 bg-orange-950/20 p-3">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-orange-300">
                HIGH Alerts
              </div>
              <div className="mt-1 text-2xl font-bold tabular-nums text-orange-200">
                {highCount}
              </div>
            </div>
            <div className="rounded-lg border border-amber-500/35 bg-amber-950/20 p-3">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-300">
                MEDIUM Alerts
              </div>
              <div className="mt-1 text-2xl font-bold tabular-nums text-amber-200">
                {mediumCount}
              </div>
            </div>
          </div>

          <div className="space-y-3">
            {severities.map((sev) => {
              const count = summary.severity_breakdown[sev] ?? 0;
              const pct = Math.round((count / maxSev) * 100);
              return (
                <div key={sev} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <SeverityBadge severity={sev} />
                    <span className="font-mono text-slate-300">{count}</span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full transition-all ${SEVERITY_BAR_STYLES[sev]}`}
                      style={{ width: `${count > 0 ? Math.max(6, pct) : 0}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
          <div className="border-t border-slate-800 pt-3 flex items-center justify-between text-xs text-slate-400">
            <span>Suppressed Duplicates Total</span>
            <span className="font-mono text-slate-200">{summary.total_suppressed_alerts}</span>
          </div>
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-2 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
              Recent Security Incidents
            </h2>
            <Link to="/investigate" className="text-xs font-medium text-cyan-400 hover:text-cyan-300">
              Open Investigation →
            </Link>
          </div>

          {summary.recent_alerts.length === 0 ? (
            <StatePanel
              title="No Security Alerts Recorded"
              message="Zero alerts have triggered in the active database. Run a scenario above or inspect patrol observations."
            />
          ) : (
            <div className="space-y-4">
              {highAlerts.length > 0 ? (
                <div className="rounded-lg border border-orange-500/35 bg-orange-950/15 px-4 pt-3 pb-1">
                  <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-orange-300">
                    <ShieldAlert className="h-3.5 w-3.5" />
                    HIGH-Severity Incidents ({highAlerts.length})
                  </div>
                  <div className="mt-1 divide-y divide-orange-500/20">
                    {highAlerts.map(renderAlertRow)}
                  </div>
                </div>
              ) : null}

              {mediumAlerts.length > 0 ? (
                <div className="rounded-lg border border-amber-500/30 bg-amber-950/10 px-4 pt-3 pb-1">
                  <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-amber-300">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    MEDIUM / Advisory Incidents ({mediumAlerts.length})
                  </div>
                  <div className="mt-1 divide-y divide-amber-500/15">
                    {mediumAlerts.map(renderAlertRow)}
                  </div>
                </div>
              ) : null}
            </div>
          )}
        </section>
      </div>

      <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
            Recent Patrol Activity
          </h2>
          <Link to="/patrols" className="text-xs font-medium text-cyan-400 hover:text-cyan-300">
            Browse All Patrols →
          </Link>
        </div>
        {summary.recent_patrols.length === 0 ? (
          <div className="mt-3">
            <StatePanel
              title="No Patrol Runs Stored"
              message="Run a scenario above to populate the clean SQLite patrol memory."
            />
          </div>
        ) : (
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-800 text-xs uppercase text-slate-400">
                  <th className="py-2 pr-4">Patrol Run</th>
                  <th className="py-2 pr-4">Activity</th>
                  <th className="py-2 pr-4">Provenance</th>
                  <th className="py-2 pr-4">Telemetry Snapshot</th>
                  <th className="py-2 pr-4">Patrol Clock</th>
                  <th className="py-2">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {summary.recent_patrols.map((run) => {
                  const latestTel = summary.patrol_latest_telemetry?.[run.run_id];
                  const telSummary = latestTel ? formatSampleInline(latestTel) : null;
                  const brief = summary.patrol_summaries_brief?.[run.run_id];
                  const patrolClock = formatWallClockHHMM(brief?.first_wall_ts_utc);
                  return (
                    <tr key={run.run_id} className="align-top">
                      <td className="py-2.5 pr-4">
                        <div className="font-mono text-xs font-semibold text-slate-200">
                          {run.run_id}
                        </div>
                        <div className="text-[11px] text-slate-400">status: {run.status}</div>
                      </td>
                      <td className="py-2.5 pr-4 text-xs text-slate-300">
                        {brief ? (
                          <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                            <span>{brief.frames_count}f</span>
                            <span>· {brief.events_count} ev</span>
                            {brief.high_alerts > 0 ? (
                              <span className="rounded border border-orange-500/40 bg-orange-500/15 px-1.5 py-0.5 text-orange-300">
                                {brief.high_alerts} HIGH
                              </span>
                            ) : null}
                            {brief.medium_alerts > 0 ? (
                              <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 text-amber-300">
                                {brief.medium_alerts} MED
                              </span>
                            ) : null}
                            {brief.alerts_count === 0 ? (
                              <span className="text-slate-500">0 alerts</span>
                            ) : null}
                          </div>
                        ) : (
                          <span className="text-slate-500">—</span>
                        )}
                      </td>
                      <td className="py-2.5 pr-4">
                        <div className="flex flex-wrap gap-1.5">
                          <ProvenanceBadge label={run.video_origin} />
                          <ProvenanceBadge label={`tel:${run.telemetry_origin}`} />
                        </div>
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-[11px] text-slate-300">
                        {telSummary ?? (
                          <span className="text-slate-500">Telemetry missing</span>
                        )}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-xs text-slate-300">
                        {patrolClock ?? <span className="text-slate-500">Clock: missing</span>}
                      </td>
                      <td className="py-2.5">
                        <Link
                          to={`/patrols/${encodeURIComponent(run.run_id)}`}
                          className="text-xs font-medium text-cyan-400 hover:text-cyan-300"
                        >
                          Explore →
                        </Link>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
