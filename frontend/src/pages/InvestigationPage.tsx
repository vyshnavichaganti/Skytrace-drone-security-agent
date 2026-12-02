import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { apiClient, API_BASE_URL } from "../api/client";
import {
  ProvenanceBadge,
  QualityBadge,
  ReviewBadge,
  SeverityBadge,
  StatePanel,
} from "../components/Badges";
import type {
  EntityHistoryResponse,
  EventDetailResponse,
  AlertIncidentStatus,
  AlertIncidentWorkflow,
  PatrolFrameItem,
  PatrolRun,
  ReviewStatus,
  SecurityEvent,
} from "../types/skytrace";
import {
  formatTelemetryMetrics,
  formatWallClockHHMM,
  telemetryBadgeTone,
} from "../utils/telemetry";

export function InvestigationPage() {
  const { eventId } = useParams<{ eventId?: string }>();
  const navigate = useNavigate();

  const [patrols, setPatrols] = useState<PatrolRun[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [events, setEvents] = useState<SecurityEvent[]>([]);
  const [patrolDetail, setPatrolDetail] = useState<import("../types/skytrace").PatrolDetailResponse | null>(null);
  const [patrolFrames, setPatrolFrames] = useState<PatrolFrameItem[]>([]);
  const [selectedEventId, setSelectedEventId] = useState<string>(eventId ?? "");
  const [detail, setDetail] = useState<EventDetailResponse | null>(null);
  const [entityHistory, setEntityHistory] = useState<EntityHistoryResponse | null>(null);

  const [reviewer, setReviewer] = useState("analyst_operator");
  const [newStatus, setNewStatus] = useState<ReviewStatus>("confirmed");
  const [reviewNotes, setReviewNotes] = useState("");
  const [submittingReview, setSubmittingReview] = useState(false);
  const [reviewFeedback, setReviewFeedback] = useState<string | null>(null);
  const [incidentNotes, setIncidentNotes] = useState<Record<string, string>>({});
  const [incidentSaving, setIncidentSaving] = useState<Record<string, boolean>>({});
  const [incidentFeedback, setIncidentFeedback] = useState<
    Record<string, { tone: "success" | "error"; message: string }>
  >({});
  const incidentRequests = useRef(new Set<string>());
  const [entityLoading, setEntityLoading] = useState(false);
  const [failedImages, setFailedImages] = useState<Record<string, boolean>>({});
  const [reloadSeq, setReloadSeq] = useState(0);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    apiClient
      .listPatrols()
      .then((list) => {
        if (!active) return;
        setPatrols(list);
        if (list.length > 0 && !selectedRunId) {
          setSelectedRunId(list[0].run_id);
        }
        if (list.length === 0 && !eventId) setLoading(false);
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load patrols");
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, [eventId]);

  useEffect(() => {
    if (!selectedRunId) return;
    let active = true;
    Promise.all([
      apiClient.getPatrolEvents(selectedRunId),
      apiClient.getPatrolDetail(selectedRunId),
      apiClient.getPatrolFrames(selectedRunId),
    ])
      .then(([evs, pDet, frs]) => {
        if (!active) return;
        setEvents(evs);
        setPatrolDetail(pDet);
        setPatrolFrames(frs);
        if (!eventId && evs.length > 0) {
          setSelectedEventId(evs[0].event_id);
        } else if (!eventId && evs.length === 0) {
          setSelectedEventId("");
          setDetail(null);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load events");
      });
    return () => {
      active = false;
    };
  }, [selectedRunId, eventId, reloadSeq]);

  useEffect(() => {
    if (eventId) setSelectedEventId(eventId);
  }, [eventId]);

  useEffect(() => {
    if (!selectedEventId) return;
    let active = true;
    setLoading(true);
    setError(null);
    setEntityHistory(null);
    setReviewFeedback(null);
    setFailedImages({});

    apiClient
      .getEventDetail(selectedEventId)
      .then((res) => {
        if (!active) return;
        setDetail(res);
        setSelectedRunId(res.event.run_id);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load event detail");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [selectedEventId, reloadSeq]);

  async function handleInspectEntity(entityId: string) {
    setEntityLoading(true);
    setError(null);
    try {
      const hist = await apiClient.getEntityHistory(entityId);
      setEntityHistory(hist);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load entity history");
    } finally {
      setEntityLoading(false);
    }
  }

  async function handleReviewSubmit(e: FormEvent) {
    e.preventDefault();
    if (!detail || !reviewer.trim()) return;
    setSubmittingReview(true);
    setReviewFeedback(null);
    setError(null);
    try {
      const rev = await apiClient.submitEventReview(detail.event.event_id, {
        new_status: newStatus,
        reviewer: reviewer.trim(),
        notes: reviewNotes.trim(),
      });
      setReviewNotes("");
      const refreshed = await apiClient.getEventDetail(detail.event.event_id);
      setDetail(refreshed);
      setReviewFeedback(`Saved decision '${rev.new_status}' by ${rev.reviewer}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit review");
    } finally {
      setSubmittingReview(false);
    }
  }

  async function handleAlertIncidentTransition(
    alertId: string,
    newStatus: AlertIncidentStatus
  ) {
    if (incidentRequests.current.has(alertId)) return;
    incidentRequests.current.add(alertId);
    setIncidentSaving((current) => ({ ...current, [alertId]: true }));
    setIncidentFeedback((current) => {
      const next = { ...current };
      delete next[alertId];
      return next;
    });

    try {
      const workflow = await apiClient.transitionAlertIncident(alertId, {
        new_status: newStatus,
        investigation_note:
          newStatus === "INVESTIGATING" ? (incidentNotes[alertId] ?? "").trim() : "",
      });
      setDetail((current) =>
        current
          ? {
              ...current,
              alert_incident_workflows: {
                ...current.alert_incident_workflows,
                [alertId]: workflow,
              },
            }
          : current
      );
      setIncidentNotes((current) => ({ ...current, [alertId]: "" }));
      setIncidentFeedback((current) => ({
        ...current,
        [alertId]: {
          tone: "success",
          message: `Operator status saved as ${workflow.status}.`,
        },
      }));
    } catch (err) {
      setIncidentFeedback((current) => ({
        ...current,
        [alertId]: {
          tone: "error",
          message:
            err instanceof Error ? err.message : "Failed to update operator alert status.",
        },
      }));
    } finally {
      incidentRequests.current.delete(alertId);
      setIncidentSaving((current) => ({ ...current, [alertId]: false }));
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">
            Event &amp; Alert Investigation
          </h1>
          <p className="text-sm text-slate-400">
            Inspect correlated Event DNA, deterministic rule traces, unverified entity matches, and human review history.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {patrols.length > 0 ? (
            <select
              aria-label="Filter Patrol"
              value={selectedRunId}
              onChange={(e) => {
                setSelectedRunId(e.target.value);
                navigate("/investigate");
              }}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm font-mono text-slate-100"
            >
              {patrols.map((p) => (
                <option key={p.run_id} value={p.run_id}>
                  {p.run_id}
                </option>
              ))}
            </select>
          ) : null}

          {events.length > 0 ? (
            <select
              aria-label="Select Event"
              value={selectedEventId}
              onChange={(e) => {
                setSelectedEventId(e.target.value);
                navigate(`/events/${encodeURIComponent(e.target.value)}`);
              }}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm font-mono text-slate-100"
            >
              {events.map((ev) => (
                <option key={ev.event_id} value={ev.event_id}>
                  {ev.event_id} ({ev.primary_class} · {ev.zone_id})
                </option>
              ))}
            </select>
          ) : null}
        </div>
      </div>

      {error ? (
        <StatePanel
          tone="error"
          title="Investigation Error"
          message={error}
          action={
            <button
              type="button"
              onClick={() => setReloadSeq((s) => s + 1)}
              className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              Retry
            </button>
          }
        />
      ) : null}
      {loading ? (
        <StatePanel tone="loading" title="Loading Event DNA" message="Fetching event provenance and linked alerts..." />
      ) : null}

      {!loading && !detail && !error ? (
        <StatePanel
          title="No Events Available"
          message="No correlated security events exist for this patrol yet. Run a scenario on the Overview page first."
        />
      ) : null}

      {detail && !loading ? (
        <div className="space-y-6">
          <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-base font-bold text-cyan-300">
                    {detail.event.event_id}
                  </span>
                  <ProvenanceBadge label={detail.event.dna.event_type} />
                  <QualityBadge quality={detail.event.evidence_quality} />
                  <ReviewBadge status={detail.event.review_status} />
                </div>
                <p className="text-sm text-slate-200">{detail.event.summary_text}</p>
              </div>
              <div className="text-left text-xs text-slate-400 lg:text-right">
                <div>
                  Patrol:{" "}
                  <Link
                    to={`/patrols/${encodeURIComponent(detail.event.run_id)}`}
                    className="font-mono text-cyan-300 hover:underline"
                  >
                    {detail.event.run_id}
                  </Link>
                </div>
                <div>
                  {(() => {
                    const startClock = formatWallClockHHMM(detail.event.dna.temporal.start_utc);
                    const endClock = formatWallClockHHMM(detail.event.dna.temporal.end_utc);
                    const clockLabel =
                      startClock && endClock
                        ? startClock === endClock
                          ? startClock
                          : `${startClock}–${endClock}`
                        : "Clock: missing";
                    return (
                      <span>
                        Window: <strong className="font-mono text-slate-200">{clockLabel}</strong>{" "}
                        <span className="font-mono text-[11px] text-slate-500">
                          (+{detail.event.start_ts_sec.toFixed(1)}s .. +{detail.event.end_ts_sec.toFixed(1)}s, {detail.event.duration_sec.toFixed(1)}s)
                        </span>
                      </span>
                    );
                  })()}
                </div>
                <div>
                  Zone: {detail.event.dna.zone.zone_label} ({detail.event.dna.zone.restriction_level})
                </div>
                {(() => {
                  const dnaTel = formatTelemetryMetrics(
                    detail.event.dna.telemetry,
                    detail.event.dna.telemetry.telemetry_quality
                  );
                  return (
                    <div className="mt-1 flex flex-wrap items-center justify-start gap-1.5 font-mono text-[11px] lg:justify-end">
                      <span
                        className={`rounded border px-1.5 py-0.5 ${telemetryBadgeTone(
                          dnaTel.quality
                        )}`}
                      >
                        tel:{dnaTel.quality}
                      </span>
                      <span className={dnaTel.hasAnyNumeric ? "text-cyan-300/90" : "text-slate-500"}>
                        Lat/Lon: {dnaTel.coords} · Alt: {dnaTel.altitude} · Batt: {dnaTel.battery} · Hdg: {dnaTel.heading}
                      </span>
                    </div>
                  );
                })()}
              </div>
            </div>
          </section>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
                Deterministic Alerts &amp; Rule Trace ({detail.alerts.length}
                {patrolDetail ? ` of ${patrolDetail.alerts_count} patrol alert(s)` : ""})
              </h2>
              {patrolDetail ? (
                <div className="text-xs text-slate-400">
                  Patrol totals: {patrolDetail.alerts_count} alert(s) ·{" "}
                  {patrolDetail.suppressed_alerts_count} suppressed duplicate(s)
                </div>
              ) : null}
              {detail.alerts.length === 0 ? (
                <p className="text-sm text-slate-400">
                  No deterministic security rules triggered for this event. {detail.event.dna.rule_evaluation.reason}
                </p>
              ) : (
                <div className="space-y-3">
                  {detail.alerts.map((al) => {
                    const incidentClock =
                      formatWallClockHHMM(detail.event.dna.temporal.end_utc ?? detail.event.dna.temporal.start_utc) ??
                      "Clock: missing";
                    const frameIds = Array.isArray(al.rule_trace.frame_ids)
                      ? (al.rule_trace.frame_ids as string[])
                      : detail.event.dna.source_frame_ids;
                    const workflow: AlertIncidentWorkflow =
                      detail.alert_incident_workflows[al.alert_id] ?? {
                        alert_id: al.alert_id,
                        status: "ACTIVE",
                        active_at: al.created_at,
                        acknowledged_at: null,
                        investigating_at: null,
                        resolved_at: null,
                        investigation_note: "",
                        updated_at: al.created_at,
                        history: [],
                      };
                    const saving = incidentSaving[al.alert_id] ?? false;
                    const feedback = incidentFeedback[al.alert_id];
                    return (
                    <div
                      key={al.alert_id}
                      className="rounded-lg border border-slate-800 bg-slate-950/60 p-3.5 space-y-2.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <SeverityBadge severity={al.severity} />
                          <span className="font-mono text-xs font-semibold text-slate-100">
                            {al.rule_id}
                          </span>
                          <ProvenanceBadge label={`status:${al.status}`} />
                        </div>
                        <span className="font-mono text-xs text-cyan-300">
                          {incidentClock}
                          {al.rule_trace.trigger_timestamp_sec !== undefined
                            ? ` (+${Number(al.rule_trace.trigger_timestamp_sec).toFixed(1)}s)`
                            : ""}
                        </span>
                      </div>
                      <p className="text-xs leading-relaxed text-slate-200">
                        {String(al.rule_trace.explanation ?? detail.event.dna.rule_evaluation.reason ?? "")}
                      </p>
                      <div className="space-y-2 rounded border border-cyan-500/20 bg-cyan-950/10 p-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2 text-xs">
                            <span className="text-slate-400">Operator status</span>
                            <ProvenanceBadge label={workflow.status} />
                          </div>
                          {workflow.status === "ACTIVE" ? (
                            <button
                              type="button"
                              disabled={saving}
                              onClick={() =>
                                void handleAlertIncidentTransition(
                                  al.alert_id,
                                  "ACKNOWLEDGED"
                                )
                              }
                              className="rounded border border-cyan-500/40 px-2.5 py-1 text-xs font-medium text-cyan-200 hover:bg-cyan-500/10 disabled:cursor-not-allowed disabled:opacity-50"
                            >
                              {saving ? "Saving..." : "Acknowledge"}
                            </button>
                          ) : null}
                          {workflow.status === "ACKNOWLEDGED" ? (
                            <div className="flex w-full flex-col gap-2 sm:w-auto sm:min-w-64 sm:flex-row">
                              <textarea
                                aria-label={`Investigation note for ${al.alert_id}`}
                                value={incidentNotes[al.alert_id] ?? ""}
                                onChange={(event) =>
                                  setIncidentNotes((current) => ({
                                    ...current,
                                    [al.alert_id]: event.target.value,
                                  }))
                                }
                                maxLength={2000}
                                placeholder="Optional investigation note"
                                rows={2}
                                className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
                              />
                              <button
                                type="button"
                                disabled={saving}
                                onClick={() =>
                                  void handleAlertIncidentTransition(
                                    al.alert_id,
                                    "INVESTIGATING"
                                  )
                                }
                                className="self-start rounded border border-amber-500/40 px-2.5 py-1 text-xs font-medium text-amber-200 hover:bg-amber-500/10 disabled:cursor-not-allowed disabled:opacity-50"
                              >
                                {saving ? "Saving..." : "Start investigation"}
                              </button>
                            </div>
                          ) : null}
                          {workflow.status === "INVESTIGATING" ? (
                            <button
                              type="button"
                              disabled={saving}
                              onClick={() =>
                                void handleAlertIncidentTransition(al.alert_id, "RESOLVED")
                              }
                              className="rounded border border-emerald-500/40 px-2.5 py-1 text-xs font-medium text-emerald-200 hover:bg-emerald-500/10 disabled:cursor-not-allowed disabled:opacity-50"
                            >
                              {saving ? "Saving..." : "Resolve"}
                            </button>
                          ) : null}
                        </div>
                        <div className="space-y-1 text-[11px] text-slate-400">
                          <p>Active: {new Date(workflow.active_at).toLocaleString()}</p>
                          {workflow.history.map((entry, index) => (
                            <div
                              key={`${entry.changed_at}-${index}`}
                              className="flex flex-wrap items-baseline gap-x-1.5"
                            >
                              <span>
                                {entry.previous_status} → {entry.new_status} ·{" "}
                                {new Date(entry.changed_at).toLocaleString()}
                              </span>
                              {entry.note ? (
                                <span className="text-slate-300">Note: {entry.note}</span>
                              ) : null}
                            </div>
                          ))}
                        </div>
                        {feedback ? (
                          <p
                            role={feedback.tone === "error" ? "alert" : "status"}
                            className={`text-xs ${
                              feedback.tone === "error"
                                ? "text-rose-300"
                                : "text-emerald-300"
                            }`}
                          >
                            {feedback.message}
                          </p>
                        ) : null}
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                        <span className="text-slate-400">Supporting Frames:</span>
                        {frameIds.length === 0 ? (
                          <span className="text-slate-500">none</span>
                        ) : (
                          frameIds.map((fid) => (
                            <Link
                              key={fid}
                              to={`/patrols/${encodeURIComponent(detail.event.run_id)}`}
                              className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-cyan-300 hover:bg-cyan-500/20"
                            >
                              {fid}
                            </Link>
                          ))
                        )}
                        {al.suppressed_count > 0 ? (
                          <span className="ml-auto text-slate-400">
                            suppressed duplicates: {al.suppressed_count}
                          </span>
                        ) : null}
                      </div>
                    </div>
                    );
                  })}
                </div>
              )}

              {(detail.recommended_actions?.length ?? 0) > 0 ? (
                <div className="border-t border-slate-800 pt-4 space-y-2.5">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                    Recommended Operator Action
                  </h3>
                  {detail.recommended_actions?.map((rec, rIdx) => (
                    <div
                      key={rIdx}
                      className="rounded-lg border border-cyan-500/30 bg-cyan-950/15 p-3 text-xs space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-slate-100">{rec.action}</span>
                        {rec.requires_human_authorization ? (
                          <span className="rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-300">
                            Human Authorization Required
                          </span>
                        ) : null}
                      </div>
                      <p className="text-slate-300">{rec.rationale}</p>
                      {rec.uncertainty_caveat ? (
                        <p className="text-[11px] text-amber-300/90">
                          Caveat: {rec.uncertainty_caveat}
                        </p>
                      ) : null}
                      <div className="flex flex-wrap gap-1 pt-0.5">
                        {rec.supporting_ids.map((sid) => (
                          <ProvenanceBadge key={sid} label={sid} />
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              ) : null}

              <div className="border-t border-slate-800 pt-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Uncertainty &amp; Degradation Flags
                </h3>
                {detail.event.degradation_flags.length === 0 ? (
                  <p className="mt-1 text-xs text-slate-400">None recorded.</p>
                ) : (
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {detail.event.degradation_flags.map((flag) => (
                      <span
                        key={flag}
                        className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-xs text-amber-300"
                      >
                        {flag}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </section>

            <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
                Entity References &amp; Candidate Matches
              </h2>
              {detail.entities.length === 0 && detail.event.dna.candidate_matches.length === 0 ? (
                <p className="text-sm text-slate-400">No entity references attached.</p>
              ) : (
                <div className="space-y-3">
                  {detail.entities.map((ent) => {
                    const isPerson = ent.object_label.toLowerCase() === "person";
                    return (
                    <div
                      key={ent.entity_id}
                      className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-mono text-xs font-semibold text-cyan-300">
                          {ent.entity_id} ({ent.object_label})
                        </span>
                        <span className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-300">
                          {isPerson
                            ? `SINGLE-PATROL ONLY · UNVERIFIED (${ent.identity_status})`
                            : `UNVERIFIED VEHICLE CANDIDATE (${ent.identity_status})`}
                        </span>
                      </div>
                      <div className="text-xs text-slate-400">
                        {isPerson
                          ? `Single-patrol timeline in [${ent.patrol_ids.join(", ")}] · cross-patrol person matching disabled`
                          : `Candidate visits: ${ent.visit_count} across patrols [${ent.patrol_ids.join(", ")}] (identity unverified)`}
                      </div>
                      <button
                        type="button"
                        disabled={entityLoading}
                        onClick={() => void handleInspectEntity(ent.entity_id)}
                        className="text-xs font-medium text-cyan-400 hover:text-cyan-300 disabled:opacity-50"
                      >
                        {entityLoading
                          ? "Loading history..."
                          : isPerson
                          ? "Inspect Single-Patrol Timeline →"
                          : "Inspect Candidate Vehicle Appearances →"}
                      </button>
                    </div>
                    );
                  })}

                  {detail.event.dna.candidate_matches.map((cm) => (
                    <div
                      key={cm.candidate_entity_id}
                      className="rounded-lg border border-amber-500/30 bg-amber-950/15 p-3 text-xs space-y-1"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-mono font-semibold text-amber-200">
                          Candidate: {cm.candidate_entity_id}
                        </span>
                        <span className="text-amber-300">
                          score={cm.identity_confidence.toFixed(2)} · verified=false
                        </span>
                      </div>
                      <p className="text-slate-300">{cm.explanation}</p>
                      <p className="text-[11px] text-amber-300/90">{cm.disclaimer}</p>
                    </div>
                  ))}
                </div>
              )}

              {entityHistory ? (
                <div className="rounded-lg border border-cyan-500/30 bg-slate-950 p-3.5 text-xs space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-cyan-300">
                      {entityHistory.entity.object_label.toLowerCase() === "person"
                        ? `Single-Patrol Person Timeline: ${entityHistory.entity.entity_id}`
                        : `Unverified Vehicle Candidate History: ${entityHistory.entity.entity_id}`}
                    </span>
                    <button
                      type="button"
                      onClick={() => setEntityHistory(null)}
                      className="text-[11px] text-slate-400 hover:text-slate-200"
                    >
                      Close
                    </button>
                  </div>
                  <p className="text-amber-300">{entityHistory.uncertainty_disclaimer}</p>
                  <ul className="space-y-1 text-slate-300">
                    {entityHistory.appearances.map((app) => (
                      <li key={app.appearance_id} className="font-mono text-[11px]">
                        [{app.run_id}] {app.frame_id} @ t={app.timestamp_sec.toFixed(1)}s ·{" "}
                        {app.match_kind} ({app.identity_confidence.toFixed(2)})
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}
            </section>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-3">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
                Source Observations &amp; Frame Provenance ({detail.observations.length})
              </h2>
              <div className="max-h-80 space-y-2.5 overflow-y-auto pr-1">
                {(() => {
                  const frameLookup = new Map(
                    patrolFrames.map((item) => [item.frame.frame_id, item])
                  );
                  return detail.observations.map((obs) => {
                    const fItem = frameLookup.get(obs.frame_id);
                    const clockHHMM = formatWallClockHHMM(fItem?.frame.wall_ts_utc);
                    const fTel = formatTelemetryMetrics(
                      fItem?.telemetry,
                      fItem?.frame.telemetry_quality ?? "missing"
                    );
                    return (
                      <div
                        key={obs.observation_id}
                        className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs"
                      >
                        <div className="flex flex-wrap justify-between gap-2 font-mono text-slate-300">
                          <span>
                            {obs.frame_id} · {obs.object_label}
                          </span>
                          <span>
                            {clockHHMM ?? "Clock: missing"} (+{obs.timestamp_sec.toFixed(1)}s)
                          </span>
                        </div>
                        <p className="mt-1 text-slate-200">{obs.description}</p>
                        {fItem?.frame_image_url && !failedImages[obs.frame_id] ? (
                          <img
                            src={`${API_BASE_URL}${fItem.frame_image_url}`}
                            alt={`Evidence frame ${obs.frame_id}`}
                            onError={() =>
                              setFailedImages((prev) => ({
                                ...prev,
                                [obs.frame_id]: true,
                              }))
                            }
                            className="mt-2 max-h-36 w-full rounded border border-slate-800 object-contain bg-black"
                          />
                        ) : null}
                        <p
                          className={`mt-1 font-mono text-[11px] ${
                            fTel.hasAnyNumeric ? "text-cyan-300/90" : "text-slate-500"
                          }`}
                        >
                          Lat/Lon: {fTel.coords} · Alt: {fTel.altitude} · Batt: {fTel.battery} · Hdg: {fTel.heading} · tel:{fTel.quality}
                        </p>
                        {obs.uncertainty_notes.length > 0 ? (
                          <p className="mt-1 text-[11px] text-amber-300/90">
                            {obs.uncertainty_notes.join(" · ")}
                          </p>
                        ) : null}
                      </div>
                    );
                  });
                })()}
              </div>
            </section>

            <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
                Human Review Status
              </h2>
              {detail.event.dna.review_status.history.length === 0 ? (
                <p className="text-xs text-slate-400">
                  Status: <strong className="text-slate-200">unreviewed</strong> — no manual review record exists yet.
                </p>
              ) : (
                <div className="space-y-2">
                  {detail.event.dna.review_status.history.map((rev) => (
                    <div
                      key={rev.review_id}
                      className="rounded border border-slate-800 bg-slate-950/60 p-2.5 text-xs"
                    >
                      <div className="flex justify-between">
                        <span className="font-semibold text-slate-200">
                          {rev.previous_status} → {rev.new_status}
                        </span>
                        <span className="text-slate-400">by {rev.reviewer}</span>
                      </div>
                      {rev.notes ? <p className="mt-1 text-slate-300">{rev.notes}</p> : null}
                    </div>
                  ))}
                </div>
              )}

              <form onSubmit={(e) => void handleReviewSubmit(e)} className="space-y-2.5 border-t border-slate-800 pt-3">
                <div className="grid grid-cols-2 gap-2">
                  <select
                    aria-label="Review Decision"
                    value={newStatus}
                    onChange={(e) => setNewStatus(e.target.value as ReviewStatus)}
                    className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
                  >
                    <option value="confirmed">confirmed</option>
                    <option value="false_positive">false_positive</option>
                    <option value="escalated">escalated</option>
                    <option value="needs_context">needs_context</option>
                  </select>
                  <input
                    type="text"
                    required
                    placeholder="Reviewer name"
                    value={reviewer}
                    onChange={(e) => setReviewer(e.target.value)}
                    className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
                  />
                </div>
                <textarea
                  rows={2}
                  placeholder="Optional review rationale..."
                  value={reviewNotes}
                  onChange={(e) => setReviewNotes(e.target.value)}
                  className="w-full rounded border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
                />
                <button
                  type="submit"
                  disabled={submittingReview}
                  className="rounded-lg bg-slate-800 border border-slate-700 px-3 py-1.5 text-xs font-semibold text-slate-100 hover:bg-slate-700 disabled:opacity-50"
                >
                  {submittingReview ? "Saving..." : "Record Review Decision"}
                </button>
                {reviewFeedback ? (
                  <p className="text-xs text-emerald-300">{reviewFeedback}</p>
                ) : null}
              </form>
            </section>
          </div>

          <details className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <summary className="cursor-pointer text-sm font-semibold uppercase tracking-wider text-slate-300">
              Full Event DNA JSON Bundle
            </summary>
            <pre className="mt-3 max-h-96 overflow-auto rounded-lg bg-slate-950 p-4 text-xs text-cyan-200">
              {JSON.stringify(detail.event.dna, null, 2)}
            </pre>
          </details>
        </div>
      ) : null}
    </div>
  );
}
