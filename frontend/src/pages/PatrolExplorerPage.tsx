import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { apiClient, API_BASE_URL } from "../api/client";
import { ProvenanceBadge, StatePanel } from "../components/Badges";
import type {
  PatrolDetailResponse,
  PatrolFrameItem,
  PatrolRun,
  UnifiedObservation,
} from "../types/skytrace";
import {
  formatTelemetryMetrics,
  formatWallClockHHMM,
  telemetryBadgeTone,
} from "../utils/telemetry";

export function PatrolExplorerPage() {
  const { runId } = useParams<{ runId?: string }>();
  const navigate = useNavigate();

  const [patrols, setPatrols] = useState<PatrolRun[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>(runId ?? "");
  const [detail, setDetail] = useState<PatrolDetailResponse | null>(null);
  const [frames, setFrames] = useState<PatrolFrameItem[]>([]);
  const [observations, setObservations] = useState<UnifiedObservation[]>([]);
  const [highlightedFrameId, setHighlightedFrameId] = useState<string | null>(null);
  const [observationFrameScope, setObservationFrameScope] = useState<"all" | "selected">("all");

  const [labelFilter, setLabelFilter] = useState("");
  const [queryFilter, setQueryFilter] = useState("");
  const [startTsFilter, setStartTsFilter] = useState("");
  const [endTsFilter, setEndTsFilter] = useState("");
  const [failedImages, setFailedImages] = useState<Record<string, boolean>>({});
  const [obsLoading, setObsLoading] = useState(false);
  const [obsError, setObsError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadSeq, setReloadSeq] = useState(0);

  useEffect(() => {
    let active = true;
    apiClient
      .listPatrols()
      .then((list) => {
        if (!active) return;
        setPatrols(list);
        if (runId) {
          setSelectedRunId(runId);
        } else if (list.length > 0 && !selectedRunId) {
          setSelectedRunId(list[0].run_id);
        }
        if (list.length === 0) setLoading(false);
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
  }, [runId]);

  useEffect(() => {
    if (!selectedRunId) return;
    let active = true;
    setLoading(true);
    setError(null);
    setFailedImages({});

    Promise.all([
      apiClient.getPatrolDetail(selectedRunId),
      apiClient.getPatrolFrames(selectedRunId),
    ])
      .then(([det, frs]) => {
        if (!active) return;
        setDetail(det);
        setFrames(frs);
        setHighlightedFrameId(frs[0]?.frame.frame_id ?? null);
        setObservationFrameScope("all");
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load patrol detail");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [selectedRunId, reloadSeq]);

  useEffect(() => {
    if (!selectedRunId) return;
    let active = true;
    const startTs = startTsFilter.trim() !== "" ? Number(startTsFilter) : undefined;
    const endTs = endTsFilter.trim() !== "" ? Number(endTsFilter) : undefined;
    if ((startTs !== undefined && Number.isNaN(startTs)) || (endTs !== undefined && Number.isNaN(endTs))) {
      setObsError("Enter numeric start/end elapsed seconds.");
      return;
    }
    if (startTs !== undefined && endTs !== undefined && endTs < startTs) {
      setObsError("Max t(s) must be greater than or equal to Min t(s).");
      return;
    }

    setObsLoading(true);
    setObsError(null);
    apiClient
      .getPatrolObservations(selectedRunId, {
        q: queryFilter.trim() || undefined,
        object_label: labelFilter.trim() || undefined,
        start_ts_sec: startTs,
        end_ts_sec: endTs,
        limit: 1000,
      })
      .then((obs) => {
        if (active) setObservations(obs);
      })
      .catch((err) => {
        if (active) setObsError(err instanceof Error ? err.message : "Observation query failed");
      })
      .finally(() => {
        if (active) setObsLoading(false);
      });

    return () => {
      active = false;
    };
  }, [selectedRunId, queryFilter, labelFilter, startTsFilter, endTsFilter, reloadSeq]);

  function handleSelectRun(nextRunId: string) {
    setSelectedRunId(nextRunId);
    navigate(`/patrols/${encodeURIComponent(nextRunId)}`);
  }

  function jumpToFrame(frameId: string) {
    setHighlightedFrameId(frameId);
    setObservationFrameScope("selected");
    const el = document.getElementById(`frame-card-${frameId}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  if (patrols.length === 0 && !loading && !error) {
    return (
      <StatePanel
        title="No Patrol Runs Stored"
        message="Run a simulated scenario from the Operations Overview page or ingest a drone patrol video to inspect frames and observations."
      />
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Patrol Explorer</h1>
          <p className="text-sm text-slate-400">
            Inspect indexed frames, original frame descriptions, and structured observations.
          </p>
        </div>

        <select
          aria-label="Select Patrol Run"
          value={selectedRunId}
          onChange={(e) => handleSelectRun(e.target.value)}
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm font-mono text-slate-100 focus:border-cyan-500 focus:outline-none"
        >
          {patrols.map((p) => (
            <option key={p.run_id} value={p.run_id}>
              {p.run_id} ({p.video_origin})
            </option>
          ))}
        </select>
      </div>

      {error ? (
        <StatePanel
          tone="error"
          title="Patrol Error"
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
        <StatePanel tone="loading" title="Loading Patrol Data" message="Querying frames and observations..." />
      ) : null}

      {detail && !loading ? (
        <>
          <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-cyan-300">
                  {detail.run.run_id}
                </span>
                <ProvenanceBadge
                  label={
                    detail.run.video_origin === "observed_video"
                      ? "RECORDED VIDEO EVIDENCE"
                      : "SIMULATED / SYNTHETIC PATROL DATA"
                  }
                />
                <ProvenanceBadge label={`telemetry:${detail.run.telemetry_origin}`} />
                <ProvenanceBadge label={`status:${detail.run.status}`} />
              </div>
              <div className="flex flex-wrap gap-4 text-xs text-slate-300">
                <span>Frames: {detail.frames_count}</span>
                <span>Observations: {detail.observations_count}</span>
                <span>Events: {detail.events_count}</span>
                <span>Alerts: {detail.alerts_count}</span>
                <span>Suppressed: {detail.suppressed_alerts_count}</span>
              </div>
            </div>
            <p className="mt-3 text-sm text-slate-300">{detail.one_sentence_summary}</p>
            <p className="mt-1 text-[11px] text-slate-500">
              Historical indexed patrol evidence; this view is not a live stream.
            </p>
          </section>

          {(() => {
            const frameById = new Map(frames.map((item) => [item.frame.frame_id, item]));
            const displayedObservations =
              observationFrameScope === "selected" && highlightedFrameId
                ? observations.filter((obs) => obs.frame_id === highlightedFrameId)
                : observations;
            return (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <section className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
                Tracking Continuity ({detail.tracks.length})
              </h2>
              <p className="mt-1 text-[11px] text-slate-500">
                Tracker IDs are patrol-scoped tracking labels, not verified real-world identities.
                Gap counts are tracker metrics, not a lost/reacquired determination.
              </p>
              {detail.tracks.length === 0 ? (
                <p className="mt-3 text-sm text-slate-400">
                  No persisted tracker summaries are available for this patrol.
                </p>
              ) : (
                <div className="mt-3 grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
                  {detail.tracks.map((track) => (
                    <div
                      key={`${track.run_id}-${track.tracker_id}`}
                      className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-cyan-200">
                          Track {track.tracker_id} · {track.class_name}
                        </span>
                        <ProvenanceBadge label={track.identity_scope} />
                      </div>
                      <p className="mt-2 text-slate-300">
                        First observed:{" "}
                        {track.first_frame_id ? (
                          <button
                            type="button"
                            onClick={() => jumpToFrame(track.first_frame_id!)}
                            className="font-mono text-cyan-300 hover:text-cyan-200"
                          >
                            {track.first_frame_id} (+{track.first_ts_sec.toFixed(1)}s)
                          </button>
                        ) : (
                          <span className="text-slate-500">Unavailable</span>
                        )}
                      </p>
                      <p className="mt-1 text-slate-300">
                        Last observed:{" "}
                        {track.last_frame_id ? (
                          <button
                            type="button"
                            onClick={() => jumpToFrame(track.last_frame_id!)}
                            className="font-mono text-cyan-300 hover:text-cyan-200"
                          >
                            {track.last_frame_id} (+{track.last_ts_sec.toFixed(1)}s)
                          </button>
                        ) : (
                          <span className="text-slate-500">Unavailable</span>
                        )}
                      </p>
                      <p className="mt-1 font-mono text-[11px] text-slate-400">
                        Appearances: {track.appearance_count} frame(s) · Continuity:{" "}
                        {(track.continuity_score * 100).toFixed(0)}% · Frame gaps: {track.gap_count}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
                  Frame Evidence Timeline ({frames.length})
                </h2>
                <span className="text-[11px] text-slate-500">Ordered by stored frame index</span>
              </div>
              {frames.length === 0 ? (
                <p className="mt-3 text-sm text-slate-400">No frames indexed for this patrol.</p>
              ) : (
                <div className="mt-3 max-h-[540px] space-y-3 overflow-y-auto pr-1">
                  {frames.map((item) => {
                    const isHighlighted = item.frame.frame_id === highlightedFrameId;
                    const clockHHMM = formatWallClockHHMM(item.frame.wall_ts_utc);
                    const tel = formatTelemetryMetrics(item.telemetry, item.frame.telemetry_quality);
                    return (
                      <div
                        id={`frame-card-${item.frame.frame_id}`}
                        key={item.frame.frame_id}
                        className={`rounded-lg border p-3.5 transition-colors ${
                          isHighlighted
                            ? "border-cyan-500/70 bg-cyan-950/20"
                            : "border-slate-800 bg-slate-950/60"
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-mono font-semibold text-slate-200">
                              Frame {item.frame.frame_index} · {item.frame.frame_id}
                            </span>
                            <span
                              className={`rounded border px-1.5 py-0.5 font-mono text-[11px] font-semibold ${
                                clockHHMM
                                  ? "border-cyan-500/30 bg-cyan-500/10 text-cyan-200"
                                  : "border-slate-700 bg-slate-900 text-slate-500"
                              }`}
                            >
                              {clockHHMM ?? "Clock: missing"}
                            </span>
                            <span className="font-mono text-[11px] text-slate-400">
                              Patrol +{item.frame.timestamp_sec.toFixed(1)}s
                            </span>
                          </div>
                          <div className="flex items-center gap-2 text-slate-400">
                            <span
                              className={`rounded border px-1.5 py-0.5 font-mono text-[11px] ${telemetryBadgeTone(
                                tel.quality
                              )}`}
                            >
                              tel:{tel.quality}
                            </span>
                            <span>obs:{item.observation_count}</span>
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={() => {
                            setHighlightedFrameId(item.frame.frame_id);
                            setObservationFrameScope("selected");
                          }}
                          className="mt-2 rounded border border-cyan-500/30 bg-cyan-950/30 px-2 py-1 text-[11px] font-medium text-cyan-200 hover:bg-cyan-900/40"
                        >
                          {isHighlighted ? "Inspecting frame" : "Inspect frame evidence"}
                        </button>

                        {item.frame_image_url && !failedImages[item.frame.frame_id] ? (
                          <img
                            src={`${API_BASE_URL}${item.frame_image_url}`}
                            alt={`Frame ${item.frame.frame_id}`}
                            onError={() =>
                              setFailedImages((prev) => ({
                                ...prev,
                                [item.frame.frame_id]: true,
                              }))
                            }
                            className="mt-2 max-h-48 w-full rounded border border-slate-800 object-contain bg-black"
                          />
                        ) : null}

                        <div className="mt-2 rounded border border-slate-800/80 bg-slate-900/60 px-3 py-2 text-xs text-slate-300 space-y-1">
                          {item.frame_image_url && failedImages[item.frame.frame_id] ? (
                            <p className="text-[11px] text-amber-300/90">
                              Keyframe image artifact unavailable; displaying indexed perception text.
                            </p>
                          ) : null}
                          {item.descriptions.length > 0 ? (
                            item.descriptions.map((desc, idx) => (
                              <p key={idx} className="leading-relaxed">
                                {desc}
                              </p>
                            ))
                          ) : (
                            <span className="italic text-slate-500">
                              Text-only frame (no visual image stored; description empty).
                            </span>
                          )}
                        </div>

                        <div
                          className={`mt-2 grid grid-cols-2 gap-x-3 gap-y-1 rounded border px-2.5 py-1.5 font-mono text-[11px] sm:grid-cols-4 ${
                            tel.hasAnyNumeric
                              ? "border-cyan-500/20 bg-cyan-950/20 text-cyan-200"
                              : "border-slate-800 bg-slate-900/40 text-slate-500"
                          }`}
                        >
                          <span>Lat/Lon: {tel.coords}</span>
                          <span>Alt: {tel.altitude}</span>
                          <span>Batt: {tel.battery}</span>
                          <span>Hdg: {tel.heading}</span>
                          {tel.origin !== "none" ? (
                            <span className="col-span-2 text-[10px] text-slate-400 sm:col-span-4">
                              Origin: {tel.origin}
                            </span>
                          ) : null}
                        </div>

                        <div className="mt-2 flex flex-wrap gap-1.5">
                          {item.zone_ids.map((zid) => (
                            <ProvenanceBadge key={zid} label={zid} />
                          ))}
                          {item.object_labels.map((lbl) => (
                            <ProvenanceBadge key={lbl} label={`obj:${lbl}`} />
                          ))}
                          {item.object_labels.length === 0 ? (
                            <span className="text-[11px] text-slate-500">
                              No object labels recorded
                            </span>
                          ) : null}
                        </div>

                        {(item.event_ids.length > 0 || item.alert_ids.length > 0) ? (
                          <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px]">
                            {item.event_ids.map((eventId) => (
                              <Link
                                key={eventId}
                                to={`/events/${encodeURIComponent(eventId)}`}
                                className="rounded border border-cyan-500/30 bg-cyan-950/30 px-1.5 py-0.5 text-cyan-200 hover:bg-cyan-900/40"
                              >
                                Event {eventId}
                              </Link>
                            ))}
                            {item.alert_ids.map((alertId) => (
                              <ProvenanceBadge key={alertId} label={`Alert ${alertId}`} />
                            ))}
                          </div>
                        ) : null}

                        {!item.frame_image_url ? (
                          <p className="mt-2 text-[11px] text-slate-500">
                            No persisted frame image is available; indexed observations remain inspectable.
                          </p>
                        ) : null}
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
                  Detection Evidence ({displayedObservations.length})
                </h2>
                <div className="flex gap-1">
                  <button
                    type="button"
                    onClick={() => setObservationFrameScope("all")}
                    aria-pressed={observationFrameScope === "all"}
                    className={`rounded border px-2 py-1 text-[11px] ${
                      observationFrameScope === "all"
                        ? "border-cyan-500/40 bg-cyan-950/40 text-cyan-200"
                        : "border-slate-700 text-slate-400"
                    }`}
                  >
                    All frames
                  </button>
                  <button
                    type="button"
                    onClick={() => setObservationFrameScope("selected")}
                    aria-pressed={observationFrameScope === "selected"}
                    disabled={!highlightedFrameId}
                    className={`rounded border px-2 py-1 text-[11px] disabled:opacity-40 ${
                      observationFrameScope === "selected"
                        ? "border-cyan-500/40 bg-cyan-950/40 text-cyan-200"
                        : "border-slate-700 text-slate-400"
                    }`}
                  >
                    Selected frame
                  </button>
                </div>
                <div className="flex flex-wrap gap-2">
                  <input
                    type="text"
                    aria-label="Keyword search"
                    placeholder="FTS search (e.g. F-150)"
                    value={queryFilter}
                    onChange={(e) => setQueryFilter(e.target.value)}
                    className="w-36 rounded border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                  />
                  <input
                    type="text"
                    aria-label="Object label filter"
                    placeholder="Object (e.g. truck)"
                    value={labelFilter}
                    onChange={(e) => setLabelFilter(e.target.value)}
                    className="w-32 rounded border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                  />
                  <input
                    type="number"
                    aria-label="Min elapsed seconds"
                    min="0"
                    step="1"
                    placeholder="Min t(s)"
                    value={startTsFilter}
                    onChange={(e) => setStartTsFilter(e.target.value)}
                    className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                  />
                  <input
                    type="number"
                    aria-label="Max elapsed seconds"
                    min="0"
                    step="1"
                    placeholder="Max t(s)"
                    value={endTsFilter}
                    onChange={(e) => setEndTsFilter(e.target.value)}
                    className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                  />
                </div>
              </div>

              {obsError ? (
                <p className="mt-3 rounded border border-rose-500/40 bg-rose-950/30 px-3 py-2 text-xs text-rose-200">
                  {obsError}
                </p>
              ) : null}

              {obsLoading ? (
                <p className="mt-4 text-sm text-slate-400">Querying indexed observations...</p>
              ) : displayedObservations.length === 0 ? (
                <p className="mt-4 text-sm text-slate-400">
                  No observations match the selected filters and frame.
                </p>
              ) : (
                <div className="mt-3 max-h-[540px] space-y-2.5 overflow-y-auto pr-1">
                  {displayedObservations.map((obs) => {
                    const frameItem = frameById.get(obs.frame_id);
                    const clockHHMM = formatWallClockHHMM(frameItem?.frame.wall_ts_utc);
                    const tel = formatTelemetryMetrics(
                      frameItem?.telemetry,
                      frameItem?.frame.telemetry_quality ?? "missing"
                    );
                    const attrEntries = Object.entries(obs.attributes ?? {}).filter(
                      ([, v]) => v !== null && v !== undefined && String(v).trim() !== ""
                    );
                    return (
                    <div
                      key={obs.observation_id}
                      className="rounded-lg border border-slate-800 bg-slate-950/60 p-3"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-1.5 text-xs">
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-semibold text-cyan-300">
                            {obs.object_label}
                          </span>
                          <ProvenanceBadge label={obs.source_type} />
                          {obs.color ? <ProvenanceBadge label={`color:${obs.color}`} /> : null}
                          {obs.vehicle_make_model ? (
                            <ProvenanceBadge label={obs.vehicle_make_model} />
                          ) : null}
                          {obs.zone_id ? <ProvenanceBadge label={obs.zone_id} /> : null}
                          {obs.confidence !== null ? (
                            <ProvenanceBadge
                              label={`conf:${obs.confidence.toFixed(2)}${
                                obs.confidence_tier ? ` (${obs.confidence_tier})` : ""
                              }`}
                            />
                          ) : (
                            <ProvenanceBadge label="confidence unavailable" />
                          )}
                          {obs.tracker_id !== null ? (
                            <ProvenanceBadge label={`track:${obs.tracker_id} (run-scoped)`} />
                          ) : null}
                        </div>
                        <button
                          type="button"
                          onClick={() => jumpToFrame(obs.frame_id)}
                          className="font-mono text-xs text-cyan-400 hover:text-cyan-300"
                        >
                          {clockHHMM ?? "Clock: missing"} · {obs.frame_id} (patrol +{obs.timestamp_sec.toFixed(1)}s) →
                        </button>
                      </div>
                      {obs.description ? (
                        <p className="mt-1.5 text-xs leading-relaxed text-slate-200">{obs.description}</p>
                      ) : null}
                      {attrEntries.length > 0 ? (
                        <div className="mt-1.5 flex flex-wrap gap-1.5">
                          {attrEntries.map(([k, v]) => (
                            <span
                              key={k}
                              className="rounded border border-slate-700/80 bg-slate-900 px-1.5 py-0.5 font-mono text-[11px] text-slate-300"
                            >
                              {k}: {typeof v === "object" ? JSON.stringify(v) : String(v)}
                            </span>
                          ))}
                        </div>
                      ) : null}
                      <p
                        className={`mt-1 font-mono text-[11px] ${
                          tel.hasAnyNumeric ? "text-cyan-300/90" : "text-slate-500"
                        }`}
                      >
                        Lat/Lon: {tel.coords} · Alt: {tel.altitude} · Batt: {tel.battery} · Hdg: {tel.heading} · tel:{tel.quality}
                      </p>
                      {obs.uncertainty_notes.length > 0 ? (
                        <p className="mt-1 text-[11px] text-amber-300/90">
                          Uncertainty: {obs.uncertainty_notes.join(" · ")}
                        </p>
                      ) : null}
                    </div>
                    );
                  })}
                </div>
              )}
            </section>
          </div>
            );
          })()}
        </>
      ) : null}
    </div>
  );
}
