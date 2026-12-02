"""Repository layer for SKYTRACE normalized SQLite tables, Event DNA, and FTS5 search."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from backend.app.memory.db import (
    InvalidAlertTransitionError,
    RecordNotFoundError,
    db_session,
    init_db,
)
from backend.app.schemas import (
    Alert,
    AlertIncidentHistoryEntry,
    AlertIncidentStatus,
    AlertIncidentWorkflow,
    AlertHistoryItem,
    AlertSeverity,
    AlertStatus,
    Detection,
    EntityAppearance,
    EntityProfile,
    EventDNA,
    EventReview,
    Frame,
    NormalizedBBox,
    ObjectTrack,
    ObservationSourceType,
    PatrolTrackSummary,
    PatrolRun,
    ReviewStatus,
    RunStatus,
    SecurityEvent,
    TelemetrySample,
    UnifiedObservation,
    VLMAnalysisRecord,
)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_FTS_CHUNK_RE = re.compile(r'"[^"]+"|[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*')
_ALPHA_NUM_SPLIT_RE = re.compile(r"^([A-Za-z]+)(\d+)$")


def _to_iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt is not None else None


def _expand_quoted_phrase(raw_inner: str) -> str:
    """Build exact phrase match plus hyphen/alphanumeric variants for quoted phrases."""
    inner_tokens = _FTS_TOKEN_RE.findall(raw_inner)
    if not inner_tokens:
        return ""
    if len(inner_tokens) == 1:
        return _sanitize_fts_chunk(inner_tokens[0])

    variants: list[str] = [" ".join(inner_tokens)]
    # Collapse hyphen-separated tokens (e.g. "Ford F-150" -> "Ford F150")
    raw_words = [w for w in raw_inner.split() if w]
    collapsed_words: list[str] = []
    expanded_words: list[str] = []
    changed = False
    for word in raw_words:
        if "-" in word:
            parts = [p for p in word.split("-") if p and _FTS_TOKEN_RE.fullmatch(p)]
            if len(parts) >= 2:
                collapsed_words.append("".join(parts))
                expanded_words.extend(parts)
                changed = True
                continue
        toks = _FTS_TOKEN_RE.findall(word)
        if len(toks) == 1:
            m = _ALPHA_NUM_SPLIT_RE.match(toks[0])
            if m:
                collapsed_words.append(toks[0])
                expanded_words.extend([m.group(1), m.group(2)])
                changed = True
                continue
        collapsed_words.extend(toks)
        expanded_words.extend(toks)

    if changed:
        for seq in (collapsed_words, expanded_words):
            cand = " ".join(seq)
            if cand and cand not in variants:
                variants.append(cand)

    if len(variants) == 1:
        return f'"{variants[0]}"'
    return "(" + " OR ".join(f'"{v}"' for v in variants) + ")"


def _sanitize_fts_chunk(chunk: str) -> str:
    """Build a safe FTS5 subquery for a plain, hyphenated, alphanumeric, or quoted phrase token."""
    if chunk.startswith('"') and chunk.endswith('"'):
        return _expand_quoted_phrase(chunk[1:-1])

    if "-" in chunk:
        parts = [p for p in chunk.split("-") if p and _FTS_TOKEN_RE.fullmatch(p)]
        if not parts:
            return ""
        if len(parts) == 1:
            return f'"{parts[0]}"'
        split_expr = "(" + " AND ".join(f'"{p}"' for p in parts) + ")"
        merged = "".join(parts)
        return f'({split_expr} OR "{merged}")'

    m = _ALPHA_NUM_SPLIT_RE.match(chunk)
    if m:
        alpha, num = m.group(1), m.group(2)
        return f'("{chunk}" OR ("{alpha}" AND "{num}"))'

    clean = _FTS_TOKEN_RE.findall(chunk)
    if not clean:
        return ""
    return " AND ".join(f'"{tok}"' for tok in clean)


def _sanitize_fts_query(raw_query: str) -> str:
    """Convert free-form search text into a safe FTS5 MATCH expression."""
    chunks = _FTS_CHUNK_RE.findall(raw_query)
    if not chunks:
        return ""
    clauses: list[str] = []
    idx = 0
    while idx < len(chunks):
        cur = chunks[idx]
        if idx + 1 < len(chunks):
            nxt = chunks[idx + 1]
            # Normalize spaced alphanumeric designations (e.g. "F 150" <-> "F150" / "F-150")
            if (
                not cur.startswith('"')
                and not nxt.startswith('"')
                and cur.isalpha()
                and 1 <= len(cur) <= 3
                and nxt.isdigit()
                and 2 <= len(nxt) <= 4
            ):
                merged = f"{cur}{nxt}"
                clauses.append(f'(("{cur}" AND "{nxt}") OR "{merged}")')
                idx += 2
                continue
        expr = _sanitize_fts_chunk(cur)
        if expr:
            clauses.append(expr)
        idx += 1
    return " AND ".join(clauses)


def _sync_dna_alerts_and_reviews(
    conn: sqlite3.Connection,
    event_id: str,
) -> Optional[SecurityEvent]:
    """Load an event and rebuild synchronized alert_history and review_status in Event DNA."""
    row = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
    if row is None:
        return None

    dna = EventDNA.model_validate_json(row["dna_json"])

    alert_rows = conn.execute(
        "SELECT * FROM alerts WHERE event_id = ? ORDER BY created_at ASC",
        (event_id,),
    ).fetchall()
    dna.alert_history = [
        AlertHistoryItem(
            alert_id=a["alert_id"],
            severity=a["severity"],
            status=a["status"],
            suppressed_duplicates=a["suppressed_count"],
            created_at=datetime.fromisoformat(a["created_at"]),
        )
        for a in alert_rows
    ]

    review_rows = conn.execute(
        "SELECT * FROM event_reviews WHERE event_id = ? ORDER BY created_at ASC",
        (event_id,),
    ).fetchall()
    reviews = [_row_to_review(r) for r in review_rows]
    dna.review_status.current_status = row["review_status"]
    dna.review_status.history = reviews

    return SecurityEvent(
        event_id=row["event_id"],
        run_id=row["run_id"],
        tracker_id=row["tracker_id"],
        primary_class=row["primary_class"],
        zone_id=row["zone_id"],
        start_ts_sec=row["start_ts_sec"],
        end_ts_sec=row["end_ts_sec"],
        duration_sec=row["duration_sec"],
        confidence=row["confidence"],
        evidence_quality=row["evidence_quality"],
        degradation_flags=json.loads(row["degradation_flags_json"]),
        review_status=row["review_status"],
        summary_text=row["summary_text"],
        created_at=datetime.fromisoformat(row["created_at"]),
        dna=dna,
    )


def _upsert_event_fts(
    conn: sqlite3.Connection,
    event: SecurityEvent,
    review_notes: str,
) -> None:
    """Insert or refresh the FTS5 search document for a SecurityEvent."""
    vlm = event.dna.vlm_context
    vlm_parts = [vlm.scene_summary, vlm.observed_activity, " ".join(vlm.salient_attributes)]
    vlm_text = " ".join(part.strip() for part in vlm_parts if part and part.strip())
    rule_id = event.dna.rule_evaluation.rule_id

    conn.execute("DELETE FROM events_fts WHERE event_id = ?", (event.event_id,))
    conn.execute(
        """
        INSERT INTO events_fts (
            event_id, run_id, zone_id, primary_class, rule_id, summary_text, vlm_text, review_notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event.event_id,
            event.run_id,
            event.zone_id,
            event.primary_class,
            rule_id,
            event.summary_text,
            vlm_text,
            review_notes,
        ),
    )


def _row_to_patrol_run(row: sqlite3.Row) -> PatrolRun:
    return PatrolRun(
        run_id=row["run_id"],
        video_path=row["video_path"],
        video_origin=row["video_origin"],
        telemetry_origin=row["telemetry_origin"],
        fps_source=row["fps_source"],
        fps_analyzed=row["fps_analyzed"],
        started_at=datetime.fromisoformat(row["started_at"]),
        completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
        status=row["status"],
        pipeline_metrics=json.loads(row["pipeline_metrics_json"]),
    )


def _row_to_telemetry(row: sqlite3.Row) -> TelemetrySample:
    return TelemetrySample(
        sample_id=row["sample_id"],
        run_id=row["run_id"],
        timestamp_sec=row["timestamp_sec"],
        lat=row["lat"],
        lon=row["lon"],
        local_x_m=row["local_x_m"],
        local_y_m=row["local_y_m"],
        alt_m=row["alt_m"],
        heading_deg=row["heading_deg"],
        speed_mps=row["speed_mps"],
        battery_pct=row["battery_pct"],
        camera_zone_hint=row["camera_zone_hint"],
        data_origin=row["data_origin"],
    )


def _row_to_frame(row: sqlite3.Row) -> Frame:
    return Frame(
        frame_id=row["frame_id"],
        run_id=row["run_id"],
        frame_index=row["frame_index"],
        timestamp_sec=row["timestamp_sec"],
        wall_ts_utc=datetime.fromisoformat(row["wall_ts_utc"]) if row["wall_ts_utc"] else None,
        telemetry_sample_id=row["telemetry_sample_id"],
        telemetry_quality=row["telemetry_quality"],
        keyframe_path=row["keyframe_path"],
        width=row["width"],
        height=row["height"],
    )


def _row_to_detection(row: sqlite3.Row) -> Detection:
    return Detection(
        detection_id=row["detection_id"],
        frame_id=row["frame_id"],
        run_id=row["run_id"],
        tracker_id=row["tracker_id"],
        class_name=row["class_name"],
        confidence=row["confidence"],
        confidence_tier=row["confidence_tier"],
        x1=row["x1"],
        y1=row["y1"],
        x2=row["x2"],
        y2=row["y2"],
        zone_id=row["zone_id"],
        descriptor=json.loads(row["descriptor_json"]) if row["descriptor_json"] else None,
    )


def _row_to_track(row: sqlite3.Row) -> ObjectTrack:
    return ObjectTrack(
        id=row["id"],
        run_id=row["run_id"],
        tracker_id=row["tracker_id"],
        identity_scope=row["identity_scope"],
        class_name=row["class_name"],
        first_ts_sec=row["first_ts_sec"],
        last_ts_sec=row["last_ts_sec"],
        frame_count=row["frame_count"],
        gap_count=row["gap_count"],
        continuity_score=row["continuity_score"],
    )


def _row_to_alert(row: sqlite3.Row) -> Alert:
    return Alert(
        alert_id=row["alert_id"],
        event_id=row["event_id"],
        run_id=row["run_id"],
        rule_id=row["rule_id"],
        severity=row["severity"],
        status=row["status"],
        suppressed_count=row["suppressed_count"],
        cooldown_until_ts=row["cooldown_until_ts"],
        rule_trace=json.loads(row["rule_trace_json"]),
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _row_to_review(row: sqlite3.Row) -> EventReview:
    return EventReview(
        review_id=row["review_id"],
        event_id=row["event_id"],
        previous_status=row["previous_status"],
        new_status=row["new_status"],
        reviewer=row["reviewer"],
        notes=row["notes"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _row_to_vlm_analysis(row: sqlite3.Row) -> VLMAnalysisRecord:
    raw_attrs = json.loads(row["attributes_json"] or "[]")
    if isinstance(raw_attrs, list):
        attrs_dict: dict[str, Any] = {"salient_attributes": raw_attrs}
    elif isinstance(raw_attrs, dict):
        attrs_dict = raw_attrs
    else:
        attrs_dict = {}

    return VLMAnalysisRecord(
        vlm_id=row["vlm_id"],
        frame_id=row["frame_id"],
        provider=row["provider"],
        status=row["status"],
        scene_summary=row["scene_summary"],
        observed_activity=row["observed_activity"],
        visible_objects=list(attrs_dict.get("visible_objects", [])),
        direct_observations=list(attrs_dict.get("direct_observations", [])),
        ai_interpretations=list(attrs_dict.get("ai_interpretations", [])),
        salient_attributes=list(attrs_dict.get("salient_attributes", [])),
        zone_context=str(attrs_dict.get("zone_context", "")),
        relevant_events=list(attrs_dict.get("relevant_events", [])),
        uncertainty_notes=list(attrs_dict.get("uncertainty_notes", [])),
        latency_ms=row["latency_ms"],
        error_message=row["error_message"],
    )


def _row_to_observation(row: sqlite3.Row) -> UnifiedObservation:
    bbox_raw = row["bbox_json"]
    bbox = NormalizedBBox.model_validate_json(bbox_raw) if bbox_raw else None
    return UnifiedObservation(
        observation_id=row["observation_id"],
        run_id=row["run_id"],
        frame_id=row["frame_id"],
        timestamp_sec=row["timestamp_sec"],
        source_type=row["source_type"],
        object_label=row["object_label"],
        attributes=json.loads(row["attributes_json"] or "{}"),
        color=row["color"],
        vehicle_make_model=row["vehicle_make_model"],
        bbox=bbox,
        confidence=row["confidence"],
        confidence_tier=row["confidence_tier"],
        tracker_id=row["tracker_id"],
        detection_id=row["detection_id"],
        description=row["description"],
        zone_id=row["zone_id"],
        uncertainty_notes=json.loads(row["uncertainty_json"] or "[]"),
        descriptor=json.loads(row["descriptor_json"]) if row["descriptor_json"] else None,
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _row_to_entity(row: sqlite3.Row) -> EntityProfile:
    return EntityProfile(
        entity_id=row["entity_id"],
        object_label=row["object_label"],
        identity_status=row["identity_status"],
        canonical_attributes=json.loads(row["canonical_attributes_json"] or "{}"),
        first_seen_ts_sec=row["first_seen_ts_sec"],
        last_seen_ts_sec=row["last_seen_ts_sec"],
        visit_count=row["visit_count"],
        patrol_ids=json.loads(row["patrol_ids_json"] or "[]"),
        frame_ids=json.loads(row["frame_ids_json"] or "[]"),
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


def _row_to_appearance(row: sqlite3.Row) -> EntityAppearance:
    return EntityAppearance(
        appearance_id=row["appearance_id"],
        entity_id=row["entity_id"],
        observation_id=row["observation_id"],
        run_id=row["run_id"],
        frame_id=row["frame_id"],
        timestamp_sec=row["timestamp_sec"],
        match_kind=row["match_kind"],
        identity_confidence=row["identity_confidence"],
        explanation=row["explanation"],
    )


class EventMemoryRepository:
    """Data access repository for patrol runs, perception records, Event DNA, alerts, and reviews."""

    def __init__(self, db_path: Union[Path, str], auto_init: bool = True) -> None:
        self.db_path = db_path
        if auto_init:
            init_db(self.db_path)

    # --- Patrol Runs ---

    def create_patrol_run(self, run: PatrolRun) -> PatrolRun:
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO patrol_runs (
                    run_id, video_path, video_origin, telemetry_origin,
                    fps_source, fps_analyzed, started_at, completed_at,
                    status, pipeline_metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.video_path,
                    run.video_origin,
                    run.telemetry_origin,
                    run.fps_source,
                    run.fps_analyzed,
                    run.started_at.isoformat(),
                    _to_iso(run.completed_at),
                    run.status,
                    json.dumps(run.pipeline_metrics),
                ),
            )
        return run

    def get_patrol_run(self, run_id: str) -> Optional[PatrolRun]:
        with db_session(self.db_path) as conn:
            row = conn.execute("SELECT * FROM patrol_runs WHERE run_id = ?", (run_id,)).fetchone()
            return _row_to_patrol_run(row) if row else None

    def list_patrol_runs(self, limit: int = 50) -> list[PatrolRun]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM patrol_runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [_row_to_patrol_run(row) for row in rows]

    def update_patrol_run(
        self,
        run_id: str,
        status: RunStatus,
        completed_at: Optional[datetime] = None,
        pipeline_metrics: Optional[dict[str, Any]] = None,
    ) -> PatrolRun:
        with db_session(self.db_path) as conn:
            existing = conn.execute(
                "SELECT * FROM patrol_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if existing is None:
                raise RecordNotFoundError(f"PatrolRun '{run_id}' not found")

            metrics_json = (
                json.dumps(pipeline_metrics)
                if pipeline_metrics is not None
                else existing["pipeline_metrics_json"]
            )
            conn.execute(
                """
                UPDATE patrol_runs
                SET status = ?, completed_at = ?, pipeline_metrics_json = ?
                WHERE run_id = ?
                """,
                (status, _to_iso(completed_at), metrics_json, run_id),
            )
            updated = conn.execute(
                "SELECT * FROM patrol_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            return _row_to_patrol_run(updated)

    def find_canonical_patrol_for_scenario(self, scenario_id: str) -> Optional[PatrolRun]:
        """Return the canonical completed PatrolRun for a simulated scenario ID if already ingested."""
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM patrol_runs
                WHERE json_extract(pipeline_metrics_json, '$.scenario_id') = ?
                  AND status = 'completed'
                ORDER BY started_at ASC
                """,
                (scenario_id,),
            ).fetchall()
            for row in rows:
                run = _row_to_patrol_run(row)
                if not run.pipeline_metrics.get("is_replay", False):
                    return run
        return None

    # --- Telemetry ---

    def add_telemetry_samples(self, samples: list[TelemetrySample]) -> list[TelemetrySample]:
        if not samples:
            return []
        saved: list[TelemetrySample] = []
        with db_session(self.db_path) as conn:
            for sample in samples:
                cursor = conn.execute(
                    """
                    INSERT INTO telemetry_samples (
                        run_id, timestamp_sec, lat, lon, local_x_m, local_y_m,
                        alt_m, heading_deg, speed_mps, battery_pct, camera_zone_hint, data_origin
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sample.run_id,
                        sample.timestamp_sec,
                        sample.lat,
                        sample.lon,
                        sample.local_x_m,
                        sample.local_y_m,
                        sample.alt_m,
                        sample.heading_deg,
                        sample.speed_mps,
                        sample.battery_pct,
                        sample.camera_zone_hint,
                        sample.data_origin,
                    ),
                )
                saved.append(sample.model_copy(update={"sample_id": cursor.lastrowid}))
        return saved

    def list_telemetry_samples(self, run_id: str) -> list[TelemetrySample]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM telemetry_samples WHERE run_id = ? ORDER BY timestamp_sec ASC",
                (run_id,),
            ).fetchall()
            return [_row_to_telemetry(row) for row in rows]

    # --- Frames, Detections, Tracks ---

    def create_frame(self, frame: Frame) -> Frame:
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO frames (
                    frame_id, run_id, frame_index, timestamp_sec, wall_ts_utc,
                    telemetry_sample_id, telemetry_quality, keyframe_path, width, height
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame.frame_id,
                    frame.run_id,
                    frame.frame_index,
                    frame.timestamp_sec,
                    _to_iso(frame.wall_ts_utc),
                    frame.telemetry_sample_id,
                    frame.telemetry_quality,
                    frame.keyframe_path,
                    frame.width,
                    frame.height,
                ),
            )
        return frame

    def get_frame(self, frame_id: str) -> Optional[Frame]:
        with db_session(self.db_path) as conn:
            row = conn.execute("SELECT * FROM frames WHERE frame_id = ?", (frame_id,)).fetchone()
            return _row_to_frame(row) if row else None

    def list_frames(self, run_id: str) -> list[Frame]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM frames WHERE run_id = ? ORDER BY frame_index ASC",
                (run_id,),
            ).fetchall()
            return [_row_to_frame(row) for row in rows]

    def add_detections(self, detections: list[Detection]) -> list[Detection]:
        if not detections:
            return []
        with db_session(self.db_path) as conn:
            conn.executemany(
                """
                INSERT INTO detections (
                    detection_id, frame_id, run_id, tracker_id, class_name,
                    confidence, confidence_tier, x1, y1, x2, y2, zone_id, descriptor_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        d.detection_id,
                        d.frame_id,
                        d.run_id,
                        d.tracker_id,
                        d.class_name,
                        d.confidence,
                        d.confidence_tier,
                        d.x1,
                        d.y1,
                        d.x2,
                        d.y2,
                        d.zone_id,
                        json.dumps(d.descriptor) if d.descriptor is not None else None,
                    )
                    for d in detections
                ],
            )
        return detections

    def list_detections_for_frame(self, frame_id: str) -> list[Detection]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM detections WHERE frame_id = ? ORDER BY confidence DESC",
                (frame_id,),
            ).fetchall()
            return [_row_to_detection(row) for row in rows]

    def upsert_track(self, track: ObjectTrack) -> ObjectTrack:
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO tracks (
                    run_id, tracker_id, identity_scope, class_name,
                    first_ts_sec, last_ts_sec, frame_count, gap_count, continuity_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, tracker_id) DO UPDATE SET
                    class_name = excluded.class_name,
                    first_ts_sec = MIN(tracks.first_ts_sec, excluded.first_ts_sec),
                    last_ts_sec = MAX(tracks.last_ts_sec, excluded.last_ts_sec),
                    frame_count = excluded.frame_count,
                    gap_count = excluded.gap_count,
                    continuity_score = excluded.continuity_score
                """,
                (
                    track.run_id,
                    track.tracker_id,
                    track.identity_scope,
                    track.class_name,
                    track.first_ts_sec,
                    track.last_ts_sec,
                    track.frame_count,
                    track.gap_count,
                    track.continuity_score,
                ),
            )
            row = conn.execute(
                "SELECT * FROM tracks WHERE run_id = ? AND tracker_id = ?",
                (track.run_id, track.tracker_id),
            ).fetchone()
            return _row_to_track(row)

    def list_tracks_for_run(self, run_id: str) -> list[ObjectTrack]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM tracks WHERE run_id = ? ORDER BY first_ts_sec ASC",
                (run_id,),
            ).fetchall()
            return [_row_to_track(row) for row in rows]

    def list_patrol_track_summaries(self, run_id: str) -> list[PatrolTrackSummary]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                WITH track_frames AS (
                    SELECT
                        d.tracker_id,
                        COUNT(DISTINCT d.frame_id) AS appearance_count,
                        MIN(f.frame_index) AS first_frame_index,
                        MAX(f.frame_index) AS last_frame_index
                    FROM detections d
                    JOIN frames f ON f.frame_id = d.frame_id
                    WHERE d.run_id = ? AND d.tracker_id IS NOT NULL
                    GROUP BY d.tracker_id
                )
                SELECT
                    t.run_id,
                    t.tracker_id,
                    t.identity_scope,
                    t.class_name,
                    t.first_ts_sec,
                    t.last_ts_sec,
                    first_frame.frame_id AS first_frame_id,
                    last_frame.frame_id AS last_frame_id,
                    COALESCE(track_frames.appearance_count, t.frame_count) AS appearance_count,
                    t.gap_count,
                    t.continuity_score
                FROM tracks t
                LEFT JOIN track_frames ON track_frames.tracker_id = t.tracker_id
                LEFT JOIN frames first_frame
                    ON first_frame.run_id = t.run_id
                    AND first_frame.frame_index = track_frames.first_frame_index
                LEFT JOIN frames last_frame
                    ON last_frame.run_id = t.run_id
                    AND last_frame.frame_index = track_frames.last_frame_index
                WHERE t.run_id = ?
                ORDER BY t.first_ts_sec ASC, t.tracker_id ASC
                """,
                (run_id, run_id),
            ).fetchall()
            return [
                PatrolTrackSummary(
                    run_id=row["run_id"],
                    tracker_id=row["tracker_id"],
                    identity_scope=row["identity_scope"],
                    class_name=row["class_name"],
                    first_ts_sec=row["first_ts_sec"],
                    last_ts_sec=row["last_ts_sec"],
                    first_frame_id=row["first_frame_id"],
                    last_frame_id=row["last_frame_id"],
                    appearance_count=row["appearance_count"],
                    gap_count=row["gap_count"],
                    continuity_score=row["continuity_score"],
                )
                for row in rows
            ]

    def get_patrol_frame_references(
        self, run_id: str
    ) -> dict[str, tuple[list[str], list[str]]]:
        """Return frame-linked event and alert IDs in one patrol-scoped query."""
        references: dict[str, tuple[list[str], list[str]]] = {}
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT f.frame_id, e.event_id, a.alert_id
                FROM frames f
                LEFT JOIN event_frames ef ON ef.frame_id = f.frame_id
                LEFT JOIN events e ON e.event_id = ef.event_id AND e.run_id = f.run_id
                LEFT JOIN alerts a ON a.event_id = e.event_id AND a.run_id = e.run_id
                WHERE f.run_id = ?
                ORDER BY f.frame_index ASC, e.event_id ASC, a.alert_id ASC
                """,
                (run_id,),
            ).fetchall()
            for row in rows:
                frame_id = str(row["frame_id"])
                event_ids, alert_ids = references.setdefault(frame_id, ([], []))
                if row["event_id"] is not None and row["event_id"] not in event_ids:
                    event_ids.append(str(row["event_id"]))
                if row["alert_id"] is not None and row["alert_id"] not in alert_ids:
                    alert_ids.append(str(row["alert_id"]))
        return references

    # --- Security Events & Event DNA ---

    def create_event(self, event: SecurityEvent) -> SecurityEvent:
        dna_json = event.dna.model_dump_json()
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO events (
                    event_id, run_id, tracker_id, primary_class, zone_id,
                    start_ts_sec, end_ts_sec, duration_sec, confidence,
                    evidence_quality, degradation_flags_json, review_status,
                    summary_text, dna_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.run_id,
                    event.tracker_id,
                    event.primary_class,
                    event.zone_id,
                    event.start_ts_sec,
                    event.end_ts_sec,
                    event.duration_sec,
                    event.confidence,
                    event.evidence_quality,
                    json.dumps(event.degradation_flags),
                    event.review_status,
                    event.summary_text,
                    dna_json,
                    event.created_at.isoformat(),
                ),
            )

            for frame_id in dict.fromkeys(event.dna.source_frame_ids):
                conn.execute(
                    "INSERT INTO event_frames (event_id, frame_id) VALUES (?, ?)",
                    (event.event_id, frame_id),
                )

            review_notes = " ".join(r.notes for r in event.dna.review_status.history if r.notes)
            _upsert_event_fts(conn, event, review_notes)

        return event

    def upsert_event(self, event: SecurityEvent) -> SecurityEvent:
        """Insert or incrementally update a correlated SecurityEvent and its Event DNA."""
        with db_session(self.db_path) as conn:
            existing = conn.execute(
                "SELECT event_id FROM events WHERE event_id = ?",
                (event.event_id,),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO events (
                        event_id, run_id, tracker_id, primary_class, zone_id,
                        start_ts_sec, end_ts_sec, duration_sec, confidence,
                        evidence_quality, degradation_flags_json, review_status,
                        summary_text, dna_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.event_id,
                        event.run_id,
                        event.tracker_id,
                        event.primary_class,
                        event.zone_id,
                        event.start_ts_sec,
                        event.end_ts_sec,
                        event.duration_sec,
                        event.confidence,
                        event.evidence_quality,
                        json.dumps(event.degradation_flags),
                        event.review_status,
                        event.summary_text,
                        event.dna.model_dump_json(),
                        event.created_at.isoformat(),
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE events
                    SET tracker_id = ?,
                        primary_class = ?,
                        zone_id = ?,
                        start_ts_sec = ?,
                        end_ts_sec = ?,
                        duration_sec = ?,
                        confidence = ?,
                        evidence_quality = ?,
                        degradation_flags_json = ?,
                        summary_text = ?,
                        dna_json = ?
                    WHERE event_id = ?
                    """,
                    (
                        event.tracker_id,
                        event.primary_class,
                        event.zone_id,
                        event.start_ts_sec,
                        event.end_ts_sec,
                        event.duration_sec,
                        event.confidence,
                        event.evidence_quality,
                        json.dumps(event.degradation_flags),
                        event.summary_text,
                        event.dna.model_dump_json(),
                        event.event_id,
                    ),
                )

            for frame_id in dict.fromkeys(event.dna.source_frame_ids):
                conn.execute(
                    "INSERT OR IGNORE INTO event_frames (event_id, frame_id) VALUES (?, ?)",
                    (event.event_id, frame_id),
                )

            synced = _sync_dna_alerts_and_reviews(conn, event.event_id)
            if synced is not None:
                conn.execute(
                    "UPDATE events SET dna_json = ? WHERE event_id = ?",
                    (synced.dna.model_dump_json(), event.event_id),
                )
                review_notes = " ".join(
                    r.notes.strip() for r in synced.dna.review_status.history if r.notes.strip()
                )
                _upsert_event_fts(conn, synced, review_notes)
                return synced

        return event

    def get_event(self, event_id: str) -> Optional[SecurityEvent]:
        with db_session(self.db_path) as conn:
            return _sync_dna_alerts_and_reviews(conn, event_id)

    def get_event_dna(self, event_id: str) -> Optional[EventDNA]:
        event = self.get_event(event_id)
        return event.dna if event else None

    def list_event_frame_ids(self, event_id: str) -> list[str]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT frame_id FROM event_frames WHERE event_id = ?",
                (event_id,),
            ).fetchall()
            return [row["frame_id"] for row in rows]

    def list_events(
        self,
        run_id: Optional[str] = None,
        zone_id: Optional[str] = None,
        review_status: Optional[ReviewStatus] = None,
        rule_id: Optional[str] = None,
        primary_class: Optional[str] = None,
        start_ts_sec: Optional[float] = None,
        end_ts_sec: Optional[float] = None,
        limit: int = 100,
    ) -> list[SecurityEvent]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("e.run_id = ?")
            params.append(run_id)
        if zone_id is not None:
            clauses.append("e.zone_id = ?")
            params.append(zone_id)
        if review_status is not None:
            clauses.append("e.review_status = ?")
            params.append(review_status)
        if rule_id is not None:
            clauses.append("json_extract(e.dna_json, '$.rule_evaluation.rule_id') = ?")
            params.append(rule_id)
        if primary_class is not None and primary_class.strip():
            clauses.append("LOWER(e.primary_class) = ?")
            params.append(primary_class.strip().lower())
        if start_ts_sec is not None:
            clauses.append("e.end_ts_sec >= ?")
            params.append(start_ts_sec)
        if end_ts_sec is not None:
            clauses.append("e.start_ts_sec <= ?")
            params.append(end_ts_sec)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        with db_session(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT e.event_id FROM events e {where_sql} ORDER BY e.start_ts_sec ASC LIMIT ?",
                params,
            ).fetchall()
            events: list[SecurityEvent] = []
            for row in rows:
                evt = _sync_dna_alerts_and_reviews(conn, row["event_id"])
                if evt is not None:
                    events.append(evt)
            return events

    def search_events_fts(
        self,
        query: str,
        run_id: Optional[str] = None,
        zone_id: Optional[str] = None,
        review_status: Optional[ReviewStatus] = None,
        rule_id: Optional[str] = None,
        primary_class: Optional[str] = None,
        start_ts_sec: Optional[float] = None,
        end_ts_sec: Optional[float] = None,
        limit: int = 50,
    ) -> list[SecurityEvent]:
        """Search events using SQLite FTS5 BM25 combined with structured filters."""
        if not query or not query.strip():
            return self.list_events(
                run_id=run_id,
                zone_id=zone_id,
                review_status=review_status,
                rule_id=rule_id,
                primary_class=primary_class,
                start_ts_sec=start_ts_sec,
                end_ts_sec=end_ts_sec,
                limit=limit,
            )

        fts_expr = _sanitize_fts_query(query)
        if not fts_expr:
            return []

        clauses = ["events_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if run_id is not None:
            clauses.append("e.run_id = ?")
            params.append(run_id)
        if zone_id is not None:
            clauses.append("e.zone_id = ?")
            params.append(zone_id)
        if review_status is not None:
            clauses.append("e.review_status = ?")
            params.append(review_status)
        if rule_id is not None:
            clauses.append("json_extract(e.dna_json, '$.rule_evaluation.rule_id') = ?")
            params.append(rule_id)
        if primary_class is not None and primary_class.strip():
            clauses.append("LOWER(e.primary_class) = ?")
            params.append(primary_class.strip().lower())
        if start_ts_sec is not None:
            clauses.append("e.end_ts_sec >= ?")
            params.append(start_ts_sec)
        if end_ts_sec is not None:
            clauses.append("e.start_ts_sec <= ?")
            params.append(end_ts_sec)

        params.append(limit)
        sql = f"""
            SELECT e.event_id
            FROM events_fts
            JOIN events e ON e.event_id = events_fts.event_id
            WHERE {' AND '.join(clauses)}
            ORDER BY bm25(events_fts) ASC, e.start_ts_sec ASC
            LIMIT ?
        """
        with db_session(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
            events: list[SecurityEvent] = []
            for row in rows:
                evt = _sync_dna_alerts_and_reviews(conn, row["event_id"])
                if evt is not None:
                    events.append(evt)
            return events

    # --- Alerts ---

    def create_alert(self, alert: Alert) -> Alert:
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO alerts (
                    alert_id, event_id, run_id, rule_id, severity, status,
                    suppressed_count, cooldown_until_ts, rule_trace_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.event_id,
                    alert.run_id,
                    alert.rule_id,
                    alert.severity,
                    alert.status,
                    alert.suppressed_count,
                    alert.cooldown_until_ts,
                    json.dumps(alert.rule_trace),
                    alert.created_at.isoformat(),
                ),
            )
            synced = _sync_dna_alerts_and_reviews(conn, alert.event_id)
            if synced is not None:
                conn.execute(
                    "UPDATE events SET dna_json = ? WHERE event_id = ?",
                    (synced.dna.model_dump_json(), alert.event_id),
                )
        return alert

    def get_alert(self, alert_id: str) -> Optional[Alert]:
        with db_session(self.db_path) as conn:
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            return _row_to_alert(row) if row else None

    def list_alerts(
        self,
        run_id: Optional[str] = None,
        event_id: Optional[str] = None,
        severity: Optional[AlertSeverity] = None,
        status: Optional[AlertStatus] = None,
        rule_id: Optional[str] = None,
        limit: int = 100,
    ) -> list[Alert]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if event_id is not None:
            clauses.append("event_id = ?")
            params.append(event_id)
        if severity is not None:
            clauses.append("severity = ?")
            params.append(severity)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if rule_id is not None:
            clauses.append("rule_id = ?")
            params.append(rule_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT * FROM alerts {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [_row_to_alert(row) for row in rows]

    def list_alert_incident_workflows(
        self, alert_ids: list[str]
    ) -> dict[str, AlertIncidentWorkflow]:
        unique_ids = list(dict.fromkeys(alert_ids))
        if not unique_ids:
            return {}

        placeholders = ", ".join("?" for _ in unique_ids)
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT a.alert_id, a.created_at, w.status, w.acknowledged_at,
                       w.investigating_at, w.resolved_at, w.investigation_note,
                       w.updated_at
                FROM alerts a
                LEFT JOIN alert_incident_workflows w ON w.alert_id = a.alert_id
                WHERE a.alert_id IN ({placeholders})
                """,
                unique_ids,
            ).fetchall()
            history_rows = conn.execute(
                f"""
                SELECT alert_id, previous_status, new_status, note, changed_at
                FROM alert_incident_history
                WHERE alert_id IN ({placeholders})
                ORDER BY history_id ASC
                """,
                unique_ids,
            ).fetchall()

        history_by_alert: dict[str, list[AlertIncidentHistoryEntry]] = {}
        for history_row in history_rows:
            history_by_alert.setdefault(history_row["alert_id"], []).append(
                AlertIncidentHistoryEntry(
                    previous_status=history_row["previous_status"],
                    new_status=history_row["new_status"],
                    note=history_row["note"],
                    changed_at=datetime.fromisoformat(history_row["changed_at"]),
                )
            )

        workflows: dict[str, AlertIncidentWorkflow] = {}
        for row in rows:
            active_at = datetime.fromisoformat(row["created_at"])
            workflows[row["alert_id"]] = AlertIncidentWorkflow(
                alert_id=row["alert_id"],
                status=row["status"] or "ACTIVE",
                active_at=active_at,
                acknowledged_at=(
                    datetime.fromisoformat(row["acknowledged_at"])
                    if row["acknowledged_at"]
                    else None
                ),
                investigating_at=(
                    datetime.fromisoformat(row["investigating_at"])
                    if row["investigating_at"]
                    else None
                ),
                resolved_at=(
                    datetime.fromisoformat(row["resolved_at"])
                    if row["resolved_at"]
                    else None
                ),
                investigation_note=row["investigation_note"] or "",
                updated_at=(
                    datetime.fromisoformat(row["updated_at"])
                    if row["updated_at"]
                    else active_at
                ),
                history=history_by_alert.get(row["alert_id"], []),
            )
        return workflows

    def get_alert_incident_workflow(
        self, alert_id: str
    ) -> Optional[AlertIncidentWorkflow]:
        return self.list_alert_incident_workflows([alert_id]).get(alert_id)

    def transition_alert_incident_workflow(
        self,
        alert_id: str,
        new_status: AlertIncidentStatus,
        *,
        investigation_note: str = "",
    ) -> AlertIncidentWorkflow:
        transitions: dict[str, AlertIncidentStatus] = {
            "ACTIVE": "ACKNOWLEDGED",
            "ACKNOWLEDGED": "INVESTIGATING",
            "INVESTIGATING": "RESOLVED",
        }
        with db_session(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            alert_row = conn.execute(
                "SELECT created_at FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
            if alert_row is None:
                conn.rollback()
                raise RecordNotFoundError(f"Alert '{alert_id}' not found")

            workflow_row = conn.execute(
                "SELECT * FROM alert_incident_workflows WHERE alert_id = ?",
                (alert_id,),
            ).fetchone()
            previous_status = workflow_row["status"] if workflow_row is not None else "ACTIVE"
            if transitions.get(previous_status) != new_status:
                conn.rollback()
                raise InvalidAlertTransitionError(
                    f"Cannot transition operator alert status from {previous_status} to {new_status}."
                )

            changed_at = datetime.now(timezone.utc).isoformat()
            timestamps = {
                "acknowledged_at": (
                    workflow_row["acknowledged_at"] if workflow_row is not None else None
                ),
                "investigating_at": (
                    workflow_row["investigating_at"] if workflow_row is not None else None
                ),
                "resolved_at": workflow_row["resolved_at"] if workflow_row is not None else None,
            }
            timestamp_field = {
                "ACKNOWLEDGED": "acknowledged_at",
                "INVESTIGATING": "investigating_at",
                "RESOLVED": "resolved_at",
            }[new_status]
            timestamps[timestamp_field] = changed_at
            note = (
                investigation_note
                if new_status == "INVESTIGATING"
                else (workflow_row["investigation_note"] if workflow_row is not None else "")
            )

            if workflow_row is None:
                conn.execute(
                    """
                    INSERT INTO alert_incident_workflows (
                        alert_id, status, acknowledged_at, investigating_at,
                        resolved_at, investigation_note, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        alert_id,
                        new_status,
                        timestamps["acknowledged_at"],
                        timestamps["investigating_at"],
                        timestamps["resolved_at"],
                        note,
                        changed_at,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE alert_incident_workflows
                    SET status = ?, acknowledged_at = ?, investigating_at = ?,
                        resolved_at = ?, investigation_note = ?, updated_at = ?
                    WHERE alert_id = ?
                    """,
                    (
                        new_status,
                        timestamps["acknowledged_at"],
                        timestamps["investigating_at"],
                        timestamps["resolved_at"],
                        note,
                        changed_at,
                        alert_id,
                    ),
                )
            conn.execute(
                """
                INSERT INTO alert_incident_history (
                    alert_id, previous_status, new_status, note, changed_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    alert_id,
                    previous_status,
                    new_status,
                    investigation_note if new_status == "INVESTIGATING" else "",
                    changed_at,
                ),
            )

        workflow = self.get_alert_incident_workflow(alert_id)
        if workflow is None:
            raise RecordNotFoundError(f"Alert '{alert_id}' not found")
        return workflow

    def increment_alert_suppression(
        self,
        alert_id: str,
        new_cooldown_until_ts: Optional[float] = None,
        *,
        additional_observation_ids: Optional[list[str]] = None,
        additional_frame_ids: Optional[list[str]] = None,
        latest_timestamp_sec: Optional[float] = None,
    ) -> Alert:
        with db_session(self.db_path) as conn:
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Alert '{alert_id}' not found")

            cooldown = (
                new_cooldown_until_ts
                if new_cooldown_until_ts is not None
                else row["cooldown_until_ts"]
            )
            trace = json.loads(row["rule_trace_json"] or "{}")
            if additional_observation_ids:
                existing_obs = list(trace.get("observation_ids", []))
                trace["observation_ids"] = list(dict.fromkeys(existing_obs + additional_observation_ids))
            if additional_frame_ids:
                existing_frames = list(trace.get("frame_ids", []))
                trace["frame_ids"] = list(dict.fromkeys(existing_frames + additional_frame_ids))
            if latest_timestamp_sec is not None:
                trace["latest_timestamp_sec"] = latest_timestamp_sec

            conn.execute(
                """
                UPDATE alerts
                SET suppressed_count = suppressed_count + 1,
                    cooldown_until_ts = ?,
                    rule_trace_json = ?
                WHERE alert_id = ?
                """,
                (cooldown, json.dumps(trace), alert_id),
            )
            updated = conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
            synced = _sync_dna_alerts_and_reviews(conn, row["event_id"])
            if synced is not None:
                conn.execute(
                    "UPDATE events SET dna_json = ? WHERE event_id = ?",
                    (synced.dna.model_dump_json(), row["event_id"]),
                )
            return _row_to_alert(updated)

    def promote_alert(
        self,
        alert_id: str,
        *,
        rule_id: str,
        severity: AlertSeverity,
        cooldown_until_ts: Optional[float],
        rule_trace: dict[str, Any],
    ) -> Alert:
        """Promote/consolidate an existing alert row in-place and re-sync Event DNA."""
        with db_session(self.db_path) as conn:
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Alert '{alert_id}' not found")
            conn.execute(
                """
                UPDATE alerts
                SET rule_id = ?, severity = ?, suppressed_count = 0, cooldown_until_ts = ?, rule_trace_json = ?
                WHERE alert_id = ?
                """,
                (rule_id, severity, cooldown_until_ts, json.dumps(rule_trace), alert_id),
            )
            updated = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            synced = _sync_dna_alerts_and_reviews(conn, row["event_id"])
            if synced is not None:
                conn.execute(
                    "UPDATE events SET dna_json = ? WHERE event_id = ?",
                    (synced.dna.model_dump_json(), row["event_id"]),
                )
            return _row_to_alert(updated)

    # --- Human-in-the-Loop Event Reviews ---

    def add_event_review(self, review: EventReview) -> EventReview:
        with db_session(self.db_path) as conn:
            event_row = conn.execute(
                "SELECT review_status FROM events WHERE event_id = ?",
                (review.event_id,),
            ).fetchone()
            if event_row is None:
                raise RecordNotFoundError(f"SecurityEvent '{review.event_id}' not found")

            authoritative_prev_status: ReviewStatus = event_row["review_status"]
            persisted_review = review.model_copy(
                update={"previous_status": authoritative_prev_status}
            )

            conn.execute(
                """
                INSERT INTO event_reviews (
                    review_id, event_id, previous_status, new_status, reviewer, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    persisted_review.review_id,
                    persisted_review.event_id,
                    persisted_review.previous_status,
                    persisted_review.new_status,
                    persisted_review.reviewer,
                    persisted_review.notes,
                    persisted_review.created_at.isoformat(),
                ),
            )
            conn.execute(
                "UPDATE events SET review_status = ? WHERE event_id = ?",
                (persisted_review.new_status, persisted_review.event_id),
            )

            synced = _sync_dna_alerts_and_reviews(conn, persisted_review.event_id)
            if synced is not None:
                conn.execute(
                    "UPDATE events SET dna_json = ? WHERE event_id = ?",
                    (synced.dna.model_dump_json(), persisted_review.event_id),
                )
                all_notes = " ".join(
                    r.notes.strip() for r in synced.dna.review_status.history if r.notes.strip()
                )
                _upsert_event_fts(conn, synced, all_notes)

        return persisted_review

    def list_event_reviews(self, event_id: str) -> list[EventReview]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM event_reviews WHERE event_id = ? ORDER BY created_at ASC",
                (event_id,),
            ).fetchall()
            return [_row_to_review(row) for row in rows]

    # --- VLM Analyses ---

    def save_vlm_analysis(self, record: VLMAnalysisRecord) -> VLMAnalysisRecord:
        attrs_payload = {
            "visible_objects": record.visible_objects,
            "direct_observations": record.direct_observations,
            "ai_interpretations": record.ai_interpretations,
            "salient_attributes": record.salient_attributes,
            "zone_context": record.zone_context,
            "relevant_events": record.relevant_events,
            "uncertainty_notes": record.uncertainty_notes,
        }
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO vlm_analyses (
                    vlm_id, frame_id, provider, status, scene_summary,
                    observed_activity, attributes_json, latency_ms, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(vlm_id) DO UPDATE SET
                    provider = excluded.provider,
                    status = excluded.status,
                    scene_summary = excluded.scene_summary,
                    observed_activity = excluded.observed_activity,
                    attributes_json = excluded.attributes_json,
                    latency_ms = excluded.latency_ms,
                    error_message = excluded.error_message
                """,
                (
                    record.vlm_id,
                    record.frame_id,
                    record.provider,
                    record.status,
                    record.scene_summary,
                    record.observed_activity,
                    json.dumps(attrs_payload),
                    record.latency_ms,
                    record.error_message,
                ),
            )
        return record

    def list_vlm_analyses_for_frame(self, frame_id: str) -> list[VLMAnalysisRecord]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM vlm_analyses WHERE frame_id = ?",
                (frame_id,),
            ).fetchall()
            return [_row_to_vlm_analysis(row) for row in rows]

    def list_vlm_analyses_for_run(self, run_id: str) -> list[VLMAnalysisRecord]:
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT v.*
                FROM vlm_analyses v
                JOIN frames f ON f.frame_id = v.frame_id
                WHERE f.run_id = ?
                ORDER BY f.frame_index ASC
                """,
                (run_id,),
            ).fetchall()
            return [_row_to_vlm_analysis(row) for row in rows]

    # --- Unified Observations & FTS5 Search ---

    def add_observations(
        self,
        observations: list[UnifiedObservation],
    ) -> list[UnifiedObservation]:
        if not observations:
            return []
        with db_session(self.db_path) as conn:
            for obs in observations:
                conn.execute(
                    """
                    INSERT INTO observations (
                        observation_id, run_id, frame_id, timestamp_sec, source_type,
                        object_label, attributes_json, color, vehicle_make_model,
                        bbox_json, confidence, confidence_tier, tracker_id, detection_id,
                        description, zone_id, uncertainty_json, descriptor_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(observation_id) DO UPDATE SET
                        attributes_json = excluded.attributes_json,
                        color = excluded.color,
                        vehicle_make_model = excluded.vehicle_make_model,
                        description = excluded.description,
                        zone_id = excluded.zone_id,
                        uncertainty_json = excluded.uncertainty_json
                    """,
                    (
                        obs.observation_id,
                        obs.run_id,
                        obs.frame_id,
                        obs.timestamp_sec,
                        obs.source_type,
                        obs.object_label,
                        json.dumps(obs.attributes),
                        obs.color,
                        obs.vehicle_make_model,
                        obs.bbox.model_dump_json() if obs.bbox is not None else None,
                        obs.confidence,
                        obs.confidence_tier,
                        obs.tracker_id,
                        obs.detection_id,
                        obs.description,
                        obs.zone_id,
                        json.dumps(obs.uncertainty_notes),
                        json.dumps(obs.descriptor) if obs.descriptor is not None else None,
                        obs.created_at.isoformat(),
                    ),
                )
                attr_text = " ".join(f"{k} {v}" for k, v in obs.attributes.items() if v)
                conn.execute(
                    "DELETE FROM observations_fts WHERE observation_id = ?",
                    (obs.observation_id,),
                )
                conn.execute(
                    """
                    INSERT INTO observations_fts (
                        observation_id, run_id, frame_id, source_type, object_label,
                        color, vehicle_make_model, zone_id, description, attributes_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        obs.observation_id,
                        obs.run_id,
                        obs.frame_id,
                        obs.source_type,
                        obs.object_label,
                        obs.color or "",
                        obs.vehicle_make_model or "",
                        obs.zone_id or "",
                        obs.description,
                        attr_text,
                    ),
                )
        return observations

    def get_observation(self, observation_id: str) -> Optional[UnifiedObservation]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM observations WHERE observation_id = ?",
                (observation_id,),
            ).fetchone()
            return _row_to_observation(row) if row else None

    def list_observations(
        self,
        *,
        run_id: Optional[str] = None,
        frame_id: Optional[str] = None,
        object_label: Optional[str] = None,
        start_ts_sec: Optional[float] = None,
        end_ts_sec: Optional[float] = None,
        source_type: Optional[ObservationSourceType] = None,
        zone_id: Optional[str] = None,
        limit: int = 200,
    ) -> list[UnifiedObservation]:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if frame_id is not None:
            clauses.append("frame_id = ?")
            params.append(frame_id)
        if object_label is not None:
            clauses.append("object_label = ?")
            params.append(object_label.strip().lower())
        if start_ts_sec is not None:
            clauses.append("timestamp_sec >= ?")
            params.append(start_ts_sec)
        if end_ts_sec is not None:
            clauses.append("timestamp_sec <= ?")
            params.append(end_ts_sec)
        if source_type is not None:
            clauses.append("source_type = ?")
            params.append(source_type)
        if zone_id is not None:
            clauses.append("zone_id = ?")
            params.append(zone_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT * FROM observations {where_sql} ORDER BY timestamp_sec ASC, observation_id ASC LIMIT ?",
                params,
            ).fetchall()
            return [_row_to_observation(row) for row in rows]

    def search_observations_fts(
        self,
        query: str,
        *,
        run_id: Optional[str] = None,
        object_label: Optional[str] = None,
        source_type: Optional[ObservationSourceType] = None,
        zone_id: Optional[str] = None,
        start_ts_sec: Optional[float] = None,
        end_ts_sec: Optional[float] = None,
        limit: int = 50,
    ) -> list[UnifiedObservation]:
        if not query or not query.strip():
            return self.list_observations(
                run_id=run_id,
                object_label=object_label,
                source_type=source_type,
                zone_id=zone_id,
                start_ts_sec=start_ts_sec,
                end_ts_sec=end_ts_sec,
                limit=limit,
            )

        fts_expr = _sanitize_fts_query(query)
        if not fts_expr:
            return []

        clauses = ["observations_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if run_id is not None:
            clauses.append("o.run_id = ?")
            params.append(run_id)
        if object_label is not None:
            clauses.append("o.object_label = ?")
            params.append(object_label.strip().lower())
        if source_type is not None:
            clauses.append("o.source_type = ?")
            params.append(source_type)
        if zone_id is not None:
            clauses.append("o.zone_id = ?")
            params.append(zone_id)
        if start_ts_sec is not None:
            clauses.append("o.timestamp_sec >= ?")
            params.append(start_ts_sec)
        if end_ts_sec is not None:
            clauses.append("o.timestamp_sec <= ?")
            params.append(end_ts_sec)

        params.append(limit)
        sql = f"""
            SELECT o.*
            FROM observations_fts
            JOIN observations o ON o.observation_id = observations_fts.observation_id
            WHERE {' AND '.join(clauses)}
            ORDER BY bm25(observations_fts) ASC, o.timestamp_sec ASC, o.observation_id ASC
            LIMIT ?
        """
        with db_session(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_observation(row) for row in rows]

    def get_event_ids_by_frames(self, frame_ids: list[str]) -> dict[str, list[str]]:
        """Map frame IDs to linked SecurityEvent IDs via event_frames."""
        if not frame_ids:
            return {}
        unique_ids = list(dict.fromkeys(frame_ids))
        placeholders = ", ".join("?" for _ in unique_ids)
        mapping: dict[str, list[str]] = {fid: [] for fid in unique_ids}
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT frame_id, event_id FROM event_frames WHERE frame_id IN ({placeholders}) ORDER BY event_id ASC",
                unique_ids,
            ).fetchall()
            for row in rows:
                mapping.setdefault(str(row["frame_id"]), []).append(str(row["event_id"]))
        return mapping

    # --- Entity Intelligence ---

    def upsert_entity(self, entity: EntityProfile) -> EntityProfile:
        if entity.object_label.strip().lower() == "person" and len(set(entity.patrol_ids)) > 1:
            raise ValueError(
                "Privacy constraint violation: person entities cannot span multiple patrols."
            )
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO entities (
                    entity_id, object_label, identity_status, canonical_attributes_json,
                    first_seen_ts_sec, last_seen_ts_sec, visit_count,
                    patrol_ids_json, frame_ids_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    identity_status = excluded.identity_status,
                    canonical_attributes_json = excluded.canonical_attributes_json,
                    first_seen_ts_sec = MIN(entities.first_seen_ts_sec, excluded.first_seen_ts_sec),
                    last_seen_ts_sec = MAX(entities.last_seen_ts_sec, excluded.last_seen_ts_sec),
                    visit_count = excluded.visit_count,
                    patrol_ids_json = excluded.patrol_ids_json,
                    frame_ids_json = excluded.frame_ids_json,
                    updated_at = excluded.updated_at
                """,
                (
                    entity.entity_id,
                    entity.object_label,
                    entity.identity_status,
                    json.dumps(entity.canonical_attributes),
                    entity.first_seen_ts_sec,
                    entity.last_seen_ts_sec,
                    entity.visit_count,
                    json.dumps(entity.patrol_ids),
                    json.dumps(entity.frame_ids),
                    entity.updated_at.isoformat(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM entities WHERE entity_id = ?",
                (entity.entity_id,),
            ).fetchone()
            return _row_to_entity(row)

    def get_entity(self, entity_id: str) -> Optional[EntityProfile]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM entities WHERE entity_id = ?",
                (entity_id,),
            ).fetchone()
            return _row_to_entity(row) if row else None

    def list_entities(
        self,
        *,
        object_label: Optional[str] = None,
        limit: int = 200,
    ) -> list[EntityProfile]:
        if object_label is not None:
            sql = "SELECT * FROM entities WHERE object_label = ? ORDER BY last_seen_ts_sec DESC LIMIT ?"
            params: tuple[Any, ...] = (object_label.strip().lower(), limit)
        else:
            sql = "SELECT * FROM entities ORDER BY last_seen_ts_sec DESC LIMIT ?"
            params = (limit,)
        with db_session(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_entity(row) for row in rows]

    def add_entity_appearance(self, appearance: EntityAppearance) -> EntityAppearance:
        parent = self.get_entity(appearance.entity_id)
        if parent is not None and parent.object_label.strip().lower() == "person":
            if parent.patrol_ids and appearance.run_id not in parent.patrol_ids:
                raise ValueError(
                    "Privacy constraint violation: person appearances cannot link across patrols."
                )
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO entity_appearances (
                    appearance_id, entity_id, observation_id, run_id, frame_id,
                    timestamp_sec, match_kind, identity_confidence, explanation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(appearance_id) DO UPDATE SET
                    match_kind = excluded.match_kind,
                    identity_confidence = excluded.identity_confidence,
                    explanation = excluded.explanation
                """,
                (
                    appearance.appearance_id,
                    appearance.entity_id,
                    appearance.observation_id,
                    appearance.run_id,
                    appearance.frame_id,
                    appearance.timestamp_sec,
                    appearance.match_kind,
                    appearance.identity_confidence,
                    appearance.explanation,
                ),
            )
        return appearance

    def list_entity_appearances(
        self,
        *,
        entity_id: Optional[str] = None,
        run_id: Optional[str] = None,
        observation_id: Optional[str] = None,
        object_label: Optional[str] = None,
        limit: int = 200,
    ) -> list[EntityAppearance]:
        clauses: list[str] = []
        params: list[Any] = []
        if entity_id is not None:
            clauses.append("ea.entity_id = ?")
            params.append(entity_id)
        if run_id is not None:
            clauses.append("ea.run_id = ?")
            params.append(run_id)
        if observation_id is not None:
            clauses.append("ea.observation_id = ?")
            params.append(observation_id)
        if object_label is not None:
            clauses.append("e.object_label = ?")
            params.append(object_label.strip().lower())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        sql = f"""
            SELECT ea.*
            FROM entity_appearances ea
            JOIN entities e ON e.entity_id = ea.entity_id
            {where_sql}
            ORDER BY ea.timestamp_sec ASC, ea.appearance_id ASC
            LIMIT ?
        """
        with db_session(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_appearance(row) for row in rows]

    # --- Dashboard & Health Aggregates ---

    def get_dashboard_counts(self) -> dict[str, Any]:
        """Compute exact aggregate counts and severity breakdown from SQLite."""
        with db_session(self.db_path) as conn:
            total_patrols = int(conn.execute("SELECT COUNT(*) FROM patrol_runs").fetchone()[0])
            total_frames = int(conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0])
            total_observations = int(conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0])
            total_events = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            total_alerts = int(conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0])
            total_suppressed_alerts = int(
                conn.execute("SELECT COALESCE(SUM(suppressed_count), 0) FROM alerts").fetchone()[0]
            )
            sev_rows = conn.execute(
                "SELECT severity, COUNT(*) AS cnt FROM alerts GROUP BY severity"
            ).fetchall()
            severity_breakdown = {"critical": 0, "high": 0, "medium": 0, "low": 0}
            for row in sev_rows:
                severity_breakdown[str(row["severity"])] = int(row["cnt"])
        return {
            "total_patrols": total_patrols,
            "total_frames": total_frames,
            "total_observations": total_observations,
            "total_events": total_events,
            "total_alerts": total_alerts,
            "total_suppressed_alerts": total_suppressed_alerts,
            "severity_breakdown": severity_breakdown,
        }

    def check_health(self) -> dict[str, bool]:
        """Verify SQLite connectivity and FTS5 table availability."""
        with db_session(self.db_path) as conn:
            conn.execute("SELECT 1").fetchone()
            fts_tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('events_fts', 'observations_fts')"
                ).fetchall()
            }
        return {
            "database_ok": True,
            "fts5_ok": {"events_fts", "observations_fts"}.issubset(fts_tables),
        }
