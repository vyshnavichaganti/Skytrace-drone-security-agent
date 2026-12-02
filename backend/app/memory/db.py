"""SQLite + FTS5 database initialization and connection management."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Union


class EventMemoryError(Exception):
    """Base exception for event memory persistence failures."""


class DatabaseIntegrityError(EventMemoryError):
    """Raised when a foreign key, unique, or schema constraint is violated."""


class RecordNotFoundError(EventMemoryError):
    """Raised when a requested record does not exist."""


class InvalidAlertTransitionError(EventMemoryError):
    """Raised when an operator alert status transition is not allowed."""


class DatabaseOperationError(EventMemoryError):
    """Raised for unexpected SQLite operational failures."""


SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS patrol_runs (
        run_id TEXT PRIMARY KEY,
        video_path TEXT NOT NULL,
        video_origin TEXT NOT NULL,
        telemetry_origin TEXT NOT NULL,
        fps_source REAL NOT NULL,
        fps_analyzed REAL NOT NULL,
        started_at TEXT NOT NULL,
        completed_at TEXT,
        status TEXT NOT NULL,
        pipeline_metrics_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS telemetry_samples (
        sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL,
        timestamp_sec REAL NOT NULL,
        lat REAL,
        lon REAL,
        local_x_m REAL,
        local_y_m REAL,
        alt_m REAL,
        heading_deg REAL,
        speed_mps REAL,
        battery_pct REAL,
        camera_zone_hint TEXT,
        data_origin TEXT NOT NULL,
        FOREIGN KEY (run_id) REFERENCES patrol_runs(run_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS frames (
        frame_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        frame_index INTEGER NOT NULL,
        timestamp_sec REAL NOT NULL,
        wall_ts_utc TEXT,
        telemetry_sample_id INTEGER,
        telemetry_quality TEXT NOT NULL,
        keyframe_path TEXT,
        width INTEGER,
        height INTEGER,
        FOREIGN KEY (run_id) REFERENCES patrol_runs(run_id) ON DELETE CASCADE,
        FOREIGN KEY (telemetry_sample_id) REFERENCES telemetry_samples(sample_id) ON DELETE SET NULL,
        UNIQUE (run_id, frame_index)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS detections (
        detection_id TEXT PRIMARY KEY,
        frame_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        tracker_id INTEGER,
        class_name TEXT NOT NULL,
        confidence REAL NOT NULL,
        confidence_tier TEXT NOT NULL,
        x1 REAL NOT NULL,
        y1 REAL NOT NULL,
        x2 REAL NOT NULL,
        y2 REAL NOT NULL,
        zone_id TEXT,
        descriptor_json TEXT,
        FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE,
        FOREIGN KEY (run_id) REFERENCES patrol_runs(run_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tracks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL,
        tracker_id INTEGER NOT NULL,
        identity_scope TEXT NOT NULL,
        class_name TEXT NOT NULL,
        first_ts_sec REAL NOT NULL,
        last_ts_sec REAL NOT NULL,
        frame_count INTEGER NOT NULL,
        gap_count INTEGER NOT NULL,
        continuity_score REAL NOT NULL,
        FOREIGN KEY (run_id) REFERENCES patrol_runs(run_id) ON DELETE CASCADE,
        UNIQUE (run_id, tracker_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS vlm_analyses (
        vlm_id TEXT PRIMARY KEY,
        frame_id TEXT NOT NULL,
        provider TEXT NOT NULL,
        status TEXT NOT NULL,
        scene_summary TEXT NOT NULL DEFAULT '',
        observed_activity TEXT NOT NULL DEFAULT '',
        attributes_json TEXT NOT NULL DEFAULT '[]',
        latency_ms REAL,
        error_message TEXT,
        FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
        event_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        tracker_id INTEGER,
        primary_class TEXT NOT NULL,
        zone_id TEXT NOT NULL,
        start_ts_sec REAL NOT NULL,
        end_ts_sec REAL NOT NULL,
        duration_sec REAL NOT NULL,
        confidence REAL NOT NULL,
        evidence_quality TEXT NOT NULL,
        degradation_flags_json TEXT NOT NULL DEFAULT '[]',
        review_status TEXT NOT NULL DEFAULT 'unreviewed',
        summary_text TEXT NOT NULL DEFAULT '',
        dna_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (run_id) REFERENCES patrol_runs(run_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS event_frames (
        event_id TEXT NOT NULL,
        frame_id TEXT NOT NULL,
        PRIMARY KEY (event_id, frame_id),
        FOREIGN KEY (event_id) REFERENCES events(event_id) ON DELETE CASCADE,
        FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS alerts (
        alert_id TEXT PRIMARY KEY,
        event_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        rule_id TEXT NOT NULL,
        severity TEXT NOT NULL,
        status TEXT NOT NULL,
        suppressed_count INTEGER NOT NULL DEFAULT 0,
        cooldown_until_ts REAL,
        rule_trace_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        FOREIGN KEY (event_id) REFERENCES events(event_id) ON DELETE CASCADE,
        FOREIGN KEY (run_id) REFERENCES patrol_runs(run_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS alert_incident_workflows (
        alert_id TEXT PRIMARY KEY,
        status TEXT NOT NULL CHECK (
            status IN ('ACTIVE', 'ACKNOWLEDGED', 'INVESTIGATING', 'RESOLVED')
        ),
        acknowledged_at TEXT,
        investigating_at TEXT,
        resolved_at TEXT,
        investigation_note TEXT NOT NULL DEFAULT '',
        updated_at TEXT NOT NULL,
        FOREIGN KEY (alert_id) REFERENCES alerts(alert_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS alert_incident_history (
        history_id INTEGER PRIMARY KEY AUTOINCREMENT,
        alert_id TEXT NOT NULL,
        previous_status TEXT NOT NULL CHECK (
            previous_status IN ('ACTIVE', 'ACKNOWLEDGED', 'INVESTIGATING')
        ),
        new_status TEXT NOT NULL CHECK (
            new_status IN ('ACKNOWLEDGED', 'INVESTIGATING', 'RESOLVED')
        ),
        note TEXT NOT NULL DEFAULT '',
        changed_at TEXT NOT NULL,
        FOREIGN KEY (alert_id) REFERENCES alerts(alert_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS event_reviews (
        review_id TEXT PRIMARY KEY,
        event_id TEXT NOT NULL,
        previous_status TEXT NOT NULL,
        new_status TEXT NOT NULL,
        reviewer TEXT NOT NULL,
        notes TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        FOREIGN KEY (event_id) REFERENCES events(event_id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_telemetry_run_ts ON telemetry_samples(run_id, timestamp_sec)",
    "CREATE INDEX IF NOT EXISTS idx_frames_run_ts ON frames(run_id, timestamp_sec)",
    "CREATE INDEX IF NOT EXISTS idx_detections_frame ON detections(frame_id)",
    "CREATE INDEX IF NOT EXISTS idx_events_run_zone ON events(run_id, zone_id, start_ts_sec)",
    "CREATE INDEX IF NOT EXISTS idx_events_review ON events(review_status)",
    "CREATE INDEX IF NOT EXISTS idx_alerts_event ON alerts(event_id)",
    "CREATE INDEX IF NOT EXISTS idx_alerts_run_rule ON alerts(run_id, rule_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_reviews_event ON event_reviews(event_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_alert_incident_history_alert ON alert_incident_history(alert_id, history_id)",
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
        event_id UNINDEXED,
        run_id UNINDEXED,
        zone_id,
        primary_class,
        rule_id,
        summary_text,
        vlm_text,
        review_notes,
        tokenize='porter unicode61'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS observations (
        observation_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        frame_id TEXT NOT NULL,
        timestamp_sec REAL NOT NULL,
        source_type TEXT NOT NULL,
        object_label TEXT NOT NULL,
        attributes_json TEXT NOT NULL DEFAULT '{}',
        color TEXT,
        vehicle_make_model TEXT,
        bbox_json TEXT,
        confidence REAL,
        confidence_tier TEXT,
        tracker_id INTEGER,
        detection_id TEXT,
        description TEXT NOT NULL DEFAULT '',
        zone_id TEXT,
        uncertainty_json TEXT NOT NULL DEFAULT '[]',
        descriptor_json TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (run_id) REFERENCES patrol_runs(run_id) ON DELETE CASCADE,
        FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE,
        FOREIGN KEY (detection_id) REFERENCES detections(detection_id) ON DELETE SET NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS entities (
        entity_id TEXT PRIMARY KEY,
        object_label TEXT NOT NULL,
        identity_status TEXT NOT NULL,
        canonical_attributes_json TEXT NOT NULL DEFAULT '{}',
        first_seen_ts_sec REAL NOT NULL,
        last_seen_ts_sec REAL NOT NULL,
        visit_count INTEGER NOT NULL DEFAULT 1,
        patrol_ids_json TEXT NOT NULL DEFAULT '[]',
        frame_ids_json TEXT NOT NULL DEFAULT '[]',
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS entity_appearances (
        appearance_id TEXT PRIMARY KEY,
        entity_id TEXT NOT NULL,
        observation_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        frame_id TEXT NOT NULL,
        timestamp_sec REAL NOT NULL,
        match_kind TEXT NOT NULL,
        identity_confidence REAL NOT NULL,
        explanation TEXT NOT NULL,
        FOREIGN KEY (entity_id) REFERENCES entities(entity_id) ON DELETE CASCADE,
        FOREIGN KEY (observation_id) REFERENCES observations(observation_id) ON DELETE CASCADE,
        FOREIGN KEY (run_id) REFERENCES patrol_runs(run_id) ON DELETE CASCADE,
        FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_obs_run_ts ON observations(run_id, timestamp_sec)",
    "CREATE INDEX IF NOT EXISTS idx_obs_frame ON observations(frame_id)",
    "CREATE INDEX IF NOT EXISTS idx_obs_label ON observations(object_label)",
    "CREATE INDEX IF NOT EXISTS idx_entities_label ON entities(object_label)",
    "CREATE INDEX IF NOT EXISTS idx_appearances_entity ON entity_appearances(entity_id, timestamp_sec)",
    "CREATE INDEX IF NOT EXISTS idx_appearances_run ON entity_appearances(run_id, timestamp_sec)",
    """
    CREATE TRIGGER IF NOT EXISTS trg_entities_person_single_patrol_insert
    BEFORE INSERT ON entities
    WHEN lower(NEW.object_label) = 'person' AND json_array_length(NEW.patrol_ids_json) > 1
    BEGIN
        SELECT RAISE(ABORT, 'Privacy constraint violation: person entities cannot span multiple patrols');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_entities_person_single_patrol_update
    BEFORE UPDATE ON entities
    WHEN lower(NEW.object_label) = 'person' AND json_array_length(NEW.patrol_ids_json) > 1
    BEGIN
        SELECT RAISE(ABORT, 'Privacy constraint violation: person entities cannot span multiple patrols');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_appearances_person_single_patrol_insert
    BEFORE INSERT ON entity_appearances
    WHEN EXISTS (
        SELECT 1 FROM entities e
        WHERE e.entity_id = NEW.entity_id AND lower(e.object_label) = 'person'
    ) AND EXISTS (
        SELECT 1 FROM entity_appearances ea
        WHERE ea.entity_id = NEW.entity_id AND ea.run_id != NEW.run_id
    )
    BEGIN
        SELECT RAISE(ABORT, 'Privacy constraint violation: person appearances cannot span multiple patrols');
    END
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS observations_fts USING fts5(
        observation_id UNINDEXED,
        run_id UNINDEXED,
        frame_id UNINDEXED,
        source_type,
        object_label,
        color,
        vehicle_make_model,
        zone_id,
        description,
        attributes_text,
        tokenize='porter unicode61'
    )
    """,
)


_WAL_PATHS: set[str] = set()


def get_connection(db_path: Union[Path, str]) -> sqlite3.Connection:
    """Open a configured SQLite connection with foreign keys, busy timeout, and WAL mode enabled."""
    is_memory = str(db_path) == ":memory:"
    target = ":memory:" if is_memory else str(Path(db_path))
    if not is_memory:
        parent = Path(target).parent
        if not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    if not is_memory:
        if target not in _WAL_PATHS:
            conn.execute("PRAGMA journal_mode = WAL;")
            _WAL_PATHS.add(target)
        conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


@contextmanager
def db_session(db_path: Union[Path, str]) -> Iterator[sqlite3.Connection]:
    """Provide a transactional SQLite connection and close it cleanly on exit."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except sqlite3.IntegrityError as exc:
        conn.rollback()
        raise DatabaseIntegrityError(str(exc)) from exc
    except sqlite3.Error as exc:
        conn.rollback()
        raise DatabaseOperationError(str(exc)) from exc
    finally:
        conn.close()


def init_db(db_path: Union[Path, str]) -> None:
    """Initialize all normalized tables, indexes, and FTS5 virtual tables."""
    with db_session(db_path) as conn:
        if str(db_path) != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
        for statement in SCHEMA_STATEMENTS:
            conn.execute(statement)
