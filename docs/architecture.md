# SKYTRACE — System Architecture

**Document Status:** Milestone 1 (Architecture & Specification)  
**Target System:** SKYTRACE — Drone Security Analyst Agent  

---

## 1. Architectural Overview

SKYTRACE follows a **layered, deterministic-core, evidence-first architecture** with strict separation between:

1. **Perception & Telemetry Ingestion** (probabilistic CV/VLM sensors + simulated/ingested drone telemetry).
2. **Correlation & Deterministic Alerting** (pure Python temporal grouping, zone geometry, and rule evaluation).
3. **Event DNA Memory Layer** (normalized SQLite + FTS5 provenance store).
4. **Analyst Agent Layer** (single LangChain tool-calling agent restricted to read-only evidence retrieval).
5. **Presentation Layer** (FastAPI REST/JSON backend + React/Vite analyst dashboard).

```mermaid
flowchart TD
    V["Drone Video (data/videos)"] --> VI["Video Ingest & Frame Indexer"]
    T["Simulated Telemetry (data/simulated)"] --> TS["Telemetry Loader & Synchronizer"]

    VI --> DET["YOLO Detector + Intra-Clip Tracker"]
    VI --> VLM["Modular VLM Provider (Gemini / Fallback)"]

    DET --> CORR["Temporal Event Correlator & Zone Mapper"]
    TS --> CORR
    VLM --> CORR

    CORR --> RULES["Deterministic Python Alert Engine"]
    CORR --> DNA["Event DNA Assembler"]
    RULES --> DNA

    DNA --> DB["SQLite + FTS5 Event Memory"]
    DB --> API["FastAPI Backend API"]
    DB --> AGENT["LangChain Analyst Agent (Read-Only Tools)"]
    AGENT --> API

    API --> UI["React + Vite Security Dashboard"]
    UI -->|HITL Review| API
```

### Repository Module Mapping (Preserving Existing Structure)

```text
SKYTRACE/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI entrypoint, lifespan, CORS, router mounting
│   │   ├── config.py                # Pydantic settings (.env), paths, thresholds
│   │   ├── logging_config.py        # Structured JSON/console logging & correlation IDs
│   │   ├── schemas.py               # Shared Pydantic v2 domain & API models (Event DNA)
│   │   ├── api/                     # FastAPI route handlers (runs, events, alerts, agent, health)
│   │   ├── perception/              # Video ingest, YOLO detection, ByteTrack/BoT-SORT, VLM client
│   │   ├── telemetry/               # Telemetry simulator, CSV/JSON loader, timestamp synchronizer
│   │   ├── event_engine/            # Zone definitions, temporal correlator, descriptor similarity
│   │   ├── alerts/                  # Deterministic rule definitions, cooldown/dedup state machine
│   │   ├── memory/                  # SQLite connection, DDL, FTS5 indexing, Event DNA DAO
│   │   └── agents/                  # LangChain analyst agent, typed retrieval tools, fallback
│   └── requirements.txt
├── frontend/                        # React + Vite + TypeScript dashboard
├── data/
│   ├── videos/                      # Real or sample drone video inputs (read-only inputs)
│   └── simulated/                   # Simulated patrol telemetry & zone configs
├── tests/                           # Pytest unit, integration, and agent grounding tests
├── docs/                            # feature_spec.md, architecture.md, design_decisions.md
├── report/                          # Experiment benchmarks & final technical report
└── demo/                            # Recorded walkthroughs & sample patrol outputs
```

---

## 2. End-to-End Data Flow (Video + Telemetry to Alerts)

```mermaid
sequenceDiagram
    participant Op as Operator / API
    participant Pipe as Patrol Pipeline Orchestrator
    participant Vid as Video & Perception
    participant Tel as Telemetry Sync
    participant Corr as Event Correlator
    participant Rule as Alert Engine
    participant Mem as SQLite + FTS5 Store

    Op->>Pipe: Start Patrol Run (video_path, telemetry_path or sim_profile, zone_config)
    Pipe->>Mem: Create patrol_runs row (run_id, data_origin flags)
    Pipe->>Tel: Load or generate telemetry timeline
    Pipe->>Vid: Sample frames at target_fps
    loop For each sampled frame
        Vid->>Vid: Run YOLO detection + tracker (run-scoped tracker_id)
        Vid->>Tel: Sync frame timestamp -> TelemetrySnapshot (matched / interpolated / missing)
        Vid->>Mem: Persist frame, telemetry link, detections, track state
    end
    Pipe->>Corr: Group frames/tracks into temporal Events + Zone occupancy
    Corr->>Vid: Request selective VLM analysis on event keyframes (with fallback)
    Corr->>Mem: Query prior events for visual_similarity_candidates (uncertain)
    Corr->>Rule: Evaluate deterministic rules + cooldown state
    Rule-->>Corr: AlertDecision(s) + rule_trace + suppressed duplicates
    Corr->>Mem: Persist Event DNA, Alerts, and update FTS5 index
    Mem-->>Op: PatrolRunSummary (events, alerts, evidence_quality, metrics)
```

### Key Pipeline Stages

1. **Frame Indexing:** Every sampled frame receives a deterministic `frame_id`, `media_timestamp_sec`, optional `wall_timestamp_utc`, and artifact keyframe path (saved only for keyframes/event windows to limit disk footprint).
2. **Detection & Intra-Clip Tracking:**
   - YOLO extracts bounding boxes `[x1, y1, x2, y2]` (normalized `0..1`), `class_name`, `confidence`, and `confidence_tier` (`high` vs `low_confidence_candidate`).
   - Tracker maintains `tracker_id` within a single `run_id`. Track continuity metrics (`track_age_frames`, `gap_frames`, `id_switch_risk`) are captured per tracklet.
3. **Telemetry Synchronization:**
   - Each frame's `media_timestamp_sec` is aligned to `telemetry_samples` using binary search (`bisect`).
   - Within `<= 0.5s`: `matched`; within `(0.5s, 2.0s]` bounded by two samples: linear pose interpolation (`interpolated`); otherwise: `missing` with no fabricated GPS/altitude values.
4. **Zone Projection & Temporal Correlation:**
   - Bounding-box bottom-center `(cx, y2)` is tested against configured zone polygons (`point_in_polygon`).
   - Consecutive observations sharing `(tracker_id, zone_id)` within `max_track_gap_sec` merge into one `Event` window `[start_ts, end_ts]`.
5. **Selective VLM Contextualization:**
   - Runs only on representative keyframes (entry frame, peak-confidence frame, or mid-event frame) rather than every frame, keeping latency and token usage bounded.
   - Failures trigger `MockFallbackVLMProvider` without aborting correlation.
6. **Deterministic Alert Evaluation:**
   - Rules run purely over structured event metrics (`dwell_sec`, `frame_count`, `high_conf_ratio`, `zone.restriction_level`, `stationary_displacement`, `site_hours_mode`).
   - Produces `alerts` with `rule_trace` and manages cooldown deduplication.
7. **Event DNA Persistence & FTS5 Indexing:**
   - Relational records + assembled `event_dna` JSON + FTS5 document are committed atomically per event/run.

---

## 3. Event DNA Architecture

**Event DNA** is the central invariant of SKYTRACE: every security event carries a self-contained, auditable provenance bundle linking observation, context, decision logic, and human review.

### Logical Structure

```json
{
  "event_id": "evt_20261201_0004",
  "run_id": "run_patrol_01",
  "data_origin": {
    "video_source": "observed_video",
    "telemetry_source": "simulated_telemetry"
  },
  "temporal": {
    "start_ts_sec": 14.5,
    "end_ts_sec": 33.0,
    "duration_sec": 18.5,
    "start_utc": "2026-12-01T08:45:14Z",
    "end_utc": "2026-12-01T08:45:33Z"
  },
  "source_frame_ids": ["run_patrol_01_f000029", "..."],
  "keyframes": [
    {
      "frame_id": "run_patrol_01_f000035",
      "role": "peak_confidence",
      "image_path": "artifacts/keyframes/run_patrol_01_f000035.jpg"
    }
  ],
  "detections": {
    "primary_class": "person",
    "observation_count": 37,
    "high_conf_count": 34,
    "low_conf_count": 3,
    "mean_confidence": 0.81,
    "max_confidence": 0.92,
    "model": "yolov8n.pt"
  },
  "tracking": {
    "identity_scope": "intra_clip_tracker",
    "tracker_id": 7,
    "track_continuity_score": 0.91,
    "track_gaps": 1,
    "visual_similarity_candidates": [
      {
        "candidate_event_id": "evt_20261130_0012",
        "candidate_tracker_id": 3,
        "similarity_score": 0.78,
        "method": "hsv_aspect_descriptor",
        "is_identity_verified": false,
        "disclaimer": "Visual similarity only; does not establish physical identity."
      }
    ]
  },
  "telemetry": {
    "telemetry_quality": "matched",
    "sample_ids": [29, 30, 31],
    "mean_altitude_m": 24.5,
    "lat": 37.4219,
    "lon": -122.0840,
    "heading_deg": 142.0,
    "drone_speed_mps": 0.4
  },
  "zone": {
    "zone_id": "zone_restricted_yard",
    "zone_label": "Restricted Server Yard",
    "restriction_level": "restricted",
    "coordinate_frame": "image_normalized"
  },
  "vlm_context": {
    "status": "ok",
    "provider": "gemini-2.5-flash",
    "scene_summary": "A person wearing a dark jacket is standing near the gated fence.",
    "salient_attributes": ["dark_jacket", "near_fence"],
    "attribute_certainty": "visual_attribute_uncertain"
  },
  "rule_evaluation": {
    "triggered": true,
    "rule_id": "RULE_LOITERING",
    "rule_version": "1.0",
    "thresholds": { "min_dwell_sec": 15.0, "max_displacement_norm": 0.12 },
    "observed": { "dwell_sec": 18.5, "net_displacement_norm": 0.04 },
    "reason": "Tracked person remained in Restricted Server Yard for 18.5s (>= 15.0s) with net displacement 0.04 (<= 0.12)."
  },
  "confidence_and_quality": {
    "overall_confidence": 0.86,
    "evidence_quality": "high",
    "degradation_flags": []
  },
  "alert_history": [
    {
      "alert_id": "alt_0002",
      "severity": "high",
      "status": "active",
      "suppressed_duplicates": 2,
      "created_at": "2026-12-01T08:45:33Z"
    }
  ],
  "review_status": {
    "current_status": "unreviewed",
    "history": []
  }
}
```

### Identity & Provenance Rules in Event DNA

- **Intra-Clip Tracker Identity (`identity_scope="intra_clip_tracker"`):** Valid only within continuous tracking in one `run_id`. Track gaps or occlusions reduce `track_continuity_score`.
- **Cross-Clip Similarity (`visual_similarity_candidates`):** Explicitly flagged `is_identity_verified: false` with a mandatory non-identity disclaimer. The agent and UI must phrase matches as *"visually similar candidate (score 0.78)"*, never *"the exact same vehicle/person"*.
- **Evidence Quality Grading:** Computed deterministically (`high` | `medium` | `low` | `degraded`) from detection confidence ratio, track continuity, telemetry sync quality, and VLM availability.

---

## 4. Database Architecture (SQLite + FTS5)

SQLite runs in `WAL` mode with `PRAGMA foreign_keys = ON`.

### Normalized Core Tables
1. `patrol_runs`: `run_id` (PK), `video_path`, `video_origin`, `telemetry_origin`, `fps_source`, `fps_analyzed`, `started_at`, `completed_at`, `status`, `pipeline_metrics_json`.
2. `telemetry_samples`: `sample_id` (PK), `run_id` (FK), `timestamp_sec`, `lat`, `lon`, `local_x_m`, `local_y_m`, `alt_m`, `heading_deg`, `speed_mps`, `battery_pct`, `data_origin`.
3. `frames`: `frame_id` (PK), `run_id` (FK), `frame_index`, `timestamp_sec`, `wall_ts_utc`, `telemetry_sample_id` (FK nullable), `telemetry_quality`, `keyframe_path`, `width` (nullable for text frames), `height` (nullable for text frames).
4. `detections`: `detection_id` (PK), `frame_id` (FK), `run_id` (FK), `tracker_id` (nullable), `class_name`, `confidence`, `confidence_tier`, `x1`, `y1`, `x2`, `y2`, `zone_id`, `descriptor_blob`.
5. `tracks`: `id` (PK), `run_id` (FK), `tracker_id`, `class_name`, `first_ts_sec`, `last_ts_sec`, `frame_count`, `gap_count`, `continuity_score`.
6. `vlm_analyses`: `vlm_id` (PK), `frame_id` (FK), `provider`, `status`, `scene_summary`, `observed_activity`, `attributes_json`, `latency_ms`, `error_message`.
7. `observations`: `observation_id` (PK), `run_id` (FK), `frame_id` (FK), `timestamp_sec`, `source_type` (`visual` | `text`), `object_label`, `attributes_json`, `color`, `vehicle_make_model`, `bbox_json`, `confidence`, `confidence_tier`, `tracker_id`, `detection_id` (FK nullable), `description`, `zone_id`, `uncertainty_json`, `descriptor_json`, `created_at`.
8. `entities`: `entity_id` (PK), `object_label`, `identity_status`, `canonical_attributes_json`, `first_seen_ts_sec`, `last_seen_ts_sec`, `visit_count`, `patrol_ids_json`, `frame_ids_json`, `updated_at`.
9. `entity_appearances`: `appearance_id` (PK), `entity_id` (FK), `observation_id` (FK), `run_id` (FK), `frame_id` (FK), `timestamp_sec`, `match_kind`, `identity_confidence`, `explanation`.
10. `events`: `event_id` (PK), `run_id` (FK), `tracker_id`, `primary_class`, `zone_id`, `start_ts_sec`, `end_ts_sec`, `duration_sec`, `confidence`, `evidence_quality`, `degradation_flags_json`, `review_status`, `dna_json`, `created_at`.
11. `event_frames`: `(event_id, frame_id)` composite PK linking every contributing frame cleanly.
12. `alerts`: `alert_id` (PK), `event_id` (FK), `run_id` (FK), `rule_id`, `severity`, `status`, `suppressed_count`, `cooldown_until_ts`, `rule_trace_json`, `created_at`.
13. `event_reviews`: `review_id` (PK), `event_id` (FK), `previous_status`, `new_status`, `reviewer`, `notes`, `created_at` (append-only audit log).
14. `alert_incident_workflows`: optional operator-managed lifecycle row created on an alert's first transition, with current status, `acknowledged_at`, `investigating_at`, `resolved_at`, investigation note and `updated_at`.
15. `alert_incident_history`: transition history keyed to the alert, recording previous/new operator status, note and change timestamp.

The two operator-workflow tables are added through additive initialization (`CREATE TABLE IF NOT EXISTS`); existing alert, event and review tables are not recreated. Before the first transition, operator status is returned as `ACTIVE` from the generated alert's creation time; a workflow row is materialized on the first transition. Generated `alerts.status`, operator lifecycle status, and `events.review_status` are separate state domains.

### Full-Text Search (`events_fts` & `observations_fts`)
- `events_fts`: FTS5 virtual table over `zone_id`, `primary_class`, `rule_id`, `summary_text`, `vlm_text`, `review_notes`.
- `observations_fts`: FTS5 virtual table over `source_type`, `object_label`, `color`, `vehicle_make_model`, `zone_id`, `description`, `attributes_text`.
- Both FTS5 tables are synchronized inside repository write transactions, with `_sanitize_fts_query` safely escaping operators/punctuation and supporting hyphenated/alphanumeric equivalence (`F150` ↔ `F-150`).

### Database Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    PATROL_RUNS ||--o{ TELEMETRY_SAMPLES : "captures"
    PATROL_RUNS ||--o{ FRAMES : "indexes"
    TELEMETRY_SAMPLES ||--o{ FRAMES : "syncs_to"
    FRAMES ||--o{ DETECTIONS : "contains"
    FRAMES ||--o{ OBSERVATIONS : "yields"
    FRAMES ||--o{ VLM_ANALYSES : "contextualizes"
    PATROL_RUNS ||--o{ TRACKS : "tracks_intra_clip"
    PATROL_RUNS ||--o{ EVENTS : "correlates"
    EVENTS }o--o{ FRAMES : "event_frames"
    ENTITIES ||--o{ ENTITY_APPEARANCES : "links"
    OBSERVATIONS ||--o{ ENTITY_APPEARANCES : "evidences"
    EVENTS ||--o{ ALERTS : "triggers"
    EVENTS ||--o{ EVENT_REVIEWS : "audits"
```

---

## 4b. Unified Perception & Entity Intelligence (`Milestone 5`)

```mermaid
flowchart TD
    V["Visual Pipeline (OpenCV + YOLO + Track + VLM)"] --> UA["visual_to_unified_observations"]
    T["Text Scenarios (data/simulated/scenarios)"] --> TP["parse_frame_description (text_perceiver.py)"]
    UA --> UO["UnifiedObservation Contract"]
    TP --> UO
    UO --> OBS["observations + observations_fts (SQLite)"]
    UO --> ET["EntityTracker (entity_tracker.py)"]
    ET -->|Same run + tracker_id| CT["confirmed_track_identity"]
    ET -->|Attribute/Descriptor Match| CM["candidate_historical_match (is_identity_verified=false)"]
    ET -->|No Match / Unknown| UE["unverified_entity"]
    CT & CM & UE --> ENT["entities + entity_appearances (SQLite)"]
```

- **Text vs. Visual Parity:** Visual perception provides normalized `bbox` and detector `confidence`, whereas deterministic text perception leaves `bbox=None` and `confidence=None` while extracting explicit attributes (`color`, `vehicle_make_model`, `clothing`, `activity`, `zone_id`, `lighting`) and uncertainty notes.
- **Entity Identity Guardrails:** Candidate historical matching scores compatible attributes (`object_label`, `color`, `vehicle_make_model`, `vehicle_type`, `clothing`, `descriptor` cosine similarity, `zone_id`) with strict conflict rejection (e.g., mismatched colors) and caps `identity_confidence <= 0.90`. Cross-run or non-tracked matches are never escalated to verified physical identity.

---

## 4c. Temporal Event Intelligence, Rules & Alert Lifecycle (`Milestone 6`)

```mermaid
flowchart LR
    UO["UnifiedObservation (visual or text)"] --> ZM["ZoneManager (zones.yaml)"]
    UO --> ET["EntityTracker"]
    UO --> TS["TelemetrySynchronizer"]
    ZM & ET & TS --> CORR["TemporalEventCorrelator"]
    CORR --> DNA["EventDNA + SecurityEvent (upsert_event)"]
    DNA --> AE["AlertEngine (rules.yaml)"]
    AE -->|New trigger| AL["alerts table + rule_trace"]
    AE -->|Active cooldown / same event| SUP["suppressed_count += 1"]
```

- **Incremental Correlation:** Observations sharing `(run_id, zone_id, track_or_entity_key)` within `max_event_gap_sec` update one continuous `SecurityEvent` via `upsert_event` rather than creating per-frame duplicate events.
- **Alert Lifecycle & Cooldowns:** `AlertEngine` evaluates all four deterministic YAML-configured rules (`RULE_RESTRICTED_ZONE_ENTRY`, `RULE_LOITERING`, `RULE_AFTER_HOURS_ACTIVITY`, `RULE_REPEAT_ENTRY`) and stores full provenance (`observation_ids`, `frame_ids`, `thresholds`, `observed`, `uncertainty_notes`) in `Alert.rule_trace`, suppressing repeat triggers per `(event_id, rule_id)` and `(run_id, rule_id, zone_id, subject_key)` until `cooldown_until_ts`.
- **Conservative Missing-Data Guard:** Missing zones (`zone_unassigned`), unknown objects, low-confidence-only visual detections, and absent time-of-day evidence do not generate false-certainty security alerts.

---

## 5. Analyst Agent Retrieval Strategy (`backend/app/agents/`)

SKYTRACE uses a **single LangGraph `StateGraph` analyst agent** (`analyst_agent.py`) rather than a multi-agent swarm, keeping workflow state explicit, read-only, and testable offline.

```mermaid
flowchart TD
    Q["User Question + ConversationTurn History"] --> C["1. classify_question (intent + greeting/clarification + follow-up)"]
    C -->|greeting_or_help / clarification_needed| R_SKIP["2. Skip DB Tools (tool_calls = empty)"]
    C -->|Security query| R["2. retrieve_evidence (6 Read-Only Tools over SQLite/FTS5)"]
    R_SKIP --> V["3. validate_evidence (sufficiency + degradation checks)"]
    R --> V
    V --> G["4. generate_answer (Gemini LLM or Deterministic Fallback)"]
    G --> CV["5. validate_citations (reject hallucinated IDs + enforce identity caveats)"]
    CV --> REC["6. build_recommended_actions (advisory, requires_human_authorization=true)"]
    REC --> RESP["AnalystResponse (answer + cited IDs + recommended_actions + uncertainty_notes)"]
```

### Read-Only Tools & Grounding Protocol

1. **Six Read-Only Retrieval Tools (`tools.py`):** `search_frames`, `query_events`, `get_entity_history`, `get_event_dna`, `get_alerts`, and `summarize_patrol` (also exposed as LangChain `StructuredTool`s via `as_langchain_tools()`).
2. **Evidence Before Generation:** `retrieve_evidence` always runs before `generate_answer` and populates `valid_event_ids`, `valid_frame_ids`, `valid_observation_ids`, and `valid_alert_ids` directly from SQLite.
3. **Citation & Identity Guardrails (`validate_citations`):** Any `evt_*`, `alt_*`, or `*_f*` ID emitted by an LLM that is absent from retrieved evidence triggers automatic rejection and fallback to verified deterministic synthesis. Cross-patrol entity references always include an explicit unverified-identity disclaimer.
4. **Hierarchical Memory (`summarizer.py`):** `HierarchicalSummarizer` derives frame-level, minute-level, hour-level, event-level, and one-sentence patrol summaries without replacing raw observations or events.
5. **Deterministic Fallback:** When `GEMINI_API_KEY` is missing or an LLM call fails, `SecurityAnalystAgent` executes deterministic intent routing and template-based evidence synthesis (`mode_used="deterministic_fallback"`).

---

## 6. Failure Handling, Safety & Observability

| Failure Mode | Detection | System Response | Impact on Event DNA |
|---|---|---|---|
| **Missing / corrupt telemetry** | File absent, parse error, or sync delta > 2.0s | Continue video pipeline; mark `telemetry_quality="missing"` | `degradation_flags += ["missing_telemetry"]`; quality downgraded |
| **VLM API timeout / quota / missing key** | Timeout (10s), HTTP 429/5xx, empty env key | Circuit breaker trips after 3 consecutive errors; use `MockFallbackVLMProvider` | `vlm_context.status="fallback"`; `degradation_flags += ["vlm_fallback"]` |
| **LLM Agent failure / rate limit** | LangChain invocation exception or missing key | Execute deterministic tool-backed summary responder | Response marks `agent_mode="deterministic_fallback"` |
| **Duplicate / jittery detections** | Same `(rule_id, zone_id, tracker_id)` within cooldown | Suppress alert creation, increment `suppressed_count` | Recorded in `alert_history` for audit |
| **Low-confidence detection** | `0.25 <= conf < 0.45` | Logged as `low_confidence_candidate`; excluded from triggering critical alerts alone | Preserved in `detections` for analyst inspection |
| **Corrupt video frame** | `cap.read()` returns `False` mid-stream | Log warning, skip/terminate stream cleanly after N retries | `patrol_runs.pipeline_metrics_json` records dropped frame count |

### Observability
- **Structured Logging:** Every pipeline step logs `run_id`, `stage`, `duration_ms`, and outcome.
- **Health & Readiness:** `GET /health` checks SQLite connectivity, FTS5 availability, LLM configuration status (`llm_configured`, `analyst_mode`), and available simulated scenarios count (without leaking keys).
- **Run Diagnostics:** `GET /api/patrols/{run_id}` returns `frames_count`, `observations_count`, `events_count`, `alerts_count`, `suppressed_alerts_count`, `severity_breakdown`, persisted intra-clip track summaries, and deterministic `one_sentence_summary` alongside the stored `PatrolRun` record.

---

## 7. API & Frontend Interface Contract

### Implemented FastAPI Endpoints (`backend/app/api/routes.py`, `backend/app/main.py`)
- `GET /health` — SQLite + FTS5 readiness, `analyst_mode` (`gemini_llm` vs `deterministic_fallback`), and available simulated scenarios count.
- `GET /api/dashboard/summary` — Aggregate counts, severity breakdown, recent alerts/patrols, available scenarios, and persisted telemetry summary for the latest patrol in the returned recent-patrol list (up to 10 patrols).
- `GET /api/patrols` & `GET /api/patrols/{run_id}` — List patrol runs and inspect run-level summary counts and persisted track evidence, including available first/last observed frames, appearance counts, and continuity metrics.
- `GET /api/patrols/{run_id}/frames` — Ordered indexed frames with observation summaries, telemetry quality, associated event/alert IDs, and `frame_image_url` (populated only when an actual visual image artifact exists).
- `GET /api/patrols/{run_id}/observations` — Filterable & FTS5-searchable `UnifiedObservation` timeline (`object_label`, `zone_id`, `source_type`, `start_ts_sec`, `end_ts_sec`, `q`).
- `GET /api/patrols/{run_id}/events` & `GET /api/patrols/{run_id}/alerts` — Filterable correlated `SecurityEvent` and `Alert` records.
- `GET /api/events/{event_id}` & `GET /api/events/{event_id}/dna` — Full event investigation payload (event, supporting observations, alerts, operator alert workflows, candidate entities) and structured **Event DNA**.
- `POST /api/events/{event_id}/review` — Append human-in-the-loop audit review (`EventReview`) and update event review status.
- `GET /api/alerts/{alert_id}/workflow` & `POST /api/alerts/{alert_id}/workflow` — Read or transition the separate operator alert lifecycle (`ACTIVE` → `ACKNOWLEDGED` → `INVESTIGATING` → `RESOLVED`), including timestamps and history; does not alter generated alert status or event review status.
- **Patrol Explorer:** `PatrolExplorerPage` displays the ordered frame evidence timeline, lets operators inspect persisted observations for a selected frame, and labels run-scoped tracker summaries as tracking evidence rather than verified physical identity. Missing values remain unavailable; the page does not stream live video or draw synthetic detections.
- `GET /api/entities/{entity_id}/history` — Historical appearances and observations with explicit `is_identity_verified=False` and uncertainty disclaimer.
- `POST /api/analyst/ask` & `POST /api/analyst/summary` — Read-only `SecurityAnalystAgent` endpoints returning cited IDs, tool traces, uncertainty notes, evidence gaps, and `mode_used`.
- `GET /api/scenarios` & `POST /api/scenarios/{scenario_name}/run` — List and deterministically execute JSON simulated patrol scenarios into SQLite.
- `GET /api/artifacts/frames/{run_id}/{filename}` — Path-traversal-guarded keyframe image serving.

### Persisted Telemetry, Operator Workflow and Patrol Evidence

- The Overview reads `recent_patrols[0]` and its latest stored telemetry sample from `/api/dashboard/summary`. It displays only sample fields actually present (battery, latitude/longitude, altitude, speed and heading), labels the sample provenance (for example `SIMULATED TELEMETRY`), and shows its patrol-relative timestamp. The telemetry quality is taken from the latest persisted frame for that patrol and can be `matched`, `interpolated`, `stale` or `missing`; it is not a live heartbeat or a claim that the sample and frame are simultaneous. Missing values are shown as unavailable. No connection state, flight mode, GPS lock or live drone status is inferred.
- `GET /api/patrols/{run_id}/frames` returns persisted frames in order, frame index/time, observation count and labels, frame-linked telemetry and quality, event/alert references, and an image URL only when an image artifact exists. The existing artifact route serves that persisted image; it does not provide a stream or synthesize detections.
- `GET /api/patrols/{run_id}` includes track summaries derived from persisted track/detection records: tracker ID, first/last frame and time when derivable, observed-frame count, gap count and continuity score. Track IDs remain patrol-scoped tracking labels, not verified real-world identities; gaps do not imply a lost/reacquired conclusion.
- `GET` and `POST /api/alerts/{alert_id}/workflow` read or persist the operator workflow. The only transitions are `ACTIVE` → `ACKNOWLEDGED` → `INVESTIGATING` → `RESOLVED`; invalid transitions return `409` and unknown alert IDs return `404`. Transition timestamps and optional investigation notes are persisted with history. Generated alert evidence/rules and event-review state remain unchanged.

### React + Vite Dashboard Views (`frontend/src/pages/`)
1. **`DashboardPage` (`/`):** Aggregate API metrics, Drone Operations Health using persisted telemetry for the most recent patrol, scenario runner (`POST /api/scenarios/{scenario_name}/run`), recent patrols and alerts. Telemetry provenance is labelled and missing fields are not replaced with guessed live status.
2. **`PatrolExplorerPage` (`/patrols`, `/patrols/:runId`):** Patrol selector, ordered frame evidence timeline, persisted image/observation inspection, telemetry quality, event/alert references and run-scoped tracking summaries. Text-simulated frames are identified as having no rendered video.
3. **`InvestigationPage` (`/investigate`, `/events/:eventId`):** Event & alert selector, full **Event DNA** breakdown, rule evaluation trace, separate operator alert lifecycle controls/history, entity history lookup (`is_identity_verified=False` warning banner), and existing HITL `EventReview` form.
4. **`AnalystPage` (`/analyst`):** Patrol-scoped or cross-patrol conversational Q&A, Shift Summary trigger, `mode_used` (`deterministic_fallback` vs `gemini_llm`) indicator, clickable event citations linking to `/events/:eventId`, tool execution trace, and uncertainty/evidence-gap callouts.
