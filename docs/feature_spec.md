# SKYTRACE — Feature Specification

**Document Status:** Milestone 1 (Architecture & Specification)  
**Target System:** SKYTRACE — Drone Security Analyst Agent  
**Workspace Root:** `C:\Users\vyshn\SKYTRACE`

---

## 1. Product Vision & Scope

SKYTRACE is a local-first, evidence-first drone security analysis system. It ingests drone patrol video and drone telemetry (real or simulated), extracts structured visual observations using computer vision (YOLO + multi-object tracking + modular VLM scene enrichment), correlates them in time and space with monitored security zones, fires deterministic Python security alerts, stores complete **Event DNA** provenance records in SQLite + FTS5, and exposes a **LangChain Security Analyst Agent** and **React Analyst Dashboard** for investigation, shift summaries, and human-in-the-loop review.

### Core Engineering Guarantees

1. **Evidence Before Explanation:** The analyst agent must retrieve stored SQLite/Event DNA records via tools before answering. Missing evidence yields an explicit gap statement rather than hallucinated events.
2. **Deterministic Alert Authority:** Only Python rules in `backend/app/alerts/` may generate or escalate security alerts. LLMs/VLMs enrich context and explain evidence; they never independently authorize security actions.
3. **Strict Identity Discipline:** Intra-clip object tracking (`tracker_id`) is explicitly distinguished from cross-clip or post-occlusion visual similarity (`visual_similarity_candidate`). SKYTRACE never claims two observations are physically the same person or vehicle based solely on appearance.
4. **Origin Provenance:** Real video observations (`observed_video`) are stored and labeled separately from simulated telemetry (`simulated_telemetry`), ingested telemetry logs, or synthetic test scenarios (`synthetic_scenario`).
5. **Graceful Degradation:** Missing telemetry, VLM outages, missing API keys, or noisy detections degrade `evidence_quality` transparently without crashing the pipeline.

---

## 2. Target User Questions & System Capabilities

| User Question | Required Backend Capability | Evidence Returned |
|---|---|---|
| *"What happened near the entrance?"* | Zone-filtered & FTS5 query over `events` + `event_dna` | Chronological events in `zone_entrance`, detections, timestamps, VLM summary, alert status, keyframes |
| *"Was the same tracked vehicle seen earlier?"* | Track history lookup + cross-clip visual similarity candidate search | Continuous `tracker_id` segments vs separate `visual_similarity_candidates` with explicit uncertainty caveats |
| *"How long did a person remain in a restricted area?"* | Temporaldwell aggregation over `track_observations` + `zone_occupancy` | First-seen/last-seen frame timestamps, dwell seconds, track gaps, occlusion uncertainty |
| *"Why was a security alert generated?"* | Deterministic rule evaluation trace inside `event_dna.rule_trace` | Rule ID, threshold values, measured values (e.g., dwell = 18.4s >= 15.0s), contributing frames |
| *"Show the evidence supporting this incident."* | Full Event DNA bundle endpoint & UI drawer | Annotated keyframes, bbox detections, tracklet stats, synced telemetry snapshot, rule trace, review history |
| *"Summarize the important events during a drone patrol."* | Patrol-scoped aggregation tool (severity ranking, alert counts, zone breakdown, unresolved reviews) | Grounded shift/patrol summary citing exact `event_id`s and `alert_id`s |

---

## 3. Functional Features & Acceptance Criteria

### F1. Video Processing & Frame Extraction (`backend/app/perception/video_ingest.py`)
- **Input:** MP4/AVI/MOV video files placed in `data/videos/` or uploaded via API, plus configurable sampling rate (`target_fps`, default 2 FPS for analysis; original FPS preserved for timestamp mapping).
- **Behavior:**
  - Validates codec/stream readability via OpenCV (`cv2.VideoCapture`).
  - Extracts frames with deterministic `frame_id` (`{run_id}_f{frame_idx:06d}`), `frame_index`, `media_timestamp_sec`, and optional `wall_timestamp_utc`.
  - Saves compressed JPEG keyframes for detected/interesting frames under a managed local artifact directory (not in `data/videos/` source files) and computes SHA-256 or frame dimensions for integrity.
- **Acceptance Criteria:** Processes a 60s 30-FPS clip into indexed frame records with accurate `media_timestamp_sec`; handles corrupt frames or premature EOF without crashing.

### F2. Object Detection & Tracking (`backend/app/perception/detector.py`, `tracker.py`)
- **Behavior:**
  - Runs YOLO (e.g., `ultralytics` YOLOv8n/s configurable via env) on sampled frames to detect security-relevant classes (`person`, `car`, `truck`, `motorcycle`, `bicycle`, `backpack`, configurable whitelist).
  - Runs intra-clip multi-object tracking (ByteTrack / BoT-SORT via Ultralytics or dedicated tracker wrapper) assigning `tracker_id` scoped strictly to `(run_id, tracker_id)`.
  - Separates detections into confidence tiers: `high` (>= `det_conf_threshold`, default 0.45) and `low_confidence_candidate` (`[0.25, 0.45)`), logging both while gating alerts on sustained high-confidence evidence.
  - Extracts lightweight, non-biometric visual descriptors (e.g., HSV color histogram + aspect ratio + cropped thumbnail path) for *candidate* similarity lookup only.
- **Acceptance Criteria:** Produces per-frame detection boxes `[x1, y1, x2, y2]` (normalized + pixel), confidence, class label, and intra-clip `tracker_id`; records track fragmentation/re-acquisition events.

### F3. Contextual VLM Frame Analysis (`backend/app/perception/vlm_client.py`)
- **Behavior:**
  - Modular `BaseVLMProvider` interface with:
    1. `GeminiVisionProvider` (configurable via `GEMINI_API_KEY`, `GEMINI_MODEL`).
    2. `MockFallbackVLMProvider` (deterministic template summary derived from YOLO detections + zone metadata when API key is absent or external call fails).
  - Triggered selectively (keyframe budget / event boundaries / periodic interval / high-severity rule candidates) to control cost and latency.
  - Returns structured JSON: `scene_summary`, `observed_activity`, `salient_attributes` (e.g., clothing color, vehicle type — explicitly tagged `visual_attribute_uncertain`), `lighting_visibility`, `vlm_status` (`ok` | `fallback` | `timeout` | `error`).
- **Acceptance Criteria:** External VLM failure or missing key never halts ingestion; fallback response clearly sets `vlm_status != "ok"` and marks `evidence_quality` accordingly.

### F4. Simulated Drone Telemetry Ingestion (`backend/app/telemetry/`)
- **Behavior:**
  - Ingests JSON/CSV patrol telemetry logs or generates deterministic simulated patrol trajectories aligned to a video duration (GPS lat/lon, local site coordinates `(x, y)` in meters, altitude `alt_m`, heading `heading_deg`, speed `speed_mps`, battery `%`, active `camera_zone_hint`, `patrol_id`).
  - Simulated telemetry rows carry `data_origin="simulated_telemetry"`; ingested samples retain their ingested provenance.
  - Synchronization service aligns video `media_timestamp_sec` to nearest telemetry sample within `max_sync_delta_sec` (default 2.0s), linearly interpolating pose when bounded by two samples, or tagging `telemetry_quality="missing"` when unavailable/out of range.
- **Acceptance Criteria:** Handles exact match, bounded interpolation, gaps, and completely absent telemetry files cleanly.

### F5. Monitored Zones & Spatial Mapping (`backend/app/event_engine/zone_manager.py`, `backend/config/zones.yaml`)
- **Behavior:**
  - Loads configurable zones (`zone_restricted_yard`, `zone_entrance`, `zone_perimeter_north`, `zone_loading_bay`) from `backend/config/zones.yaml` with `restriction_level` (`public` | `monitored` | `restricted`), normalized image polygons, and text aliases.
  - For visual observations, evaluates bounding-box bottom-center ground anchors via `point_in_polygon`, falling back to reliable telemetry `camera_zone_hint` (`telemetry_hint_uncertain`) only when telemetry is present.
  - For text observations, uses explicitly extracted zone labels without inventing coordinates; missing locations resolve conservatively to `zone_unassigned` (`location_certainty="missing"`).

### F6. Temporal Event Correlation (`backend/app/event_engine/correlator.py`)
- **Behavior:**
  - Incrementally or batch-correlates `UnifiedObservation` records (both `visual` and `text`) into consolidated `SecurityEvent` windows using `(run_id, zone_id, track_or_entity_key)` within `max_event_gap_sec` (default `120.0s`).
  - Links `EntityTracker` resolutions, `TelemetrySynchronizer` samples, `Frame` wall-clock timestamps, and `VLMAnalysisRecord` context into complete **Event DNA** bundles (`related_observation_ids`, `source_frame_ids`, `entity_references`, `candidate_matches`, `triggered_rules`, `confidence_and_quality`, `alert_history`).
  - Preserves raw observations in `observations` as the source of truth and enforces strict patrol isolation across runs.

### F7. Configurable Deterministic Alert Engine (`backend/app/alerts/engine.py`, `backend/config/rules.yaml`)
- **Behavior:**
  - Pure Python rule engine loading configurable thresholds, severities, and cooldowns from `backend/config/rules.yaml`:
    1. `RULE_RESTRICTED_ZONE_ENTRY`: Non-unknown/high-confidence observation inside a `restricted` zone.
    2. `RULE_LOITERING`: Object remaining in a `monitored`/`restricted` zone >= `loiter_threshold_sec` (default `180.0s`) across `>= min_observations` with low visual displacement.
    3. `RULE_AFTER_HOURS_ACTIVITY`: Activity inside configurable midnight-crossing window (`22:00`–`06:00`) backed by confirmed wall-clock timestamps (`wall_ts_utc`) or explicit nighttime lighting evidence; skipped conservatively when time evidence is missing.
    4. `RULE_REPEAT_ENTRY`: Entity reaching `>= min_distinct_visits` (default `2`) inside `monitored`/`restricted` zones (`monitored_levels`) with `identity_confidence >= 0.50`, requiring departure evidence (`leaving`/`exiting`) before counting another intra-run visit and isolating repeated replays of identical synthetic scenarios; explicitly tagged as unverified physical identity when based on candidate matching.
  - **Deduplication & Cooldown:** Suppresses duplicate alerts per `(event_id, rule_id)` and `(run_id, rule_id, zone_id, subject_key)` within `cooldown_sec`, incrementing `suppressed_count` in SQLite and syncing `EventDNA.alert_history`.

### F8. Event DNA & Searchable Historical Event Memory (`backend/app/memory/`)
- **Behavior:**
  - SQLite database (`WAL` mode, foreign keys enabled) + FTS5 virtual tables (`events_fts` and `observations_fts`) indexing event summaries, descriptions, colors, vehicle models, zone names, object classes, VLM descriptions, rule names, and review notes.
  - Query sanitization (`_sanitize_fts_query`) blocks raw FTS5 syntax errors on malformed user strings while supporting quoted phrases, hyphenated terms, and alphanumeric variants (`F150` ↔ `F-150`).
  - Stores normalized tables (`patrol_runs`, `frames`, `telemetry_samples`, `detections`, `tracks`, `observations`, `entities`, `entity_appearances`, `events`, `event_frames`, `alerts`, `event_reviews`, `alert_incident_workflows`, `alert_incident_history`, `vlm_analyses`) plus a unified **Event DNA** JSON payload.
  - Supports structured filters (`zone_id`, `severity`, `start_ts`, `end_ts`, `rule_id`, `review_status`, `data_origin`) combined with FTS5 BM25 keyword search.
- **Acceptance Criteria:** Every event resolves a complete Event DNA object even when optional links (telemetry or VLM) are missing; malformed queries never raise SQLite FTS5 syntax exceptions.

### F9. LangGraph Conversational Security Analyst (`backend/app/agents/`)
- **Behavior:**
  - Single LangGraph `StateGraph` agent (`analyst_agent.py`, `state.py`, `prompts.py`, `summarizer.py`, `tools.py`, `cli.py`) orchestrating 5 explicit nodes: `classify_question -> retrieve_evidence -> validate_evidence -> generate_answer -> validate_citations`.
  - Equipped with 6 strictly read-only database retrieval tools (`ReadOnlyAnalystToolkit`):
    1. `search_frames` (FTS5 + structured run/object/zone/time filters)
    2. `query_events` (FTS5 + structured zone/rule/review/time filters)
    3. `get_entity_history` (visit counts, timestamps, patrol/frame history, unverified identity caveat)
    4. `get_event_dna` (full Event DNA bundle + linked observations)
    5. `get_alerts` (alerts with `rule_trace` and suppressed counts)
    6. `summarize_patrol` (derived frame/minute/hour/event summaries + concise one-sentence summary via `HierarchicalSummarizer`)
  - Handles lightweight conversational inputs (`greeting_or_help`, `clarification_needed`) without querying all alerts or summarizing the patrol automatically, and asks clarifying questions or suggests example security queries while preserving full evidence retrieval for domain questions.
  - Supports multi-turn follow-up Q&A via `ConversationTurn` context without promoting unverified assumptions to facts, validates every cited `event_id`/`frame_id`/`alert_id` against retrieved records, attaches evidence-backed advisory `recommended_actions` (`requires_human_authorization=True`), abstains with `recommended_actions=[]` when evidence is missing, and falls back deterministically when `GEMINI_API_KEY` is absent or fails.
  - Includes an offline/live CLI (`python -m backend.app.agents.cli`).
- **Acceptance Criteria:** Returns `AnalystResponse` with `answer`, `cited_event_ids`, `cited_frame_ids`, `cited_timestamps`, `recommended_actions`, `tool_calls`, `uncertainty_notes`, and `evidence_gaps`.

### F10. Incident Investigation & Shift Summaries
- **Behavior:**
  - Dedicated API (`POST /api/analyst/summary`, `GET /api/events/{event_id}`, `GET /api/events/{event_id}/dna`) & UI workflow to generate a **Patrol Summary** for any `run_id` and inspect correlated incidents.
  - Investigation view lets operators inspect alert rule traces, supporting observations, **Event DNA** JSON/sections, candidate entity history (`is_identity_verified=False`), and visual keyframes when available (while displaying `Text Frame — No Rendered Video` for simulated text observations).

### F11. Human-in-the-Loop (HITL) Review (`backend/app/memory/` + API + UI)
- **Behavior:**
  - Analysts can submit reviews via `POST /api/events/{event_id}/review` (`confirmed`, `false_positive`, `escalated`, or `needs_context`) with reviewer name and rationale notes.
  - Appends immutable audit entries to `event_reviews` and updates the event review status + re-indexes FTS5 so future analyst queries reflect human feedback. This event review status is separate from operator alert lifecycle status.
- **Acceptance Criteria:** Review history preserves every status transition chronologically; future analyst queries see the confirmed/false-positive disposition.

### F11a. Operator Alert Incident Lifecycle
- **Behavior:**
  - Operators manage an individual generated alert via `GET` and `POST /api/alerts/{alert_id}/workflow` through `ACTIVE` → `ACKNOWLEDGED` → `INVESTIGATING` → `RESOLVED`.
  - A newly generated alert is presented with operator status `ACTIVE`; the current status is persisted on first transition. The workflow stores transition timestamps/history and an optional note supplied when investigation starts in additive SQLite tables.
  - Operator lifecycle status is independent of generated `Alert.status` and `Event.review_status`; transitions do not modify alert severity, rule trace, cooldown, deduplication, or event-review state.
- **Acceptance Criteria:** Only the next transition in the sequence is accepted. Invalid transitions return HTTP `409`, unknown alert IDs return `404`, and workflow status/history survive API/database reinitialization.

### F12. Error Handling, Observability & Diagnostics
- **Behavior:**
  - Health endpoint (`GET /health`) reporting SQLite/FTS5 readiness, `analyst_mode`, and available scenario count without exposing secrets.
  - Safe input validation on scenario names and artifact paths (path-traversal protection returning HTTP `400` or `404`), plus clean HTTP `404` / `409` / `422` semantics across REST endpoints.

### F13. Unified Perception: Visual & Text-Based Simulated Modes (`backend/app/perception/text_perceiver.py`, `unified.py`)
- **Behavior:**
  - Supports two first-class perception input modes producing identical `UnifiedObservation` records:
    1. **Visual Mode (`source_type="visual"`):** Adapts OpenCV + YOLO + ByteTrack/IoU + optional VLM outputs via `visual_to_unified_observations`.
    2. **Text-Simulated Mode (`source_type="text"`):** Deterministic offline parser (`parse_frame_description`) converting simulated drone frame descriptions into structured observations (object label, color, explicit vehicle make/model, clothing/activity attributes, lighting, zone hints, uncertainty notes) without requiring any external API key.
  - Strictly enforces that text observations never fabricate bounding boxes (`bbox=None`) or visual confidence scores (`confidence=None`).
  - Includes reproducible scenarios under `data/simulated/scenarios/` covering normal daytime patrol, vehicle transit, entrance loitering, restricted-area approach, repeated similar vehicles, nighttime activity, unknown objects, and incomplete frame descriptions.

### F14. Historical Entity Intelligence (`backend/app/event_engine/entity_tracker.py`)
- **Behavior:**
  - Processes `UnifiedObservation` streams across frames and patrol runs, persisting `EntityProfile` and `EntityAppearance` records (`first_seen_ts_sec`, `last_seen_ts_sec`, `visit_count`, `patrol_ids`, `frame_ids`).
  - Strictly distinguishes `confirmed_track_identity` (continuous intra-clip visual `tracker_id` scoped to a single `run_id`) from `candidate_historical_match` (explainable attribute/descriptor similarity capped below `1.0` with `is_identity_verified=False`) and `unverified_entity`.

### F15. FastAPI Backend & React Security Intelligence Dashboard (`backend/app/api/`, `backend/app/main.py`, `frontend/`)
- **Behavior:**
  - Exposes persisted SQLite memory, deterministic scenario execution, Event DNA inspection, HITL review submission, operator alert lifecycle, entity history lookup, and read-only `SecurityAnalystAgent` endpoints over REST (`GET /health`, `/api/dashboard/summary`, `/api/patrols/*`, `/api/events/*`, `/api/alerts/{alert_id}/workflow`, `/api/entities/{entity_id}/history`, `/api/analyst/*`, `/api/scenarios/*`).
  - React + Vite + TypeScript + Tailwind CSS dashboard (`DashboardPage`, `PatrolExplorerPage`, `InvestigationPage`, `AnalystPage`) consuming actual API responses via `VITE_API_BASE_URL` without hardcoded metrics or fabricated visual media.

### F16. Patrol Explorer Evidence & Tracking Intelligence
- **Behavior:**
  - Shows an ordered frame timeline using persisted frame sequence/index and patrol-relative timestamp, observation counts and object labels, telemetry quality, and frame-linked event/alert references.
  - Allows inspection of the persisted frame image when available and the actual observations associated with a selected frame. Object class, confidence, tracker ID, and timestamps are shown only from stored observation data; missing confidence is identified as unavailable.
  - Displays stored intra-clip track summaries with first/last observed frames and times when derivable from detections, appearance count, gap count, and continuity score. Tracker IDs remain run-scoped tracking labels and are not represented as verified physical identity; gaps are not labeled lost/reacquired.
  - Labels observed video evidence separately from simulated/synthetic patrol data and does not provide live streaming, fabricated video, or synthetic bounding boxes.
- **Acceptance Criteria:** Empty patrols and missing telemetry/confidence remain graceful and explicit; frame/event evidence and existing image artifact behavior are preserved.

### F17. Drone Operations Health
- **Behavior:**
  - The Security Operations Overview uses `GET /api/dashboard/summary` and the latest stored telemetry sample for the first (most recent) patrol in the endpoint's recent-patrol list. It displays only persisted battery percentage, GPS coordinates/availability, altitude, speed and heading when present.
  - Labels simulated telemetry as `SIMULATED TELEMETRY` and ingested telemetry according to its provenance. Displays the sample timestamp as patrol-relative, plus telemetry quality (`matched`, `interpolated`, `stale` or `missing`) from the latest persisted frame for that patrol.
  - Missing sample fields and missing/stale telemetry remain `Unknown` or `Unavailable`. The panel does not report connection status, flight mode, GPS lock, heartbeat, or live drone status.
- **Acceptance Criteria:** No telemetry values or operational states are fabricated; the dashboard metrics and existing layout remain otherwise unchanged.

---

## 4. Non-Functional Requirements

- **Platform:** Runs locally on Windows 10/11 (Python 3.10+, Node 20+) with CPU-friendly defaults (YOLOv8n / configurable batching) and optional GPU acceleration.
- **Security & Secrets:** API keys loaded solely via `.env` / environment variables; `.env.example` committed, `.env` gitignored; no arbitrary code execution by agents.
- **Testability:** All deterministic modules (telemetry sync, zone geometry, event correlation, alert rules, Event DNA assembly, FTS5 search, mocked VLM/LLM agent tool loops) testable via `pytest` offline without paid API keys.
- **Explainability:** Every alert and every agent answer traces back to concrete `event_id` -> `frame_id` -> `detection` / `telemetry` / `rule_trace`.
