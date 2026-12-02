# SKYTRACE — Design Decisions, Roadmap & Risk Analysis

**Document Status:** Milestone 1 (Architecture & Specification)  
**Target System:** SKYTRACE — Drone Security Analyst Agent  

---

## 1. Architecture Decision Records (ADRs)

### ADR-001: Deterministic Python Rules Own Security Alerting
- **Context:** VLMs and LLMs are probabilistic and non-deterministic; relying on an LLM to decide whether to trigger a security alert introduces prompt-sensitivity, latency, and auditability failures.
- **Decision:** All security alerts are computed exclusively by pure Python rules in `backend/app/alerts/engine.py` using structured thresholds (`dwell_sec`, `frame_count`, `zone.restriction_level`, `confidence_tier`, `cooldown_sec`).
- **Consequences:**
  - *Pros:* 100% reproducible alert decisions, unit-testable edge cases, zero API cost for alerting, clear `rule_trace` for compliance.
  - *Cons:* Novel semantic threats not captured by rules (e.g., "person carrying ladder") are surfaced as VLM context notes rather than autonomous critical alerts unless an explicit rule/keyword policy is configured and audited.

### ADR-002: SQLite (WAL) + FTS5 for Event Memory Instead of External Vector DBs
- **Context:** The system must run reliably offline/locally on Windows with minimal operational dependencies while supporting structured temporal/spatial filtering and keyword search.
- **Decision:** Use Python's built-in `sqlite3` (verified 3.39.4 with FTS5 enabled in the workspace environment) in `WAL` mode, combining normalized relational tables (`events`, `alerts`, `frames`, `detections`, `tracks`, `telemetry_samples`, `event_reviews`) with an `events_fts` virtual table using BM25 ranking.
- **Consequences:**
  - *Pros:* Zero external database daemon, ACID transactions for Event DNA consistency, sub-100ms local queries, trivial backup/reset during demos and tests.
  - *Cons:* Not designed for multi-node horizontal write scaling or high-dimensional dense vector ANN search across millions of clips (acceptable for single-node tactical/shift patrol scope; can be swapped behind the repository interface later).

### ADR-003: Single LangChain Tool-Calling Agent Over Multi-Agent Orchestration
- **Context:** Multi-agent frameworks often introduce opaque inter-agent chatter, higher token cost, and non-deterministic failure modes without improving retrieval accuracy.
- **Decision:** Use a single LangChain agent (`backend/app/agents/analyst.py`) backed by 5 deterministic, read-only SQLite/Event-DNA tools (`search_events`, `get_event_dna`, `query_track_and_similarity`, `list_alerts`, `summarize_patrol`) plus a deterministic fallback formatter.
- **Consequences:**
  - *Pros:* Predictable tool-call traces, easy to test tool selection and grounding assertions in `pytest`, lower latency, lower API cost.
  - *Cons:* Very complex multi-hop investigations rely on clean tool design and clear prompt instructions rather than specialized sub-personas.

### ADR-004: Strict Separation of Tracker Identity vs. Cross-Clip Visual Similarity
- **Context:** Object trackers (ByteTrack/BoT-SORT) assign integer IDs (`tracker_id`) based on frame-to-frame motion and IoU/appearance association *within* a single continuous video segment. Re-identifying a person or vehicle across separate clips or long occlusions based on color/shape alone is scientifically unsound and creates false accusations in security systems.
- **Decision:**
  - Scope `tracker_id` strictly to `(run_id, tracker_id)` and record `identity_scope="intra_clip_tracker"`.
  - Provide cross-event/cross-clip matching solely as `visual_similarity_candidates` using lightweight HSV/aspect descriptors with `is_identity_verified=False` and an explicit non-identity disclaimer enforced in both schema and analyst prompts.
- **Consequences:**
  - *Pros:* Honest uncertainty quantification; avoids false identity claims while still supporting investigative leads (*"Was a visually similar dark sedan seen earlier?"*).
  - *Cons:* Does not perform biometric facial recognition or ALPR (intentional privacy and scope boundary).

### ADR-005: Selective Keyframe VLM Enrichment with Circuit-Breaker Fallback
- **Context:** Calling a cloud VLM (Gemini Vision) on every sampled video frame (e.g., 120 frames/min) is slow, expensive, and hits rate limits quickly.
- **Decision:** Invoke the VLM selectively on event keyframes (entry/peak-confidence frames) and periodic patrol checkpoints via a `BaseVLMProvider` abstraction. Wrap external calls with timeouts, retry limits, and a circuit breaker that transparently switches to `MockFallbackVLMProvider` (deterministic YOLO + zone summary) while flagging `degradation_flags += ["vlm_fallback"]`.
- **Consequences:**
  - *Pros:* Predictable latency/cost; pipeline remains 100% operational offline or when API keys are unconfigured.
  - *Cons:* During VLM outages, fine-grained visual semantics (e.g., clothing details, activity posture) are unavailable and clearly marked as absent.

### ADR-006: Explicit Separation of Observed Video vs. Simulated Telemetry
- **Context:** Real drone hardware telemetry is often unavailable in local assignment/test environments, requiring simulated flight paths in `data/simulated/`. Mixing simulated telemetry silently with real video observations compromises forensic trustworthiness.
- **Decision:** Every telemetry sample and `patrol_runs` record carries explicit provenance (`video_origin="observed_video"`, `telemetry_origin="simulated_telemetry" | "ingested_log" | "none"`), surfaced in Event DNA, API responses, and UI badges. Monitored zones default to normalized image coordinates (`image_normalized`) with documented coordinate-frame metadata rather than pretending to do uncalibrated 3D-to-GPS raycasting.
- **Consequences:**
  - *Pros:* Zero hidden assumptions; no fragile homography claims without camera calibration matrices.
  - *Cons:* Moving-camera patrol videos require either time-windowed camera zone presets (`camera_zone_hint` from telemetry) or calibrated homography if world-space polygons are introduced later.

### ADR-007: Append-Only Human-in-the-Loop (HITL) Review Audit Trail
- **Context:** Security operators must confirm or dismiss alerts, and historical decisions should inform future analyst queries without erasing original detector/rule evidence.
- **Decision:** Store original `dna_json` detection/rule provenance intact and record operator dispositions (`confirmed`, `false_positive`, `escalated`, `needs_context`) in an append-only `event_reviews` table while syncing `events.review_status` and `events_fts.review_notes`.
- **Consequences:**
  - *Pros:* Full auditability of human overrides; analyst agent can report *"Alert triggered by RULE_LOITERING, later marked false_positive by operator due to authorized maintenance."*

### ADR-008: Unified Perception Contract (`UnifiedObservation`) Across Visual & Text Modes
- **Context:** Offline/CPU-only environments and reproducible hiring demos require a reliable, deterministic text-based perception path alongside the OpenCV + YOLO + VLM visual pipeline, without duplicating downstream event intelligence.
- **Decision:** Define `UnifiedObservation` (`source_type="visual" | "text"`) in `backend/app/schemas.py` backed by `observations` and `observations_fts`. Text observations are parsed deterministically by `text_perceiver.py` and strictly forbid fabricated `bbox` or visual `confidence` values; visual `Detection` + `VLMAnalysisRecord` outputs adapt into the same schema via `unified.py`.
- **Consequences:**
  - *Pros:* Identical storage, FTS5 search, and entity intelligence across both modes; zero API key dependency for text scenarios.
  - *Cons:* Deterministic rule-based text parsing only extracts explicitly supported objects and modifiers, logging unrecognized descriptions as `unknown` with uncertainty notes.

### ADR-009: Historical Entity Candidate Matching Without Unverified Identity Claims
- **Context:** Repeated appearances across patrol runs (e.g., a "blue truck" in two clips or frames) are valuable investigative leads, but attributing physical identity from appearance or text descriptions alone creates false certainty.
- **Decision:** Implement `EntityTracker` (`backend/app/event_engine/entity_tracker.py`) distinguishing `confirmed_track_identity` (strictly continuous intra-clip `tracker_id` within one `run_id`) from `candidate_historical_match` (explainable attribute/descriptor similarity capped `<= 0.90`, `is_identity_verified=False`) and `unverified_entity`. Conflicting colors, makes/models, vehicle types, or clothing reject candidate linking.
- **Consequences:**
  - *Pros:* Preserves visit counts, first/last seen timestamps, and frame references while maintaining forensic honesty.
  - *Cons:* Cross-patrol matching relies on explicit non-conflicting attributes or visual HSV descriptors and may split appearances when attributes are omitted.

### ADR-010: Conservative Evidence Guards in Deterministic Rule Evaluation
- **Context:** Missing telemetry, omitted zone references, or missing wall-clock timestamps can cause naive rule engines to fall back to `datetime.now()` or guessed zones, creating false security alerts during offline or daytime scenario evaluation.
- **Decision:** Configure zones (`backend/config/zones.yaml`) and rules (`backend/config/rules.yaml`) explicitly. `ZoneManager` resolves missing spatial information to `zone_unassigned` (`restriction_level="public"`), and `RULE_AFTER_HOURS_ACTIVITY` evaluates strictly against confirmed frame `wall_ts_utc` or explicit nighttime lighting attributes rather than system wall-clock execution time.
- **Consequences:**
  - *Pros:* Zero spurious after-hours or restricted-zone alerts caused by test execution time or incomplete inputs; Event DNA clearly marks `missing_telemetry` and `missing_location` degradation flags.
  - *Cons:* Videos lacking UTC wall-clock metadata or lighting tags will not trigger `RULE_AFTER_HOURS_ACTIVITY` unless `wall_ts_utc` is supplied at ingest.

### ADR-011: Explicit LangGraph State Workflow & Post-Generation Citation Validation
- **Context:** Unconstrained LLM tool-calling loops can hallucinate nonexistent `event_id`/`frame_id` citations, omit uncertainty caveats, or fail when API keys are absent.
- **Decision:** Orchestrate the analyst via a deterministic 5-node LangGraph `StateGraph` (`classify_question -> retrieve_evidence -> validate_evidence -> generate_answer -> validate_citations`), enforce retrieval prior to synthesis, validate all cited IDs against retrieved SQLite sets, and provide deterministic intent-based fallback synthesis when `GEMINI_API_KEY` is unconfigured.
- **Consequences:**
  - *Pros:* Inspectable state transitions, zero unverified citations reaching the user, full offline/free-tier operability, and clean multi-turn follow-up resolution.
  - *Cons:* Deterministic fallback phrasing uses structured templates rather than free-form prose, and complex open-ended queries outside defined keywords rely on FTS5 + zone/object filters.

### ADR-012: Decoupled FastAPI Service Container & Read-Only Analyst Boundary
- **Context:** Milestone 8 exposes SQLite telemetry/perception memory, Event DNA, deterministic alert triggers, HITL reviews, and `SecurityAnalystAgent` Q&A over HTTP to a separate React + Vite dashboard without duplicating business logic or letting the analyst mutate database state.
- **Decision:** Wire one shared `ServiceContainer` in FastAPI lifespan (`backend/app/api/deps.py`, `backend/app/main.py`) wrapping `EventMemoryRepository`, `ZoneManager`, `RulesRegistry`, and `SecurityAnalystAgent`. Keep `/api/analyst/*` strictly read-only, isolate state mutations to deterministic endpoints (`POST /api/scenarios/{scenario_name}/run`, `POST /api/events/{event_id}/review`, and `POST /api/alerts/{alert_id}/workflow`), and persist operator alert status separately from both generated `Alert.status` and event review status using additive SQLite tables. Configure CORS + `VITE_API_BASE_URL` cleanly via environment settings.
- **Consequences:**
  - *Pros:* Backend remains the single source of truth; frontend renders strictly persisted backend responses; alert lifecycle transitions retain timestamps/history without mutating alert-generation evidence; FastAPI `TestClient` tests execute against isolated temporary SQLite databases with zero network dependencies.
  - *Cons:* Interactive scenario execution via HTTP currently supports simulated JSON scenarios (`POST /api/scenarios/{scenario_name}/run`), while video upload/streaming ingestion remains a backend pipeline CLI/module concern.

### ADR-013: Repeat-Entry Departure Semantics, Scenario Replay Isolation & Conversational Analyst Guard
- **Context:** Manual dashboard QA uncovered false `RULE_REPEAT_ENTRY` alerts caused by: (a) re-running `01_normal_daytime_patrol` multiple times in a shared SQLite database where replays linked onto prior runs of the exact same synthetic scenario, (b) intra-run `visit_count` inflation when continuous stationary frames were spaced past `visit_gap_sec=30s` without departure evidence, and (c) evaluating repeat entry on `public` zones (`zone_loading_bay`). Separately, conversational inputs like `"hi"` or vague off-topic text triggered fallback alert retrieval in `SecurityAnalystAgent`.
- **Decision:**
  - Require `monitored`/`restricted` zone restriction level (`monitored_levels`) for `RULE_REPEAT_ENTRY` in `backend/config/rules.yaml` and `alerts/engine.py`.
  - In `EntityTracker` (`backend/app/event_engine/entity_tracker.py`), isolate replays sharing the exact same synthetic scenario `video_path` (`isolate_same_scenario_replays=True`) and require departure activity (`leaving`/`exiting`) before counting another intra-run visit (`require_departure_for_intra_run_reentry=True`).
  - Add `greeting_or_help` and `clarification_needed` intents in `SecurityAnalystAgent` returning helpful responses without querying DB alerts or summarizing the patrol automatically.
- **Consequences:**
  - *Pros:* Re-running simulated scenarios produces reproducible alerts (`0` on `01_normal_daytime_patrol`, `1` `RULE_LOITERING` on `09_vehicle_loitering_entrance`), genuine cross-patrol and intra-run departure/re-entry cases trigger cleanly with `is_identity_verified=False`, and dashboard/patrol/event alert counts agree identically.
  - *Cons:* If an intra-run departure occurs cleanly off-camera between sparse frames without a `"leaving"`/`"exiting"` observation, `EntityTracker` will conservatively treat the object as one continuous visit unless `require_departure_for_intra_run_reentry=False` is configured; pre-existing records stored in `data/skytrace.db` prior to QA remain untouched unless explicitly cleared by the operator.

### ADR-014: Clean Demo Database Isolation, FTS5 Alphanumeric Equivalence & Advisory Recommendations
- **Context:** Reviewers need a reproducible clean demo database (`data/demo_skytrace.db`) without disturbing existing user SQLite files (`data/skytrace.db`), resilient FTS5 queries across hyphenated/non-hyphenated IDs (`F-150` vs `F150`) and malformed inputs, and actionable operator recommendations without autonomous security dispatch.
- **Decision:** Provide `backend/app/demo_seed.py` with idempotent skip-if-present default behavior and explicit `--reset` protection refusing to overwrite `SKYTRACE_DB_PATH` by default; enhance `_sanitize_fts_query` to match alphanumeric hyphenation equivalents and safely neutralize FTS5 syntax tokens; attach `RecommendedAction` items (`requires_human_authorization: Literal[True] = True`) only when sufficient evidence is retrieved.
- **Consequences:**
  - *Pros:* Safe local demos, clean project-local Git `.gitignore` protection, zero FTS5 syntax exceptions, and human-in-the-loop accountability for every suggested security response.
  - *Cons:* Deterministic recommendations follow rule-specific templates rather than free-form mission planning when running without `GEMINI_API_KEY`.

### ADR-015: Zone Repeat-Entry Policy Gating, Identity Confidence Threshold (0.70), and Person Exclusion
- **Context:** Routine transit zones such as `zone_entrance` and `zone_loading_bay` experience frequent benign repeat passes by different vehicles and delivery trucks, and cross-patrol attribute matching (`black`/`white`/clothing) is too noisy to trigger `RULE_REPEAT_ENTRY` for `person` or low-confidence (`< 0.70`) similarity matches. Meanwhile, dedicated monitoring areas such as `zone_garage` require explicit repeat-entry alerting.
- **Decision:**
  - Add a structured `policy.repeat_entry` boolean (default `False`) to `ZoneDefinition` / `ZoneResolution` and `backend/config/zones.yaml`, setting `repeat_entry: false` on `zone_entrance` and `zone_loading_bay` and adding `zone_garage` with `repeat_entry: true` (supporting empty `polygon: []` for telemetry/text-resolved zones without failing visual polygon checks).
  - Restrict `RULE_REPEAT_ENTRY` in `backend/config/rules.yaml` and `AlertEngine._evaluate_repeat_entry` to require `zone.policy.repeat_entry is True`, exclude `label="person"` unconditionally, and raise `min_identity_confidence` from `0.50` to `0.70` (with 4-decimal rounding before comparison).
  - Route conversational small-talk (`greeting_or_help` / `clarification_needed`) via an explicit LangGraph conditional edge (`_route_after_classification`) directly to response generation, bypassing both SQLite tool retrieval and LLM synthesis (`tools_used == []`).
- **Consequences:**
  - *Pros:* Eliminates routine-zone and pedestrian false repeat-entry alerts, requires corroborating vehicle attributes (e.g., color + make/model) to reach `0.70` confidence before firing `RULE_REPEAT_ENTRY`, and keeps `hi`/`thanks` replies instantaneous with zero DB/LLM overhead.
  - *Cons:* Adding cross-patrol repeat monitoring to any newly added zone requires explicitly setting `policy.repeat_entry: true` in `backend/config/zones.yaml`.

### ADR-016: Single-Patrol Person Privacy Boundary & Removal of Clothing-Based Persistent Identity
- **Context:** Matching pedestrians across separate patrols—or persisting clothing attributes into global entity profiles to link people across visits—creates unacceptable privacy risk and spurious cross-visit history, even when observations share clothing descriptions or occur in the same security zone.
- **Decision:**
  - Restrict cross-patrol historical candidate matching in `EntityTracker` (`backend/app/event_engine/entity_tracker.py`) exclusively to `VEHICLE_ENTITY_CLASSES` (`car`, `truck`, `motorcycle`, `bus`, `van`, `vehicle`), keeping vehicle candidate matches explicitly unverified (`is_identity_verified=False`, confidence capped `<= 0.90`).
  - Remove `clothing` from persisted `entities.canonical_attributes_json` and from positive candidate similarity scoring, using transient intra-patrol cues/conflicts and `frame_id` / `tracker_id` separation only to prevent linking distinct individuals inside the same zone while preserving intra-patrol temporal association (e.g., loitering).
  - Enforce the single-patrol constraint for `person` at the domain model (`EntityProfile`), repository (`EventMemoryRepository.upsert_entity` / `add_entity_appearance`), SQLite trigger (`trg_entities_person_single_patrol_*`, `trg_appearances_person_single_patrol_insert`), API (`GET /api/entities/{entity_id}/history`), and React UI (`InvestigationPage.tsx`).
- **Consequences:**
  - *Pros:* Guarantees defense-in-depth enforcement that persons never accumulate cross-patrol visit history or persistent clothing-based identity, while preserving single-patrol loitering/restricted-zone detection and cross-patrol vehicle candidate investigation.
  - *Cons:* Repeat visits by the same human across different patrols are intentionally treated as separate single-patrol observations rather than linked cross-patrol subjects.

### ADR-017: Persisted Telemetry Only for Drone Operations Health
- **Context:** The Overview needs an at-a-glance operations panel, but local patrols may contain simulated telemetry, ingested logs, partial samples, or no telemetry; the application has no live drone heartbeat or connection service.
- **Decision:** Build the panel from the latest persisted sample for the most recent patrol in the dashboard summary. Surface provenance and patrol-relative sample time; show battery, coordinates, altitude, speed and heading only when present. Display synchronization quality from the latest persisted frame and represent absent or stale evidence explicitly. Do not infer connection, flight mode, GPS lock, heartbeat or live drone state.
- **Consequences:**
  - *Pros:* Operators can inspect supported values without confusing simulation or historical records for live hardware state; missing/stale evidence is visible rather than silently filled.
  - *Cons:* The summary covers only the most recent patrols returned by the endpoint and does not provide real-time telemetry.

### ADR-018: Separate Operator Alert Lifecycle from Generated Alert and Event Review State
- **Context:** Operators need to acknowledge and investigate generated alerts without changing the deterministic alert-generation result or the separate human review disposition on an event.
- **Decision:** Store operator status and transition history in additive SQLite tables (`alert_incident_workflows`, `alert_incident_history`). Before the first transition, expose `ACTIVE` based on alert creation time; materialize the workflow row on first transition. Enforce the ordered `ACTIVE` -> `ACKNOWLEDGED` -> `INVESTIGATING` -> `RESOLVED` workflow, retain transition timestamps, and accept an optional investigation note. Keep `Alert.status`, severity, rule trace, cooldown/deduplication behavior, and `Event.review_status` independent.
- **Consequences:**
  - *Pros:* Lifecycle persistence and audit history are added without altering alert evidence, generation rules, or event-review semantics; existing SQLite data is preserved.
  - *Cons:* The current workflow supports one-way sequential transitions and does not provide reopen or rollback operations.

### ADR-019: Patrol Evidence and Tracking Views Must Reflect Persisted Data
- **Context:** A patrol timeline is useful only when its timestamps, observations, images and tracking summaries can be traced to stored frame and tracker records. Missing telemetry/confidence and tracker gaps do not establish that an object is absent, lost, or reacquired.
- **Decision:** Populate Patrol Explorer from existing frame, observation, telemetry, event/alert-reference and track records. Render an image only when an image artifact exists; omit or mark unavailable missing observation fields. Present tracker IDs as run-scoped tracking labels, never as verified physical identity, and do not infer lost/reacquired state from gap counts.
- **Consequences:**
  - *Pros:* Frame selection remains evidence-backed, empty/missing evidence is transparent, and tracking continuity is not overstated.
  - *Cons:* The page cannot offer live streaming, fabricated video/bounding boxes, or claims not explicitly represented by persisted records.

---

## 2. Development Roadmap (Milestones 2–9)

| Milestone | Scope & Deliverables | Status |
|---|---|---|
| **M2: Data Models & DB Schema** | `backend/app/config.py`, `schemas.py`, `memory/db.py`, `memory/repository.py`, `.env.example` | Completed |
| **M3: Telemetry Simulation & Frame Indexing** | `telemetry/simulator.py`, `telemetry/loader.py`, `telemetry/sync.py`, `perception/video_ingest.py` | Completed |
| **M4: Video Processing, Detection & Tracking** | `perception/detector.py`, `perception/tracker.py`, `perception/vlm_client.py` (Gemini + fallback) | Completed |
| **M5: Unified Perception & Entity Intelligence** | `perception/text_perceiver.py`, `perception/unified.py`, `event_engine/entity_tracker.py` | Completed |
| **M6: Event Correlation & Deterministic Alert Engine** | `event_engine/zone_manager.py`, `event_engine/correlator.py`, `alerts/engine.py` | Completed |
| **M7: LangGraph Analyst Agent & CLI** | `agents/analyst_agent.py`, `agents/tools.py`, `agents/summarizer.py`, `agents/cli.py` | Completed |
| **M8 / M8.1: FastAPI Backend, React UI & QA Fixes** | `backend/app/api/`, `backend/app/main.py`, `frontend/`, repeat-entry & greeting QA fixes | Completed |
| **M9 / Final Alignment: Evaluation, Benchmarking & Docs** | `benchmarks/`, `backend/app/demo_seed.py`, `docs/evaluation.md`, `docs/testing.md`, `AI_USAGE_LOG.md` | Completed |

---

## 3. Major Technical Risks & Mitigations

1. **Moving Drone Camera Breaking Static Image-Space Zones**
   - *Risk:* When a drone pans or flies forward, static normalized image polygons shift relative to ground landmarks.
   - *Mitigation:* Label coordinate frame explicitly (`image_normalized`), support per-patrol/time-segment zone profiles (`camera_zone_hint` from telemetry), and document static-hover vs pan limitations in `report/`.
2. **YOLO Tracker ID Switches Under Occlusion or Low FPS**
   - *Risk:* At 2 FPS analysis rate, fast vehicles or occluded pedestrians may receive a new `tracker_id`, splitting a single loitering incident into two shorter events.
   - *Mitigation:* Configurable `target_fps` (default 2–5 FPS for tracking, keyframe selection sparser), `max_track_gap_sec` correlation tolerance, `track_continuity_score` transparency, and `visual_similarity_candidates` linking fragmented segments with explicit uncertainty.
3. **Cloud VLM / LLM Rate Limits, Cost, or Offline Evaluation**
   - *Risk:* Evaluators running locally without a `GEMINI_API_KEY` (or hitting free-tier quota) could see crashes.
   - *Mitigation:* First-class `MockFallbackVLMProvider` and deterministic `AnalystService` fallback tested in CI/pytest; system remains 100% functional without external keys.
4. **Windows Path, OpenCV Codec, & Ultralytics Weight Download Issues**
   - *Risk:* Windows backslash paths, missing `ffmpeg` codecs, or slow first-run YOLO weight downloads can break demos.
   - *Mitigation:* Use `pathlib.Path` everywhere, validate video codecs on ingest with clear error messages, and pre-cache/document `yolov8n.pt` weight location in `README.md`.
5. **Agent Hallucination on "Zero-Evidence" Questions**
   - *Risk:* LLMs tend to invent plausible security events when asked *"What happened at the North Gate?"* if nothing occurred there.
   - *Mitigation:* Strict tool-first prompt + programmatic post-check verifying that any cited `event_id` exists in retrieved tool outputs, plus automated pytest negative-grounding tests.

---

## 4. Explicit Scope Boundaries & Limitations

- No biometric face recognition or license-plate OCR identity claims (visual similarity is strictly advisory).
- No autonomous physical drone flight control or automated alert dispatch to external authorities (read-only analysis + human review).
- Real-time RTSP streaming is out of scope for v1 unless added cleanly after batch/recorded patrol ingestion is rock-solid; architecture supports batch/segmented patrol files reliably and deterministically.
