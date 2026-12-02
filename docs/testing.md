# SKYTRACE — Testing & Verification Guide

This document describes the automated test suites, QA defect verification, dynamic-input & emergency edge cases, and reproducible test commands across all milestones of SKYTRACE.

---

## 1. Test Suite Architecture

All tests run offline inside isolated temporary SQLite databases (`tmp_path`) without modifying `data/skytrace.db` or requiring paid external API keys.

| Test File | Scope Covered | External Keys Needed |
|---|---|---|
| [test_milestone2_models_and_memory.py](file:///c:/Users/vyshn/SKYTRACE/tests/test_milestone2_models_and_memory.py) | Pydantic v2 domain models, settings resolution, SQLite WAL + foreign keys, Event DNA round-trip, FTS5 search & structured filters | None |
| [test_milestone3_telemetry_and_ingest.py](file:///c:/Users/vyshn/SKYTRACE/tests/test_milestone3_telemetry_and_ingest.py) | Telemetry simulator, CSV/JSON loader, binary-search `TelemetrySynchronizer` (`matched`/`interpolated`/`missing`), OpenCV frame extraction & corrupt-video guard | None |
| [test_milestone4_perception.py](file:///c:/Users/vyshn/SKYTRACE/tests/test_milestone4_perception.py) | YOLO output parsing & confidence tiers, graceful missing-weights failure, intra-clip tracking gaps & run isolation, VLM fallback (`test_optional_real_yolo_smoke` skips if `yolov8n.pt` absent) | Optional YOLO weight (`yolov8n.pt`) |
| [test_milestone5_unified_perception.py](file:///c:/Users/vyshn/SKYTRACE/tests/test_milestone5_unified_perception.py) | Text parser extraction, text provenance invariants (`bbox=None`, `confidence=None`), visual-to-unified adapter, `EntityTracker` unverified matching & patrol isolation, 10 scenario ingestion | None |
| [test_milestone6_event_engine.py](file:///c:/Users/vyshn/SKYTRACE/tests/test_milestone6_event_engine.py) | Polygon & text `ZoneManager`, midnight-crossing after-hours logic, missing telemetry/timestamp guards, restricted-zone/loitering/repeat-entry rules, cooldown deduplication, low-confidence visual suppression | None |
| [test_milestone7_analyst_agent.py](file:///c:/Users/vyshn/SKYTRACE/tests/test_milestone7_analyst_agent.py) | 6 read-only toolkit functions & filter validation, `HierarchicalSummarizer`, deterministic fallback, multi-turn follow-up resolution, hallucinated citation rejection, offline `--demo` CLI | None (mocked LLM + fallback) |
| [test_milestone8_api.py](file:///c:/Users/vyshn/SKYTRACE/tests/test_milestone8_api.py) | FastAPI `TestClient`: `/health`, dashboard telemetry, scenario execution, ordered patrol frames, frame-linked event/alert references, missing observation confidence, persisted track spans/counts/gaps, missing telemetry, empty patrol frames, event/DNA/entity endpoints, HITL review, operator alert lifecycle, path-traversal, read-only analyst routes | None |
| [test_canonical_yaml_scenarios.py](file:///c:/Users/vyshn/SKYTRACE/tests/test_canonical_yaml_scenarios.py) | Canonical night-loitering, repeat-entry and normal-day scenario behavior | None |
| [test_milestone81_qa.py](file:///c:/Users/vyshn/SKYTRACE/tests/test_milestone81_qa.py) | QA regression: repeated normal-patrol reruns (`0` alerts), consecutive slow-FPS continuous presence (`visit_count=1`), intra-run departure+return & cross-patrol repeat entry, `zone_loading_bay` exclusion, `"hi"`/off-topic greeting guards, dashboard/patrol/event alert count agreement | None |
| [test_milestone9_evaluation.py](file:///c:/Users/vyshn/SKYTRACE/tests/test_milestone9_evaluation.py) | Precision/Recall/F1 undefined denominator handling, ground-truth dataset & isolation, duplicate emission penalties, analyst citation evaluation, 16-case robustness checks, benchmark output schema | None |
| [test_final_alignment.py](file:///c:/Users/vyshn/SKYTRACE/tests/test_final_alignment.py) | Clean demo seed script idempotency & primary DB protection, bidirectional `F150`/`F-150` & malformed FTS5 retrieval, independent extraction & scenario evaluation, `RecommendedAction` human-authorization & abstention checks, raw vs hierarchical context compression | None |

---

## 2. Dynamic-Input, Emergency, and Failure-Mode Test Cases

| Case Category | Test Scenario / Input | Expected & Verified Outcome |
|---|---|---|
| **Restricted Perimeter Breach (Emergency High)** | Person enters `zone_restricted_yard` across 3 consecutive observations (`04_person_approaching_restricted.json`) | Single `high`-severity `RULE_RESTRICTED_ZONE_ENTRY` alert emitted with `suppressed_count=2`, `recommended_actions` require human verification (`requires_human_authorization=True`). |
| **Extended Loitering Under Slow Sampling** | Vehicle dwells `0s..220s` at `65s` intervals near `zone_entrance` (`09_vehicle_loitering_entrance.json`) | Single `medium` `RULE_LOITERING` alert emitted (`suppressed_count=1`), continuous stationary frames keep `visit_count=1` (no false repeat-entry alarm). |
| **After-Hours Activity Boundary** | Confirmed `23:30 UTC` wall clock vs `14:00 UTC` vs missing timestamp; `22:00..06:00` midnight wrap | `RULE_AFTER_HOURS_ACTIVITY` triggers at `23:30 UTC` or explicit `"nighttime"` text; conservatively skipped when UTC timestamp and lighting evidence are absent. |
| **Dynamic Telemetry Dropouts & Missing Zones** | Empty telemetry log + `zone_id=null` + glare-obscured text (`08_incomplete_frame_info.json`, `gt_10_missing_telemetry`) | Preserves `telemetry_quality="missing"` with `lat=None, lon=None`, resolves zone to `zone_unassigned`, downgrades `evidence_quality="degraded"`, emits `0` false alerts. |
| **Conflicting Attributes vs Similar Vehicles** | Black vs White Ford F-150 (`rob_07`, `ind_04`) vs Black Ford F-150 across 2 patrols (`05` -> `05b`) | Color conflict blocks entity linking (`0` repeat alerts); matching non-conflicting black Ford F-150 emits `candidate_historical_match` with `is_identity_verified=False`. |
| **Malformed Search & Path-Traversal Inputs** | `'"""'`, `'AND OR NOT'`, `'-- ; DROP TABLE'`, `end_ts_sec < start_ts_sec`, `..bad.jpg` | Sanitized FTS5 returns `[]` for non-empty malformed/punctuation-only queries (never raises `OperationalError` or leaks full tables); blank queries list filtered rows; invalid windows return HTTP `422` / `ValidationError`; artifact traversal returns HTTP `400`. |
| **Database Transaction Integrity Failure** | Foreign-key violation mid-transaction inside `db_session` (`rob_13`) | Raises `DatabaseIntegrityError` and rolls back uncommitted partial writes cleanly. |

---

## 3. Milestone 8.1 Defects & Verified Corrections

1. **False `RULE_REPEAT_ENTRY` on Re-run Normal Patrols:** Re-running `01_normal_daytime_patrol` in the shared SQLite DB linked replay runs onto prior runs of the exact same synthetic `video_path`. Fixed via `EntityTracker(..., isolate_same_scenario_replays=True)`.
2. **Consecutive Frame Visit Inflation:** Gaps `>30s` inside a continuous stationary stay (`09_vehicle_loitering_entrance`) incremented `visit_count` without departure evidence. Fixed via `require_departure_for_intra_run_reentry=True`.
3. **Public Zone Repeat-Entry Exposure:** `zone_loading_bay` (`restriction_level="public"`) could emit `RULE_REPEAT_ENTRY`. Fixed via `monitored_levels: [monitored, restricted]` in `backend/config/rules.yaml` and `AlertEngine`.
4. **Broad Alert Retrieval on Greetings/Chitchat:** `"hi"` and off-topic text triggered fallback `get_alerts()`. Fixed via `greeting_or_help` and `clarification_needed` intents in `SecurityAnalystAgent`.
5. **Cross-Page Alert/Suppressed Count Exposure:** Added `total_suppressed_alerts` and per-patrol `suppressed_alerts_count` + `severity_breakdown` across API and UI pages.

---

## 4. Verification Commands

```powershell
# Full automated regression suite
python -m pytest -v

# Clean demo database seed (idempotent; use --reset to rebuild data/demo_skytrace.db)
python -m backend.app.demo_seed --reset
python -m backend.app.demo_seed

# Cross-domain FTS5 retrieval precision/recall benchmark
python -m benchmarks.evaluate_retrieval

# Frontend TypeScript check & production build
npm --prefix frontend run build
```

## 5. Latest Verified Workspace Run

The following results were obtained during the final documentation synchronization:

| Command | Result |
|---|---|
| `python -m pytest -q` | **92 passed**, 1 warning, in 127.17 seconds. The warning is a LangChain pending-deprecation notice: a future version changes the default for `allowed_objects`. |
| `npm --prefix frontend run build` | **Passed**; `tsc -b` and Vite production build completed successfully. |

The full pytest run includes the canonical scenario tests and the focused API tests for dashboard telemetry, alert lifecycle persistence/transitions, and Patrol Explorer evidence. No browser-based manual interaction check was run; the frontend result establishes a production build, not end-to-end UI behavior.
