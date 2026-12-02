# SKYTRACE Scalability & Concurrency Validation Results

> All metrics in this report were measured directly from freshly executed runs of [`benchmarks/run_benchmarks.py`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/run_benchmarks.py) and [`benchmarks/run_scalability_100k_and_context.py`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/run_scalability_100k_and_context.py) against isolated temporary SQLite databases. Neither `data/skytrace.db` nor `data/demo.db` was modified.

## 1. Environment & Database Configuration

| Component | Measured Configuration |
| :--- | :--- |
| Operating System | `Windows-10-10.0.26300-SP0` (`AMD64`) |
| CPU | `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel` (`10` physical / `12` logical cores) |
| RAM | `15.68 GB` |
| Python | `3.10.9` |
| SQLite Engine | `3.39.4` |
| Journal Mode | `wal` (`PRAGMA journal_mode = WAL`) |
| Foreign Keys | `1` (`PRAGMA foreign_keys = ON`) |
| Synchronous Mode | `1` (`PRAGMA synchronous = NORMAL`) |
| Busy Timeout | `5000 ms` (`PRAGMA busy_timeout = 5000`, `sqlite3.connect(..., timeout=30.0)`) |
| FTS5 Tokenizer | `porter unicode61` |
| Benchmark Generated At | `2026-12-02T04:10:27.998680+00:00` |

### Reproducible Synthetic Dataset Generation Method

Workloads are generated deterministically by `_generate_synthetic_patrol_workload()` in [`benchmarks/run_benchmarks.py`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/run_benchmarks.py#L160-L246) (`random_seed = 42`, `frames_per_patrol = 500` for pipeline workloads and `1,000` for bulk-indexed query scaling). Frames step at `2.0s` (`0.5 Hz` logical patrol intervals) across five deterministic security observation templates covering daytime vehicle movement (`zone_entrance`), delivery unloading (`zone_loading_bay`), routine perimeter patrols (`zone_perimeter_north`), restricted server-yard entry (`zone_restricted_yard` every 100th frame at `idx % 100 == 50`), and nighttime perimeter motorcycle sightings (`idx % 100 == 75`). Telemetry samples, `UnifiedObservation` parsing (`parse_frame_description`), `TemporalEventCorrelator`, `ZoneManager`, `EntityTracker`, and `_TimedAlertEngine` rule evaluation + alert persistence all execute through the production application code paths—never bare SQL inserts—in full-pipeline workloads. Setup generation time is recorded separately (`setup_included_in_processing_time = false`).

---

## 2. Full-Pipeline Workloads (`1,000`, `10,000`, and `100,000` Frames)

Each full-pipeline run executes Stage 1 (`create_patrol_run`, `add_telemetry_samples`, per-frame `create_frame`, `add_observations`) followed by Stage 2 & 3 (`TemporalEventCorrelator.process_observation` -> zone resolution -> entity candidate resolution -> Event DNA upsert & `events_fts` sync -> `AlertEngine` rule evaluation & alert persistence) and Stage 4 query / end-to-end `SecurityAnalystAgent.ask()` profiling.

| Workload Target | Status | Frames Ingested | Obs Correlated | Events / Alerts | DB Size (MB) | Setup (s) | Ingest (s) | Pure Corr (s) | Alert Eval (s) | Total Proc (s) | Ingest FPS | Corr (obs/s) | E2E FPS | Mean Alert Eval / Event (ms) | RSS Delta (MB) | `tracemalloc` Peak (MB) |
| ---: | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1,000** | `completed` | 1,000 | 1,000 | 26 / 14 | 2.094 | 0.2179 | 14.8702 | 55.5293 | 7.3322 | 77.7317 | 67.25 | 15.91 | 12.86 | 7.332 | +27.07 | 19.99 |
| **10,000** | `completed` | 10,000 | 10,000 | 260 / 140 | 18.734 | 1.4115 | 108.2934 | 571.1865 | 65.4958 | 744.9756 | 92.34 | 15.71 | 13.42 | 6.550 | +408.63 | 383.20 |
| **100,000** | `partial_ingestion_budget` | 7,000 / 100,000 | 1,440 / 7,000 | 37 / 20 | 8.750 | 17.6098 | 91.3467 | 80.3502 | 10.3953 | 182.0923 | 76.63 | 15.87 | 7.91 | 7.219 | +232.70 | 495.99 |

### Pipeline Latency Metrics (`p50` & `p95`, ms)

| Workload | FTS5 Frame Search `p50` / `p95` | Structured Obs Query `p50` / `p95` | Event Query `p50` / `p95` | Analyst Toolkit Retrieval `p50` / `p95` | End-to-End Analyst Q&A `p50` / `p95` |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **1,000** | 4.859 / 5.924 ms | 5.947 / 7.601 ms | 9.482 / 11.762 ms | 75.904 / 87.428 ms | 87.275 / 505.264 ms |
| **10,000** | 18.107 / 27.765 ms | 7.998 / 11.032 ms | 19.597 / 28.617 ms | 116.611 / 175.608 ms | 112.450 / 731.168 ms |
| **100,000** (`7k` partial) | 13.907 / 22.325 ms | 7.668 / 14.557 ms | 15.406 / 31.929 ms | 115.803 / 189.886 ms | 198.776 / 940.610 ms |

### Bottleneck Analysis & Honest 100K Runtime Behavior

- **Why `100,000` full-pipeline ingestion is time-boxed:** At measured full-pipeline throughput (`67.25–92.34 frames/s` synchronous per-frame ingestion and `~15.7–15.9 obs/s` incremental per-observation correlation), ingesting and correlating `100,000` frames synchronously requires **~18–25 minutes for per-frame ingestion commits plus ~105 minutes for per-observation correlation + incremental `events_fts` / `entity_appearances` SQLite commits** on single-node synchronous SQLite WAL. Under the 90s per-stage budget, the `100,000`-frame workload accurately hit `partial_ingestion_budget` at `7,000 / 100,000` frames (`91.3467s`) and `1,440` correlated observations (`80.3502s`).
- **Measured Optimization Verified:** Eliminating negative-lookup cache misses in [`TemporalEventCorrelator._get_vlm`](file:///C:/Users/vyshn/SKYTRACE/backend/app/event_engine/correlator.py#L160-L164) and optimizing SQLite connection pragma setup in [`backend/app/memory/db.py`](file:///C:/Users/vyshn/SKYTRACE/backend/app/memory/db.py#L315-L340) lifted correlation throughput from ~`4.04 obs/s` to **`15.71–15.91 obs/s`**, enabling `10,000` frames to complete end-to-end (`744.98s`). Remaining correlation time is dominated by synchronous per-observation SQLite commit churn (`upsert_entity`, `add_entity_appearance`, `upsert_event`, `get_event`, and `events_fts` re-indexing inside `db_session`).

---

## 3. Bulk-Indexed Query Scaling Across `1,000`, `10,000`, and `100,000` Frames

To measure true indexed storage footprint and query latency at full `100,000`-frame scale without multi-hour synchronous per-frame commit overhead, `_bulk_seed_benchmark_db()` seeds normalized `patrol_runs`, `telemetry_samples`, `frames`, `observations`, `observations_fts`, `events`, `event_frames`, `events_fts`, and `alerts` tables in a single SQLite transaction (`30` query iterations per metric per scale).

From [`benchmarks/results/query_scaling_results.csv`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/query_scaling_results.csv):

| Indexed Frames | Observations / Events | DB Size (MB) | Bulk Seed (s) | FTS5 Search `p50` / `p95` | Structured Frame/Obs `p50` / `p95` | Event Query `p50` / `p95` | Analyst Toolkit `p50` / `p95` |
| ---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **1,000** | 1,000 / 100 | 1.828 | 0.0656 | 4.752 / 8.477 ms | 5.955 / 9.089 ms | 16.024 / 30.964 ms | 100.128 / 171.519 ms |
| **10,000** | 10,000 / 1,000 | 16.219 | 0.6436 | 16.104 / 26.141 ms | 4.990 / 7.045 ms | 16.525 / 19.589 ms | 109.278 / 172.008 ms |
| **100,000** | 100,000 / 10,000 | 161.750 | 6.8893 | 122.853 / 154.069 ms | 5.980 / 9.898 ms | 34.916 / 64.513 ms | 214.010 / 336.313 ms |

Independent confirmation from [`benchmarks/results/query_scaling_1k_10k_100k.csv`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/query_scaling_1k_10k_100k.csv) measured FTS5 `p95` at `4.860 ms` (1K), `15.482 ms` (10K), and `154.388 ms` (100K), with structured B-tree lookup `p95` staying below `8.0 ms` across all scales (`6.098 ms` at 1K, `5.511 ms` at 10K, `7.969 ms` at 100K).

---

## 4. SQLite WAL Handling & Concurrent Read/Write Verification

Verified via `run_sqlite_wal_concurrency_benchmark(scale_frames=1000, duration_sec=3.0, reader_threads=4)` in [`benchmarks/results/wal_concurrency_results.csv`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/wal_concurrency_results.csv):

- **Configuration Verified:** `journal_mode = wal`, `foreign_keys = 1`, `synchronous = 1`, `busy_timeout_ms = 5000`.
- **Concurrent Workload:** `1` writer thread continuously inserting frames & observations concurrently with `4` reader threads executing FTS5 searches, event queries, and alert lookups for `3.061s`.
- **Results:**
  - Writer operations completed: **`56`** (`p50 = 52.588 ms`, `p95 = 80.502 ms`)
  - Reader operations completed: **`596`** (`p50 = 18.817 ms`, `p95 = 46.824 ms`)
  - SQLite lock errors (`database is locked`): **`0`**
  - Unexpected errors: **`0`**
  - Peak `-wal` file size observed: **`3,951.05 KB`**
  - Post-load `PRAGMA wal_checkpoint(TRUNCATE)` latency: **`0.155 ms`** (`0` uncheckpointed pages remaining after writers/readers closed)

---

## 5. FastAPI API Responsiveness Under `10,000`-Frame Load

Verified via FastAPI `TestClient` against a `10,000`-frame populated SQLite WAL database (`1,000` events, `200` alerts) in [`benchmarks/results/api_latency_under_load.csv`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/api_latency_under_load.csv):

| Method | Endpoint | Iterations | HTTP 200 OK | Errors | Mean (ms) | `p50` (ms) | `p95` (ms) | Max (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GET` | `/health` | 15 | 15 | 0 | 26.795 | 26.330 | 33.970 | 33.970 |
| `GET` | `/api/dashboard/summary` | 15 | 15 | 0 | 110.835 | 110.180 | 144.446 | 144.446 |
| `GET` | `/api/patrols?limit=50` | 15 | 15 | 0 | 5.489 | 5.446 | 7.465 | 7.465 |
| `GET` | `/api/patrols/{run_id}` | 15 | 15 | 0 | 58.165 | 52.093 | 138.539 | 138.539 |
| `GET` | `/api/patrols/{run_id}/frames` | 15 | 15 | 0 | 57.650 | 41.190 | 198.203 | 198.203 |
| `GET` | `/api/patrols/{run_id}/observations?q=hoodie&limit=50` | 15 | 15 | 0 | 11.509 | 11.027 | 20.264 | 20.264 |
| `GET` | `/api/patrols/{run_id}/events?limit=100` | 15 | 15 | 0 | 16.114 | 15.534 | 21.135 | 21.135 |
| `GET` | `/api/patrols/{run_id}/alerts?limit=100` | 15 | 15 | 0 | 9.115 | 9.131 | 10.609 | 10.609 |
| `POST` | `/api/analyst/ask` | 10 | 10 | 0 | 254.909 | 251.501 | 296.414 | 296.414 |

**Concurrent API Load (`4` workers, `60` mixed requests):**
- Successful `200 OK` responses: **`60 / 60`** (`0` errors)
- Total duration: **`2.3114s`** (`25.96 req/s`)
- Latency: **`p50 = 20.615 ms`**, **`p95 = 696.657 ms`**, `max = 795.644 ms`

---

## 6. Bounded Agent Context via Hierarchical Summaries

Rather than injecting raw frame-by-frame observation arrays into LLM prompts, SKYTRACE routes summaries through [`HierarchicalSummarizer`](file:///C:/Users/vyshn/SKYTRACE/backend/app/agents/summarizer.py#L86-L282) and enforces prompt-payload caps inside [`compact_evidence_for_prompt()`](file:///C:/Users/vyshn/SKYTRACE/backend/app/agents/prompts.py#L22-L106) (stripping per-frame lists, omitting duplicate Event DNA blobs on summary rows, and capping minute/hour buckets, events, frames, and alerts).

From [`benchmarks/results/context_size_comparison.csv`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/context_size_comparison.csv):

| Frames | Events | Raw Frame Context (Chars / Est. Tokens) | Hierarchical Summary (`PatrolSummary`, Chars / Est. Tokens) | Bounded Analyst Prompt (`build_evidence_prompt`, Chars / Est. Tokens) | Bounded Compression Ratio |
| ---: | ---: | :---: | :---: | :---: | ---: |
| **50** | 5 | 33,279 / ~8,320 tok | 11,911 / ~2,978 tok | 19,164 / ~4,791 tok | **1.74x** |
| **250** | 25 | 166,987 / ~41,747 tok | 55,840 / ~13,960 tok | 45,773 / ~11,444 tok | **3.65x** |
| **1,000** | 100 | 668,689 / ~167,173 tok | 220,337 / ~55,085 tok | 65,834 / ~16,459 tok | **10.16x** |
| **10,000** | 1,000 | 6,697,329 / ~1,674,333 tok | 1,869,828 / ~467,457 tok | 102,365 / ~25,592 tok | **65.43x** |

At `10,000` frames, raw frame injection (`~1.67M` estimated tokens) exceeds standard LLM context windows by an order of magnitude, whereas the bounded prompt built by [`build_evidence_prompt`](file:///C:/Users/vyshn/SKYTRACE/backend/app/agents/prompts.py#L109-L128) stays capped at **`~25.6K` tokens** (`65.43x` reduction) while retaining hierarchical minute/hour aggregations, top event summaries, alert traces, and provenance notes.

---

## 7. Artifact Index & Reproduction Commands

- Full benchmark summary JSON: [`benchmarks/results/benchmark_summary.json`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/benchmark_summary.json)
- Full-pipeline workload CSV: [`benchmarks/results/benchmark_results.csv`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/benchmark_results.csv)
- Query scaling CSV (`1K`, `10K`, `100K`): [`benchmarks/results/query_scaling_results.csv`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/query_scaling_results.csv)
- Standalone 100K query scaling CSV: [`benchmarks/results/query_scaling_1k_10k_100k.csv`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/query_scaling_1k_10k_100k.csv)
- SQLite WAL concurrency CSV: [`benchmarks/results/wal_concurrency_results.csv`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/wal_concurrency_results.csv)
- API latency under 10K load CSV: [`benchmarks/results/api_latency_under_load.csv`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/api_latency_under_load.csv)
- Raw vs bounded context CSV: [`benchmarks/results/context_size_comparison.csv`](file:///C:/Users/vyshn/SKYTRACE/benchmarks/results/context_size_comparison.csv)

```bash
python -m benchmarks.run_benchmarks
python -m benchmarks.run_scalability_100k_and_context
python -m pytest -q
```
