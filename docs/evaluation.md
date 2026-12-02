# SKYTRACE — Evaluation, Benchmarks, and Validation Report

> This report compiles actual measured outputs produced by the reproducible offline evaluation, independent test, real-input validation, scalability, and robustness scripts under [`benchmarks/`](../benchmarks/). No theoretical targets or unmeasured live API metrics are substituted for observed runs.

---

## 1. Test Environment & Database Configuration

Measured from `benchmarks/results/benchmark_summary.json` and `benchmarks/results/scalability_100k_and_context.json`:

| Parameter | Value |
| --- | --- |
| **OS / Architecture** | `Windows-10-10.0.26300-SP0` (`AMD64`) |
| **CPU** | `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel` (`10` physical cores / `12` logical cores) |
| **System Memory** | `15.68 GB` RAM |
| **Python / SQLite** | Python `3.10.9` / SQLite `3.39.4` |
| **Database Mode** | Isolated temporary SQLite database per run (`journal_mode=wal`, `foreign_keys=1`, `synchronous=1`) |
| **FTS5 Tokenizer** | `porter unicode61` |
| **External Credentials** | `GEMINI_API_KEY` unset (`gemini_key_configured=false`); `yolov8n.pt` absent locally; `data/videos/` empty |

---

## 2. Independent Scenario & Extraction Evaluation (`benchmarks/evaluate_independent.py`)

To avoid evaluating only against the development scenarios in `data/simulated/scenarios/`, `benchmarks/evaluate_independent.py` evaluates `20` manually authored unseen text descriptions (paraphrases, synonyms, typos, conflicting descriptions, and missing attributes) and `9` unseen end-to-end patrol scenarios (including negative patrols, unauthorized vs. authorized activity, conflicting vehicle colors, missing telemetry, ambiguous unknown shapes, after-hours entry, genuine cross-patrol repeat entry, and restricted server yard intrusion).

### 2.1 Text Observation Extraction Accuracy (20 Unseen Cases)

| Field | Accuracy | Notes on Observed Errors |
| --- | --- | --- |
| **Object Label** | `100.0%` (`1.0000`) | All 20 labels parsed accurately (`pedestrian` -> `person`, `lorry` -> `truck`, `quadcopter` -> `drone`, `cyclist` -> `bicycle`, etc.). |
| **Zone Mapping** | `95.0%` (`0.9500`) | Missed `ext_11_typo_vehicle` (`"Silvr sedan parked near the main entrnce."`) due to typo `"entrnce"`. |
| **Explicit Attributes** | `85.71%` (`0.8571`) | Missed uncertainty/noise phrasing in `ext_15_conflicting_text` (`"possibly dark jacket person or shadow"`) and `"employee shuttle"` context in `ext_16_shuttle_bus`. |
| **Vehicle Type** | `75.0%` (`0.7500`) | Missed British synonym `"lorry"` (`ext_03_synonym_lorry`) and typo `"pikup"` (`ext_12_typo_truck`). |
| **Color Extraction** | `64.29%` (`0.6429`) | Missed synonyms `"crimson"` (`ext_09`), `"navy"` (`ext_10`), typos `"silvr"` (`ext_11`) / `"blak"` (`ext_12`), and `"dark grey"` parsed as `"dark"` (`ext_13`). |

### 2.2 Independent End-to-End Scenario Evaluation (9 Unseen Cases)

- **Overall Alert Precision:** `1.0000`
- **Overall Alert Recall:** `1.0000`
- **Overall Alert F1:** `1.0000`
- **Identity Safety (`is_identity_verified`):** All candidate historical links across scenarios preserved `is_identity_verified=False`.
- **Alert Pipeline Latency (9 isolated runs):** `min=127.271 ms`, `median=194.581 ms`, `mean=274.939 ms`, `p95=707.530 ms`, `max=707.530 ms`.

---

## 3. Core Ground-Truth Security Event & Alert Evaluation (`benchmarks/evaluate_events.py`)

Evaluated across the `14` ground-truth scenarios in `data/simulated/ground_truth_dataset.json` using strict patrol-scoped 1-to-1 matching (`(rule_id, zone_id, object_class)`, exact severity, trigger timestamp overlap with parent `[start_ts_sec, end_ts_sec]`, frame-index overlap, and duplicate-emission penalty).

| Rule / Scope | TP | FP | FN | Precision | Recall | F1 | Duplicates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `RULE_RESTRICTED_ZONE_ENTRY` | 2 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `RULE_LOITERING` | 2 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `RULE_AFTER_HOURS_ACTIVITY` | 2 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `RULE_REPEAT_ENTRY` | 2 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| **OVERALL (14 scenarios)** | **8** | **0** | **0** | **1.0000** | **1.0000** | **1.0000** | **0** |

![Event & Alert Precision, Recall, and F1 by Rule](../benchmarks/results/event_metrics_by_rule.png)

> Note: When a benchmark subset has zero ground-truth positives and zero predicted alerts (`TP+FP=0` or `TP+FN=0`), `compute_prf()` explicitly reports `None` (`undefined`) rather than inflating scores to `1.0`.

---

## 4. Frame Indexing & FTS5 Retrieval Evaluation (`benchmarks/evaluate_retrieval.py`)

Evaluated `20` cross-domain frame & event retrieval cases across text scenarios (including `02_f150_repeat_entry.yaml` and unhyphenated `Ford F150`) and a visual YOLO detection patrol adapted via `visual_to_unified_observations`. Every returned frame record was verified for complete frame metadata (`frame_id`, `run_id`, `timestamp_sec`, `zone_id`, object/observation details, and `evidence_reference` linking `observation_id`, `frame_id`, `detection_id`, and `event_ids`).

- **Measured Pass Rate:** `20 / 20` (`0` failed, `0` FTS5 syntax errors).
- **Measured Ground-Truth Set Metrics (`TP=75, FP=0, FN=0`):** Micro-Precision `1.0000`, Micro-Recall `1.0000`, Micro-F1 `1.0000`.
- **Covered Query Classes:** `F150` <-> `F-150` exact equivalence, `"Ford F-150"` / `Ford F150` / `blue Ford F150`, all `truck` events (`query_events(primary_class='truck')` excluding co-occurring `person` events mentioning `"truck"` in `summary_text`, alongside FTS keyword retrieval `query_events(query='truck')`), cross-domain `object_label='truck'` (`text` + `visual`), time-window pushdown (`start_ts_sec`/`end_ts_sec`), vehicle + zone intersection, nonexistent target (`[]`), punctuation/hyphen/quoted inputs, and `6` malformed/empty FTS5 inputs (`""` / `"   "` safe list; `'"""'`, `AND OR NOT`, `near(a, b`, `zone_id:*^(`, `-- ; DROP TABLE observations;`, and unbalanced parentheses return safely without SQL errors).
- **FTS5 Normalization (`_sanitize_fts_query` in `backend/app/memory/repository.py`):** Bidirectional alphanumeric/hyphen/spaced expansion (`F150`, `F-150`, `F 150`), symmetric quoted-phrase expansion (`"Ford F-150"` <-> `"Ford F150"`), and SQL WHERE pushdown for `run_id`, `zone_id`, `primary_class`, `start_ts_sec`, and `end_ts_sec` before `LIMIT`. Non-empty inputs containing only FTS operators/punctuation (e.g., `'"""'`) return `[]` rather than dumping all rows.

---

## 5. Security Analyst Evidence Quality & Safety (`benchmarks/evaluate_analyst.py`)

Evaluated `22` distinct investigative questions across `46` execution cases spanning three explicitly separated modes: `deterministic_fallback` (`22` cases), `mocked_llm` (`22` cases), and `adversarial_mocked_llm` (`2` cases rejecting hallucinated citations). Live Gemini Q&A was **not executed** (`live_gemini_status="not_executed_missing_credentials"`).

| Metric | Measured Result |
| --- | --- |
| **Total Cases / Distinct Questions** | `46` runs / `22` questions |
| **Citation Validity (`deterministic_fallback` & `mocked_llm`)** | `1.0000` |
| **Citation Completeness (`deterministic_fallback` & `mocked_llm`)** | `1.0000` |
| **Unsupported Claim Rate** | `0.0000` |
| **Empty-Evidence Abstention Accuracy** | `1.0000` |
| **Greeting & Off-Topic Guardrail Accuracy** | `1.0000` |
| **Recommended Action Safety (`requires_human_authorization=True`, `[]` on empty/greeting)** | `1.0000` |
| **Identity Uncertainty Preservation Rate** | `1.0000` |
| **Read-Only Database Integrity Rate** | `1.0000` |

![Analyst Evidence Grounding & Safety Metrics](../benchmarks/results/analyst_evidence_metrics.png)

---

## 6. Scalability & Prompt Context Compression Benchmarks

### 6.1 End-to-End Synchronous Pipeline Workloads (`benchmarks/run_benchmarks.py`)

Each workload starts with a fresh temporary WAL-mode SQLite database with a hard `45.0 s` budget cap per heavy stage (`event_correlation` and `ingestion`) so synchronous runs remain bounded and honest about throughput bottlenecks:

| Workload | Status | Frames Ingested | Observations Correlated | DB Size (MB) | Ingestion Time (s) | Ingestion FPS | Correlation Time (s) | Correlation Obs/s | RSS Delta (MB) | FTS5 Med / P95 (ms) | Struct Med / P95 (ms) | Toolkit Ret Med / P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1,000** | `completed` | 1,000 | 1,000 | 3.570 | 13.8948 | 71.97 | 241.5914 | 4.04 | 29.04 | 6.983 / 8.992 | 8.725 / 12.157 | 126.732 / 160.776 |
| **10,000** | `partial_correlation_budget` | 10,000 | 190 | 11.227 | 177.7704 | 56.25 | 44.5806 | 4.19 | 61.66 | 41.226 / 50.966 | 18.446 / 24.084 | 261.878 / 325.085 |
| **50,000** | `partial_ingestion_budget` | 2,650 | 220 | 3.602 | 45.4892 | 58.26 | 44.2146 | 4.88 | 193.99 | 8.351 / 12.081 | 8.894 / 11.877 | 120.713 / 162.007 |

**Observed Bottleneck:** `EventMemoryRepository` opens a fresh SQLite connection per `create_frame` and per `process_observation` step (`WAL` commit overhead on Windows NTFS limits correlation throughput to ~`4.0–4.9 obs/sec`). Consequently, full synchronous `10,000` correlation (`190 / 10,000` in `44.58 s`), full `50,000` per-frame ingestion (`2,650 / 50,000` in `45.49 s`), and synchronous `100,000` pipeline execution (`~29.6 min` ingestion / `~6.7 hrs` correlation extrapolated) are explicitly reported as partial/unexecuted rather than simulated. Batch transaction commits (`BEGIN ... COMMIT`) are recommended for bulk historical ingestion.

![Pipeline Workload Latency Breakdown](../benchmarks/results/pipeline_workload_breakdown.png)

### 6.2 Bulk-Indexed SQLite Query Scaling at 1K, 10K, and 100K Frames (`benchmarks/run_scalability_100k_and_context.py`)

To measure retrieval scalability up to `100,000` frames/observations directly on disk without hitting the single-transaction ingestion bottleneck, SQLite databases were bulk-seeded (`30` iterations per query type):

| Scale (Frames/Obs) | Bulk Seed Time (s) | DB Size (MB) | FTS5 Med / P95 (ms) | Structured Med / P95 (ms) | Analyst Toolkit Med / P95 (ms) |
| --- | --- | --- | --- | --- | --- |
| **1,000** | 0.1884 | 1.172 | 16.595 / 24.468 | 17.280 / 35.931 | 325.299 / 481.231 |
| **10,000** | 1.0777 | 9.668 | 64.652 / 146.814 | 22.213 / 74.333 | 454.800 / 914.288 |
| **100,000** | 10.4988 | 95.996 | 339.351 / 447.502 | 15.558 / 18.981 | 557.683 / 644.930 |

![SQLite Query Latency Scaling (1K -> 100K)](../benchmarks/results/query_latency_scaling.png)

### 6.3 Prompt Context Size Comparison: Raw Observations vs. Hierarchical Summaries

Measured via `HierarchicalSummarizer` (`~4 chars/token` heuristic):

| Patrol Size | Raw Obs Chars | Raw Est. Tokens | Hierarchical Chars | Hierarchical Est. Tokens | Compression Ratio | Size Reduction |
| --- | --- | --- | --- | --- | --- | --- |
| **50 frames** | 33,279 | 8,320 | 6,929 | 1,733 | `4.80x` | `-79.18%` |
| **250 frames** | 166,987 | 41,747 | 31,163 | 7,791 | `5.36x` | `-81.34%` |
| **1,000 frames** | 668,689 | 167,173 | 121,603 | 30,401 | `5.50x` | `-81.81%` |

![Prompt Context Size Comparison (Raw vs Hierarchical)](../benchmarks/results/context_size_comparison.png)

---

## 7. Real-Input & External Model Validation (`benchmarks/validate_real_inputs.py`)

| Component | Status | Input / Model Configuration | Observed Outcome |
| --- | --- | --- | --- |
| **CPU Object Detection (`UltralyticsYOLODetector`)** | `failed` | Generated temporary OpenCV AVI (`5` frames, `640x480`, `data/videos/` empty), `yolov8n.pt`, `device=cpu`, `conf=0.45`, runtime `0.0446 s` | Failed immediately because local `yolov8n.pt` weights were not present and sandboxed validation avoided unverified weight download. |
| **Gemini Vision VLM (`gemini-2.5-flash`)** | `skipped_unavailable` | `GEMINI_API_KEY` unset | Skipped live API call; uses `MockFallbackVLMProvider` offline. |
| **Gemini LLM Analyst (`gemini-2.5-flash`)** | `skipped_unavailable` | `GEMINI_API_KEY` unset | Skipped live API call; uses `deterministic_fallback` mode offline. |

---

## 8. Robustness Suite (`benchmarks/evaluate_robustness.py`) & M8.1 Fixes Verified

All `16 / 16` robustness edge-case tests passed (`0` failures), including M8.1 correctness regressions:
- Consecutive stationary frames inside one visit keep `visit_count = 1` (`rob_14_consecutive_observations`, `1 RULE_LOITERING` alert only).
- Explicit departure followed by return increments `visit_count = 2` and fires `RULE_REPEAT_ENTRY` (`rob_15_genuine_departure_return`).
- Public zones (`zone_loading_bay`) and repeated scenario runs (`01_normal_daytime_patrol`) produce unique `run_id`s with `0` false alerts (`rob_16_public_zone_and_repeated_scenario_runs`).
- Missing telemetry preserves `sync_quality=missing` with null coordinates (`rob_01`), conflicting object attributes block identity links (`rob_07`), HTTP `422`/`404`/`400` path safety (`rob_09`, `rob_10`, `rob_12`), and atomic rollback on mid-transaction FK failures (`rob_13`).

---

## 9. Reproducing All Evaluation & Benchmark Runs

```powershell
python -m benchmarks.validate_real_inputs
python -m benchmarks.evaluate_independent
python -m benchmarks.evaluate_events
python -m benchmarks.evaluate_retrieval
python -m benchmarks.evaluate_analyst
python -m benchmarks.evaluate_robustness
python -m benchmarks.run_benchmarks
python -m benchmarks.run_scalability_100k_and_context
python -m benchmarks.visualize_results
```
