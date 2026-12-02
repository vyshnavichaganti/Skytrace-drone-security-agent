# SKYTRACE — Evaluation Methodology

## 1. Guiding Principles

SKYTRACE's evaluation suite is designed to verify correctness, quantify alert noise suppression, and expose failure boundaries honestly rather than optimize synthetic benchmark scores:

1. **Isolated Per-Scenario Execution**: Every evaluation scenario executes in a dedicated temporary SQLite database without reading or mutating `data/skytrace.db` or `data/demo.db`.
2. **Strict Ground-Truth vs. Uncertainty Separation**: Cross-patrol vehicle candidate matches are never treated as verified physical identity (`is_identity_verified=False`). Undefined Precision/Recall/F1 denominators (`TP+FP=0` or `TP+FN=0`) report `None` (`undefined`) instead of `1.0`.
3. **Strict Domain Separation**: Simulated text-scenario parsing (`source_type="text"`), synthetic visual tests (`source_type="visual"`), real CPU `yolov8n.pt` + OpenCV inference on `vtest_25s.avi`, and unvalidated live Gemini Vision (`GEMINI_API_KEY` unset) are never conflated.
4. **Train/Dev vs. Held-Out Freeze**: Rule/lexicon behavior is never tuned against the `held_out` extraction or scenario split; gaps on unseen synonyms/modifiers are preserved and analyzed as honest error modes.

---

## 2. Evaluation Suites (A–E)

### A. Event Detection (`benchmarks/evaluate_events.py`, `benchmarks/ground_truth.py`)
- **Dataset (`19` scenarios, [ground_truth_dataset.json](file:///c:/Users/vyshn/SKYTRACE/data/simulated/ground_truth_dataset.json))**: Covers both positive triggers and negative controls:
  - Night loitering (`gt_16_night_loitering`, `01_night_loiter.yaml`, inclusive `300s` main-gate policy threshold)
  - Short daytime stay (`gt_03_vehicle_short_stay`)
  - Repeat vehicle entry with explicit departure (`gt_05_repeat_entry_cross_patrol`, `gt_13_intra_run_departure_return`)
  - Two similar non-identical vehicles (`gt_11_similar_non_identical_vehicles`)
  - Restricted-zone entry (`gt_04_restricted_zone_entry`, `gt_12_visual_restricted_loiter`)
  - Midnight-wrapping after-hours activity (`gt_17_midnight_wrap_after_hours`, `23:59:40Z -> 00:00:15Z` within `22:00..06:00` UTC)
  - Authorized daytime commercial delivery (`gt_18_authorized_delivery`)
  - Telemetry dropout & stale telemetry (`gt_10_missing_telemetry`, `gt_19_stale_telemetry_gap`)
  - Public/entrance zone policy exclusions (`gt_14_public_zone_repeat_excluded`, `gt_15_entrance_repeat_excluded`)
  - Normal daytime baseline & degraded unknown/incomplete frames (`gt_01_normal_daytime`, `gt_02_vehicle_transit`, `gt_07_unknown_object`, `gt_08_incomplete_frame_info`)
- **Matching Criteria & Duplicate Penalty**: Alerts are matched 1-to-1 on `(rule_id, zone_id, object_class)`, exact `severity`, trigger timestamp inside parent event `[start_ts_sec, end_ts_sec]`, and supporting frame overlap. Multiple un-suppressed alerts sharing the same key are penalized as `duplicate_emission` false positives.
- **Alert Latency Metrics**:
  - `processing_latency_ms`: Measured wall-clock CPU time (`time.perf_counter()`) to execute temporal event correlation, entity resolution, and deterministic rule evaluation on the scenario batch.
  - `trigger_delay_sec`: Domain timeline delta `min(alert.trigger_timestamp_sec) - min(observation.timestamp_sec)` for triggered scenarios (reflecting `0.0s` immediate triggers vs dwell accumulation such as `195.0s`/`300.0s` loitering).

### B. Extraction & Generalization (`benchmarks/evaluate_independent.py`)
- **Inputs ([independent_eval_cases.json](file:///c:/Users/vyshn/SKYTRACE/data/simulated/independent_eval_cases.json))**: Evaluated across `object_label`, `vehicle_type`, `color`, `zone_id`, and composite explicit attributes (`clothing`, `activity`, `vehicle_make_model`).
- **Development vs. Held-Out Split**:
  - `dev` split (`20` extraction cases, `10` scenario cases): Used while developing `text_perceiver.py` paraphrase/synonym normalization.
  - `held_out` split (`14` extraction cases, `4` scenario cases): Authored independently with unseen color terms (`navy`, `burgundy`, `charcoal`, `maroon`), compound nouns (`utility cart`, `safety vest`, `security contractor`, `panel van`, `cargo van`), and unseen vehicle make/models (`Toyota Tacoma`). `text_perceiver.py` was **not** modified after authoring `held_out`.

### C. Cross-Domain Retrieval & FTS5 Normalization (`benchmarks/evaluate_retrieval.py`)
- **Methodology**: Ingests YAML/JSON text scenarios alongside a synthetic visual YOLO patrol adapted via `visual_to_unified_observations`. Ground-truth evidence ID lists (`expected_evidence_ids`) are derived directly from authoritative stored observation/event records, and every query returns exact set-based TP/FP/FN, Precision, Recall, F1, and metadata completeness (`frame_id`, `run_id`, `timestamp_sec`, `zone_id`, `object_label`, `description`, `evidence_reference`).
- **Query Classes**: Exact object tokens, `F150` <-> `F-150` bidirectional equivalence, multi-term model/color phrases (`"Ford F-150"`, `Ford F150`, `blue Ford F150`), structured class lookup (`primary_class="truck"`) vs FTS summary co-occurrence (`query="truck"`), cross-domain (`text` + `visual`), time windows, zone intersections, nonexistent queries, quoted/punctuated strings, blank inputs, and 6 malformed/hostile FTS5 expressions.

### D. Robustness & Edge-Case Suite (`benchmarks/evaluate_robustness.py`)
- `20` automated isolated checks verifying behavior under: missing telemetry, missing/negative timestamps, out-of-order telemetry and observation timestamps, stale telemetry tolerance windows, unknown objects, empty patrols, paraphrased descriptions, missing attributes, conflicting object attributes, duplicate frames, repeated frame suppression, consecutive slow-FPS observations vs genuine departure-return, missing frame artifacts, path traversal, invalid search filters, malformed FTS5 inputs, DB foreign-key transaction rollback, and replayed API scenarios.

### E. Controlled Ablation Study (`benchmarks/evaluate_ablation.py`)
- **Design**: Evaluates `4` configurations against the **exact same 19 ground-truth scenarios** and matching rules:
  1. `full_system`: Baseline with all defenses active.
  2. `no_entity_correlation`: `EntityTracker(..., enable_correlation=False)` (isolated singletons per observation; intra/cross-patrol candidate linking disabled).
  3. `no_replay_deduplication`: `enable_alert_dedup=False`, `cooldown_sec=0.0`, `isolate_same_scenario_replays=False`, `require_departure_for_intra_run_reentry=False`.
  4. `no_zone_eligibility_policy`: All zones set `ZonePolicy(repeat_entry=True)` and `RULE_LOITERING` / `RULE_REPEAT_ENTRY` `monitored_levels` widened to include `public`.

### F. Real Visual Perception vs. Synthetic Separation (`scripts/validate_perception.py`)
- Real computer vision performance is evaluated separately on [vtest_25s.avi](file:///c:/Users/vyshn/SKYTRACE/data/videos/vtest_25s.avi) (`250` frames @ `10.0 fps`, Apache-2.0 sample) using `yolov8n.pt` + ByteTrack vs `SimpleIOUTracker`, documented with saved annotated sample frames in [real_perception_validation.md](file:///c:/Users/vyshn/SKYTRACE/docs/real_perception_validation.md). Live Gemini Vision remains unvalidated due to missing `GEMINI_API_KEY` and offline sandbox constraints.
