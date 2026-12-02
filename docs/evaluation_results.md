# SKYTRACE — Evaluation Results

All results below were generated offline by running the reproducible scripts in [benchmarks/](file:///c:/Users/vyshn/SKYTRACE/benchmarks) and [scripts/](file:///c:/Users/vyshn/SKYTRACE/scripts) against isolated temporary databases (`data/skytrace.db` untouched). Ground-truth visual mAP/MOTA is omitted because `vtest_25s.avi` carries no annotated boxes, and live Gemini Vision/LLM calls were not executed (`GEMINI_API_KEY` unset).

---

## A. Event Detection Results ([evaluate_events.py](file:///c:/Users/vyshn/SKYTRACE/benchmarks/evaluate_events.py))

Source artifacts: [event_evaluation.json](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/event_evaluation.json), [event_evaluation_rules.csv](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/event_evaluation_rules.csv), [event_evaluation_scenarios.csv](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/event_evaluation_scenarios.csv).

Across **`19` ground-truth scenarios** (`gt_01`–`gt_19`):
- **Aggregate Metrics**: `TP=10`, `FP=0`, `FN=0`, Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, Duplicate Emissions `0`.
- **Alert Latency**: Mean CPU processing latency `308.389 ms` across all 19 scenarios (`228.711 ms`–`607.832 ms` on triggered scenarios); mean timeline trigger delay `71.25 s` across the `8` alert-producing scenarios:
  - Immediate triggers (`0.0 s` delay): `gt_04_restricted_zone_entry` (`468.741 ms`), `gt_05_repeat_entry_cross_patrol` (`243.035 ms`), `gt_06_nighttime_activity` (`228.711 ms`), `gt_12_visual_restricted_loiter` (`395.209 ms`), `gt_17_midnight_wrap_after_hours` (`257.319 ms`).
  - Accumulation / return triggers: `gt_13_intra_run_departure_return` (`75.0 s`, `350.553 ms`), `gt_09_vehicle_loitering_entrance` (`195.0 s`, `607.832 ms`), `gt_16_night_loitering` (`300.0 s`, `508.413 ms`).

| Rule / Scope | TP | FP | FN | Precision | Recall | F1 | Duplicates |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RULE_RESTRICTED_ZONE_ENTRY` | 2 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `RULE_LOITERING` | 3 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `RULE_AFTER_HOURS_ACTIVITY` | 3 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| `RULE_REPEAT_ENTRY` | 2 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0 |
| **OVERALL (19 scenarios)** | **10** | **0** | **0** | **1.0000** | **1.0000** | **1.0000** | **0** |

---

## B. Synthetic Text Extraction Results — Dev vs. Held-Out ([evaluate_independent.py](file:///c:/Users/vyshn/SKYTRACE/benchmarks/evaluate_independent.py))

Source artifacts: [independent_evaluation.json](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/independent_evaluation.json), [independent_extraction_splits.csv](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/independent_extraction_splits.csv), [independent_extraction.csv](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/independent_extraction.csv), [independent_scenarios.csv](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/independent_scenarios.csv).

`text_perceiver.py` was **not** tuned against the `14`-case `held_out` split, exposing realistic generalization limits on unseen lexicon terms:

| Split | Cases | Object Acc | Color Acc | Vehicle Type Acc | Zone Acc | Explicit Attrs Acc |
|---|---:|---:|---:|---:|---:|---:|
| **`dev` (tuning split)** | 20 | `1.0000` | `0.6429` | `0.7500` | `0.9500` | `0.8571` |
| **`held_out` (frozen unseen)** | 14 | `0.8571` | `0.2727` | `0.4286` | `0.9286` | `0.5000` |
| **Combined (`dev + held_out`)** | 34 | `0.9412` | `0.4800` | `0.6000` | `0.9412` | `0.6923` |

**Held-Out Error Analysis**:
- **Objects (`12/14`)**: Unseen role nouns `"security contractor"` (`ext_ho_02`) and `"utility cart"` (`ext_ho_10`) fell back to `unknown` without heuristic hallucination.
- **Colors (`3/11`)**: Unseen shade synonyms (`navy`, `grey`, `burgundy`, `charcoal`, `maroon`) returned `None` (`dark blue` mapped to `"dark"`), showing why visual/VLM attribute enrichment is required rather than relying on static text rules.
- **Downstream Scenario Alerts (`14` scenarios: `10 dev`, `4 held_out`)**: `dev` Precision `1.0000` / Recall `1.0000` / F1 `1.0000` (`TP=3, FP=0, FN=0`); `held_out` Precision `1.0000` / Recall `1.0000` / F1 `1.0000` (`TP=3, FP=0, FN=0`); overall alert latency median `90.299 ms`, p95 `206.915 ms`.

---

## C. Cross-Domain Retrieval & FTS5 Results ([evaluate_retrieval.py](file:///c:/Users/vyshn/SKYTRACE/benchmarks/evaluate_retrieval.py))

Source artifacts: [retrieval_evaluation.json](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/retrieval_evaluation.json), [retrieval_evaluation.csv](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/retrieval_evaluation.csv).

- **Measured Results (`20` cases)**: `20 / 20` passed (`0` failed, `0` FTS5 syntax errors).
- **Set-Based Evidence Metrics**: `TP=75`, `FP=0`, `FN=0`, Micro-Precision `1.0000`, Micro-Recall `1.0000`, Micro-F1 `1.0000`.
- Verified `F150` <-> `F-150` exact result equivalence (`f150_equivalence_verified=true`), cross-domain `text` + `visual` observation retrieval (`cross_domain_verified=true`), complete `evidence_reference` fields on every frame hit, and `[]` safe returns on 6 malformed FTS5 queries.

---

## D. Robustness & Edge-Case Suite ([evaluate_robustness.py](file:///c:/Users/vyshn/SKYTRACE/benchmarks/evaluate_robustness.py))

Source artifacts: [robustness_results.json](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/robustness_results.json), [robustness_results.csv](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/robustness_results.csv).

- **Measured Pass Rate**: **`20 / 20` passed (`0` failed)** across missing telemetry (`rob_01`), missing/negative timestamps (`rob_02`), unknown objects (`rob_03`), empty patrols (`rob_04`), duplicate frames (`rob_05`), repeated observations (`rob_06`), conflicting attributes (`rob_07`), similar vehicles (`rob_08`), missing frame images/path traversal (`rob_09`), invalid search filters (`rob_10`), empty/malformed FTS5 (`rob_11`), unknown IDs (`rob_12`), DB transaction rollback (`rob_13`), slow-FPS consecutive stays (`rob_14`), genuine departure/return (`rob_15`), public-zone exclusion & replayed scenarios (`rob_16`), paraphrased descriptions (`rob_17`), missing attributes (`rob_18`), out-of-order telemetry/observation timestamps (`rob_19`), and stale telemetry (`rob_20`).

---

## E. Controlled Ablation Study ([evaluate_ablation.py](file:///c:/Users/vyshn/SKYTRACE/benchmarks/evaluate_ablation.py))

Source artifacts: [ablation_results.json](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/ablation_results.json), [ablation_results.csv](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/ablation_results.csv).

Executed on the identical `19`-scenario ground-truth benchmark:

| Ablation Condition | TP | FP | FN | Precision | Recall | F1 | Raw Alerts | Dups | Delta Noise (FP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`full_system` (Baseline)** | 10 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 10 | 0 | 0 |
| **`no_entity_correlation`** | 6 | 7 | 4 | 0.4615 | 0.6000 | 0.5217 | 13 | 6 | +7 (`+3` raw alerts) |
| **`no_replay_deduplication`** | 10 | 9 | 0 | 0.5263 | 1.0000 | 0.6896 | 19 | 8 | +9 (`+9` raw alerts) |
| **`no_zone_eligibility_policy`** | 10 | 2 | 0 | 0.8333 | 1.0000 | 0.9091 | 12 | 0 | +2 (`+2` raw alerts) |

**Ablation Takeaways**:
1. Disabling **entity correlation** collapses Recall (`1.0000 -> 0.6000`) and F1 (`0.5217`) by breaking cross-patrol / intra-run repeat-entry tracking and fragmenting continuous stays (`gt_04`, `gt_05`, `gt_09`, `gt_13`, `gt_16`, `gt_17`).
2. Disabling **replay & cooldown deduplication** increases raw alert emissions by `+90%` (`10 -> 19` alerts, Precision `1.0000 -> 0.5263`) via un-suppressed frame duplicates (`8` duplicates) and visit inflation (`gt_05`).
3. Disabling **zone eligibility policy** injects false `RULE_REPEAT_ENTRY` alerts (`Precision 0.8333`) on routine traffic in `zone_loading_bay` (`gt_14`) and `zone_entrance` (`gt_15`).

---

## F. Real Visual Perception Summary (Separate from Text Evaluation)

Detailed in [real_perception_validation.md](file:///c:/Users/vyshn/SKYTRACE/docs/real_perception_validation.md) and [real_perception_validation.json](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/real_perception_validation.json):
- **YOLOv8n + OpenCV on `vtest_25s.avi` (`250` source frames @ `10.0 fps`)**:
  - `ByteTrack @ 0.6 fps`: `15` frames, `51` high-conf detections, `9` tracks (`9.671 s` CPU), visually confirmed severe moving-pedestrian drops (`0/7` pedestrians at frame 234 vs `10` raw `predict()` boxes) and ID swap (`id=2`).
  - `SimpleIOU @ 2.0 fps` (`predict()`): `50` frames, `426` detections (`400` high-conf, `26` low-conf candidates including 1 real sign-post false positive caught at `0.35 < 0.45`), `160` fragmented tracks (`9.775 s` CPU).
- **Live Gemini Vision (`gemini-2.5-flash`)**: **Not validated** (`GEMINI_API_KEY` unset; offline sandbox). Only deterministic `MockFallbackVLMProvider` (`6/6` fallback) and mocked client tests ran.

---

## G. Reproduction Commands

```powershell
python -m benchmarks.evaluate_events
python -m benchmarks.evaluate_independent
python -m benchmarks.evaluate_retrieval
python -m benchmarks.evaluate_robustness
python -m benchmarks.evaluate_ablation
python scripts/validate_perception.py --mode both
```
