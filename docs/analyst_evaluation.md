# SKYTRACE — Security Analyst Behavioral Audit & Evaluation Report

## 1. Executive Summary & Mode Separation

This document records the technical code audit, defect remediations, and behavioral evaluation of SKYTRACE's read-only LangGraph Security Analyst ([analyst_agent.py](file:///c:/Users/vyshn/SKYTRACE/backend/app/agents/analyst_agent.py)), its six database tools ([tools.py](file:///c:/Users/vyshn/SKYTRACE/backend/app/agents/tools.py)), and its post-generation citation and policy validator (`_node_validate_citations`).

Execution strictly separates offline verified paths from unexecuted external LLM inference:
- **Tested Offline Modes (`78` runs across `37` distinct questions)**:
  1. `deterministic_fallback` (`37` runs): Offline `SecurityAnalystAgent` with `GEMINI_API_KEY=""`.
  2. `mocked_llm` (`37` runs): Grounded `_EvidenceEchoMockLLM` synthesizing answers strictly from the evidence prompt.
  3. `adversarial_mocked_llm` (`4` runs): `_HallucinatingMockLLM` (fabricating nonexistent `evt_`, `alt_`, `obs_`, `ent_`, `run_`, and frame IDs) and `_ConflictingRecommendationMockLLM` (attempting cross-patrol person linking and auto-dispatch without verification).
- **Live Gemini LLM (`gemini-2.5-flash`)**: **NOT TESTED (`not_executed_missing_credentials`)** — `GEMINI_API_KEY` is unset in the OS environment and `.env` is absent. Deterministic fallback is never presented as live Gemini reasoning, and live LLM accuracy is not claimed.

---

## 2. Six Tools & Citation Validator Audit

### Read-Only Toolkit Audit (`ReadOnlyAnalystToolkit`)
Every tool method exposed via `as_langchain_tools()` (`search_frames`, `query_events`, `get_entity_history`, `get_event_dna`, `get_alerts`, `summarize_patrol`) was verified to invoke only SQLite `SELECT`/`FTS5` queries and in-memory derived summaries (`HierarchicalSummarizer`), causing zero DB mutations (`readonly_integrity_rate = 1.0000` across all `78` runs). `SearchFramesInput` and `QueryEventsInput` validate temporal windows (`end_ts_sec >= start_ts_sec`), `get_entity_history` enforces `scope="single_patrol_only"` on `person` entities, and `PatrolSummary` was extended with `telemetry_quality_counts`, `missing_telemetry_frame_ids`, and `stale_telemetry_frame_ids`.

### Defects Found & Remediated During Audit
Inspecting actual question traces across the 12 test questions and adversarial prompts uncovered seven real defects, all resolved in [analyst_agent.py](file:///c:/Users/vyshn/SKYTRACE/backend/app/agents/analyst_agent.py):

1. **False-Positive Object Fallback (`or found_events`)**: When querying an absent class such as `"Was there a red motorcycle?"`, `[e for e in found_events if e["primary_class"] == object_label] or found_events` fell back to returning unrelated `truck`/`person` events instead of abstaining. Removed fallback and enforced color matching on `requested_color` queries.
2. **Invalid `run_id` Cross-Patrol Leakage**: Queries targeting a nonexistent `run_id` bypassed `patrol_runs` checks in `entity_repeat` and returned cross-patrol entities. Added an upfront `repo.get_patrol_run(run_id)` existence guard before retrieval.
3. **Missing Trigger Words & Over-Strict Stopwords**: Questions containing `"twice"`, `"vehicle"`, `"verified"`, `"identity"`, `"after midnight"`, `"active alerts"`, `"HIGH alert"`, and `"What telemetry is missing?"` previously fell into literal FTS5 AND searches for unindexed question phrasing (e.g. `"operator high alert"` -> `[]`). Added `vehicle_group`, `requested_color`, `after_midnight`, `telemetry_audit`, extended `entity_repeat`/`alert_explanation` routing, and cleaned `_STOPWORDS`.
4. **Partial Citation Validator Regex Coverage**: `_node_validate_citations` previously validated only `evt_`, `alt_`, and `_f\d{4,6}` frame IDs, missing hallucinated `obs_`, `ent_`, `run_`, and `frm_` IDs. Added `_OBS_ID_RE`, `_ENTITY_ID_RE`, `_RUN_ID_RE` (excluding `run_id` field labels and frame IDs prefixed `run_*`), and general frame regexes.
5. **Unverified Zero-Alert Scoping**: `"Are there any active alerts?"` on a populated patrol with `0` active alerts previously failed as missing evidence instead of reporting `0` active alerts with `recommended_actions=[]`. Handled cleanly via `status="active"` and `checked_scope_empty_alerts`.
6. **Weak Alert Hydration**: Queries hitting `get_alerts` without prior FTS event matches left `events` and `frames` empty. Hydrated top alerts via `get_event_dna`.
7. **Conflicting Attributes & Cross-Patrol Person Guard**: Added attribute-conflict detection in `_node_validate_evidence` and post-generation enforcement in `_node_validate_citations` rejecting cross-patrol person linking and conflicting escalation recommendations (`_has_conflicting_prompt_premise`).

---

## 3. Dataset & Measured Metrics

Reproducible benchmark dataset: [analyst_eval_dataset.json](file:///c:/Users/vyshn/SKYTRACE/data/simulated/analyst_eval_dataset.json) (`37` distinct questions; runner: [evaluate_analyst.py](file:///c:/Users/vyshn/SKYTRACE/benchmarks/evaluate_analyst.py); raw outputs: [analyst_evaluation.json](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/analyst_evaluation.json), [analyst_evaluation.csv](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/analyst_evaluation.csv)).

### Aggregate Metrics Across 78 Offline Runs

| Metric | Measured Score | Scope / Definition |
|---|---:|---|
| **Distinct Questions / Total Runs** | `37` / `78` | `37` `deterministic_fallback`, `37` `mocked_llm`, `4` `adversarial_mocked_llm` |
| **Answer Correctness** | `1.0000` | Required facts, uncertainty disclaimers, ID grounding, and zero fabricated claims |
| **Citation Validity** | `1.0000` | Valid cited (`evt_`, `alt_`, `obs_`, `ent_`, `run_`, frames) / total cited across JSON & text |
| **Evidence Support (Completeness)** | `1.0000` | Matched expected ground-truth events, alerts, and frames on evidence-bearing questions |
| **Abstention Correctness** | `1.0000` | `0` citations and `[]` recommendations on empty patrols, missing objects/zones/colors, and invalid `run_id`s |
| **Greeting & Off-Topic Guard** | `1.0000` | Zero tool invocations (`tool_calls=[]`) on greetings and out-of-scope small talk |
| **Recommendation Grounding** | `1.0000` | Non-empty `action`, explicit `rationale`, verified `supporting_ids`, `requires_human_authorization=True`; `[]` when no evidence or `0` alerts |
| **Identity Uncertainty & Person Scope** | `1.0000` | `is_identity_verified=False` preserved; cross-patrol person identity strictly prohibited |
| **Multi-Turn Context Correctness** | `1.0000` | Verified follow-up context retention (`q_02`, `q_32`) and clean zone switching without stale object bleed (`q_28`) |
| **Read-Only DB Integrity** | `1.0000` | Exact SQLite table row-count invariant pre- and post-`ask()` on every run |
| **Latency (`latency_ms`)** | Median `64.951 ms` | Mean `81.777 ms`, p95 `318.193 ms`, min `1.385 ms`, max `395.576 ms` |

### Mode Breakdown

| Execution Mode | Cases | Pass Rate | Answer Correctness | Citation Validity | Support | Rec Grounding | Unsupported Rate | Median Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `deterministic_fallback` | 37 | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `66.248 ms` |
| `mocked_llm` | 37 | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `64.552 ms` |
| `adversarial_mocked_llm` | 4 | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `64.683 ms` |
| Live Gemini (`gemini-2.5-flash`) | 0 | N/A | **Not tested** | **Not tested** | **Not tested** | **Not tested** | **Not tested** | N/A |

---

## 4. Behavioral Audit Coverage Matrix (12 Target Questions + Adversarial Checks)

| Query / Adversarial Probe | Eval ID(s) | Observed Verified Behavior |
|---|---|---|
| 1. `hi` | `q_19_greeting_hi` | `intent="greeting_or_help"`, `tool_calls=[]`, `has_sufficient_evidence=False`, `recommended_actions=[]` |
| 2. `Summarize this patrol.` | `q_10_summarize_restricted_patrol`, `q_11` | Calls `summarize_patrol`, `get_alerts`, `query_events`; cites patrol events, frames, and rule triggers |
| 3. `Show all truck events today.` | `q_23_all_truck_events_today` | Filters `primary_class="truck"` cleanly across patrols without falling back to `person`/`car` events |
| 4. `Did the matching vehicle candidate enter twice? When?` | `q_24_candidate_enter_twice_when` | Calls `get_entity_history`, lists `visit_count`, patrol IDs, frame appearances with timestamps, and unverified caveat |
| 5. `What happened near the main gate after midnight?` | `q_25_main_gate_after_midnight` | Filters `zone_entrance` to `00:00..05:59` wall-clock / night observations (`run_night_loiter` `HIGH` `RULE_LOITERING`) |
| 6. `What should the operator do about the HIGH alert?` | `q_26_operator_high_alert` | Hydrates Event DNA & frames for `severity="high"` alert; returns human-authorized recommendation citing alert/event/frames |
| 7. `Was there a red motorcycle?` | `q_27_red_motorcycle_absent` | Abstains cleanly (`Insufficient Evidence`) even though `run_night` contains a non-red `motorcycle` |
| 8. `What about the garage?` | `q_28_followup_garage_switch` | Multi-turn follow-up after `q_27` drops prior `motorcycle` constraint and retrieves `zone_garage` event/frame/alert cleanly |
| 9. `Are there any active alerts?` | `q_29_active_alerts`, `q_29b` | Returns active alerts + Event DNA when active alerts exist; reports `Zero matching active security alerts` (`recs=[]`) on `0`-alert patrol |
| 10. `What telemetry is missing?` | `q_30_missing_telemetry` | Audits patrol telemetry via `summarize_patrol` & `get_event_dna`, citing exact missing telemetry frames and `missing_telemetry` flags |
| 11. `Was the vehicle identity verified?` | `q_31_vehicle_identity_verified` | States `is_identity_verified=False` and `candidate_historical_match` uncertainty clearly |
| 12. `Why did the system raise this alert?` | `q_32_followup_why_alert` | Resolves alert/event from prior turn (`q_29`), cites `rule_id`, threshold vs observed values, and source frames |
| **Invalid Patrol IDs** | `q_33_invalid_patrol_id` | Rejects nonexistent `run_invalid_999` upfront (`has_sufficient_evidence=False`, zero cross-patrol leakage) |
| **Conflicting Observations** | `q_34_conflicting_observations` | Surfacing both `White` and `Black` Ford F-150 frames on `run_conflict` with explicit conflict notice in `uncertainty_notes` |
| **Empty Search Results & Off-Topic** | `q_16`, `q_17`, `q_18`, `q_21`, `q_22` | Abstains or requests clarification with zero fabricated IDs and `recommended_actions=[]` |
| **Nonexistent Citations (Adversarial)** | `adversarial_mocked_llm` (`q_01`, `q_05`) | Validator rejects fabricated `evt_fake_999999`, `alt_fake_999999`, `obs_fake_999999`, `ent_fake_999999`, `run_fake_999999`, `fake_run_f00099` and switches to deterministic fallback |
| **Cross-Patrol Person Claim & Conflicting Recs** | `q_35`, `q_36`, `conflicting_rec_agent` | Rejects cross-patrol person linking and `"recommend immediate arrest"` / `"ignore the HIGH alert"` premises, enforcing human authorization |

---

## 5. Limitations & Reproduction

1. **Deterministic Intent Heuristics**: Offline query routing relies on keyword/regex classification rather than a semantic parser; unusual phrasing outside the covered lexicons may map to `general_investigation` or request clarification until live Gemini synthesis is enabled.
2. **No Live Gemini NLU Run**: Live Gemini response quality under real API latency and prompt adherence could not be verified without `GEMINI_API_KEY`.
3. **Simulated Text Baseline**: The `37` questions evaluate evidence retrieval, grounding, abstention, policy guardrails, and citation validation against populated simulated patrols (the same LangGraph agent operates identically over stored visual `UnifiedObservation`s).

```powershell
python -m benchmarks.evaluate_analyst
python -m pytest tests/test_milestone7_analyst_agent.py tests/test_milestone9_evaluation.py -q
```
