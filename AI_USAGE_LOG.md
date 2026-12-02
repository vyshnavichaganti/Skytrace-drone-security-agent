# SKYTRACE — AI Assistance & Engineering Usage Log

This log documents how AI tools were used during the design, implementation, debugging, evaluation, and documentation of SKYTRACE, along with the human architectural choices and manual verification performed.

---

## Division of Responsibility

| Area | Human / Principal Architect Decisions | AI-Assisted Acceleration | Verification Method |
|---|---|---|---|
| **System Architecture (M1)** | Chose SQLite + FTS5 + WAL (`EventMemoryRepository`), separated perception from deterministic YAML rule evaluation (`AlertEngine`), enforced read-only analyst boundary, and strictly separated `observed_video` from `synthetic_scenario` provenance. | Drafted Markdown architecture specs and Mermaid diagrams reviewed line by line. | Architecture review and approval gate before M2. |
| **Core Backend & Schemas (M2–M6)** | Specified Pydantic v2 domain models, Event DNA bundle, binary-search telemetry sync (`matched` / `interpolated` / `missing`), CPU YOLO + ByteTrack fallback, deterministic text parser, and non-verified cross-patrol identity rules (`is_identity_verified=False`). | Implemented boilerplate modules, SQL schema statements, and milestone pytest suites (`test_milestone2`..`test_milestone6`). | Executed offline `pytest` suite across temp SQLite DBs on Windows. |
| **LangGraph Analyst Agent (M7)** | Defined the 5-node read-only graph (`classify_question -> retrieve_evidence -> validate_evidence -> generate_answer -> validate_citations`) and deterministic fallback requirement. | Implemented toolkit wrappers, hierarchical summarizer, CLI demo, and mocked-LLM citation rejection tests. | Verified read-only DB invariant, citation filtering, and `--demo` CLI output. |
| **Full-Stack Web App (M8)** | Approved FastAPI REST endpoints and dark security-ops React + TypeScript dashboard layout consuming live SQLite state without hardcoded metrics. | Generated typed FastAPI routers, React Router pages, and `TestClient` API tests. | Ran `uvicorn` + `vite`, verified browser screenshots manually, and ran `npm --prefix frontend run build`. |
| **QA Bug Discovery & Fixes (M8.1)** | Inspected live browser dashboard screenshots and flagged false `RULE_REPEAT_ENTRY` alerts on `01_normal_daytime_patrol`, slow-FPS consecutive-frame visit inflation on `09_vehicle_loitering_entrance`, `"hi"` broad alert dumps, and cross-page alert/suppressed count visibility. | Traced `data/skytrace.db` state, patched `EntityTracker` (departure requirement + same-scenario replay isolation), added `monitored_levels` to `RULE_REPEAT_ENTRY`, implemented greeting/clarification intents, and added M8.1 QA tests. | Verified zero false alerts across repeated scenario reruns and exact count agreement across all endpoints (`53 passed, 1 skipped`). |
| **Independent Evaluation & Benchmarking (M9 / Final Alignment)** | Enforced zero-fabrication rules: separate setup vs measured times, `undefined` denominator handling, independent non-circular test cases, and honest reporting when `yolov8n.pt` / `GEMINI_API_KEY` are absent or 50K/100K per-frame ingestion exceeds budget. | Implemented benchmark harnesses, clean `demo_seed.py`, FTS5 `F150`/`F-150` query expansion, `recommended_actions`, matplotlib chart generator, and submission docs. | Ran every benchmark and pytest file directly and transcribed actual measured outputs into `docs/evaluation.md` and `docs/testing.md`. |

---

## Safeguards Against Over-Reliance on AI Outputs

1. **Zero LLM Alert Decisions:** Triggering security alerts (`RULE_RESTRICTED_ZONE_ENTRY`, `RULE_LOITERING`, `RULE_AFTER_HOURS_ACTIVITY`, `RULE_REPEAT_ENTRY`) runs purely in Python (`AlertEngine`) against YAML configs — an LLM never decides whether an alert fires.
2. **Post-Generation Citation Guard:** `validate_citations` regex-scans LLM responses (`evt_*`, `alt_*`, `*_f*`) and discards any hallucinated ID not present in SQLite query results before falling back to verified synthesis.
3. **Human Authorization Gate:** `RecommendedAction.requires_human_authorization` is typed `Literal[True]` so recommendations remain strictly advisory.
4. **Honest Missing-Dependency Reporting:** Tests and reports explicitly distinguish deterministic text simulations from live YOLO (`test_optional_real_yolo_smoke` skipped) and live Gemini inference (`not_executed_missing_credentials`).
