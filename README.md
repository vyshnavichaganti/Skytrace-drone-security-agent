# SKYTRACE — Drone Security Analyst Agent

SKYTRACE is an evidence-first drone security analysis system that processes drone video frames and timestamped telemetry (plus deterministic text-based simulated patrol scenarios) to detect security incidents, assemble inspectable **Event DNA**, trigger deterministic rule-based alerts, track historical candidate entities safely, and answer investigative questions via a read-only LangGraph Security Analyst agent.

---

## Core Architecture

1. **Perception (`backend/app/perception/`)**
   - **Visual Mode:** OpenCV frame indexing (`video_ingest.py`), Ultralytics YOLO CPU object detection (`detector.py`), intra-clip tracking (`tracker.py`), and optional Gemini VLM enrichment (`vlm_client.py`).
   - **Text-Simulated Mode:** Deterministic offline scenario parser (`text_perceiver.py`) generating `UnifiedObservation` records without fabricating bounding boxes or visual confidence scores.
2. **Telemetry Synchronization (`backend/app/telemetry/`)**
   - Timestamped telemetry simulation (`simulator.py`) and CSV/JSON binary-search alignment (`sync.py`) explicitly preserving `matched`, `interpolated`, and `missing` sync statuses.
3. **Temporal Event Intelligence & Deterministic Alerts (`backend/app/event_engine/`, `backend/app/alerts/`)**
   - `ZoneManager`, `EntityTracker`, `TemporalEventCorrelator`, and `AlertEngine` evaluating explicit YAML rules (`backend/config/rules.yaml`, `backend/config/zones.yaml`) with cooldown deduplication and **Event DNA** provenance assembly.
   - Candidate historical matches across patrol runs are always marked `is_identity_verified=False`.
4. **SQLite + FTS5 Memory (`backend/app/memory/`)**
   - Normalized relational storage with foreign keys, WAL mode, FTS5 full-text indexes, Event DNA JSON persistence, and append-only `EventReview` audit trails (`EventMemoryRepository`).
5. **Read-Only LangGraph Security Analyst (`backend/app/agents/`)**
   - 5-node `StateGraph` (`classify_question -> retrieve_evidence -> validate_evidence -> generate_answer -> validate_citations`) enforcing database retrieval before synthesis, with offline deterministic fallback when `GEMINI_API_KEY` is not set.
6. **FastAPI Backend & React Dashboard (`backend/app/api/`, `backend/app/main.py`, `frontend/`)**
   - REST API serving live SQLite data, Event DNA inspection, HITL reviews, scenario execution, and analyst Q&A to a React + Vite + TypeScript + Tailwind CSS dashboard.

---

## Directory Structure

```text
SKYTRACE/
├── backend/
│   ├── app/
│   │   ├── agents/          # Read-only LangGraph Security Analyst, tools, summarizer, CLI
│   │   ├── alerts/          # Deterministic AlertEngine & YAML rule loader
│   │   ├── api/             # FastAPI router, Pydantic API schemas, ServiceContainer deps
│   │   ├── event_engine/    # TemporalEventCorrelator, EntityTracker, ZoneManager, Event DNA
│   │   ├── memory/          # SQLite schema, WAL/FTS5 initialization, EventMemoryRepository
│   │   ├── perception/      # Video ingest, YOLO detector, tracker, VLM client, text_perceiver
│   │   ├── telemetry/       # Telemetry simulator & CSV/JSON binary-search synchronizer
│   │   ├── config.py        # Pydantic Settings (.env)
│   │   ├── demo_seed.py     # Deterministic idempotent clean demo database seeder
│   │   ├── main.py          # FastAPI app factory & lifespan wiring
│   │   └── schemas.py       # Shared domain models
│   ├── config/              # zones.yaml and rules.yaml
│   └── requirements.txt
├── benchmarks/              # Reproducible evaluation, retrieval, analyst & scaling scripts
├── frontend/                # React + Vite + TypeScript + Tailwind CSS dashboard
│   ├── src/pages/           # DashboardPage, PatrolExplorerPage, InvestigationPage, AnalystPage
│   └── .env.example
├── data/
│   ├── simulated/scenarios/ # 3 canonical YAML + 10 evaluation JSON patrol scenarios
│   └── videos/              # Local test video inputs
├── docs/                    # Architecture, feature spec, ADRs, evaluation & scalability reports
├── scripts/                 # Clean demo DB seeding script (seed_demo.py)
├── tests/                   # Pytest offline test suite
├── AI_USAGE_LOG.md          # Engineering & AI tool usage attribution log
├── render.yaml              # Proposed Render backend Blueprint (single-worker + persistent disk)
└── .env.example
```

---

## Environment Configuration

Copy the example environment files before customizing local values:

```powershell
Copy-Item .env.example .env
Copy-Item frontend\.env.example frontend\.env
```

- **Backend (`.env.example`):**
  - Storage: `SKYTRACE_DB_PATH=data/skytrace.db`, `SKYTRACE_DEMO_DB_PATH=data/demo_skytrace.db`, `SKYTRACE_VIDEOS_DIR=data/videos`, `SKYTRACE_SIMULATED_DIR=data/simulated`, `SKYTRACE_ARTIFACTS_DIR=data/artifacts`, `SKYTRACE_ZONES_CONFIG=backend/config/zones.yaml`, `SKYTRACE_RULES_CONFIG=backend/config/rules.yaml`
  - Perception & rules: `SKYTRACE_TARGET_FPS=2.0`, `SKYTRACE_DET_CONF_THRESHOLD=0.45`, `SKYTRACE_YOLO_WEIGHTS=yolov8n.pt`, `SKYTRACE_YOLO_DEVICE=cpu`, `SKYTRACE_LOITER_THRESHOLD_SEC=15.0`, `SKYTRACE_ALERT_COOLDOWN_SEC=60.0`
  - Optional Gemini API (`GEMINI_API_KEY=`): leave empty to run offline in `deterministic_fallback` mode.
  - Note: `.gitignore` excludes `.env`, API keys, `*.db*` / `*.sqlite*`, generated `data/artifacts/`, and YOLO weights (`*.pt`) from Git tracking while preserving your local `data/skytrace.db`.
  - Server & CORS: `SKYTRACE_API_HOST=127.0.0.1`, `SKYTRACE_API_PORT=8000`, `SKYTRACE_CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173`
- **Frontend (`frontend/.env.example`):**
  - `VITE_API_BASE_URL=http://127.0.0.1:8000`

---

## Fresh-Clone Quickstart (Windows / POSIX)

### 1. Clone & Create Python Virtual Environment

```powershell
git clone <your-private-repo-url> SKYTRACE
cd SKYTRACE
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

POSIX (`bash`/`zsh`):

```bash
git clone <your-private-repo-url> SKYTRACE && cd SKYTRACE
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r backend/requirements.txt
```

### 2. Install Frontend Dependencies & Copy Env Templates

```powershell
npm --prefix frontend install
Copy-Item .env.example .env
Copy-Item frontend\.env.example frontend\.env
```

### 3. Seed Clean Demo Database (`data/demo.db`)

```powershell
$env:SKYTRACE_DB_PATH="data/demo.db"
python scripts\seed_demo.py --reset
```

### 4. Start Backend API & Frontend Dashboard

In terminal 1 (FastAPI backend on port `8000` pointing at clean `data/demo.db`):

```powershell
$env:SKYTRACE_DB_PATH="data/demo.db"
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In terminal 2 (React + Vite dev server on port `5173`):

```powershell
npm --prefix frontend run dev
```

Open `http://127.0.0.1:5173` (or `http://localhost:5173`) in your browser.

---

## Deployment Notes (Vercel Frontend + Render Backend)

Proposed deployment configs are provided in [`frontend/vercel.json`](frontend/vercel.json) (SPA route rewrites for React Router) and [`render.yaml`](render.yaml):

- **Frontend (Vercel):** Set Root Directory to `frontend`, Build Command `npm run build`, Output Directory `dist`, and environment variable `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`.
- **Backend (Render):** Requires **`--workers 1`** and a **Persistent Disk** (`mountPath: /var/data`, `SKYTRACE_DB_PATH=/var/data/demo.db`, `SKYTRACE_ARTIFACTS_DIR=/var/data/artifacts`), `SKYTRACE_CORS_ORIGINS=https://<your-vercel-domain>.vercel.app`, and optional `GEMINI_API_KEY` stored in Render platform environment variables.
- **Architectural Limitation:** Render Free tier uses an **ephemeral filesystem** (SQLite data resets on restart/redeploy) and only `512 MB` RAM (insufficient for loading `ultralytics` + PyTorch on live HTTP video upload). Persistent SQLite on Render requires a paid Starter+ Persistent Disk with a single worker instance (`--workers 1`), or migrating persistence + background perception workers to Postgres + an async worker queue.

---

## Simulated Demo Workflow

1. From the **Overview (`DashboardPage`)** in the web dashboard, select any of the 10 simulated scenarios (for example `04_person_approaching_restricted`, `05_repeated_similar_vehicle`, or `09_vehicle_loitering_entrance`) and click **Run Scenario** (`POST /api/scenarios/{scenario_name}/run`).
2. Open **Patrol Explorer** (`/patrols/:runId`) to inspect timeline frames, text observations (`Text Frame — No Rendered Video`), and telemetry sync quality.
3. Open **Event & Alert Investigation** (`/investigate` or `/events/:eventId`) to inspect **Event DNA**, rule evaluation traces, uncertainty notes, and submit Human-in-the-Loop reviews (`POST /api/events/{event_id}/review`).
4. Open **AI Security Analyst** (`/analyst`) to run patrol summaries (`POST /api/analyst/summary`) or evidence-grounded Q&A (`POST /api/analyst/ask`) with clickable event citations.

### Clean Demo Database Seeding

To seed a clean demo database at `data/demo.db` using the three canonical YAML scenarios (`01_night_loiter.yaml`, `02_f150_repeat_entry.yaml`, `03_normal_day.yaml`) through the API execution pipeline (never modifying `data/skytrace.db`):

```powershell
# Set isolated demo DB path and seed fresh canonical scenarios
$env:SKYTRACE_DB_PATH="data/demo.db"
python scripts\seed_demo.py --reset

# Repeated runs without --reset are idempotent (skip existing canonical scenarios)
python scripts\seed_demo.py

# Start the API against data/demo.db
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Expected canonical output on a fresh `data/demo.db`:
- `Patrols: 3` (`01_night_loiter`, `02_f150_repeat_entry`, `03_normal_day`)
- `Frames: 10` (`4 + 3 + 3`, all `Telemetry Quality: {'matched': 10}`; telemetry coordinates, altitude `m`, battery `%`, heading `°`, and speed are **synthetic** `simulated_telemetry` values embedded in the canonical YAML files, never real drone flight logs)
- `Observations: 10`, `Events: 6`
- `Alerts: 2`:
  - `1` `HIGH` `RULE_LOITERING` alert (`01_night_loiter.yaml`, 00:01–00:06 IST)
  - `1` `MEDIUM` `RULE_REPEAT_ENTRY` alert (`02_f150_repeat_entry.yaml`, garage return after loading-bay departure)
  - `0` alerts from `03_normal_day.yaml`

In POSIX shells, pass `SKYTRACE_DB_PATH=data/demo.db uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`.

Alternatively, to seed all legacy evaluation JSON scenarios into `data/demo_skytrace.db`:

```powershell
# Reset and seed data/demo_skytrace.db (overwrites only the demo DB file)
python -m backend.app.demo_seed --reset

# Re-running without --reset is idempotent: existing demo_00..demo_09 runs are skipped cleanly
python -m backend.app.demo_seed

# Start the API against the clean demo database
$env:SKYTRACE_DB_PATH="data/demo_skytrace.db"
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### Offline CLI Analyst Demo

You can also run the read-only analyst CLI against simulated scenarios in a temporary SQLite database without starting the web servers:

```powershell
python -m backend.app.agents.cli --demo --summary
python -m backend.app.agents.cli --demo --question "What happened near the entrance?"
```

### Operational Notes & Known Limitations

- Re-running the same simulated scenario (`POST /api/scenarios/{scenario_name}/run`) generates a unique `run_id` while isolating replays of the same scenario source so routine scenarios (such as `03_normal_day` or `01_normal_daytime_patrol`) do not cross-contaminate into false `RULE_REPEAT_ENTRY` alerts.
- **Person privacy policy:** Cross-patrol historical candidate matching is restricted strictly to vehicle classes (`car`, `truck`, `motorcycle`, `bus`, `van`, `vehicle`). Persons may be tracked only within an individual patrol for loitering and temporal analysis and are never linked across separate patrols by appearance, clothing, or zone similarity.
- `RULE_REPEAT_ENTRY` requires `monitored` or `restricted` zones (`public` zones such as `zone_loading_bay` are excluded) and requires departure evidence (`leaving`/`exiting`) before counting another visit inside the same patrol run.
- Historical records persisted in an existing local SQLite database (`data/skytrace.db`) remain intact unless explicitly modified.

---

## Documentation & Benchmarks

- [Architecture Overview & Diagrams](docs/architecture.md)
- [Feature Specification](docs/feature_spec.md)
- [Architecture Decision Records (ADRs)](docs/design_decisions.md)
- [Evaluation, Benchmarks & Validation Report](docs/evaluation.md)
- [Evaluation Methodology](docs/evaluation_methodology.md)
- [Evaluation Results](docs/evaluation_results.md)
- [Real Perception Validation Report](docs/real_perception_validation.md)
- [Security Analyst Behavioral Audit](docs/analyst_evaluation.md)
- [Scalability & Concurrency Validation](docs/scalability_results.md)
- [Testing & Verification Guide](docs/testing.md)
- [AI Usage Log](AI_USAGE_LOG.md)

---

## Running Tests & Frontend Build Verification

Run the full Python test suite offline (no external API keys required):

```powershell
python -m pytest -v
```

Verify the React + TypeScript production bundle:

```powershell
npm --prefix frontend run build
```
