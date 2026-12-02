# SKYTRACE — Drone Security Analyst Agent

An evidence-first, agentic AI system for drone-based property security monitoring.

SKYTRACE transforms drone video frames, timestamped telemetry and simulated patrol scenarios into structured security observations, explainable events and deterministic alerts. Its read-only LangGraph Security Analyst helps operators investigate what happened using indexed evidence and traceable citations.

**Core principle:** AI assists investigation; deterministic rules make security-alert decisions.

---

## Overview

Security monitoring requires more than detecting an object in a video frame. An operator needs to understand:

- What was observed?
- When and where did it happen?
- Was the drone telemetry synchronized with the observation?
- Has a similar candidate entity appeared before?
- Does the activity violate a configured security rule?
- Which frames and records support the conclusion?

SKYTRACE addresses these questions through a modular processing pipeline combining computer vision, telemetry synchronization, temporal event correlation, rule-based alerting, searchable evidence and an AI-assisted analyst.

The project is designed for a fixed-property monitoring scenario. Its patrol inputs are simulated, with a separate limited validation of YOLOv8n on a real sample video.

---

## Key Features

| Capability | Description |
| :--- | :--- |
| **Video perception** | OpenCV frame extraction, YOLOv8n detection and object tracking |
| **Text-simulated perception** | Deterministic scenario processing without fabricated visual bounding boxes or confidence scores |
| **Telemetry synchronization** | Timestamp-based alignment with `matched`, `interpolated`, `stale` and `missing` quality states |
| **Entity candidates** | Historical candidate grouping without claiming verified identity |
| **Temporal event correlation** | Combines observations into meaningful events across time |
| **Deterministic security alerts** | Configurable rules for loitering, restricted-zone activity and repeat entry |
| **Event DNA** | Structured event records linked to supporting evidence |
| **Searchable memory** | SQLite relational storage and FTS5 full-text retrieval |
| **AI Security Analyst** | Read-only LangGraph agent with evidence validation and citation checks |
| **Human review** | Event review and audit trail support |
| **Operator dashboard** | React interface for patrols, events, alerts and analyst investigation |

---

## System Architecture

```mermaid
flowchart TD
    A["Drone Video / Simulated Patrol Scenarios"] --> B["Frame Extraction and Ingestion"]
    C["Timestamped Drone Telemetry"] --> D["Telemetry Synchronization"]
    B --> E["Perception Pipeline"]
    E --> F["Unified Observations"]
    D --> F
    F --> G["Entity Candidate Tracking"]
    G --> H["Temporal Event Correlation"]
    H --> I["Deterministic Rule Engine"]
    I --> J["Security Alerts"]
    H --> K["Event DNA"]
    F --> L[("SQLite + FTS5")]
    G --> L
    H --> L
    I --> L
    K --> L
    J --> L
    L --> M["Read-Only LangGraph Analyst"]
    M --> N["Evidence-Grounded Answers and Citations"]
    L --> O["FastAPI Backend"]
    N --> O
    O --> P["React + Vite Dashboard"]
```

### Processing Flow

1. **Ingestion:** Load simulated telemetry and video or text-described patrol scenarios.
2. **Frame extraction:** Extract timestamped frames and maintain stable frame references.
3. **Perception:** Detect and track objects or parse structured text-simulated observations.
4. **Synchronization:** Associate observations with telemetry and retain synchronization quality (`matched`, `interpolated`, `stale` and `missing`).
5. **Entity tracking:** Group compatible observations into uncertain candidate entities.
6. **Event correlation:** Combine observations into temporal events.
7. **Rule evaluation:** Apply configured security policies and generate deterministic alerts.
8. **Event DNA:** Assemble structured event context and supporting evidence.
9. **Analyst investigation:** Retrieve evidence through read-only tools and generate cited answers.
10. **Dashboard:** Present patrol history, frames, telemetry, events, alerts and analyst responses.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python, FastAPI, Pydantic |
| **Computer Vision** | OpenCV, YOLOv8n, Ultralytics |
| **Object Tracking** | ByteTrack / SimpleIOU fallback |
| **Vision-Language Integration** | Optional Gemini Vision |
| **Agent Framework** | LangGraph |
| **Database** | SQLite, FTS5 |
| **Frontend** | React, Vite, TypeScript, Tailwind CSS |
| **Configuration** | YAML, environment variables |
| **Testing** | Pytest, FastAPI TestClient |
| **Evaluation** | Python benchmark scripts, CSV/JSON results |

---

## Repository Structure

```text
SKYTRACE/
├── backend/
│   ├── app/
│   │   ├── agents/          # LangGraph analyst, tools, prompts, summaries
│   │   ├── alerts/          # Deterministic alert engine
│   │   ├── api/             # FastAPI routes and schemas
│   │   ├── event_engine/    # Zones, entity tracking, event correlation
│   │   ├── memory/          # SQLite schema, repository and FTS5
│   │   ├── perception/      # Video, YOLO, tracking and VLM components
│   │   ├── telemetry/       # Simulation, loading and synchronization
│   │   ├── config.py
│   │   ├── demo_seed.py
│   │   ├── main.py
│   │   └── schemas.py
│   ├── config/
│   │   ├── rules.yaml
│   │   └── zones.yaml
│   └── requirements.txt
├── benchmarks/
│   ├── results/             # Evaluation outputs and plots
│   └── *.py                 # Evaluation and benchmark scripts
├── data/
│   └── simulated/
│       ├── scenarios/       # Canonical YAML and evaluation scenarios
│       └── *.csv / *.json   # Simulated telemetry and datasets
├── docs/                    # Architecture, design, evaluation and QA
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── types/
│   │   └── utils/
│   ├── package.json
│   └── vercel.json
├── scripts/
│   ├── seed_demo.py
│   └── validate_perception.py
├── tests/                   # Backend and regression tests
├── AI_USAGE_LOG.md
├── .env.example
├── render.yaml
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/vyshnavichaganti/Skytrace-drone-security-agent.git
cd Skytrace-drone-security-agent
```

The repository is private. You must have access to clone it.

### 2. Create a Python environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
```

### 3. Install frontend dependencies

```bash
npm --prefix frontend install
```

### 4. Configure environment variables

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
Copy-Item frontend\.env.example frontend\.env
```

**Linux / macOS**

```bash
cp .env.example .env
cp frontend/.env.example frontend/.env
```

The backend configuration is documented in [`.env.example`](.env.example). The frontend API URL is configured through [`frontend/.env.example`](frontend/.env.example).

Gemini integration is optional. Leave `GEMINI_API_KEY` empty to use the deterministic offline fallback.

### 5. Seed the clean demo database

The demo database is isolated from any existing local database (`data/skytrace.db`).

**Windows PowerShell**

```powershell
$env:SKYTRACE_DB_PATH="data/demo.db"
python scripts\seed_demo.py --reset
```

**Linux / macOS**

```bash
SKYTRACE_DB_PATH=data/demo.db python scripts/seed_demo.py --reset
```

The seed script processes the three canonical YAML scenarios through the application pipeline.

### 6. Start the backend

**Windows PowerShell**

```powershell
$env:SKYTRACE_DB_PATH="data/demo.db"
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

**Linux / macOS**

```bash
SKYTRACE_DB_PATH=data/demo.db uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Backend address: `http://127.0.0.1:8000`

### 7. Start the frontend

Open another terminal:

```bash
npm --prefix frontend run dev
```

Open the dashboard at: `http://127.0.0.1:5173`

---

## Canonical Demo Scenarios

SKYTRACE includes three reference scenarios for demonstrating the main security workflows:

| Scenario | Expected behavior |
| :--- | :--- |
| **Night Loitering** (`01_night_loiter.yaml`) | Detect a person remaining in a restricted zone at night and raise a `HIGH` alert |
| **F150 Repeat Entry** (`02_f150_repeat_entry.yaml`) | Recognize a matching vehicle candidate returning after explicit departure and raise a `MEDIUM` alert |
| **Normal Daytime** (`03_normal_day.yaml`) | Process authorized routine activity without generating alerts |

### Expected Clean Demo Results

On a freshly seeded `data/demo.db`:

| Metric | Expected result |
| :--- | :--- |
| **Patrols** | `3` |
| **Frames** | `10` |
| **Observations** | `10` |
| **Events** | `6` |
| **Alerts** | `2` |
| **Telemetry frames with `matched` status** | `10` |

**Expected alerts:**

- **`HIGH` — `RULE_LOITERING`:** night loitering at the 300-second threshold.
- **`MEDIUM` — `RULE_REPEAT_ENTRY`:** matching vehicle candidate returns after departure.
- **Normal daytime patrol:** zero alerts.

All canonical telemetry coordinates, battery values, altitude, heading and speed are simulated values. They are not real drone flight logs.

### Additional Demo Workflows

From the dashboard:

- **Security Overview (`/`):** Review patrol summaries and alert counts.
- **Patrol Explorer (`/patrols`, `/patrols/:runId`):** Inspect patrol frames, observations and telemetry synchronization.
- **Events & Alerts Investigation (`/investigate`, `/events/:eventId`):** Review event evidence, Event DNA and rule decisions.
- **AI Security Analyst (`/analyst`):** Ask investigative questions and inspect evidence citations.

The scenario execution API can also be used to run supported scenarios:

```text
POST /api/scenarios/{scenario_name}/run
```

---

## AI Security Analyst

The analyst uses a five-node LangGraph `StateGraph`:

```text
classify_question
       |
       v
retrieve_evidence
       |
       v
validate_evidence
       |
       v
generate_answer
       |
       v
validate_citations
```

It uses six read-only retrieval tools (`search_frames`, `query_events`, `get_entity_history`, `get_event_dna`, `get_alerts` and `summarize_patrol`) to investigate stored evidence, including frame search, event queries, entity history, Event DNA, alerts and patrol summaries.

### Analyst Design Principles

- Evidence retrieval precedes answer generation.
- Retrieved evidence is validated before synthesis.
- Citations are checked against retrieved evidence.
- Unsupported questions can be answered with an abstention.
- The analyst cannot modify alerts or underlying evidence through its retrieval tools.
- When Gemini credentials are unavailable, a deterministic fallback supports offline evaluation.

> **Important:** The offline analyst evaluation measures the deterministic fallback and evidence-handling workflow. It is not a validation of live Gemini reasoning.

---

## Security and Identity Handling

SKYTRACE deliberately distinguishes an entity candidate from a verified identity:

- Similar vehicle observations may be grouped into candidate histories.
- Candidate matching does not establish that two sightings are the same physical vehicle (`is_identity_verified=False`).
- Historical cross-patrol candidate matching is restricted to supported vehicle classes.
- Person observations may be tracked within an individual patrol for temporal analysis.
- People are not linked across separate patrols using appearance, clothing or zone similarity.
- Repeat-entry detection requires explicit departure evidence before another visit is counted.
- Public zones such as the loading bay (`zone_loading_bay`) are excluded from the configured repeat-entry policy (`backend/config/rules.yaml` and `backend/config/zones.yaml`).

This keeps security conclusions aligned with the evidence actually available.

---

## Evaluation and Validation

Evaluation results are recorded in `benchmarks/results/` and documented under `docs/`.

### Recorded Results

| Evaluation | Recorded result |
| :--- | :--- |
| **Backend Pytest suite** | `88 passed, 1 warning` |
| **Frontend production build** | Successful (`tsc -b && vite build`) |
| **Event detection** | `19/19` cases |
| **Retrieval** | `20/20` queries; `75/75` expected frame hits |
| **Robustness** | `20/20` cases |
| **Independent scenarios** | `14/14` (`10` development, `4` held-out) |
| **Offline analyst evaluation** | `78/78` cases |

### Ablation Study

| Configuration | Event F1 |
| :--- | :--- |
| **Full system** | `1.0000` |
| **Without entity linking** | `0.5217` |
| **Without deduplication** | `0.6896` |
| **Without zone policy** | `0.9091` |

### Held-Out Attribute Extraction

| Attribute | Score |
| :--- | :--- |
| **Colour** | `0.2727` |
| **Vehicle type** | `0.4286` |
| **Explicit attributes** | `0.5000` |

These results expose a weakness in the current keyword-based extraction approach, especially for colour and vehicle type. Candidate matches therefore remain uncertain rather than being presented as verified identities.

### Real-Video Perception Check

A YOLOv8n and tracker validation was performed on one 25-second sample video (`vtest_25s.avi`):

- `15` frames processed.
- `51` detections.
- `9` tracks.

These are functional execution counts, not detection accuracy measurements. The video is not a real drone patrol of a property.

### Scalability

| Workload | Result |
| :--- | :--- |
| **1,000 frames** | Completed in `77.73` seconds |
| **10,000 frames** | Completed in `744.98` seconds |
| **100,000 frames** | Full run stopped at `7,000` frames |

The full `100,000`-frame pipeline was not completed. The recorded results do not establish successful full-pipeline processing at that scale.

### Evaluation Scope

The scenario and benchmark datasets are synthetic and relatively small. The results demonstrate behavior on the tested cases; they do not establish real-world security detection accuracy or production-scale performance.

---

## Testing

Run the backend suite:

```bash
python -m pytest -v
```

Build the frontend:

```bash
npm --prefix frontend run build
```

Additional evaluation scripts are available in `benchmarks/`, including event, retrieval, robustness, analyst, ablation, scalability and independent scenario evaluation.

---

## Documentation

Detailed technical documentation is available in the `docs/` directory:

| Document | Description |
| :--- | :--- |
| [Architecture](docs/architecture.md) | System architecture and data flow |
| [Feature Specification](docs/feature_spec.md) | Functional requirements and scope |
| [Design Decisions](docs/design_decisions.md) | Engineering decisions and trade-offs |
| [Evaluation](docs/evaluation.md) | Evaluation overview |
| [Evaluation Methodology](docs/evaluation_methodology.md) | Benchmark methodology |
| [Evaluation Results](docs/evaluation_results.md) | Recorded evaluation outcomes |
| [Real Perception Validation](docs/real_perception_validation.md) | YOLO sample-video validation |
| [Analyst Evaluation](docs/analyst_evaluation.md) | Analyst behavior and evidence validation |
| [Scalability Results](docs/scalability_results.md) | Query, concurrency and scaling results |
| [Testing Guide](docs/testing.md) | Test and verification documentation |
| [AI Usage Log](AI_USAGE_LOG.md) | AI-assisted development disclosure |

---

## Deployment

The repository includes starter deployment configuration for a React frontend and FastAPI backend:

- **Frontend:** Vercel ([`frontend/vercel.json`](frontend/vercel.json))
- **Backend:** Render ([`render.yaml`](render.yaml))

Deployment configuration is provided as a starting point; the application should not be considered deployed until the services and their endpoints have been independently verified.

### Hosting Considerations

- The current backend uses SQLite and local filesystem storage (`data/artifacts/`).
- **Render Free tier:** Uses an ephemeral filesystem, so SQLite data and generated artifacts do **not** persist across service restarts, sleep/spin-downs or redeployments. Free-tier memory and CPU limits are also unsuitable for assuming that YOLO/PyTorch inference will run reliably in the hosted backend.
- **Persistent SQLite on Render (`render.yaml`):** [`render.yaml`](render.yaml) targets a paid `starter` instance with a `1 GB` Persistent Disk mounted at `/var/data` (`SKYTRACE_DB_PATH=/var/data/demo.db`) and `--workers 1` for SQLite WAL locking — it is **not** persistent on Render's free tier. Persisting data on free hosting would require migrating away from local SQLite/filesystem storage to managed external storage/database services and separate perception workers.
- The local CPU-based perception validation should not be confused with cloud-hosted inference validation.
- Gemini requires a separately configured `GEMINI_API_KEY` environment variable.
- Do not treat the provided deployment files as proof of a persistent or production-ready deployment.

---

## Known Limitations

- Most event and scenario evaluation uses synthetic inputs.
- Held-out attribute extraction remains weak, particularly for colour and vehicle type.
- Gemini Vision and live Gemini analyst inference have not been validated.
- The real-video YOLO check reports execution counts, not detection accuracy.
- The full `100,000`-frame pipeline benchmark did not complete.
- Candidate entity matching does not establish verified physical identity.
- Real-time incremental drone processing has not been demonstrated.
- Free hosting introduces storage and compute constraints.

---

## Future Improvements

- Evaluate on labelled real drone patrol footage.
- Improve attribute extraction and candidate association.
- Expand independent test datasets and negative cases.
- Batch SQLite writes and optimize large-scale ingestion.
- Validate live Gemini Vision and analyst workflows.
- Add incremental video processing and real-time telemetry ingestion.
- Expand human review and operational alert acknowledgement.
- Evaluate persistent multi-property deployment architecture.

---

## AI-Assisted Development Disclosure

AI tools were used as development and documentation assistants. Their outputs were reviewed and incorporated into the engineering workflow, with implementation and evaluation claims grounded in the project repository and recorded results.

The detailed tool attribution is maintained in [`AI_USAGE_LOG.md`](AI_USAGE_LOG.md).

---

## Project Information

| Field | Details |
| :--- | :--- |
| **Project** | SKYTRACE — Drone Security Analyst Agent |
| **Category** | Agentic AI · Computer Vision · Drone Security Intelligence |
| **Backend** | Python / FastAPI |
| **Frontend** | React / Vite / TypeScript |
| **Agent** | LangGraph |
| **Storage** | SQLite / FTS5 |
| **Repository** | [Skytrace-drone-security-agent](https://github.com/vyshnavichaganti/Skytrace-drone-security-agent) |

Developed as an engineering prototype for the FlytBase AI Engineer assignment.
