"""1K / 10K / 100K query scaling and raw vs bounded hierarchical agent context benchmark."""

from __future__ import annotations

import csv
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.app.agents.prompts import build_evidence_prompt
from backend.app.agents.summarizer import HierarchicalSummarizer
from backend.app.agents.tools import ReadOnlyAnalystToolkit
from backend.app.config import PROJECT_ROOT
from benchmarks.run_benchmarks import (
    QueryScalingRow,
    _bulk_seed_benchmark_db,
    collect_runtime_environment,
    run_query_scaling_benchmark,
)

RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"


class ContextSizeComparisonRow(BaseModel):
    frames_count: int
    observations_count: int
    events_count: int
    raw_observations_chars: int
    raw_observations_est_tokens: int
    hierarchical_summary_chars: int
    hierarchical_summary_est_tokens: int
    compression_ratio_x: float
    size_reduction_pct: float
    bounded_analyst_prompt_chars: int = 0
    bounded_analyst_prompt_est_tokens: int = 0
    bounded_compression_ratio_x: float = 0.0


class ScalabilityExtendedReport(BaseModel):
    generated_at: str
    environment: dict[str, Any]
    database_settings: dict[str, Any]
    query_scaling_1k_10k_100k: list[QueryScalingRow]
    context_size_comparisons: list[ContextSizeComparisonRow] = Field(default_factory=list)
    full_100k_pipeline_note: str


def _est_tokens(chars: int) -> int:
    return int(math.ceil(chars / 4.0))


def measure_raw_vs_hierarchical_context(
    frame_counts: tuple[int, ...] = (50, 250, 1000, 10000),
) -> list[ContextSizeComparisonRow]:
    """Compare raw frame injection vs HierarchicalSummarizer and O(1) bounded analyst prompt sizes."""
    rows: list[ContextSizeComparisonRow] = []

    for n_frames in frame_counts:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / f"ctx_{n_frames}.db"
            repo, batches, _, _, _ = _bulk_seed_benchmark_db(db_path, n_frames, frames_per_patrol=n_frames)
            run_id = batches[0]["run"].run_id

            # Raw observation JSON payload size (what naive raw-frame prompt injection would send)
            raw_obs = repo.list_observations(run_id=run_id, limit=n_frames + 500)
            raw_json = json.dumps([o.model_dump(mode="json") for o in raw_obs], default=str)
            raw_chars = len(raw_json)

            # Hierarchical summary size
            summary = HierarchicalSummarizer(repo).summarize_patrol(run_id)
            assert summary is not None
            hierarchical_payload = {
                "run_id": summary.run_id,
                "one_sentence_summary": summary.one_sentence_summary,
                "counts": {
                    "frames": summary.frames_count,
                    "observations": summary.observations_count,
                    "events": summary.events_count,
                    "alerts": summary.alerts_count,
                },
                "hour_summaries": [h.model_dump(mode="json") for h in summary.hour_summaries],
                "minute_summaries": [m.model_dump(mode="json") for m in summary.minute_summaries],
                "event_summaries": [e.model_dump(mode="json") for e in summary.event_summaries],
                "uncertainty_notes": summary.uncertainty_notes,
            }
            hier_json = json.dumps(hierarchical_payload, default=str)
            hier_chars = len(hier_json)

            # Bounded SecurityAnalystAgent prompt size (what is actually sent to Gemini via compact_evidence_for_prompt)
            toolkit = ReadOnlyAnalystToolkit(repo)
            ev_res = toolkit.query_events(run_id=run_id, limit=30)
            al_res = toolkit.get_alerts(run_id=run_id, limit=30)
            prompt_str = build_evidence_prompt(
                question="Summarize this patrol.",
                intent="patrol_summary",
                retrieved_evidence={
                    "patrol_summary": summary.model_dump(mode="json"),
                    "events": ev_res["events"],
                    "alerts": al_res["alerts"],
                    "frames": [],
                    "event_dnas": [],
                    "entities": [],
                },
                uncertainty_notes=summary.uncertainty_notes,
                conversation_history=[],
            )
            prompt_chars = len(prompt_str)

            ratio = round(raw_chars / max(1, hier_chars), 2)
            reduction = round(((raw_chars - hier_chars) / max(1, raw_chars)) * 100.0, 2)
            bounded_ratio = round(raw_chars / max(1, prompt_chars), 2)

            rows.append(
                ContextSizeComparisonRow(
                    frames_count=n_frames,
                    observations_count=len(raw_obs),
                    events_count=summary.events_count,
                    raw_observations_chars=raw_chars,
                    raw_observations_est_tokens=_est_tokens(raw_chars),
                    hierarchical_summary_chars=hier_chars,
                    hierarchical_summary_est_tokens=_est_tokens(hier_chars),
                    compression_ratio_x=ratio,
                    size_reduction_pct=reduction,
                    bounded_analyst_prompt_chars=prompt_chars,
                    bounded_analyst_prompt_est_tokens=_est_tokens(prompt_chars),
                    bounded_compression_ratio_x=bounded_ratio,
                )
            )
    return rows


def run_extended_scalability() -> ScalabilityExtendedReport:
    env_info, db_settings = collect_runtime_environment()
    q_scaling = run_query_scaling_benchmark((1000, 10000, 100000), query_iterations=30)
    ctx_rows = measure_raw_vs_hierarchical_context((50, 250, 1000, 10000))
    return ScalabilityExtendedReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        environment=env_info,
        database_settings=db_settings,
        query_scaling_1k_10k_100k=q_scaling,
        context_size_comparisons=ctx_rows,
        full_100k_pipeline_note=(
            "100,000-frame indexed query scaling (frames, observations, FTS5, events, alerts) was measured "
            "directly via bulk-seeded SQLite WAL transactions; synchronous single-frame/per-observation full "
            "pipeline throughput & budget behavior is separately measured by benchmarks/run_benchmarks.py."
        ),
    )


def save_extended_scalability(
    report: ScalabilityExtendedReport,
    output_dir: Path = RESULTS_DIR,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "scalability_100k_and_context.json"
    q_csv = output_dir / "query_scaling_1k_10k_100k.csv"
    ctx_csv = output_dir / "context_size_comparison.csv"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    with q_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "scale_frames",
                "observations_indexed",
                "events_indexed",
                "db_file_size_mb",
                "bulk_seed_time_sec",
                "fts5_median_ms",
                "fts5_p95_ms",
                "structured_median_ms",
                "structured_p95_ms",
                "event_query_median_ms",
                "event_query_p95_ms",
                "analyst_retrieval_median_ms",
                "analyst_retrieval_p95_ms",
            ],
        )
        writer.writeheader()
        for q in report.query_scaling_1k_10k_100k:
            writer.writerow(
                {
                    "scale_frames": q.scale_frames,
                    "observations_indexed": q.observations_indexed,
                    "events_indexed": q.events_indexed,
                    "db_file_size_mb": q.db_file_size_mb,
                    "bulk_seed_time_sec": q.bulk_seed_time_sec,
                    "fts5_median_ms": q.fts5_search_latency.median_ms,
                    "fts5_p95_ms": q.fts5_search_latency.p95_ms,
                    "structured_median_ms": q.structured_query_latency.median_ms,
                    "structured_p95_ms": q.structured_query_latency.p95_ms,
                    "event_query_median_ms": q.event_query_latency.median_ms if q.event_query_latency else "",
                    "event_query_p95_ms": q.event_query_latency.p95_ms if q.event_query_latency else "",
                    "analyst_retrieval_median_ms": q.analyst_retrieval_latency.median_ms,
                    "analyst_retrieval_p95_ms": q.analyst_retrieval_latency.p95_ms,
                }
            )

    with ctx_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "frames_count",
                "observations_count",
                "events_count",
                "raw_observations_chars",
                "raw_observations_est_tokens",
                "hierarchical_summary_chars",
                "hierarchical_summary_est_tokens",
                "compression_ratio_x",
                "size_reduction_pct",
                "bounded_analyst_prompt_chars",
                "bounded_analyst_prompt_est_tokens",
                "bounded_compression_ratio_x",
            ],
        )
        writer.writeheader()
        for c in report.context_size_comparisons:
            writer.writerow(
                {
                    "frames_count": c.frames_count,
                    "observations_count": c.observations_count,
                    "events_count": c.events_count,
                    "raw_observations_chars": c.raw_observations_chars,
                    "raw_observations_est_tokens": c.raw_observations_est_tokens,
                    "hierarchical_summary_chars": c.hierarchical_summary_chars,
                    "hierarchical_summary_est_tokens": c.hierarchical_summary_est_tokens,
                    "compression_ratio_x": c.compression_ratio_x,
                    "size_reduction_pct": c.size_reduction_pct,
                    "bounded_analyst_prompt_chars": c.bounded_analyst_prompt_chars,
                    "bounded_analyst_prompt_est_tokens": c.bounded_analyst_prompt_est_tokens,
                    "bounded_compression_ratio_x": c.bounded_compression_ratio_x,
                }
            )

    return {"json": json_path, "query_csv": q_csv, "context_csv": ctx_csv}


if __name__ == "__main__":
    rep = run_extended_scalability()
    paths = save_extended_scalability(rep)
    for q in rep.query_scaling_1k_10k_100k:
        print(
            f"[Query Scale {q.scale_frames:,}] size={q.db_file_size_mb}MB "
            f"fts5(med={q.fts5_search_latency.median_ms}ms, p95={q.fts5_search_latency.p95_ms}ms) "
            f"struct(med={q.structured_query_latency.median_ms}ms, p95={q.structured_query_latency.p95_ms}ms) "
            f"toolkit(med={q.analyst_retrieval_latency.median_ms}ms, p95={q.analyst_retrieval_latency.p95_ms}ms)"
        )
    for c in rep.context_size_comparisons:
        print(
            f"[Context {c.frames_count}f] raw={c.raw_observations_chars:,} chars (~{c.raw_observations_est_tokens:,} tok) "
            f"vs hierarchical={c.hierarchical_summary_chars:,} chars (~{c.hierarchical_summary_est_tokens:,} tok) "
            f"({c.compression_ratio_x}x, -{c.size_reduction_pct}%)"
        )
    print("Saved:", {k: str(v) for k, v in paths.items()})
