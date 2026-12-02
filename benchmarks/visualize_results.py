"""Generate reproducible matplotlib charts solely from measured Milestone 9 CSV outputs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.app.config import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _parse_metric(val: str) -> float:
    return float(val) if val and val.lower() != "undefined" else 0.0


def generate_event_metrics_chart(results_dir: Path = RESULTS_DIR) -> Path:
    """Plot Precision, Recall, and F1 per rule and overall from event_evaluation_rules.csv."""
    rows = _read_csv(results_dir / "event_evaluation_rules.csv")
    labels = [
        r["label"].replace("RULE_", "").replace("_", "\n")
        for r in rows
    ]
    precision = [_parse_metric(r["precision"]) for r in rows]
    recall = [_parse_metric(r["recall"]) for r in rows]
    f1 = [_parse_metric(r["f1"]) for r in rows]

    x = list(range(len(labels)))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    b1 = ax.bar([i - width for i in x], precision, width, label="Precision", color="#38bdf8")
    b2 = ax.bar(x, recall, width, label="Recall", color="#34d399")
    b3 = ax.bar([i + width for i in x], f1, width, label="F1 Score", color="#fbbf24")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylim(0.0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Score")
    ax.set_title("SKYTRACE Event & Alert Detection Metrics (Measured)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()

    out = results_dir / "event_metrics_by_rule.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_benchmark_charts(results_dir: Path = RESULTS_DIR) -> list[Path]:
    """Generate query-scaling latency and analyst/robustness charts from measured CSVs."""
    outputs: list[Path] = []

    q_csv = results_dir / "query_scaling_1k_10k_100k.csv"
    if not q_csv.exists():
        q_csv = results_dir / "query_scaling_results.csv"
    if q_csv.exists():
        q_rows = _read_csv(q_csv)
        scales = [f"{int(r['scale_frames']):,} frames" for r in q_rows]
        fts_med = [float(r["fts5_median_ms"]) for r in q_rows]
        fts_p95 = [float(r["fts5_p95_ms"]) for r in q_rows]
        str_p95 = [float(r["structured_p95_ms"]) for r in q_rows]
        tk_p95 = [float(r["analyst_retrieval_p95_ms"]) for r in q_rows]

        x = list(range(len(scales)))
        w = 0.20
        fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=150)
        b1 = ax.bar([i - 1.5 * w for i in x], fts_med, w, label="FTS5 Median (ms)", color="#22d3ee")
        b2 = ax.bar([i - 0.5 * w for i in x], fts_p95, w, label="FTS5 p95 (ms)", color="#0284c7")
        b3 = ax.bar([i + 0.5 * w for i in x], str_p95, w, label="Structured Query p95 (ms)", color="#34d399")
        b4 = ax.bar([i + 1.5 * w for i in x], tk_p95, w, label="Analyst Toolkit p95 (ms)", color="#f59e0b")

        for bars in (b1, b2, b3, b4):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(scales, fontsize=9)
        ax.set_ylabel("Latency (ms)")
        ax.set_title("SQLite + FTS5 & Analyst Retrieval Latency by Dataset Scale (Measured)")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()

        out_q = results_dir / "query_latency_scaling.png"
        fig.savefig(out_q)
        plt.close(fig)
        outputs.append(out_q)

    b_csv = results_dir / "benchmark_results.csv"
    if b_csv.exists():
        b_rows = _read_csv(b_csv)
        labels = [f"{int(r['workload_frames']):,}\n({r['status']})" for r in b_rows]
        ing_t = [float(r["ingestion_time_sec"]) for r in b_rows]
        corr_t = [float(r["event_correlation_time_sec"]) for r in b_rows]
        alert_t = [float(r["alert_evaluation_time_sec"]) for r in b_rows]

        x = list(range(len(labels)))
        fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=150)
        ax.bar(x, ing_t, 0.45, label="Ingestion (s)", color="#38bdf8")
        ax.bar(x, corr_t, 0.45, bottom=ing_t, label="Correlation (s)", color="#818cf8")
        bottoms = [i + c for i, c in zip(ing_t, corr_t)]
        ax.bar(x, alert_t, 0.45, bottom=bottoms, label="Alert Eval (s)", color="#f43f5e")

        for idx, (i_s, c_s, a_s) in enumerate(zip(ing_t, corr_t, alert_t)):
            tot = i_s + c_s + a_s
            ax.annotate(
                f"{tot:.1f}s\n({int(b_rows[idx]['frames_ingested']):,} fr ing / {int(b_rows[idx]['observations_correlated']):,} obs corr)",
                xy=(idx, tot),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.2)
        ax.set_ylabel("Measured Wall Time (seconds)")
        ax.set_ylim(0.0, max(10.0, max(bottoms) * 1.25))
        ax.set_title("Full-Pipeline Processing Breakdown & Budget Boundaries (Measured)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()

        out_b = results_dir / "pipeline_workload_breakdown.png"
        fig.savefig(out_b)
        plt.close(fig)
        outputs.append(out_b)

    c_csv = results_dir / "context_size_comparison.csv"
    if c_csv.exists():
        c_rows = _read_csv(c_csv)
        labels = [f"{int(r['frames_count'])} frames" for r in c_rows]
        raw_tok = [int(r["raw_observations_est_tokens"]) for r in c_rows]
        hier_tok = [int(r["hierarchical_summary_est_tokens"]) for r in c_rows]

        x = list(range(len(labels)))
        w = 0.34
        fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=150)
        b1 = ax.bar([i - w / 2 for i in x], raw_tok, w, label="Raw Observations (~tokens)", color="#f43f5e")
        b2 = ax.bar([i + w / 2 for i in x], hier_tok, w, label="Hierarchical Summary (~tokens)", color="#34d399")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:,}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Estimated Prompt Tokens (~chars / 4)")
        ax.set_ylim(0, max(100, max(raw_tok) * 1.18))
        ax.set_title("Context Size: Raw Observations vs. Hierarchical Summary (Measured)")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        fig.tight_layout()

        out_c = results_dir / "context_size_comparison.png"
        fig.savefig(out_c)
        plt.close(fig)
        outputs.append(out_c)

    return outputs


def generate_analyst_chart(results_dir: Path = RESULTS_DIR) -> Path:
    """Plot measured SecurityAnalystAgent citation & grounding metrics by mode."""
    rows = _read_csv(results_dir / "analyst_evaluation.csv")
    modes = ["deterministic_fallback", "mocked_llm", "adversarial_mocked_llm"]
    mode_labels = ["Deterministic\nFallback", "Grounded\nMocked LLM", "Adversarial\nHallucination Guard"]

    validity_vals = []
    completeness_vals = []
    pass_rates = []
    for m in modes:
        sub = [r for r in rows if r["mode"] == m]
        if not sub:
            validity_vals.append(0.0)
            completeness_vals.append(0.0)
            pass_rates.append(0.0)
            continue
        validity_vals.append(sum(float(r["citation_validity"]) for r in sub) / len(sub))
        ev_sub = [r for r in sub if r["expect_evidence"] == "True"]
        completeness_vals.append(
            sum(float(r["citation_completeness"]) for r in ev_sub) / len(ev_sub) if ev_sub else 0.0
        )
        pass_rates.append(sum(1.0 for r in sub if r["passed"] == "True") / len(sub))

    x = list(range(len(modes)))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=150)
    b1 = ax.bar([i - w for i in x], validity_vals, w, label="Citation Validity", color="#34d399")
    b2 = ax.bar(x, completeness_vals, w, label="Citation Completeness", color="#38bdf8")
    b3 = ax.bar([i + w for i in x], pass_rates, w, label="Case Pass Rate", color="#a78bfa")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylim(0.0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(mode_labels, fontsize=8.8)
    ax.set_ylabel("Ratio")
    ax.set_title("SecurityAnalystAgent Evidence Grounding & Guard Metrics (Measured)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()

    out = results_dir / "analyst_evidence_metrics.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_all_charts(results_dir: Path = RESULTS_DIR) -> list[Path]:
    paths: list[Path] = []
    if (results_dir / "event_evaluation_rules.csv").exists():
        paths.append(generate_event_metrics_chart(results_dir))
    paths.extend(generate_benchmark_charts(results_dir))
    if (results_dir / "analyst_evaluation.csv").exists():
        paths.append(generate_analyst_chart(results_dir))
    return paths


if __name__ == "__main__":
    generated = generate_all_charts()
    print("Generated charts:", [str(p) for p in generated])
