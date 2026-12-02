"""Command-line interface for SKYTRACE Security Analyst Q&A and patrol summaries."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Optional

from backend.app.agents.analyst_agent import SecurityAnalystAgent
from backend.app.agents.state import AnalystResponse, ConversationTurn
from backend.app.config import PROJECT_ROOT, get_settings
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.text_perceiver import ingest_text_scenario, load_text_scenario


def bootstrap_demo_repository(db_path: Path) -> EventMemoryRepository:
    """Populate a repository with the simulated security scenarios for offline CLI demos."""
    repo = EventMemoryRepository(db_path)
    correlator = TemporalEventCorrelator(repo)
    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"
    for path in sorted(scenarios_dir.glob("*.json")):
        scenario = load_text_scenario(path)
        ingest_res = ingest_text_scenario(repo, scenario)
        correlator.process_observations(ingest_res.observations)
    return repo


def format_response(res: AnalystResponse) -> str:
    """Format an AnalystResponse cleanly for terminal display."""
    lines = [
        f"=== SKYTRACE Analyst ({res.mode_used} | intent={res.intent}) ===",
        res.answer,
        "",
        "Evidence References:",
        f"  Events:     {res.cited_event_ids or ['none']}",
        f"  Frames:     {res.cited_frame_ids or ['none']}",
        f"  Alerts:     {res.cited_alert_ids or ['none']}",
        f"  Timestamps: {res.cited_timestamps or ['none']}",
        f"  Tools Used: {[t['tool'] for t in res.tool_calls]}",
    ]
    if res.uncertainty_notes:
        lines.append("Uncertainty & Limitations:")
        for note in res.uncertainty_notes:
            lines.append(f"  - {note}")
    if res.evidence_gaps:
        lines.append("Evidence Gaps:")
        for gap in res.evidence_gaps:
            lines.append(f"  - {gap}")
    return "\n".join(lines)


def run_cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SKYTRACE Security Analyst CLI")
    parser.add_argument("--db", type=Path, default=None, help="Path to SQLite DB (defaults to config).")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Load simulated scenarios into a temporary DB for offline demonstration.",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Target patrol run_id.")
    parser.add_argument("--question", type=str, default=None, help="Single question (non-interactive).")
    parser.add_argument("--summary", action="store_true", help="Print patrol summary and exit.")
    args = parser.parse_args(argv)

    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        if args.demo:
            tmp_ctx = tempfile.TemporaryDirectory()
            repo = bootstrap_demo_repository(Path(tmp_ctx.name) / "demo_cli.db")
        else:
            db_path = args.db or get_settings().db_path
            repo = EventMemoryRepository(db_path)

        agent = SecurityAnalystAgent(repo)
        selected_run = args.run_id

        if args.summary:
            target = selected_run
            if not target:
                runs = repo.list_patrol_runs(limit=1)
                if not runs:
                    print("No patrol runs found in database.")
                    return 1
                target = runs[0].run_id
            res = agent.ask("Summarize the important events during this drone patrol.", run_id=target)
            print(format_response(res))
            return 0

        if args.question:
            res = agent.ask(args.question, run_id=selected_run)
            print(format_response(res))
            return 0

        # Interactive REPL supporting patrol selection, summaries, and follow-up Q&A
        runs = repo.list_patrol_runs(limit=20)
        print("SKYTRACE Analyst CLI (read-only). Commands: 'patrols', 'select <run_id>', 'summary', 'clear', 'exit'")
        if runs:
            print("Available patrols:", [r.run_id for r in runs])
            if selected_run is None:
                selected_run = runs[0].run_id
                print(f"Selected patrol: {selected_run}")

        history: list[ConversationTurn] = []
        while True:
            try:
                raw = input(f"\n[{selected_run or 'all_patrols'}] Ask> ").strip()
            except EOFError:
                break
            if not raw:
                continue
            cmd = raw.lower()
            if cmd in {"exit", "quit"}:
                break
            if cmd == "patrols":
                print("Patrols:", [r.run_id for r in repo.list_patrol_runs(limit=50)])
                continue
            if cmd.startswith("select "):
                cand = raw.split(maxsplit=1)[1].strip()
                if cand in {"all", "*"}:
                    selected_run = None
                    print("Cleared patrol filter (searching all patrols).")
                else:
                    selected_run = cand
                    print(f"Selected patrol: {selected_run}")
                history = []
                continue
            if cmd == "clear":
                history = []
                print("Conversation history cleared.")
                continue
            if cmd == "summary":
                res = agent.ask(
                    "Summarize the important events during this drone patrol.",
                    run_id=selected_run,
                    conversation_history=history,
                )
            else:
                res = agent.ask(raw, run_id=selected_run, conversation_history=history)

            history = res.conversation_history
            print("\n" + format_response(res))

        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(run_cli())
