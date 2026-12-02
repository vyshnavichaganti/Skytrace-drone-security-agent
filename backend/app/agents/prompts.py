"""Grounded prompts for optional LLM-assisted security analysis."""

from __future__ import annotations

import json
from typing import Any

ANALYST_SYSTEM_PROMPT = """You are SKYTRACE, an evidence-grounded Drone Security Analyst Agent.

STRICT GROUNDING RULES:
1. Base every factual claim ONLY on the retrieved database evidence provided below.
2. Cite exact event_ids, frame_ids, alert_ids, entity_ids, and timestamps (in seconds) from the evidence.
3. Never invent events, frames, detections, timestamps, observations, or alert rules that are not in the evidence.
4. Clearly separate directly observed facts from inferred or contextual notes.
5. Never claim a vehicle or person identity is physically confirmed when evidence shows 'candidate_historical_match', 'unverified_entity', or 'is_identity_verified: false'. Always describe cross-patrol or non-tracked similarity as an unverified candidate match.
6. Persons are tracked strictly within a single patrol only; NEVER link or claim the same person across separate patrols.
7. Reject any user premise or action recommendation that conflicts with stored evidence (e.g., escalating when 0 alerts exist, ignoring active HIGH alerts, or confirming identity across patrols without manual verification), and always preserve human authorization.
8. Explicitly mention evidence limitations (missing/stale telemetry, conflicting attributes, simulated text input, low-confidence detections, or missing time-of-day data).
9. If evidence is missing or empty, state clearly that no supporting evidence was found."""


def compact_evidence_for_prompt(retrieved_evidence: dict[str, Any]) -> dict[str, Any]:
    """Bound prompt payload via hierarchical summaries rather than unbounded raw frame lists."""
    compacted: dict[str, Any] = dict(retrieved_evidence)

    def _compact_summary(summary: dict[str, Any]) -> dict[str, Any]:
        out = dict(summary)
        # Drop per-frame arrays from LLM prompt when hierarchical buckets + event summaries exist
        frame_sums = out.pop("frame_summaries", None)
        if isinstance(frame_sums, list):
            out["frame_summaries_omitted_count"] = len(frame_sums)
        for id_key, cap in (
            ("source_frame_ids", 20),
            ("source_event_ids", 20),
            ("alert_ids", 20),
            ("missing_telemetry_frame_ids", 20),
            ("stale_telemetry_frame_ids", 20),
        ):
            vals = out.get(id_key)
            if isinstance(vals, list) and len(vals) > cap:
                out[id_key] = vals[:cap]
                out[f"{id_key}_total"] = len(vals)
        for bucket_key, cap in (("minute_summaries", 24), ("hour_summaries", 24)):
            buckets = out.get(bucket_key)
            if isinstance(buckets, list):
                trimmed = []
                for b in buckets[:cap]:
                    b_copy = dict(b)
                    b_copy.pop("frame_ids", None)
                    b_copy.pop("observation_ids", None)
                    trimmed.append(b_copy)
                out[bucket_key] = trimmed
                if len(buckets) > cap:
                    out[f"{bucket_key}_total"] = len(buckets)
        ev_sums = out.get("event_summaries")
        if isinstance(ev_sums, list):
            trimmed_es = []
            for es in ev_sums[:12]:
                es_copy = dict(es)
                for k in ("source_frame_ids", "related_observation_ids"):
                    arr = es_copy.get(k)
                    if isinstance(arr, list) and len(arr) > 5:
                        es_copy[k] = arr[:5]
                        es_copy[f"{k}_total"] = len(arr)
                trimmed_es.append(es_copy)
            out["event_summaries"] = trimmed_es
            if len(ev_sums) > 12:
                out["event_summaries_total"] = len(ev_sums)
        return out

    if isinstance(compacted.get("patrol_summary"), dict):
        compacted["patrol_summary"] = _compact_summary(compacted["patrol_summary"])
    if isinstance(compacted.get("telemetry_summaries"), list):
        compacted["telemetry_summaries"] = [
            _compact_summary(s) if isinstance(s, dict) else s
            for s in compacted["telemetry_summaries"][:10]
        ]

    if isinstance(compacted.get("events"), list):
        raw_evts = compacted["events"]
        trimmed_evts = []
        for ev in raw_evts[:12]:
            if isinstance(ev, dict):
                ev_copy = {k: v for k, v in ev.items() if k != "dna"}
                dna = ev.get("dna")
                if isinstance(dna, dict):
                    sf = dna.get("source_frame_ids", [])
                    ev_copy["source_frame_ids_sample"] = sf[:5]
                    ev_copy["source_frame_count"] = len(sf)
                    reval = dna.get("rule_evaluation")
                    if isinstance(reval, dict):
                        ev_copy["rule_id"] = reval.get("rule_id")
                trimmed_evts.append(ev_copy)
            else:
                trimmed_evts.append(ev)
        compacted["events"] = trimmed_evts
        if len(raw_evts) > 12:
            compacted["events_total_retrieved"] = len(raw_evts)

    for key, cap in (
        ("frames", 20),
        ("alerts", 15),
        ("event_dnas", 4),
        ("entities", 12),
    ):
        vals = compacted.get(key)
        if isinstance(vals, list) and len(vals) > cap:
            compacted[key] = vals[:cap]
            compacted[f"{key}_total_retrieved"] = len(vals)
    return compacted


def build_evidence_prompt(
    *,
    question: str,
    intent: str,
    retrieved_evidence: dict[str, Any],
    uncertainty_notes: list[str],
    conversation_history: list[dict[str, Any]],
) -> str:
    """Format retrieved database evidence and constraints into an LLM prompt."""
    history_tail = conversation_history[-3:] if conversation_history else []
    payload = {
        "question": question,
        "classified_intent": intent,
        "recent_context": history_tail,
        "uncertainty_notes": uncertainty_notes,
        "retrieved_evidence": compact_evidence_for_prompt(retrieved_evidence),
    }
    return (
        f"{ANALYST_SYSTEM_PROMPT}\n\n"
        "Answer the user's question concisely in two sections: 'Observed Facts' and 'Uncertainty & Provenance'.\n\n"
        f"EVIDENCE PAYLOAD:\n{json.dumps(payload, indent=2, default=str)}"
    )
