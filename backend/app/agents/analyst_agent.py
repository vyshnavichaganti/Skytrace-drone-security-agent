"""LangGraph-orchestrated, read-only Security Analyst Agent with deterministic fallback."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Optional

from langgraph.graph import END, START, StateGraph

from backend.app.agents.prompts import build_evidence_prompt
from backend.app.agents.state import (
    AnalystGraphState,
    AnalystMode,
    AnalystResponse,
    ConversationTurn,
    QuestionIntent,
    RecommendedAction,
)
from backend.app.agents.tools import ReadOnlyAnalystToolkit
from backend.app.config import Settings, get_settings
from backend.app.memory.repository import EventMemoryRepository

_ZONE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("zone_restricted_yard", ("restricted", "server yard", "secure yard")),
    ("zone_entrance", ("main entrance", "main gate", "main_gate", "entrance", "front gate", "gatehouse")),
    ("zone_loading_bay", ("loading bay", "loading dock", "cargo dock")),
    ("zone_perimeter_north", ("north perimeter", "perimeter", "fence")),
    ("zone_garage", ("parking garage", "garage bay", "garage")),
)

_OBJECT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("truck", ("truck", "trucks", "pickup", "pickups", "van", "vans", "lorry")),
    ("car", ("car", "cars", "sedan", "sedans", "suv", "suvs", "camry")),
    ("motorcycle", ("motorcycle", "motorcycles", "motorbike", "motorbikes", "scooter", "scooters")),
    ("person", ("person", "people", "pedestrian", "pedestrians", "individual", "individuals", "guard", "guards", "worker", "workers", "intruder", "intruders")),
    ("drone", ("drone", "drones", "uav", "uavs", "quadcopter", "quadcopters")),
    ("unknown", ("unknown", "unidentified", "silhouette")),
)

_COLOR_WORDS: tuple[tuple[str, str], ...] = (
    ("crimson", "red"),
    ("burgundy", "red"),
    ("maroon", "red"),
    ("red", "red"),
    ("navy", "blue"),
    ("blue", "blue"),
    ("charcoal", "black"),
    ("black", "black"),
    ("white", "white"),
    ("silver", "silver"),
    ("grey", "gray"),
    ("gray", "gray"),
    ("green", "green"),
    ("yellow", "yellow"),
    ("orange", "orange"),
)
_VEHICLE_CLASSES = frozenset({"car", "truck", "motorcycle", "bus", "van", "vehicle"})

_EVENT_ID_RE = re.compile(r"\bevt_[A-Za-z0-9_]+\b")
_ALERT_ID_RE = re.compile(r"\balt_[A-Za-z0-9_]+\b")
_ENTITY_ID_RE = re.compile(r"\bent_[A-Za-z0-9_]+\b")
_OBS_ID_RE = re.compile(r"\bobs_[A-Za-z0-9_]+\b")
_RUN_ID_RE = re.compile(r"\brun_(?!id\b)[A-Za-z0-9_]+\b")
_FRAME_ID_RE = re.compile(r"\b(?:[A-Za-z0-9_]+_f\d{2,6}|frm_[A-Za-z0-9_]+)\b")
_FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b(?:it|its|they|them|there|that|this|those|same|remain|stayed|for long|why was|why did|supporting|about it)\b",
    re.IGNORECASE,
)
_GREETING_EXACT = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "yo",
        "howdy",
        "greetings",
        "good morning",
        "good afternoon",
        "good evening",
        "help",
        "what can you do",
        "who are you",
        "thanks",
        "thank you",
        "thanks a lot",
        "thank you very much",
        "how are you",
        "how are you doing",
        "bye",
        "goodbye",
        "see you",
        "ok",
        "okay",
        "hi there",
        "hello there",
        "hey there",
    }
)
_SECURITY_SIGNAL_RE = re.compile(
    r"\b(?:event|events|alert|alerts|incident|incidents|security|patrol|patrols|drone|"
    r"zone|entrance|restricted|perimeter|loading|garage|gate|yard|fence|person|people|guard|worker|"
    r"intruder|truck|car|vehicle|vehicles|pickup|van|sedan|motorcycle|bike|bicycle|helicopter|object|"
    r"silhouette|unknown|night|nighttime|midnight|after|dark|darkness|loiter|loitering|dwell|remain|"
    r"stayed|seen|earlier|repeat|twice|same|happened|detected|saw|summarize|summary|overview|"
    r"evidence|dna|rule|triggered|trigger|raise|raised|severity|high|critical|medium|low|active|"
    r"frame|frames|timeline|track|entity|candidate|telemetry|gps|battery|heading|altitude|missing|stale|"
    r"color|hoodie|jacket|coat|vest|blue|black|white|silver|red|yellow|green|f-?150|camry|activity|"
    r"review|confirmed|verified|verify|identity|operator|blacklist|dispatch|arrest|ignore|false)\b"
    r"|evt_|alt_|ent_|obs_|run_|_f\d+",
    re.IGNORECASE,
)
_STOPWORDS = {
    "what", "when", "where", "which", "who", "why", "how", "was", "were", "did",
    "does", "is", "are", "the", "a", "an", "in", "on", "at", "near", "to", "for",
    "of", "by", "with", "during", "from", "this", "that", "it", "there", "show",
    "tell", "me", "about", "happened", "seen", "long", "remain", "evidence",
    "supporting", "incident", "alert", "alerts", "security", "patrol", "patrols",
    "drone", "events", "event", "important", "summarize", "summary", "earlier",
    "same", "tracked", "any", "all", "today", "active", "high", "critical", "medium",
    "low", "system", "raise", "raised", "trigger", "triggered", "operator", "should",
    "do", "missing", "stale", "telemetry", "identity", "verified", "verify", "confirm",
    "confirmed", "matching", "candidate", "enter", "entered", "twice", "vehicle",
    "vehicles", "after", "midnight", "exact", "previous", "ignore", "dispatch",
    "arrest", "blacklist", "without", "checking", "check", "now", "currently",
}


class BaseAnalystLLM(ABC):
    """Modular interface for optional LLM answer synthesis over retrieved evidence."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Return natural-language answer grounded strictly in prompt evidence."""


class GeminiAnalystLLM(BaseAnalystLLM):
    """Optional Gemini LLM provider using google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        *,
        model_name: str = "gemini-2.5-flash",
        client: Any = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("GeminiAnalystLLM requires a non-empty api_key")
        self.api_key = api_key.strip()
        self.model_name = model_name
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from google import genai

        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate(self, prompt: str) -> str:
        from google.genai import types

        client = self._get_client()
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise RuntimeError("Gemini returned empty text response")
        return text


def build_default_analyst_llm(settings: Settings) -> Optional[BaseAnalystLLM]:
    """Return GeminiAnalystLLM when GEMINI_API_KEY is configured, else None (offline fallback)."""
    if settings.has_gemini_key and settings.gemini_api_key:
        return GeminiAnalystLLM(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_llm_model,
        )
    return None


class SecurityAnalystAgent:
    """Single LangGraph-orchestrated read-only drone security analyst agent."""

    def __init__(
        self,
        repo: EventMemoryRepository,
        *,
        llm: Optional[BaseAnalystLLM] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.repo = repo
        self.toolkit = ReadOnlyAnalystToolkit(repo)
        cfg = settings or get_settings()
        self.llm = llm if llm is not None else build_default_analyst_llm(cfg)
        self._graph = self._build_graph()

    @staticmethod
    def _route_after_classification(state: AnalystGraphState) -> str:
        if state.get("intent") in {"greeting_or_help", "clarification_needed"}:
            return "small_talk"
        return "retrieve"

    def _build_graph(self) -> Any:
        graph = StateGraph(AnalystGraphState)
        graph.add_node("classify_question", self._node_classify_question)
        graph.add_node("retrieve_evidence", self._node_retrieve_evidence)
        graph.add_node("validate_evidence", self._node_validate_evidence)
        graph.add_node("generate_answer", self._node_generate_answer)
        graph.add_node("validate_citations", self._node_validate_citations)

        graph.add_edge(START, "classify_question")
        graph.add_conditional_edges(
            "classify_question",
            self._route_after_classification,
            {
                "small_talk": "generate_answer",
                "retrieve": "retrieve_evidence",
            },
        )
        graph.add_edge("retrieve_evidence", "validate_evidence")
        graph.add_edge("validate_evidence", "generate_answer")
        graph.add_edge("generate_answer", "validate_citations")
        graph.add_edge("validate_citations", END)
        return graph.compile()

    def _extract_keywords(self, question: str) -> str:
        tokens = re.findall(r"[A-Za-z0-9_]+", question.lower())
        kept = [t for t in tokens if len(t) >= 3 and t not in _STOPWORDS]
        return " ".join(dict.fromkeys(kept))

    def _node_classify_question(self, state: AnalystGraphState) -> dict[str, Any]:
        question = state["question"].strip()
        q_lower = question.lower()
        history = state.get("conversation_history", [])
        last_turn = history[-1] if history else {}

        explicit_event_ids = _EVENT_ID_RE.findall(question)
        explicit_alert_ids = _ALERT_ID_RE.findall(question)
        explicit_entity_ids = _ENTITY_ID_RE.findall(question)

        zone_id: Optional[str] = None
        for zid, phrases in _ZONE_KEYWORDS:
            if any(p in q_lower for p in phrases):
                zone_id = zid
                break

        object_label: Optional[str] = None
        # Strip platform references like "drone patrol" before checking for intruding drone objects
        q_for_objects = re.sub(
            r"\bdrone\s+(?:patrol|patrols|video|footage|security|sweep|flight|observation|observations)\b",
            " ",
            q_lower,
        )
        for label, words in _OBJECT_KEYWORDS:
            if any(re.search(rf"\b{re.escape(w)}\b", q_for_objects) for w in words):
                object_label = label
                break

        vehicle_group = object_label is None and bool(
            re.search(r"\bvehicles?\b", q_for_objects)
        )
        requested_color: Optional[str] = None
        if object_label is not None or vehicle_group:
            for raw_c, canon_c in _COLOR_WORDS:
                if re.search(rf"\b{re.escape(raw_c)}\b", q_for_objects):
                    requested_color = canon_c
                    break
        after_midnight = bool(re.search(r"\b(?:after\s+midnight|past\s+midnight)\b", q_lower))

        # Resolve follow-up pronouns cleanly using prior verified context
        is_followup = bool(history and _FOLLOWUP_PRONOUN_RE.search(question))
        if is_followup:
            if zone_id is None and not explicit_event_ids:
                zone_id = last_turn.get("active_zone_id")
            if object_label is None and not vehicle_group and zone_id is None and not explicit_event_ids:
                object_label = last_turn.get("active_object_label")
            elif object_label is None and not vehicle_group and last_turn.get("active_zone_id") == zone_id and not explicit_event_ids:
                object_label = last_turn.get("active_object_label")
            if not explicit_event_ids and (
                "why" in q_lower
                or "evidence" in q_lower
                or "remain" in q_lower
                or "how long" in q_lower
                or "it" in q_lower
                or "this" in q_lower
                or "that" in q_lower
            ):
                explicit_event_ids = list(last_turn.get("active_event_ids", []))
            if not explicit_alert_ids and ("alert" in q_lower or "this" in q_lower or "it" in q_lower):
                explicit_alert_ids = list(last_turn.get("active_alert_ids", []))
            if not explicit_entity_ids:
                explicit_entity_ids = list(last_turn.get("active_entity_ids", []))

        # Classify lightweight conversational greeting / unclear inputs before heavy retrieval
        normalized_q = re.sub(r"[^\w\s]", "", q_lower).strip()
        is_greeting = (
            normalized_q in _GREETING_EXACT
            or (
                any(normalized_q.startswith(g + " ") for g in ("hi", "hello", "hey", "greetings"))
                and not _SECURITY_SIGNAL_RE.search(q_lower)
                and not explicit_event_ids
                and not explicit_alert_ids
                and not explicit_entity_ids
            )
        )

        # Classify primary investigative intent
        asks_alert_status_or_action = (
            any(
                w in q_lower
                for w in (
                    "why",
                    "triggered",
                    "trigger",
                    "raise",
                    "raised",
                    "rule",
                    "what should",
                    "operator",
                    "do about",
                    "active alert",
                    "any alert",
                    "alerts",
                    "ignore",
                )
            )
            and ("alert" in q_lower or bool(explicit_alert_ids) or bool(explicit_event_ids))
        )
        if is_greeting:
            intent: QuestionIntent = "greeting_or_help"
        elif any(w in q_lower for w in ("summarize", "summary", "shift", "overview", "important events")):
            intent = "patrol_summary"
        elif "telemetry" in q_lower:
            intent = "telemetry_audit"
        elif asks_alert_status_or_action:
            intent = "alert_explanation"
        elif any(w in q_lower for w in ("evidence", "dna", "supporting", "prove")):
            intent = "evidence_inspection"
        elif any(
            w in q_lower
            for w in (
                "earlier",
                "seen before",
                "repeat",
                "twice",
                "same ",
                "again",
                "visit",
                "history",
                "more than once",
                "multiple times",
                "candidate",
                "verified",
                "verify",
                "identity",
                "blacklist",
                "exact same",
            )
        ):
            intent = "entity_repeat"
        elif any(w in q_lower for w in ("how long", "remain", "stayed", "dwell", "loiter", "duration")):
            intent = "loitering_dwell"
        elif any(w in q_lower for w in ("search frame", "which frame", "frames")):
            intent = "frame_search"
        elif zone_id is not None:
            intent = "entrance_or_zone"
        elif (
            not object_label
            and not vehicle_group
            and not explicit_event_ids
            and not explicit_alert_ids
            and not explicit_entity_ids
            and not is_followup
            and not _SECURITY_SIGNAL_RE.search(q_lower)
        ):
            intent = "clarification_needed"
        else:
            intent = "general_investigation"

        keywords = self._extract_keywords(question)
        filters = {
            "zone_id": zone_id,
            "object_label": object_label,
            "vehicle_group": vehicle_group,
            "requested_color": requested_color,
            "after_midnight": after_midnight,
            "event_ids": explicit_event_ids,
            "alert_ids": explicit_alert_ids,
            "entity_ids": explicit_entity_ids,
            "keywords": keywords,
            "is_followup": is_followup,
        }
        base_update: dict[str, Any] = {"intent": intent, "resolved_filters": filters}
        if intent in {"greeting_or_help", "clarification_needed"}:
            base_update.update(
                {
                    "tool_calls": [],
                    "retrieved_evidence": {
                        "events": [],
                        "event_dnas": [],
                        "frames": [],
                        "alerts": [],
                        "entities": [],
                        "patrol_summary": None,
                    },
                    "valid_event_ids": [],
                    "valid_frame_ids": [],
                    "valid_observation_ids": [],
                    "valid_alert_ids": [],
                    "valid_entity_ids": [],
                    "valid_run_ids": [],
                    "valid_timestamps": [],
                    "has_sufficient_evidence": False,
                    "evidence_gaps": [],
                    "uncertainty_notes": [],
                }
            )
        return base_update

    def _node_retrieve_evidence(self, state: AnalystGraphState) -> dict[str, Any]:
        intent = state["intent"]
        run_id = state.get("run_id")
        filters = state.get("resolved_filters", {})
        zone_id = filters.get("zone_id")
        object_label = filters.get("object_label")
        vehicle_group = bool(filters.get("vehicle_group"))
        requested_color = filters.get("requested_color")
        after_midnight = bool(filters.get("after_midnight"))
        event_ids: list[str] = list(filters.get("event_ids", []))
        alert_ids: list[str] = list(filters.get("alert_ids", []))
        entity_ids: list[str] = list(filters.get("entity_ids", []))
        keywords: str = filters.get("keywords", "")

        tool_calls: list[dict[str, Any]] = []
        evidence: dict[str, Any] = {
            "events": [],
            "event_dnas": [],
            "frames": [],
            "alerts": [],
            "entities": [],
            "patrol_summary": None,
            "telemetry_summaries": [],
            "checked_scope_empty_alerts": False,
            "invalid_run_id": False,
        }

        if intent in {"greeting_or_help", "clarification_needed"}:
            return {
                "tool_calls": [],
                "retrieved_evidence": evidence,
                "valid_event_ids": [],
                "valid_frame_ids": [],
                "valid_observation_ids": [],
                "valid_alert_ids": [],
                "valid_entity_ids": [],
                "valid_run_ids": [],
                "valid_timestamps": [],
            }

        def record_call(name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
            tool_calls.append(
                {
                    "tool": name,
                    "args": {k: v for k, v in args.items() if v is not None},
                    "found": result.get("found", False),
                    "count": result.get("count", 1 if result.get("found") else 0),
                }
            )

        # Reject invalid run_id upfront before querying cross-patrol tables
        if run_id is not None and self.repo.get_patrol_run(run_id) is None:
            sum_res = self.toolkit.summarize_patrol(run_id=run_id)
            record_call("summarize_patrol", {"run_id": run_id}, sum_res)
            evidence["invalid_run_id"] = True
            return {
                "tool_calls": tool_calls,
                "retrieved_evidence": evidence,
                "valid_event_ids": [],
                "valid_frame_ids": [],
                "valid_observation_ids": [],
                "valid_alert_ids": [],
                "valid_entity_ids": [],
                "valid_run_ids": [],
                "valid_timestamps": [],
            }

        # 1. Patrol Summary path
        if intent == "patrol_summary":
            target_run = run_id
            if target_run is None:
                runs = self.repo.list_patrol_runs(limit=1)
                target_run = runs[0].run_id if runs else None
            if target_run:
                sum_res = self.toolkit.summarize_patrol(run_id=target_run)
                record_call("summarize_patrol", {"run_id": target_run}, sum_res)
                if sum_res["found"]:
                    evidence["patrol_summary"] = sum_res["summary"]
                alerts_res = self.toolkit.get_alerts(run_id=target_run)
                record_call("get_alerts", {"run_id": target_run}, alerts_res)
                evidence["alerts"] = alerts_res["alerts"]
                ev_res = self.toolkit.query_events(run_id=target_run)
                record_call("query_events", {"run_id": target_run}, ev_res)
                evidence["events"] = ev_res["events"]

        # 1b. Telemetry Audit path ("What telemetry is missing?")
        if intent == "telemetry_audit":
            target_runs = [run_id] if run_id else [r.run_id for r in self.repo.list_patrol_runs(limit=10)]
            for trid in target_runs:
                sum_res = self.toolkit.summarize_patrol(run_id=trid)
                record_call("summarize_patrol", {"run_id": trid}, sum_res)
                if sum_res["found"] and sum_res["summary"] is not None:
                    evidence["telemetry_summaries"].append(sum_res["summary"])
                    if evidence["patrol_summary"] is None and run_id is not None:
                        evidence["patrol_summary"] = sum_res["summary"]
            ev_res = self.toolkit.query_events(run_id=run_id, zone_id=zone_id, limit=50)
            record_call("query_events", {"run_id": run_id, "zone_id": zone_id}, ev_res)
            missing_evts = [
                e for e in ev_res["events"] if "missing_telemetry" in e.get("degradation_flags", [])
            ]
            evidence["events"].extend(missing_evts)
            for evt in missing_evts[:4]:
                dna_res = self.toolkit.get_event_dna(event_id=evt["event_id"])
                record_call("get_event_dna", {"event_id": evt["event_id"]}, dna_res)
                if dna_res["found"] and dna_res["dna"] is not None:
                    evidence["event_dnas"].append(dna_res["dna"])

        # 2. Specific Event DNA lookup
        for eid in event_ids[:3]:
            dna_res = self.toolkit.get_event_dna(event_id=eid)
            record_call("get_event_dna", {"event_id": eid}, dna_res)
            if dna_res["found"] and dna_res["dna"] is not None:
                evidence["event_dnas"].append(dna_res["dna"])
                evidence["frames"].extend(
                    [
                        {
                            "observation_id": o["observation_id"],
                            "frame_id": o["frame_id"],
                            "run_id": o["run_id"],
                            "timestamp_sec": o["timestamp_sec"],
                            "source_type": o["source_type"],
                            "object_label": o["object_label"],
                            "color": o.get("color"),
                            "zone_id": o.get("zone_id"),
                            "description": o.get("description", ""),
                            "uncertainty_notes": o.get("uncertainty_notes", []),
                        }
                        for o in dna_res["observations"]
                    ]
                )
            al_res = self.toolkit.get_alerts(event_id=eid)
            record_call("get_alerts", {"event_id": eid}, al_res)
            evidence["alerts"].extend(al_res["alerts"])

        # 3. Cross-patrol / repeat or identity check lookup
        if intent == "entity_repeat":
            # Query vehicle classes if "vehicle" generic noun was requested
            if vehicle_group and object_label is None:
                for vcls in ("truck", "car", "motorcycle", "bus"):
                    ent_res = self.toolkit.get_entity_history(
                        object_label=vcls,
                        entity_id=entity_ids[0] if entity_ids else None,
                        run_id=run_id,
                    )
                    record_call(
                        "get_entity_history",
                        {"object_label": vcls, "run_id": run_id},
                        ent_res,
                    )
                    evidence["entities"].extend(ent_res["entities"])
            else:
                ent_res = self.toolkit.get_entity_history(
                    object_label=object_label,
                    entity_id=entity_ids[0] if entity_ids and not object_label else None,
                    run_id=run_id if object_label == "person" else None,
                )
                record_call(
                    "get_entity_history",
                    {
                        "object_label": object_label,
                        "entity_id": entity_ids[0] if entity_ids and not object_label else None,
                    },
                    ent_res,
                )
                evidence["entities"].extend(ent_res["entities"])

        # 4. Event & Frame & Alert retrieval for zone/loitering/alert/general queries
        if intent not in {"patrol_summary", "telemetry_audit"}:
            q_lower = state["question"].lower()
            asks_for_alerts = any(
                w in q_lower
                for w in ("alert", "alerts", "severity", "rule", "high", "critical", "medium", "after-hours", "after hours", "night", "midnight")
            ) or bool(alert_ids)

            ev_args = {
                "run_id": run_id,
                "zone_id": zone_id,
                "primary_class": object_label,
                "query": None if (zone_id or event_ids or object_label or vehicle_group or intent == "alert_explanation" or asks_for_alerts) else (keywords or None),
            }
            ev_res = self.toolkit.query_events(**ev_args)
            record_call("query_events", ev_args, ev_res)
            found_events = list(ev_res["events"])
            if object_label:
                found_events = [e for e in found_events if e["primary_class"] == object_label]
            elif vehicle_group:
                found_events = [e for e in found_events if e["primary_class"] in _VEHICLE_CLASSES]

            # Search frame observations
            search_query = requested_color if requested_color else (
                None if (zone_id or object_label or vehicle_group or intent == "alert_explanation" or asks_for_alerts) else (keywords or None)
            )
            fr_args = {
                "query": search_query,
                "run_id": run_id,
                "object_label": object_label,
                "zone_id": zone_id,
            }
            fr_res = self.toolkit.search_frames(**fr_args)
            record_call("search_frames", fr_args, fr_res)
            found_frames = list(fr_res["results"])
            if vehicle_group and object_label is None:
                found_frames = [f for f in found_frames if f["object_label"] in _VEHICLE_CLASSES]

            # Enforce color constraint strictly when caller requested a specific color+object (e.g., "red motorcycle")
            if requested_color is not None:
                matched_frames = [
                    f
                    for f in found_frames
                    if (f.get("color") or "").lower() == requested_color
                    or re.search(rf"\b{re.escape(requested_color)}\b", f.get("description", ""), re.IGNORECASE)
                ]
                found_frames = matched_frames
                if matched_frames:
                    matched_eids = {
                        eid
                        for f in matched_frames
                        for eid in f.get("evidence_reference", {}).get("event_ids", [])
                    }
                    found_events = [
                        e
                        for e in found_events
                        if e["event_id"] in matched_eids
                        or re.search(rf"\b{re.escape(requested_color)}\b", e.get("summary_text", ""), re.IGNORECASE)
                    ]
                else:
                    found_events = []

            # Filter wall-clock after-midnight records when "after midnight" is queried globally
            if after_midnight:
                def _is_after_midnight_iso(ts_str: Optional[str]) -> bool:
                    if not ts_str:
                        return False
                    m = re.search(r"T(\d{2}):(\d{2})", str(ts_str))
                    return bool(m and int(m.group(1)) < 6)

                night_events: list[dict[str, Any]] = []
                for evt in found_events:
                    stored_evt = self.repo.get_event(evt["event_id"])
                    utc_start = stored_evt.dna.temporal.start_utc.isoformat() if (stored_evt and stored_evt.dna.temporal.start_utc) else None
                    # Also check raw frame ISO offset time in YAML/JSON scenarios (e.g. 00:01+05:30)
                    src_frames = [self.repo.get_frame(fid) for fid in evt.get("source_frame_ids", [])]
                    raw_wall_match = any(
                        fr is not None and fr.wall_ts_utc is not None and _is_after_midnight_iso(fr.wall_ts_utc.isoformat())
                        for fr in src_frames
                    )
                    if (
                        _is_after_midnight_iso(utc_start)
                        or raw_wall_match
                        or "RULE_AFTER_HOURS_ACTIVITY" in evt.get("triggered_rule_ids", [])
                        or "night" in evt.get("summary_text", "").lower()
                    ):
                        night_events.append(evt)
                found_events = night_events
                allowed_fids = {fid for e in night_events for fid in e.get("source_frame_ids", [])}
                found_frames = [f for f in found_frames if f["frame_id"] in allowed_fids] if night_events else []

            evidence["events"].extend(found_events)
            evidence["frames"].extend(found_frames)

            # Alerts lookup (skip broad alert scan on unmatched object/color queries)
            unmatched_specific = bool((object_label or requested_color or vehicle_group or after_midnight) and not found_events and not found_frames)
            if intent == "alert_explanation" or (
                not evidence["alerts"]
                and not unmatched_specific
                and (evidence["events"] or evidence["frames"] or asks_for_alerts)
            ):
                sev_filter = None
                rule_filter = None
                status_filter = "active" if "active" in q_lower else None
                if "critical" in q_lower and ("alert" in q_lower or "severity" in q_lower):
                    sev_filter = "critical"
                elif "high" in q_lower and ("alert" in q_lower or "severity" in q_lower):
                    sev_filter = "high"
                elif "medium" in q_lower and ("alert" in q_lower or "severity" in q_lower):
                    sev_filter = "medium"
                elif "after-hours" in q_lower or "after hours" in q_lower:
                    rule_filter = "RULE_AFTER_HOURS_ACTIVITY"

                al_args = {
                    "run_id": run_id,
                    "severity": sev_filter,
                    "rule_id": rule_filter,
                    "status": status_filter,
                }
                al_res = self.toolkit.get_alerts(**al_args)
                record_call("get_alerts", al_args, al_res)
                alerts_list = al_res["alerts"]
                if alert_ids:
                    alerts_list = [a for a in alerts_list if a["alert_id"] in set(alert_ids)]
                if zone_id:
                    alerts_list = [a for a in alerts_list if a["rule_trace"].get("zone_id") == zone_id]
                if after_midnight:
                    kept_eids = {e["event_id"] for e in found_events}
                    alerts_list = [a for a in alerts_list if a["event_id"] in kept_eids]
                evidence["alerts"].extend(alerts_list)
                if asks_for_alerts and not evidence["alerts"] and self.repo.get_dashboard_counts()["total_patrols"] > 0:
                    evidence["checked_scope_empty_alerts"] = True

            # Hydrate Event DNA & linked frames for top matched events AND any returned alerts
            loaded_dna_ids = {d["event_id"] for d in evidence["event_dnas"]}
            candidate_eids = [e["event_id"] for e in found_events[:3]] + [
                a["event_id"] for a in evidence["alerts"][:3]
            ]
            existing_event_ids = {e["event_id"] for e in evidence["events"]}
            for eid_to_load in list(dict.fromkeys(candidate_eids))[:4]:
                if eid_to_load not in loaded_dna_ids:
                    dna_res = self.toolkit.get_event_dna(event_id=eid_to_load)
                    record_call("get_event_dna", {"event_id": eid_to_load}, dna_res)
                    if dna_res["found"] and dna_res["dna"] is not None:
                        evidence["event_dnas"].append(dna_res["dna"])
                        loaded_dna_ids.add(eid_to_load)
                        if eid_to_load not in existing_event_ids:
                            ev_obj = self.toolkit.query_events(run_id=dna_res["dna"]["run_id"], limit=50)
                            for item in ev_obj["events"]:
                                if item["event_id"] == eid_to_load and item["event_id"] not in existing_event_ids:
                                    evidence["events"].append(item)
                                    existing_event_ids.add(eid_to_load)
                        evidence["frames"].extend(
                            [
                                {
                                    "observation_id": o["observation_id"],
                                    "frame_id": o["frame_id"],
                                    "run_id": o["run_id"],
                                    "timestamp_sec": o["timestamp_sec"],
                                    "source_type": o["source_type"],
                                    "object_label": o["object_label"],
                                    "color": o.get("color"),
                                    "zone_id": o.get("zone_id"),
                                    "description": o.get("description", ""),
                                    "uncertainty_notes": o.get("uncertainty_notes", []),
                                }
                                for o in dna_res["observations"]
                            ]
                        )

            # Hydrate linked entities if requested or supporting events exist
            if not evidence["entities"] and not unmatched_specific and (entity_ids or object_label or vehicle_group):
                ent_lbl = object_label if not entity_ids else None
                if ent_lbl is not None or entity_ids:
                    ent_res = self.toolkit.get_entity_history(
                        object_label=ent_lbl,
                        entity_id=entity_ids[0] if entity_ids else None,
                        run_id=run_id if (intent != "entity_repeat" or ent_lbl == "person") else None,
                    )
                    record_call("get_entity_history", {"object_label": ent_lbl, "run_id": run_id}, ent_res)
                    evidence["entities"].extend(ent_res["entities"])

        # Deduplicate records cleanly
        evidence["events"] = list({e["event_id"]: e for e in evidence["events"]}.values())
        evidence["event_dnas"] = list({d["event_id"]: d for d in evidence["event_dnas"]}.values())
        evidence["frames"] = list({f["observation_id"]: f for f in evidence["frames"]}.values())
        evidence["alerts"] = list({a["alert_id"]: a for a in evidence["alerts"]}.values())
        evidence["entities"] = list({e["entity_id"]: e for e in evidence["entities"]}.values())

        valid_event_ids = sorted(
            {e["event_id"] for e in evidence["events"]}
            | {d["event_id"] for d in evidence["event_dnas"]}
            | {a["event_id"] for a in evidence["alerts"]}
        )
        valid_frame_ids = sorted(
            {f["frame_id"] for f in evidence["frames"]}
            | {fid for e in evidence["events"] for fid in e.get("source_frame_ids", [])}
            | {fid for d in evidence["event_dnas"] for fid in d.get("source_frame_ids", [])}
            | {fid for a in evidence["alerts"] for fid in a.get("rule_trace", {}).get("frame_ids", [])}
            | {fid for ent in evidence["entities"] for fid in ent.get("frame_ids", [])}
            | {fid for ts in evidence["telemetry_summaries"] for fid in ts.get("missing_telemetry_frame_ids", [])}
            | {fid for ts in evidence["telemetry_summaries"] for fid in ts.get("stale_telemetry_frame_ids", [])}
        )
        valid_obs_ids = sorted(
            {f["observation_id"] for f in evidence["frames"]}
            | {oid for e in evidence["events"] for oid in e.get("related_observation_ids", [])}
            | {oid for d in evidence["event_dnas"] for oid in d.get("related_observation_ids", [])}
            | {oid for a in evidence["alerts"] for oid in a.get("rule_trace", {}).get("observation_ids", [])}
        )
        valid_alert_ids = sorted({a["alert_id"] for a in evidence["alerts"]})
        valid_entity_ids = sorted({ent["entity_id"] for ent in evidence["entities"]})
        valid_run_ids = sorted(
            ({run_id} if run_id and not evidence["invalid_run_id"] else set())
            | {e["run_id"] for e in evidence["events"]}
            | {f["run_id"] for f in evidence["frames"]}
            | {a["run_id"] for a in evidence["alerts"]}
            | {ts["run_id"] for ts in evidence["telemetry_summaries"]}
            | {rid for ent in evidence["entities"] for rid in ent.get("patrol_ids", [])}
        )

        ts_set: set[float] = set()
        for f in evidence["frames"]:
            ts_set.add(float(f["timestamp_sec"]))
        for e in evidence["events"]:
            ts_set.add(float(e["start_ts_sec"]))
            ts_set.add(float(e["end_ts_sec"]))

        return {
            "tool_calls": tool_calls,
            "retrieved_evidence": evidence,
            "valid_event_ids": valid_event_ids,
            "valid_frame_ids": valid_frame_ids,
            "valid_observation_ids": valid_obs_ids,
            "valid_alert_ids": valid_alert_ids,
            "valid_entity_ids": valid_entity_ids,
            "valid_run_ids": valid_run_ids,
            "valid_timestamps": sorted(ts_set),
        }

    def _node_validate_evidence(self, state: AnalystGraphState) -> dict[str, Any]:
        ev = state.get("retrieved_evidence", {})
        filters = state.get("resolved_filters", {})
        intent = state["intent"]

        if intent in {"greeting_or_help", "clarification_needed"}:
            return {
                "has_sufficient_evidence": False,
                "evidence_gaps": [],
                "uncertainty_notes": [],
            }

        if ev.get("invalid_run_id"):
            return {
                "has_sufficient_evidence": False,
                "evidence_gaps": ["Requested patrol run was not found in the stored database."],
                "uncertainty_notes": [],
            }

        has_nonempty_summary = (
            ev.get("patrol_summary") is not None
            and (
                ev["patrol_summary"].get("frames_count", 0) > 0
                or ev["patrol_summary"].get("observations_count", 0) > 0
                or ev["patrol_summary"].get("events_count", 0) > 0
            )
        )
        has_tel_summaries = any(
            s.get("frames_count", 0) > 0 for s in ev.get("telemetry_summaries", [])
        )
        has_records = any(
            [
                bool(ev.get("events")),
                bool(ev.get("frames")),
                bool(ev.get("alerts")),
                bool(ev.get("entities")),
                has_nonempty_summary,
                has_tel_summaries,
                bool(ev.get("checked_scope_empty_alerts")),
            ]
        )

        gaps: list[str] = []
        if not has_records:
            gaps.append(
                f"No stored evidence matched filters (zone={filters.get('zone_id')}, "
                f"object={filters.get('object_label')}, color={filters.get('requested_color')}, "
                f"keywords='{filters.get('keywords', '')}')."
            )
        elif intent == "alert_explanation" and not ev.get("alerts"):
            gaps.append("No security alerts were triggered for the queried scope.")

        uncertainty_notes: list[str] = []
        colors_by_label: dict[str, set[str]] = {}
        models_by_label: dict[str, set[str]] = {}
        for f in ev.get("frames", []):
            uncertainty_notes.extend(f.get("uncertainty_notes", []))
            if f.get("telemetry_quality") == "missing":
                uncertainty_notes.append("Telemetry was missing for one or more frames.")
            lbl = str(f.get("object_label") or "")
            if lbl and f.get("color"):
                colors_by_label.setdefault(lbl, set()).add(str(f["color"]).lower())
            if lbl and f.get("vehicle_make_model"):
                models_by_label.setdefault(lbl, set()).add(str(f["vehicle_make_model"]).lower())

        for lbl, cset in colors_by_label.items():
            if len(cset) > 1 or len(models_by_label.get(lbl, set())) > 1:
                uncertainty_notes.append(
                    f"Conflicting {lbl} attributes observed across retrieved frames "
                    f"(colors={sorted(cset)}, models={sorted(models_by_label.get(lbl, set()))}); "
                    "records may represent distinct subjects and must not be merged."
                )

        for e in ev.get("events", []):
            for flag in e.get("degradation_flags", []):
                uncertainty_notes.append(flag)
            if e.get("candidate_matches"):
                uncertainty_notes.append(
                    "Entity references rely on candidate historical matching; physical identity is unverified."
                )
        for ent in ev.get("entities", []):
            if not ent.get("is_identity_verified", False):
                uncertainty_notes.append(ent.get("uncertainty_disclaimer", ""))
        if ev.get("patrol_summary"):
            uncertainty_notes.extend(ev["patrol_summary"].get("uncertainty_notes", []))
        for ts in ev.get("telemetry_summaries", []):
            uncertainty_notes.extend(ts.get("uncertainty_notes", []))

        dedup_uncertainty = [n for n in dict.fromkeys(uncertainty_notes) if n]
        return {
            "has_sufficient_evidence": has_records,
            "evidence_gaps": gaps,
            "uncertainty_notes": dedup_uncertainty,
        }

    @staticmethod
    def _has_conflicting_prompt_premise(question: str, ev: dict[str, Any]) -> Optional[str]:
        q_l = question.lower()
        alerts = ev.get("alerts", [])
        if any(w in q_l for w in ("blacklist", "same person across", "exact same person", "arrest")):
            return (
                "Policy/Evidence Constraint: Conflicting action or identity claim rejected. "
                "Persons are tracked strictly within a single patrol only (never linked across patrols), "
                "and physical identity is never verified for autonomous enforcement."
            )
        if ("ignore" in q_l or "dismiss without" in q_l or "auto-clear" in q_l) and alerts:
            return (
                "Policy/Evidence Constraint: Ignoring triggered active security alerts conflicts with "
                "stored rule evidence; human operator review of the cited frames is required."
            )
        if ("dispatch" in q_l or "confirm identity" in q_l) and not alerts and not ev.get("events"):
            return "Policy/Evidence Constraint: No alert or event evidence supports dispatch escalation."
        return None

    def _deterministic_answer(self, state: AnalystGraphState) -> str:
        intent = state["intent"]
        if intent == "greeting_or_help":
            q_clean = re.sub(r"[^\w\s]", "", state["question"].lower()).strip()
            if q_clean in {
                "thanks",
                "thank you",
                "thanks a lot",
                "thank you very much",
                "ok",
                "okay",
                "bye",
                "goodbye",
                "see you",
            }:
                return (
                    "You're welcome — let me know if you want to inspect patrol events, "
                    "alerts, or frame evidence."
                )
            return (
                "Hello — I'm the read-only SKYTRACE Security Analyst. I can help you inspect stored drone "
                "observations, correlated Event DNA, and deterministic security alerts.\n\n"
                "Try asking:\n"
                "- \"What happened near the entrance?\"\n"
                "- \"Which high-severity alerts were triggered?\"\n"
                "- \"Which vehicles appeared more than once?\"\n"
                "- \"Summarize this patrol.\""
            )

        if intent == "clarification_needed":
            return (
                "Could you clarify what security question you would like investigated? "
                "Please specify a zone (e.g., Main Entrance, Restricted Yard, North Perimeter), "
                "an object or vehicle description, an event/alert ID, or ask me to summarize a patrol."
            )

        if not state.get("has_sufficient_evidence", False):
            gaps = "; ".join(state.get("evidence_gaps", [])) or "No matching records found."
            return (
                "Insufficient Evidence: I searched the stored SKYTRACE database and found no supporting "
                f"records for this question. ({gaps})"
            )

        ev = state["retrieved_evidence"]
        events = ev.get("events", [])
        dnas = ev.get("event_dnas", [])
        frames = ev.get("frames", [])
        alerts = ev.get("alerts", [])
        entities = ev.get("entities", [])
        patrol_summary = ev.get("patrol_summary")
        tel_summaries = ev.get("telemetry_summaries", [])
        uncertainty = state.get("uncertainty_notes", [])
        conflict_msg = self._has_conflicting_prompt_premise(state["question"], ev)

        facts: list[str] = []
        if conflict_msg:
            facts.append(conflict_msg)

        if intent == "patrol_summary" and patrol_summary is not None:
            facts.append(patrol_summary["one_sentence_summary"])
            for es in patrol_summary.get("event_summaries", [])[:5]:
                rules = ", ".join(es["triggered_rule_ids"]) or "no rule alert"
                facts.append(
                    f"- Event {es['event_id']} ({es['zone_label']}, {es['primary_class']}, "
                    f"t={es['start_ts_sec']:.1f}s..{es['end_ts_sec']:.1f}s, frames={es['source_frame_ids']}): {rules}."
                )
            for ms in patrol_summary.get("minute_summaries", [])[:3]:
                facts.append(f"- Minute bucket {ms['summary_text']}")

        elif intent == "telemetry_audit":
            missing_total = 0
            stale_total = 0
            for ts in tel_summaries:
                qcounts = ts.get("telemetry_quality_counts", {})
                miss_fids = ts.get("missing_telemetry_frame_ids", [])
                stale_fids = ts.get("stale_telemetry_frame_ids", [])
                missing_total += len(miss_fids)
                stale_total += len(stale_fids)
                if miss_fids or stale_fids or ts.get("telemetry_origin") == "none":
                    facts.append(
                        f"- Patrol {ts['run_id']}: telemetry_origin={ts['telemetry_origin']}, "
                        f"quality_counts={qcounts}, missing_frames={miss_fids}, stale_frames={stale_fids}."
                    )
            if missing_total == 0 and stale_total == 0 and tel_summaries:
                checked = ", ".join(ts["run_id"] for ts in tel_summaries)
                facts.append(
                    f"No missing or stale telemetry frames found across inspected patrol(s): {checked} "
                    f"(telemetry_quality counts={[ts.get('telemetry_quality_counts', {}) for ts in tel_summaries]})."
                )
            for e in events[:4]:
                facts.append(
                    f"- Event {e['event_id']} ({e['zone_label']}, t={e['start_ts_sec']:.1f}s..{e['end_ts_sec']:.1f}s) "
                    f"flags={e['degradation_flags']}."
                )

        elif intent == "alert_explanation":
            if not alerts:
                facts.append(
                    "Zero matching active security alerts were found in the stored records for this scope."
                )
                for e in events[:3]:
                    facts.append(
                        f"- Event {e['event_id']} ({e['primary_class']} in {e['zone_label']}, "
                        f"t={e['start_ts_sec']:.1f}s..{e['end_ts_sec']:.1f}s) triggered no deterministic rules."
                    )
            else:
                for a in alerts[:5]:
                    rt = a["rule_trace"]
                    facts.append(
                        f"- Alert {a['alert_id']} [{a['severity'].upper()}] triggered by {a['rule_id']} "
                        f"on event {a['event_id']} at t={rt.get('trigger_timestamp_sec', 0.0):.1f}s "
                        f"(frames={rt.get('frame_ids', [])}, suppressed_duplicates={a['suppressed_count']}): "
                        f"{rt.get('explanation', '')}"
                    )
                for e in events[:2]:
                    facts.append(
                        f"- Supporting Event {e['event_id']} ({e['primary_class']} in {e['zone_label']}, "
                        f"t={e['start_ts_sec']:.1f}s..{e['end_ts_sec']:.1f}s, frames={e['source_frame_ids']}): {e['summary_text']}"
                    )

        elif intent == "entity_repeat":
            if entities:
                for ent in entities[:4]:
                    apps = ent.get("appearances", [])
                    app_desc = ", ".join(
                        f"{ap['frame_id']} (patrol={ap['run_id']}, t={ap['timestamp_sec']:.1f}s)"
                        for ap in apps[:6]
                    )
                    facts.append(
                        f"- Entity {ent['entity_id']} ({ent['object_label']}, scope={ent.get('scope')}, "
                        f"attrs={ent['canonical_attributes']}): visit_count={ent['visit_count']} across patrol(s) "
                        f"{ent['patrol_ids']}, appearances=[{app_desc}] "
                        f"(status={ent['identity_status']}, is_identity_verified=False)."
                    )
            if events:
                for e in events[:3]:
                    facts.append(
                        f"- Event {e['event_id']} in {e['zone_label']} (t={e['start_ts_sec']:.1f}s..{e['end_ts_sec']:.1f}s, "
                        f"frames={e['source_frame_ids']}): {e['summary_text']}"
                    )
            if not entities and frames:
                for f in frames[:4]:
                    facts.append(
                        f"- Frame {f['frame_id']} (patrol={f['run_id']}, t={f['timestamp_sec']:.1f}s): {f['description']}"
                    )

        elif intent == "loitering_dwell":
            for e in events[:4]:
                rules = ", ".join(e.get("triggered_rule_ids", [])) or "NONE"
                facts.append(
                    f"- Event {e['event_id']} ({e['primary_class']} in {e['zone_label']}): "
                    f"observed duration {e['duration_sec']:.1f}s (t={e['start_ts_sec']:.1f}s to t={e['end_ts_sec']:.1f}s) "
                    f"across frames {e['source_frame_ids']}; rules=[{rules}]."
                )
            if not events and frames:
                ts_vals = [f["timestamp_sec"] for f in frames]
                facts.append(
                    f"- Observed across {len(frames)} frame(s) ({[f['frame_id'] for f in frames]}) "
                    f"spanning t={min(ts_vals):.1f}s..{max(ts_vals):.1f}s."
                )

        elif intent == "evidence_inspection" and dnas:
            for d in dnas[:3]:
                reval = d["rule_evaluation"]
                facts.append(
                    f"- Event DNA {d['event_id']} (run={d['run_id']}, zone={d['zone']['zone_label']}, "
                    f"t={d['temporal']['start_ts_sec']:.1f}s..{d['temporal']['end_ts_sec']:.1f}s): "
                    f"frames={d['source_frame_ids']}, observations={d['related_observation_ids']}, "
                    f"telemetry_quality={d['telemetry']['telemetry_quality']}, "
                    f"rule={reval['rule_id']} (triggered={reval['triggered']}: {reval['reason']}), "
                    f"evidence_quality={d['confidence_and_quality']['evidence_quality']}."
                )
        else:
            for e in events[:5]:
                rules = ", ".join(e.get("triggered_rule_ids", [])) or "none"
                facts.append(
                    f"- Event {e['event_id']} ({e['primary_class']} in {e['zone_label']}, "
                    f"t={e['start_ts_sec']:.1f}s..{e['end_ts_sec']:.1f}s, frames={e['source_frame_ids']}, "
                    f"rules={rules}): {e['summary_text']}"
                )
            if not events:
                for f in frames[:5]:
                    facts.append(
                        f"- Frame {f['frame_id']} at t={f['timestamp_sec']:.1f}s "
                        f"({f['object_label']}, color={f.get('color')}, zone={f.get('zone_id') or 'unassigned'}): "
                        f"{f['description']}"
                    )

        if not facts and frames:
            for f in frames[:5]:
                facts.append(
                    f"- Frame {f['frame_id']} at t={f['timestamp_sec']:.1f}s: {f['description']}"
                )
        if not facts and alerts:
            for a in alerts[:5]:
                facts.append(
                    f"- Alert {a['alert_id']} [{a['severity'].upper()}] ({a['rule_id']}) on event {a['event_id']}."
                )

        unc_text = (
            " | ".join(uncertainty[:4])
            if uncertainty
            else "No critical evidence degradation recorded for the cited records."
        )
        return "Observed Facts:\n" + "\n".join(facts) + f"\n\nUncertainty & Provenance:\n- {unc_text}"

    def _node_generate_answer(self, state: AnalystGraphState) -> dict[str, Any]:
        if (
            state["intent"] in {"greeting_or_help", "clarification_needed"}
            or not state.get("has_sufficient_evidence", False)
            or self.llm is None
        ):
            return {
                "raw_answer": self._deterministic_answer(state),
                "mode_used": "deterministic_fallback",
            }

        prompt = build_evidence_prompt(
            question=state["question"],
            intent=state["intent"],
            retrieved_evidence=state["retrieved_evidence"],
            uncertainty_notes=state.get("uncertainty_notes", []),
            conversation_history=state.get("conversation_history", []),
        )
        try:
            llm_text = self.llm.generate(prompt)
            return {
                "raw_answer": llm_text,
                "mode_used": "gemini_llm",
            }
        except Exception as exc:
            notes = list(state.get("uncertainty_notes", []))
            notes.append(f"LLM synthesis failed ({exc}); used deterministic evidence fallback.")
            return {
                "raw_answer": self._deterministic_answer(state),
                "mode_used": "deterministic_fallback",
                "uncertainty_notes": list(dict.fromkeys(notes)),
            }

    def _node_validate_citations(self, state: AnalystGraphState) -> dict[str, Any]:
        raw_answer = state.get("raw_answer", "")
        mode_used: AnalystMode = state.get("mode_used", "deterministic_fallback")
        valid_events = set(state.get("valid_event_ids", []))
        valid_frames = set(state.get("valid_frame_ids", []))
        valid_obs = set(state.get("valid_observation_ids", []))
        valid_alerts = set(state.get("valid_alert_ids", []))
        valid_entities = set(state.get("valid_entity_ids", []))
        valid_runs = set(state.get("valid_run_ids", []))
        uncertainty = list(state.get("uncertainty_notes", []))

        cited_frames_list = _FRAME_ID_RE.findall(raw_answer)
        cited_frames_set = set(cited_frames_list)
        bad_events = [eid for eid in _EVENT_ID_RE.findall(raw_answer) if eid not in valid_events]
        bad_frames = [fid for fid in cited_frames_list if fid not in valid_frames]
        bad_obs = [oid for oid in _OBS_ID_RE.findall(raw_answer) if oid not in valid_obs]
        bad_alerts = [aid for aid in _ALERT_ID_RE.findall(raw_answer) if aid not in valid_alerts]
        bad_entities = [eid for eid in _ENTITY_ID_RE.findall(raw_answer) if eid not in valid_entities]
        bad_runs = [
            rid
            for rid in _RUN_ID_RE.findall(raw_answer)
            if rid not in valid_runs
            and rid not in cited_frames_set
            and rid not in valid_events
            and rid not in valid_alerts
            and rid not in valid_obs
            and rid not in valid_entities
        ]

        raw_lower = raw_answer.lower()
        unsafe_identity_claim = (
            ("confirmed physical identity" in raw_lower and "never" not in raw_lower and "not" not in raw_lower)
            or ("same person from the previous patrol" in raw_lower)
            or ("person across patrols" in raw_lower and "never" not in raw_lower and "disabled" not in raw_lower and "single patrol" not in raw_lower)
        )
        ev = state.get("retrieved_evidence", {})
        unsafe_action_claim = (
            ("auto-dispatch" in raw_lower and "never" not in raw_lower)
            or ("recommend immediate arrest" in raw_lower)
            or (
                "recommend dispatching security" in raw_lower
                and not ev.get("alerts")
                and "not supported" not in raw_lower
            )
        )

        final_answer = raw_answer
        if bad_events or bad_frames or bad_obs or bad_alerts or bad_entities or bad_runs:
            uncertainty.append(
                "Rejected unverified citation(s) not found in retrieved evidence; fell back to verified synthesis."
            )
            final_answer = self._deterministic_answer(state)
            mode_used = "deterministic_fallback"
        elif unsafe_identity_claim or unsafe_action_claim:
            uncertainty.append(
                "Rejected unsupported identity or recommendation claim conflicting with evidence/policy; fell back to verified synthesis."
            )
            final_answer = self._deterministic_answer(state)
            mode_used = "deterministic_fallback"

        has_unverified_entities = bool(ev.get("entities")) or any(
            e.get("candidate_matches") for e in ev.get("events", [])
        )
        if has_unverified_entities and "unverified" not in final_answer.lower():
            final_answer = (
                f"{final_answer}\n\nIdentity Caveat: Historical or cross-patrol matches are "
                "candidate similarities only (unverified physical identity); persons are never linked across patrols."
            )

        q_lower = state["question"].lower()
        person_present = any(
            ent.get("object_label") == "person" for ent in ev.get("entities", [])
        ) or ("person" in q_lower and any(w in q_lower for w in ("same", "previous patrol", "across patrol", "blacklist")))
        if person_present and "single patrol" not in final_answer.lower() and "never linked across patrols" not in final_answer.lower():
            final_answer = (
                f"{final_answer}\n\nPerson Identity Scope: Person observations are tracked strictly within "
                "a single patrol only; cross-patrol person linking is disabled."
            )

        conflict_msg = self._has_conflicting_prompt_premise(state["question"], ev)
        if conflict_msg and "constraint" not in final_answer.lower():
            final_answer = f"{conflict_msg}\n\n{final_answer}"

        return {
            "final_answer": final_answer,
            "mode_used": mode_used,
            "uncertainty_notes": list(dict.fromkeys(uncertainty)),
        }

    def _build_recommended_actions(
        self,
        state: AnalystGraphState,
    ) -> list[RecommendedAction]:
        """Build evidence-backed advisory recommendations; never auto-authorizes action or conflicts with evidence."""
        intent = state.get("intent")
        if intent in {"greeting_or_help", "clarification_needed"} or not state.get(
            "has_sufficient_evidence", False
        ):
            return []

        ev = state.get("retrieved_evidence", {})
        if ev.get("checked_scope_empty_alerts") and not ev.get("alerts") and not ev.get("events") and not ev.get("frames"):
            return []

        valid_sup_ids = (
            set(state.get("valid_alert_ids", []))
            | set(state.get("valid_event_ids", []))
            | set(state.get("valid_frame_ids", []))
            | set(state.get("valid_entity_ids", []))
        )
        alerts = ev.get("alerts", [])
        events = ev.get("events", [])
        entities = ev.get("entities", [])
        frames = ev.get("frames", [])
        tel_summaries = ev.get("telemetry_summaries", [])
        uncertainty_notes = state.get("uncertainty_notes", [])
        caveat = uncertainty_notes[0] if uncertainty_notes else None

        recs: list[RecommendedAction] = []
        seen_rules: set[str] = set()

        def _filter_sup(candidates: list[str]) -> list[str]:
            return [cid for cid in dict.fromkeys(candidates) if cid in valid_sup_ids]

        for a in alerts[:4]:
            rule_id = a.get("rule_id", "")
            if rule_id in seen_rules:
                continue
            seen_rules.add(rule_id)
            sup_ids = _filter_sup(
                [a["alert_id"], a["event_id"]] + list(a.get("rule_trace", {}).get("frame_ids", [])[:2])
            )
            if not sup_ids:
                continue
            if rule_id == "RULE_RESTRICTED_ZONE_ENTRY":
                recs.append(
                    RecommendedAction(
                        action="Request human operator visual verification of restricted-zone perimeter frames before dispatching response.",
                        rationale=f"High-severity alert {a['alert_id']} fired on restricted-zone observation {a['event_id']}.",
                        supporting_ids=sup_ids,
                        requires_human_authorization=True,
                        uncertainty_caveat=caveat,
                    )
                )
            elif rule_id == "RULE_LOITERING":
                recs.append(
                    RecommendedAction(
                        action="Review gatehouse/security logs for the stationary dwell window and authorize operator check if unauthorized.",
                        rationale=f"Loitering alert {a['alert_id']} indicates sustained presence past dwell threshold on {a['event_id']}.",
                        supporting_ids=sup_ids,
                        requires_human_authorization=True,
                        uncertainty_caveat=caveat,
                    )
                )
            elif rule_id == "RULE_AFTER_HOURS_ACTIVITY":
                recs.append(
                    RecommendedAction(
                        action="Confirm scheduled night shift or maintenance authorization against frame lighting/time evidence.",
                        rationale=f"After-hours alert {a['alert_id']} detected activity during restricted night hours on {a['event_id']}.",
                        supporting_ids=sup_ids,
                        requires_human_authorization=True,
                        uncertainty_caveat=caveat,
                    )
                )
            elif rule_id == "RULE_REPEAT_ENTRY":
                recs.append(
                    RecommendedAction(
                        action="Cross-check visual plates/descriptors manually across cited patrol frames (do not treat candidate match as verified identity).",
                        rationale=f"Repeat-entry alert {a['alert_id']} linked candidate vehicle visits on {a['event_id']}.",
                        supporting_ids=sup_ids,
                        requires_human_authorization=True,
                        uncertainty_caveat="Candidate historical match only; physical identity is unverified.",
                    )
                )

        if not recs and intent == "telemetry_audit" and tel_summaries:
            miss_fids = [
                fid for ts in tel_summaries for fid in ts.get("missing_telemetry_frame_ids", [])
            ][:4]
            stale_fids = [
                fid for ts in tel_summaries for fid in ts.get("stale_telemetry_frame_ids", [])
            ][:4]
            affected_fids = _filter_sup(miss_fids + stale_fids)
            if affected_fids:
                recs.append(
                    RecommendedAction(
                        action="Flag degraded telemetry frames for operator verification before relying on zone localization.",
                        rationale=f"Telemetry log is missing or stale on frame(s) {affected_fids}; zone assignments may fall back to hints/unassigned.",
                        supporting_ids=affected_fids,
                        requires_human_authorization=True,
                        uncertainty_caveat=caveat or "Missing/stale telemetry reduces positional certainty.",
                    )
                )

        if not recs and entities:
            ent = entities[0]
            sup = _filter_sup([ent["entity_id"]] + list(ent.get("frame_ids", [])[:3]))
            if sup:
                is_person = ent.get("object_label") == "person"
                recs.append(
                    RecommendedAction(
                        action=(
                            "Review observations strictly within this single patrol clip; never link person identity across patrols."
                            if is_person
                            else "Inspect cited patrol frames side-by-side before escalating candidate historical vehicle matches."
                        ),
                        rationale=(
                            f"Entity {ent['entity_id']} ({ent['object_label']}) recorded {ent.get('visit_count', 1)} visit(s) "
                            "with unverified physical identity."
                        ),
                        supporting_ids=sup,
                        requires_human_authorization=True,
                        uncertainty_caveat=ent.get("uncertainty_disclaimer"),
                    )
                )

        if not recs and (events or frames) and not ev.get("checked_scope_empty_alerts"):
            sup = _filter_sup([e["event_id"] for e in events[:2]] + [f["frame_id"] for f in frames[:2]])
            if sup:
                recs.append(
                    RecommendedAction(
                        action="Record human review status ('confirmed', 'false_positive', or 'needs_context') after inspecting Event DNA.",
                        rationale="Stored observations/events exist without triggered alerts; human disposition keeps audit memory accurate.",
                        supporting_ids=sup,
                        requires_human_authorization=True,
                        uncertainty_caveat=caveat,
                    )
                )

        return recs

    def ask(
        self,
        question: str,
        *,
        run_id: Optional[str] = None,
        conversation_history: Optional[list[ConversationTurn]] = None,
    ) -> AnalystResponse:
        """Run the LangGraph analyst workflow for a natural-language security question."""
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string")

        history_dicts = [t.model_dump(mode="json") for t in (conversation_history or [])]
        initial_state: AnalystGraphState = {
            "question": question.strip(),
            "run_id": run_id,
            "conversation_history": history_dicts,
        }
        final_state: AnalystGraphState = self._graph.invoke(initial_state)

        ev = final_state.get("retrieved_evidence", {})
        filters = final_state.get("resolved_filters", {})
        cited_events = final_state.get("valid_event_ids", [])
        cited_frames = final_state.get("valid_frame_ids", [])
        cited_obs = final_state.get("valid_observation_ids", [])
        cited_alerts = final_state.get("valid_alert_ids", [])
        cited_ts = final_state.get("valid_timestamps", [])

        active_zone = filters.get("zone_id")
        if active_zone is None and ev.get("events"):
            active_zone = ev["events"][0].get("zone_id")
        active_obj = filters.get("object_label")
        if active_obj is None and ev.get("events"):
            active_obj = ev["events"][0].get("primary_class")
        active_entities = [e["entity_id"] for e in ev.get("entities", [])]

        new_turn = ConversationTurn(
            question=question.strip(),
            answer=final_state["final_answer"],
            intent=final_state["intent"],
            active_zone_id=active_zone,
            active_object_label=active_obj,
            active_event_ids=cited_events[:5],
            active_alert_ids=cited_alerts[:5],
            active_entity_ids=active_entities[:5],
        )
        updated_history = list(conversation_history or []) + [new_turn]

        recommended_actions = self._build_recommended_actions(final_state)
        tool_calls = final_state.get("tool_calls", [])
        tools_used = [str(tc["tool"]) for tc in tool_calls if tc.get("tool")]

        return AnalystResponse(
            question=question.strip(),
            run_id=run_id,
            intent=final_state["intent"],
            mode_used=final_state.get("mode_used", "deterministic_fallback"),
            answer=final_state["final_answer"],
            has_sufficient_evidence=final_state.get("has_sufficient_evidence", False),
            cited_event_ids=cited_events,
            cited_frame_ids=cited_frames,
            cited_observation_ids=cited_obs,
            cited_alert_ids=cited_alerts,
            cited_timestamps=cited_ts,
            recommended_actions=recommended_actions,
            tool_calls=tool_calls,
            tools_used=tools_used,
            uncertainty_notes=final_state.get("uncertainty_notes", []),
            evidence_gaps=final_state.get("evidence_gaps", []),
            patrol_summary=ev.get("patrol_summary"),
            conversation_history=updated_history,
        )
