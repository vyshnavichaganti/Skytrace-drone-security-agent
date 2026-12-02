"""Read-only database retrieval tools for the SKYTRACE security analyst agent."""

from __future__ import annotations

from typing import Any, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, model_validator

from backend.app.agents.summarizer import HierarchicalSummarizer
from backend.app.memory.repository import EventMemoryRepository
from backend.app.schemas import AlertSeverity, AlertStatus, ReviewStatus


class SearchFramesInput(BaseModel):
    query: Optional[str] = None
    run_id: Optional[str] = None
    object_label: Optional[str] = None
    zone_id: Optional[str] = None
    start_ts_sec: Optional[float] = Field(default=None, ge=0.0)
    end_ts_sec: Optional[float] = Field(default=None, ge=0.0)
    limit: int = Field(default=30, ge=1, le=200)

    @model_validator(mode="after")
    def _validate_window(self) -> SearchFramesInput:
        if (
            self.start_ts_sec is not None
            and self.end_ts_sec is not None
            and self.end_ts_sec < self.start_ts_sec
        ):
            raise ValueError("end_ts_sec must be >= start_ts_sec")
        return self


class QueryEventsInput(BaseModel):
    query: Optional[str] = None
    run_id: Optional[str] = None
    zone_id: Optional[str] = None
    rule_id: Optional[str] = None
    primary_class: Optional[str] = None
    review_status: Optional[ReviewStatus] = None
    start_ts_sec: Optional[float] = Field(default=None, ge=0.0)
    end_ts_sec: Optional[float] = Field(default=None, ge=0.0)
    limit: int = Field(default=30, ge=1, le=200)

    @model_validator(mode="after")
    def _validate_window(self) -> QueryEventsInput:
        if (
            self.start_ts_sec is not None
            and self.end_ts_sec is not None
            and self.end_ts_sec < self.start_ts_sec
        ):
            raise ValueError("end_ts_sec must be >= start_ts_sec")
        return self


class GetEntityHistoryInput(BaseModel):
    object_label: Optional[str] = None
    entity_id: Optional[str] = None
    run_id: Optional[str] = None
    limit: int = Field(default=20, ge=1, le=200)


class GetEventDNAInput(BaseModel):
    event_id: str = Field(min_length=1)


class GetAlertsInput(BaseModel):
    run_id: Optional[str] = None
    event_id: Optional[str] = None
    severity: Optional[AlertSeverity] = None
    rule_id: Optional[str] = None
    status: Optional[AlertStatus] = None
    limit: int = Field(default=30, ge=1, le=200)


class SummarizePatrolInput(BaseModel):
    run_id: str = Field(min_length=1)


class ReadOnlyAnalystToolkit:
    """Collection of strictly read-only evidence retrieval tools over EventMemoryRepository."""

    def __init__(self, repo: EventMemoryRepository) -> None:
        self.repo = repo
        self.summarizer = HierarchicalSummarizer(repo)

    def search_frames(
        self,
        *,
        query: Optional[str] = None,
        run_id: Optional[str] = None,
        object_label: Optional[str] = None,
        zone_id: Optional[str] = None,
        start_ts_sec: Optional[float] = None,
        end_ts_sec: Optional[float] = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        """Search frame-level observations using FTS5 and/or structured patrol/time filters."""
        params = SearchFramesInput(
            query=query,
            run_id=run_id,
            object_label=object_label,
            zone_id=zone_id,
            start_ts_sec=start_ts_sec,
            end_ts_sec=end_ts_sec,
            limit=limit,
        )

        if params.query and params.query.strip():
            obs_list = self.repo.search_observations_fts(
                params.query.strip(),
                run_id=params.run_id,
                object_label=params.object_label,
                zone_id=params.zone_id,
                start_ts_sec=params.start_ts_sec,
                end_ts_sec=params.end_ts_sec,
                limit=params.limit,
            )
        else:
            obs_list = self.repo.list_observations(
                run_id=params.run_id,
                object_label=params.object_label,
                zone_id=params.zone_id,
                start_ts_sec=params.start_ts_sec,
                end_ts_sec=params.end_ts_sec,
                limit=params.limit,
            )

        frame_cache: dict[str, Any] = {}
        event_ids_by_frame = self.repo.get_event_ids_by_frames(
            [obs.frame_id for obs in obs_list]
        )
        results: list[dict[str, Any]] = []
        for obs in obs_list:
            if obs.frame_id not in frame_cache:
                frame_cache[obs.frame_id] = self.repo.get_frame(obs.frame_id)
            frame = frame_cache[obs.frame_id]
            linked_events = event_ids_by_frame.get(obs.frame_id, [])
            results.append(
                {
                    "observation_id": obs.observation_id,
                    "frame_id": obs.frame_id,
                    "run_id": obs.run_id,
                    "timestamp_sec": obs.timestamp_sec,
                    "wall_ts_utc": frame.wall_ts_utc.isoformat() if frame and frame.wall_ts_utc else None,
                    "telemetry_quality": frame.telemetry_quality if frame else "missing",
                    "source_type": obs.source_type,
                    "object_label": obs.object_label,
                    "color": obs.color,
                    "vehicle_make_model": obs.vehicle_make_model,
                    "zone_id": obs.zone_id,
                    "detection_id": obs.detection_id,
                    "event_ids": linked_events,
                    "evidence_reference": {
                        "observation_id": obs.observation_id,
                        "frame_id": obs.frame_id,
                        "detection_id": obs.detection_id,
                        "event_ids": linked_events,
                    },
                    "attributes": obs.attributes,
                    "description": obs.description,
                    "uncertainty_notes": obs.uncertainty_notes,
                }
            )

        frame_ids = list(dict.fromkeys(r["frame_id"] for r in results))
        obs_ids = [r["observation_id"] for r in results]
        return {
            "tool": "search_frames",
            "found": bool(results),
            "count": len(results),
            "frame_ids": frame_ids,
            "observation_ids": obs_ids,
            "results": results,
            "message": "" if results else "No matching frame observations found in stored database.",
        }

    def query_events(
        self,
        *,
        query: Optional[str] = None,
        run_id: Optional[str] = None,
        zone_id: Optional[str] = None,
        rule_id: Optional[str] = None,
        primary_class: Optional[str] = None,
        review_status: Optional[ReviewStatus] = None,
        start_ts_sec: Optional[float] = None,
        end_ts_sec: Optional[float] = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        """Retrieve correlated SecurityEvents using FTS5 and/or zone/time/rule filters."""
        params = QueryEventsInput(
            query=query,
            run_id=run_id,
            zone_id=zone_id,
            rule_id=rule_id,
            primary_class=primary_class,
            review_status=review_status,
            start_ts_sec=start_ts_sec,
            end_ts_sec=end_ts_sec,
            limit=limit,
        )

        if params.query is not None and params.query.strip():
            filtered = self.repo.search_events_fts(
                params.query.strip(),
                run_id=params.run_id,
                zone_id=params.zone_id,
                review_status=params.review_status,
                rule_id=params.rule_id,
                primary_class=params.primary_class,
                start_ts_sec=params.start_ts_sec,
                end_ts_sec=params.end_ts_sec,
                limit=params.limit,
            )
        else:
            filtered = self.repo.list_events(
                run_id=params.run_id,
                zone_id=params.zone_id,
                review_status=params.review_status,
                rule_id=params.rule_id,
                primary_class=params.primary_class,
                start_ts_sec=params.start_ts_sec,
                end_ts_sec=params.end_ts_sec,
                limit=params.limit,
            )

        items: list[dict[str, Any]] = []
        for evt in filtered:
            triggered = [r.rule_id for r in evt.dna.triggered_rules if r.triggered]
            if not triggered and evt.dna.rule_evaluation.triggered:
                triggered = [evt.dna.rule_evaluation.rule_id]
            items.append(
                {
                    "event_id": evt.event_id,
                    "run_id": evt.run_id,
                    "event_type": evt.dna.event_type,
                    "primary_class": evt.primary_class,
                    "zone_id": evt.zone_id,
                    "zone_label": evt.dna.zone.zone_label,
                    "start_ts_sec": evt.start_ts_sec,
                    "end_ts_sec": evt.end_ts_sec,
                    "duration_sec": evt.duration_sec,
                    "source_frame_ids": evt.dna.source_frame_ids,
                    "related_observation_ids": evt.dna.related_observation_ids,
                    "entity_references": evt.dna.entity_references,
                    "candidate_matches": [
                        cm.model_dump(mode="json") for cm in evt.dna.candidate_matches
                    ],
                    "triggered_rule_ids": triggered,
                    "alert_ids": [a.alert_id for a in evt.dna.alert_history],
                    "evidence_quality": evt.evidence_quality,
                    "degradation_flags": evt.degradation_flags,
                    "review_status": evt.review_status,
                    "summary_text": evt.summary_text,
                }
            )

        return {
            "tool": "query_events",
            "found": bool(items),
            "count": len(items),
            "event_ids": [i["event_id"] for i in items],
            "frame_ids": list(dict.fromkeys(fid for i in items for fid in i["source_frame_ids"])),
            "events": items,
            "message": "" if items else "No matching correlated events found in stored database.",
        }

    def get_entity_history(
        self,
        *,
        object_label: Optional[str] = None,
        entity_id: Optional[str] = None,
        run_id: Optional[str] = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Retrieve historical entity profiles, visit counts, and appearance uncertainty."""
        params = GetEntityHistoryInput(
            object_label=object_label,
            entity_id=entity_id,
            run_id=run_id,
            limit=limit,
        )

        entities = []
        if params.entity_id:
            ent = self.repo.get_entity(params.entity_id)
            if ent is not None:
                entities = [ent]
        else:
            entities = self.repo.list_entities(
                object_label=params.object_label,
                limit=params.limit,
            )

        if params.run_id is not None:
            entities = [e for e in entities if params.run_id in e.patrol_ids]

        records: list[dict[str, Any]] = []
        all_frame_ids: list[str] = []
        for ent in entities:
            apps = self.repo.list_entity_appearances(entity_id=ent.entity_id, limit=200)
            is_person = ent.object_label.strip().lower() == "person"
            if is_person and ent.patrol_ids:
                allowed_run = ent.patrol_ids[0]
                apps = [a for a in apps if a.run_id == allowed_run]
            if params.run_id is not None:
                run_apps = [a for a in apps if a.run_id == params.run_id]
            else:
                run_apps = apps
            all_frame_ids.extend(ent.frame_ids)
            records.append(
                {
                    "entity_id": ent.entity_id,
                    "object_label": ent.object_label,
                    "identity_status": ent.identity_status,
                    "is_identity_verified": False,
                    "scope": "single_patrol_only" if is_person else "cross_patrol_vehicle_candidate",
                    "canonical_attributes": ent.canonical_attributes,
                    "first_seen_ts_sec": ent.first_seen_ts_sec,
                    "last_seen_ts_sec": ent.last_seen_ts_sec,
                    "visit_count": ent.visit_count,
                    "patrol_ids": ent.patrol_ids,
                    "frame_ids": ent.frame_ids,
                    "appearances": [
                        {
                            "appearance_id": a.appearance_id,
                            "observation_id": a.observation_id,
                            "run_id": a.run_id,
                            "frame_id": a.frame_id,
                            "timestamp_sec": a.timestamp_sec,
                            "match_kind": a.match_kind,
                            "identity_confidence": a.identity_confidence,
                            "explanation": a.explanation,
                        }
                        for a in run_apps
                    ],
                    "uncertainty_disclaimer": (
                        "Person tracking is strictly restricted to a single patrol; cross-patrol person linking and "
                        "clothing-based persistent identity are disabled, and identity is never verified."
                        if is_person
                        else (
                            "Cross-patrol or non-tracked vehicle appearances are candidate historical matches only; "
                            "physical identity is unverified."
                        )
                    ),
                }
            )

        return {
            "tool": "get_entity_history",
            "found": bool(records),
            "count": len(records),
            "entity_ids": [r["entity_id"] for r in records],
            "frame_ids": list(dict.fromkeys(all_frame_ids)),
            "entities": records,
            "message": "" if records else "No matching entity history found in stored database.",
        }

    def get_event_dna(self, *, event_id: str) -> dict[str, Any]:
        """Retrieve complete Event DNA provenance bundle and linked observations for an event."""
        params = GetEventDNAInput(event_id=event_id)
        event = self.repo.get_event(params.event_id)
        if event is None:
            return {
                "tool": "get_event_dna",
                "found": False,
                "event_id": params.event_id,
                "dna": None,
                "observations": [],
                "message": f"Event '{params.event_id}' not found in stored database.",
            }

        observations = [
            obs.model_dump(mode="json")
            for oid in event.dna.related_observation_ids
            if (obs := self.repo.get_observation(oid)) is not None
        ]
        return {
            "tool": "get_event_dna",
            "found": True,
            "event_id": event.event_id,
            "frame_ids": event.dna.source_frame_ids,
            "observation_ids": event.dna.related_observation_ids,
            "dna": event.dna.model_dump(mode="json"),
            "observations": observations,
            "message": "",
        }

    def get_alerts(
        self,
        *,
        run_id: Optional[str] = None,
        event_id: Optional[str] = None,
        severity: Optional[AlertSeverity] = None,
        rule_id: Optional[str] = None,
        status: Optional[AlertStatus] = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        """Retrieve deterministic security alerts with rule traces and source frame references."""
        params = GetAlertsInput(
            run_id=run_id,
            event_id=event_id,
            severity=severity,
            rule_id=rule_id,
            status=status,
            limit=limit,
        )
        alerts = self.repo.list_alerts(
            run_id=params.run_id,
            event_id=params.event_id,
            severity=params.severity,
            status=params.status,
            rule_id=params.rule_id,
            limit=params.limit,
        )
        items = [a.model_dump(mode="json") for a in alerts]
        frame_ids = list(
            dict.fromkeys(
                fid
                for a in alerts
                for fid in a.rule_trace.get("frame_ids", [])
            )
        )
        return {
            "tool": "get_alerts",
            "found": bool(items),
            "count": len(items),
            "alert_ids": [a.alert_id for a in alerts],
            "event_ids": list(dict.fromkeys(a.event_id for a in alerts)),
            "frame_ids": frame_ids,
            "alerts": items,
            "message": "" if items else "No matching security alerts found in stored database.",
        }

    def summarize_patrol(self, *, run_id: str) -> dict[str, Any]:
        """Generate a derived hierarchical patrol summary preserving source event and frame IDs."""
        params = SummarizePatrolInput(run_id=run_id)
        summary = self.summarizer.summarize_patrol(params.run_id)
        if summary is None:
            return {
                "tool": "summarize_patrol",
                "found": False,
                "run_id": params.run_id,
                "summary": None,
                "message": f"Patrol run '{params.run_id}' not found in stored database.",
            }
        return {
            "tool": "summarize_patrol",
            "found": True,
            "run_id": params.run_id,
            "event_ids": summary.source_event_ids,
            "frame_ids": summary.source_frame_ids,
            "alert_ids": summary.alert_ids,
            "summary": summary.model_dump(mode="json"),
            "message": "",
        }

    def as_langchain_tools(self) -> list[StructuredTool]:
        """Expose all 6 read-only tools as LangChain StructuredTools."""
        return [
            StructuredTool.from_function(
                func=self.search_frames,
                name="search_frames",
                description="Search stored frame-level observations by keyword, patrol run_id, object_label, zone_id, or timestamp window.",
                args_schema=SearchFramesInput,
            ),
            StructuredTool.from_function(
                func=self.query_events,
                name="query_events",
                description="Query correlated security events by keyword, run_id, zone_id, rule_id, review_status, or timestamp window.",
                args_schema=QueryEventsInput,
            ),
            StructuredTool.from_function(
                func=self.get_entity_history,
                name="get_entity_history",
                description="Inspect historical entity appearances, visit counts, timestamps, and candidate-match uncertainty.",
                args_schema=GetEntityHistoryInput,
            ),
            StructuredTool.from_function(
                func=self.get_event_dna,
                name="get_event_dna",
                description="Retrieve full Event DNA provenance and linked observations for a specific event_id.",
                args_schema=GetEventDNAInput,
            ),
            StructuredTool.from_function(
                func=self.get_alerts,
                name="get_alerts",
                description="List deterministic security alerts with rule_trace explanations and source frame IDs.",
                args_schema=GetAlertsInput,
            ),
            StructuredTool.from_function(
                func=self.summarize_patrol,
                name="summarize_patrol",
                description="Generate a hierarchical frame/minute/hour/event/patrol summary for a patrol run_id.",
                args_schema=SummarizePatrolInput,
            ),
        ]
