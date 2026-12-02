"""Historical entity intelligence and uncertain candidate matching."""

from __future__ import annotations

import math
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from backend.app.memory.repository import EventMemoryRepository
from backend.app.schemas import (
    EntityAppearance,
    EntityMatchKind,
    EntityProfile,
    HistoricalCandidateMatch,
    PatrolRun,
    UnifiedObservation,
    utc_now,
)

_DEPARTURE_ACTIVITIES = frozenset({"leaving", "leaves", "exiting", "exits"})
VEHICLE_ENTITY_CLASSES = frozenset({"car", "truck", "motorcycle", "bus", "van", "vehicle"})
_PERSON_ROLE_RE = re.compile(r"\b(guard|worker|intruder|suspect|visitor|resident)\b", re.IGNORECASE)
_DISTINCT_PERSON_CUE_RE = re.compile(
    r"\b(?:another|second|other|different|new)\s+(?:person|pedestrian|man|woman|individual|guard|worker|visitor|intruder)\b",
    re.IGNORECASE,
)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


class EntityResolutionResult(BaseModel):
    """Result of resolving an observation against historical entity memory."""

    observation: UnifiedObservation
    entity: EntityProfile
    appearance: EntityAppearance
    candidate_matches: list[HistoricalCandidateMatch] = Field(default_factory=list)
    uncertainty_statement: str


class EntityTracker:
    """Tracks historical appearances and ranks uncertain candidate matches across patrols."""

    def __init__(
        self,
        repo: EventMemoryRepository,
        *,
        min_candidate_score: float = 0.50,
        visit_gap_sec: float = 30.0,
        allow_cross_run_matching: bool = True,
        require_departure_for_intra_run_reentry: bool = True,
        isolate_same_scenario_replays: bool = True,
        enable_correlation: bool = True,
        cross_run_eligible_classes: Optional[frozenset[str] | set[str] | tuple[str, ...]] = None,
    ) -> None:
        if not (0.0 < min_candidate_score < 1.0):
            raise ValueError("min_candidate_score must be in (0.0, 1.0)")
        if visit_gap_sec < 0.0:
            raise ValueError("visit_gap_sec must be >= 0.0")

        self.repo = repo
        self.min_candidate_score = min_candidate_score
        self.visit_gap_sec = visit_gap_sec
        self.allow_cross_run_matching = allow_cross_run_matching
        self.require_departure_for_intra_run_reentry = require_departure_for_intra_run_reentry
        self.isolate_same_scenario_replays = isolate_same_scenario_replays
        self.enable_correlation = enable_correlation
        self.cross_run_eligible_classes = (
            frozenset(c.strip().lower() for c in cross_run_eligible_classes)
            if cross_run_eligible_classes is not None
            else VEHICLE_ENTITY_CLASSES
        )
        self._track_to_entity: dict[tuple[str, int], str] = {}
        self._departed_in_run: dict[tuple[str, str], bool] = {}
        self._intra_patrol_person_cues: dict[tuple[str, str], dict[str, str]] = {}
        self._run_cache: dict[str, Optional[PatrolRun]] = {}
        self._seq_counter = len(self.repo.list_entities(limit=10000))

    def _get_run(self, run_id: str) -> Optional[PatrolRun]:
        if run_id not in self._run_cache:
            self._run_cache[run_id] = self.repo.get_patrol_run(run_id)
        return self._run_cache[run_id]

    def _is_same_scenario_replay_entity(
        self,
        obs: UnifiedObservation,
        entity: EntityProfile,
    ) -> bool:
        """Prevent replays of the same synthetic scenario from counting as repeat visits."""
        if not self.isolate_same_scenario_replays:
            return False
        cur_run = self._get_run(obs.run_id)
        synthetic_origins = {"synthetic_scenario", "synthetic_replay"}
        if cur_run is None or cur_run.video_origin not in synthetic_origins:
            return False
        cur_scenario_id = cur_run.pipeline_metrics.get("scenario_id")
        for pid in entity.patrol_ids:
            if pid == obs.run_id:
                continue
            prior_run = self._get_run(pid)
            if (
                prior_run is not None
                and prior_run.video_origin in synthetic_origins
            ):
                if prior_run.video_path == cur_run.video_path:
                    return True
                prior_scenario_id = prior_run.pipeline_metrics.get("scenario_id")
                if cur_scenario_id and prior_scenario_id == cur_scenario_id:
                    return True
        return False

    def _next_entity_id(self, label: str) -> str:
        self._seq_counter += 1
        clean = label.strip().lower().replace(" ", "_")
        return f"ent_{clean}_{self._seq_counter:04d}"

    def _extract_canonical_attributes(self, obs: UnifiedObservation) -> dict[str, Any]:
        attrs: dict[str, Any] = {}
        if obs.color:
            attrs["color"] = obs.color
        if obs.vehicle_make_model:
            attrs["vehicle_make_model"] = obs.vehicle_make_model
        # Clothing similarity must never establish persistent person identity
        if obs.object_label.strip().lower() != "person":
            val = obs.attributes.get("vehicle_type")
            if val:
                attrs["vehicle_type"] = val
        if obs.zone_id:
            attrs["last_zone_id"] = obs.zone_id
        if obs.descriptor:
            attrs["descriptor"] = obs.descriptor
        return attrs

    def _extract_person_cues(self, obs: UnifiedObservation) -> dict[str, str]:
        cues: dict[str, str] = {}
        cloth = obs.attributes.get("clothing")
        if cloth:
            cues["clothing"] = str(cloth).strip().lower()
        role_match = _PERSON_ROLE_RE.search(obs.description or "")
        if role_match:
            cues["role"] = role_match.group(1).lower()
        return cues

    def _record_person_cues(self, entity_id: str, obs: UnifiedObservation) -> None:
        if obs.object_label.strip().lower() != "person":
            return
        cues = self._extract_person_cues(obs)
        if not cues:
            return
        bucket = self._intra_patrol_person_cues.setdefault((entity_id, obs.run_id), {})
        for k, v in cues.items():
            bucket.setdefault(k, v)

    def _score_candidate(
        self,
        obs: UnifiedObservation,
        entity: EntityProfile,
    ) -> tuple[float, list[str], str]:
        if obs.object_label == "unknown" or entity.object_label != obs.object_label:
            return 0.0, [], "Object label incompatible."

        label_norm = obs.object_label.strip().lower()
        ent_attrs = entity.canonical_attributes
        obs_color = obs.color
        ent_color = ent_attrs.get("color")
        if obs_color and ent_color and obs_color != ent_color:
            return 0.0, [], f"Conflicting color ({obs_color} vs {ent_color})."

        if label_norm == "person":
            # Persons may only be associated within the same patrol for temporal activity analysis
            if obs.run_id not in entity.patrol_ids:
                return 0.0, [], "Cross-patrol person matching is disabled."
            if obs.frame_id in entity.frame_ids:
                return 0.0, [], "Separate person in the same frame cannot share identity."
            if obs.description and _DISTINCT_PERSON_CUE_RE.search(obs.description):
                return 0.0, [], "Description indicates a distinct person."

            prior_cues = self._intra_patrol_person_cues.get((entity.entity_id, obs.run_id), {})
            cur_cues = self._extract_person_cues(obs)
            if prior_cues.get("clothing") and cur_cues.get("clothing") and prior_cues["clothing"] != cur_cues["clothing"]:
                return 0.0, [], "Conflicting clothing attributes indicate distinct individuals."
            if prior_cues.get("role") and cur_cues.get("role") and prior_cues["role"] != cur_cues["role"]:
                return 0.0, [], "Conflicting role descriptions indicate distinct individuals."

            if not obs.zone_id or ent_attrs.get("last_zone_id") != obs.zone_id:
                return 0.0, [], "Same-patrol person continuity requires matching zone context."
            if abs(obs.timestamp_sec - entity.last_seen_ts_sec) > 180.0:
                return 0.0, [], "Temporal gap exceeds intra-patrol continuity window."

            # Clothing similarity is never added as an identity match score
            score = round(min(0.90, 0.25 + 0.10 + 0.15), 4)
            matched = [
                "object_label=person",
                f"zone_id={obs.zone_id}",
                "intra_patrol_temporal_continuity",
            ]
            explanation = (
                f"Same-patrol temporal continuity ({', '.join(matched)}) with score {score:.2f}; "
                "scoped strictly to this patrol without persistent identity claims."
            )
            return score, matched, explanation

        obs_mm = obs.vehicle_make_model
        ent_mm = ent_attrs.get("vehicle_make_model")
        if obs_mm and ent_mm and obs_mm.lower() != str(ent_mm).lower():
            return 0.0, [], f"Conflicting make/model ({obs_mm} vs {ent_mm})."

        obs_vt = obs.attributes.get("vehicle_type")
        ent_vt = ent_attrs.get("vehicle_type")
        if obs_vt and ent_vt and str(obs_vt).lower() != str(ent_vt).lower():
            return 0.0, [], f"Conflicting vehicle_type ({obs_vt} vs {ent_vt})."

        score = 0.25
        matched = [f"object_label={obs.object_label}"]

        if obs_color and ent_color and obs_color == ent_color:
            score += 0.30
            matched.append(f"color={obs_color}")

        if obs_mm and ent_mm and obs_mm.lower() == str(ent_mm).lower():
            score += 0.25
            matched.append(f"vehicle_make_model={obs_mm}")

        if obs_vt and ent_vt and str(obs_vt).lower() == str(ent_vt).lower():
            score += 0.15
            matched.append(f"vehicle_type={obs_vt}")

        ent_desc = ent_attrs.get("descriptor")
        if obs.descriptor and isinstance(ent_desc, list):
            sim = _cosine_similarity(obs.descriptor, [float(v) for v in ent_desc])
            if sim >= 0.70:
                score += 0.25 * sim
                matched.append(f"visual_descriptor_sim={sim:.2f}")

        if obs.zone_id and ent_attrs.get("last_zone_id") == obs.zone_id:
            score += 0.10
            matched.append(f"zone_id={obs.zone_id}")

        # Candidate attribute matching is strictly capped below 1.0 (never physical identity proof)
        capped = round(min(0.90, score), 4)
        explanation = (
            f"Candidate historical match ({', '.join(matched)}) with score {capped:.2f}; "
            "attribute similarity does not prove physical identity."
        )
        return capped, matched, explanation

    def find_historical_candidates(
        self,
        obs: UnifiedObservation,
        *,
        limit: int = 5,
    ) -> list[HistoricalCandidateMatch]:
        """Search stored entities for explainable candidate historical matches."""
        if obs.object_label == "unknown":
            return []

        label_norm = obs.object_label.strip().lower()
        # A visual person with a fresh tracker_id must stay track-scoped rather than merging with other people
        if label_norm == "person" and obs.source_type == "visual" and obs.tracker_id is not None:
            return []

        existing_entities = self.repo.list_entities(object_label=obs.object_label, limit=500)
        candidates: list[HistoricalCandidateMatch] = []

        for entity in existing_entities:
            if obs.frame_id in entity.frame_ids:
                continue
            if obs.run_id not in entity.patrol_ids:
                if not self.allow_cross_run_matching:
                    continue
                if label_norm not in self.cross_run_eligible_classes:
                    continue
            elif label_norm == "person" and entity.identity_status == "confirmed_track_identity":
                continue
            if self._is_same_scenario_replay_entity(obs, entity):
                continue
            score, matched, explanation = self._score_candidate(obs, entity)
            if round(score, 4) >= round(self.min_candidate_score, 4):
                candidates.append(
                    HistoricalCandidateMatch(
                        candidate_entity_id=entity.entity_id,
                        match_kind="candidate_historical_match",
                        identity_confidence=score,
                        matched_attributes=matched,
                        explanation=explanation,
                    )
                )

        candidates.sort(key=lambda c: c.identity_confidence, reverse=True)
        return candidates[:limit]

    def process_observation(self, obs: UnifiedObservation) -> EntityResolutionResult:
        """Resolve one observation against historical memory and persist entity/appearance links."""
        # 1. Intra-clip continuous tracker identity (scoped strictly to same run_id + tracker_id)
        if obs.source_type == "visual" and obs.tracker_id is not None:
            track_key = (obs.run_id, obs.tracker_id)
            mapped_entity_id = self._track_to_entity.get(track_key)
            if mapped_entity_id is not None:
                existing = self.repo.get_entity(mapped_entity_id)
                if existing is not None:
                    frame_ids = list(dict.fromkeys([*existing.frame_ids, obs.frame_id]))
                    patrol_ids = list(dict.fromkeys([*existing.patrol_ids, obs.run_id]))
                    merged_attrs = dict(existing.canonical_attributes)
                    for k, v in self._extract_canonical_attributes(obs).items():
                        merged_attrs.setdefault(k, v)
                    if obs.zone_id:
                        merged_attrs["last_zone_id"] = obs.zone_id

                    updated_entity = self.repo.upsert_entity(
                        existing.model_copy(
                            update={
                                "identity_status": "confirmed_track_identity",
                                "canonical_attributes": merged_attrs,
                                "first_seen_ts_sec": min(existing.first_seen_ts_sec, obs.timestamp_sec),
                                "last_seen_ts_sec": max(existing.last_seen_ts_sec, obs.timestamp_sec),
                                "patrol_ids": patrol_ids,
                                "frame_ids": frame_ids,
                                "updated_at": utc_now(),
                            }
                        )
                    )
                    track_conf = round(min(0.99, obs.confidence if obs.confidence is not None else 0.90), 4)
                    explanation = (
                        f"Confirmed track identity via continuous intra-clip tracker_id={obs.tracker_id} "
                        f"within patrol '{obs.run_id}' (scoped to this clip only)."
                    )
                    appearance = self.repo.add_entity_appearance(
                        EntityAppearance(
                            appearance_id=f"app_{obs.observation_id}",
                            entity_id=updated_entity.entity_id,
                            observation_id=obs.observation_id,
                            run_id=obs.run_id,
                            frame_id=obs.frame_id,
                            timestamp_sec=obs.timestamp_sec,
                            match_kind="confirmed_track_identity",
                            identity_confidence=track_conf,
                            explanation=explanation,
                        )
                    )
                    return EntityResolutionResult(
                        observation=obs,
                        entity=updated_entity,
                        appearance=appearance,
                        candidate_matches=[],
                        uncertainty_statement=(
                            "Tracker identity is confirmed only within this continuous patrol clip."
                        ),
                    )

        # 2. Candidate historical matching across frames/patrols (never verified physical identity)
        candidates = self.find_historical_candidates(obs) if self.enable_correlation else []
        if candidates:
            best = candidates[0]
            target = self.repo.get_entity(best.candidate_entity_id)
            if target is not None:
                obs_activity = str(obs.attributes.get("activity", "")).strip().lower()
                departed_runs = set(target.canonical_attributes.get("departed_runs", []))
                if obs.run_id not in target.patrol_ids:
                    is_new_visit = True
                elif self.require_departure_for_intra_run_reentry:
                    has_departed = (obs.run_id in departed_runs) or self._departed_in_run.get(
                        (target.entity_id, obs.run_id), False
                    )
                    is_new_visit = bool(
                        has_departed
                        and obs_activity not in _DEPARTURE_ACTIVITIES
                        and abs(obs.timestamp_sec - target.last_seen_ts_sec) >= self.visit_gap_sec
                    )
                else:
                    is_new_visit = abs(obs.timestamp_sec - target.last_seen_ts_sec) > self.visit_gap_sec

                if obs_activity in _DEPARTURE_ACTIVITIES:
                    departed_runs.add(obs.run_id)
                    self._departed_in_run[(target.entity_id, obs.run_id)] = True
                elif is_new_visit and obs.run_id in target.patrol_ids:
                    departed_runs.discard(obs.run_id)
                    self._departed_in_run[(target.entity_id, obs.run_id)] = False

                new_visit_count = target.visit_count + (1 if is_new_visit else 0)
                patrol_ids = list(dict.fromkeys([*target.patrol_ids, obs.run_id]))
                frame_ids = list(dict.fromkeys([*target.frame_ids, obs.frame_id]))
                merged_attrs = dict(target.canonical_attributes)
                for k, v in self._extract_canonical_attributes(obs).items():
                    merged_attrs.setdefault(k, v)
                if departed_runs:
                    merged_attrs["departed_runs"] = sorted(departed_runs)
                else:
                    merged_attrs.pop("departed_runs", None)
                if obs.zone_id:
                    merged_attrs["last_zone_id"] = obs.zone_id

                # Never escalate a cross-frame/cross-patrol match to confirmed identity
                next_status: EntityMatchKind = "candidate_historical_match"
                updated_entity = self.repo.upsert_entity(
                    target.model_copy(
                        update={
                            "identity_status": next_status,
                            "canonical_attributes": merged_attrs,
                            "first_seen_ts_sec": min(target.first_seen_ts_sec, obs.timestamp_sec),
                            "last_seen_ts_sec": max(target.last_seen_ts_sec, obs.timestamp_sec),
                            "visit_count": new_visit_count,
                            "patrol_ids": patrol_ids,
                            "frame_ids": frame_ids,
                            "updated_at": utc_now(),
                        }
                    )
                )
                if obs.source_type == "visual" and obs.tracker_id is not None:
                    self._track_to_entity[(obs.run_id, obs.tracker_id)] = updated_entity.entity_id
                self._record_person_cues(updated_entity.entity_id, obs)

                appearance = self.repo.add_entity_appearance(
                    EntityAppearance(
                        appearance_id=f"app_{obs.observation_id}",
                        entity_id=updated_entity.entity_id,
                        observation_id=obs.observation_id,
                        run_id=obs.run_id,
                        frame_id=obs.frame_id,
                        timestamp_sec=obs.timestamp_sec,
                        match_kind="candidate_historical_match",
                        identity_confidence=best.identity_confidence,
                        explanation=best.explanation,
                    )
                )
                return EntityResolutionResult(
                    observation=obs,
                    entity=updated_entity,
                    appearance=appearance,
                    candidate_matches=candidates,
                    uncertainty_statement=best.disclaimer,
                )

        # 3. No sufficient match -> register new unverified entity
        new_id = self._next_entity_id(obs.object_label)
        is_tracked_visual = obs.source_type == "visual" and obs.tracker_id is not None
        initial_status: EntityMatchKind = (
            "confirmed_track_identity" if is_tracked_visual else "unverified_entity"
        )
        new_attrs = self._extract_canonical_attributes(obs)
        obs_activity = str(obs.attributes.get("activity", "")).strip().lower()
        if obs_activity in _DEPARTURE_ACTIVITIES:
            new_attrs["departed_runs"] = [obs.run_id]
            self._departed_in_run[(new_id, obs.run_id)] = True
        new_entity = self.repo.upsert_entity(
            EntityProfile(
                entity_id=new_id,
                object_label=obs.object_label,
                identity_status=initial_status,
                canonical_attributes=new_attrs,
                first_seen_ts_sec=obs.timestamp_sec,
                last_seen_ts_sec=obs.timestamp_sec,
                visit_count=1,
                patrol_ids=[obs.run_id],
                frame_ids=[obs.frame_id],
            )
        )
        if is_tracked_visual and obs.tracker_id is not None:
            self._track_to_entity[(obs.run_id, obs.tracker_id)] = new_entity.entity_id
        self._record_person_cues(new_entity.entity_id, obs)

        initial_conf = (
            round(min(0.99, obs.confidence if obs.confidence is not None else 0.85), 4)
            if is_tracked_visual
            else 0.0
        )
        explanation = (
            f"Initial observation for intra-clip tracker_id={obs.tracker_id} in '{obs.run_id}'."
            if is_tracked_visual
            else "Registered as unverified entity; no prior matching entity exceeded similarity threshold."
        )
        appearance = self.repo.add_entity_appearance(
            EntityAppearance(
                appearance_id=f"app_{obs.observation_id}",
                entity_id=new_entity.entity_id,
                observation_id=obs.observation_id,
                run_id=obs.run_id,
                frame_id=obs.frame_id,
                timestamp_sec=obs.timestamp_sec,
                match_kind=initial_status,
                identity_confidence=initial_conf,
                explanation=explanation,
            )
        )
        return EntityResolutionResult(
            observation=obs,
            entity=new_entity,
            appearance=appearance,
            candidate_matches=[],
            uncertainty_statement=(
                "New unverified entity registered; physical identity outside continuous tracking is unverified."
            ),
        )

    def process_observations(
        self,
        observations: list[UnifiedObservation],
    ) -> list[EntityResolutionResult]:
        """Process a sequence of observations in chronological order."""
        ordered = sorted(observations, key=lambda o: (o.run_id, o.timestamp_sec, o.observation_id))
        return [self.process_observation(obs) for obs in ordered]
