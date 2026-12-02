export type VideoOrigin = "observed_video" | "synthetic_scenario" | "synthetic_replay";
export type TelemetryOrigin = "simulated_telemetry" | "ingested_log" | "none";
export type TelemetryQuality = "matched" | "interpolated" | "stale" | "missing";
export type EvidenceQuality = "high" | "medium" | "low" | "degraded";
export type ReviewStatus =
  | "unreviewed"
  | "confirmed"
  | "false_positive"
  | "escalated"
  | "needs_context";
export type AlertSeverity = "low" | "medium" | "high" | "critical";
export type AlertStatus = "active" | "suppressed" | "acknowledged" | "resolved";
export type AlertIncidentStatus =
  | "ACTIVE"
  | "ACKNOWLEDGED"
  | "INVESTIGATING"
  | "RESOLVED";
export type AnalystMode = "gemini_llm" | "deterministic_fallback";

export interface HealthResponse {
  status: "ok" | "degraded";
  database_ok: boolean;
  fts5_ok: boolean;
  llm_configured: boolean;
  analyst_mode: AnalystMode;
  available_scenarios_count: number;
}

export interface ScenarioInfo {
  scenario_name: string;
  scenario_id: string;
  title: string;
  category: string;
  description: string;
  frame_count: number;
  group?: "canonical" | "evaluation";
}

export interface TelemetrySample {
  sample_id: number | null;
  run_id: string;
  timestamp_sec: number;
  lat: number | null;
  lon: number | null;
  local_x_m: number | null;
  local_y_m: number | null;
  alt_m: number | null;
  heading_deg: number | null;
  speed_mps: number | null;
  battery_pct: number | null;
  camera_zone_hint: string | null;
  data_origin: TelemetryOrigin;
}

export interface PatrolRun {
  run_id: string;
  video_path: string;
  video_origin: VideoOrigin;
  telemetry_origin: TelemetryOrigin;
  fps_source: number;
  fps_analyzed: number;
  started_at: string;
  completed_at: string | null;
  status: "pending" | "running" | "completed" | "failed";
  pipeline_metrics: Record<string, unknown>;
}

export interface Alert {
  alert_id: string;
  event_id: string;
  run_id: string;
  rule_id: string;
  severity: AlertSeverity;
  status: AlertStatus;
  suppressed_count: number;
  cooldown_until_ts: number | null;
  rule_trace: Record<string, unknown>;
  created_at: string;
}

export interface AlertIncidentHistoryEntry {
  previous_status: AlertIncidentStatus;
  new_status: AlertIncidentStatus;
  note: string;
  changed_at: string;
}

export interface AlertIncidentWorkflow {
  alert_id: string;
  status: AlertIncidentStatus;
  active_at: string;
  acknowledged_at: string | null;
  investigating_at: string | null;
  resolved_at: string | null;
  investigation_note: string;
  updated_at: string;
  history: AlertIncidentHistoryEntry[];
}

export interface RecommendedAction {
  action: string;
  rationale: string;
  supporting_ids: string[];
  requires_human_authorization: true;
  uncertainty_caveat?: string | null;
}

export interface AlertIncidentTime {
  start_utc: string | null;
  end_utc: string | null;
  zone_id: string;
  zone_label: string;
  primary_class: string;
}

export interface PatrolSummaryBrief {
  frames_count: number;
  events_count: number;
  alerts_count: number;
  high_alerts: number;
  medium_alerts: number;
  first_wall_ts_utc: string | null;
}

export interface DashboardSummary {
  total_patrols: number;
  total_frames: number;
  total_observations: number;
  total_events: number;
  total_alerts: number;
  total_suppressed_alerts: number;
  severity_breakdown: Record<string, number>;
  recent_alerts: Alert[];
  recent_patrols: PatrolRun[];
  available_scenarios: ScenarioInfo[];
  patrol_latest_telemetry?: Record<string, TelemetrySample>;
  patrol_latest_telemetry_quality?: Record<string, TelemetryQuality>;
  alert_incident_times?: Record<string, AlertIncidentTime>;
  patrol_summaries_brief?: Record<string, PatrolSummaryBrief>;
}

export interface Frame {
  frame_id: string;
  run_id: string;
  frame_index: number;
  timestamp_sec: number;
  wall_ts_utc: string | null;
  telemetry_sample_id: number | null;
  telemetry_quality: TelemetryQuality;
  keyframe_path: string | null;
  width: number | null;
  height: number | null;
}

export interface PatrolFrameItem {
  frame: Frame;
  observation_count: number;
  descriptions: string[];
  zone_ids: string[];
  object_labels: string[];
  frame_image_url: string | null;
  telemetry?: TelemetrySample | null;
  event_ids: string[];
  alert_ids: string[];
}

export interface PatrolTrackSummary {
  run_id: string;
  tracker_id: number;
  identity_scope: "intra_clip_tracker";
  class_name: string;
  first_ts_sec: number;
  last_ts_sec: number;
  first_frame_id: string | null;
  last_frame_id: string | null;
  appearance_count: number;
  gap_count: number;
  continuity_score: number;
}

export interface PatrolDetailResponse {
  run: PatrolRun;
  frames_count: number;
  observations_count: number;
  events_count: number;
  alerts_count: number;
  suppressed_alerts_count: number;
  severity_breakdown: Record<string, number>;
  one_sentence_summary: string;
  tracks: PatrolTrackSummary[];
}

export interface NormalizedBBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface UnifiedObservation {
  observation_id: string;
  run_id: string;
  frame_id: string;
  timestamp_sec: number;
  source_type: "visual" | "text";
  object_label: string;
  attributes: Record<string, unknown>;
  color: string | null;
  vehicle_make_model: string | null;
  bbox: NormalizedBBox | null;
  confidence: number | null;
  confidence_tier: string | null;
  tracker_id: number | null;
  detection_id: string | null;
  description: string;
  zone_id: string | null;
  uncertainty_notes: string[];
  created_at: string;
}

export interface HistoricalCandidateMatch {
  candidate_entity_id: string;
  match_kind: string;
  identity_confidence: number;
  matched_attributes: string[];
  explanation: string;
  is_identity_verified: false;
  disclaimer: string;
}

export interface EventReview {
  review_id: string;
  event_id: string;
  previous_status: ReviewStatus;
  new_status: ReviewStatus;
  reviewer: string;
  notes: string;
  created_at: string;
}

export interface RuleEvaluation {
  triggered: boolean;
  rule_id: string;
  rule_version: string;
  thresholds: Record<string, unknown>;
  observed: Record<string, unknown>;
  reason: string;
}

export interface EventDNA {
  event_id: string;
  run_id: string;
  event_type: string;
  data_origin: {
    video_source: VideoOrigin;
    telemetry_source: TelemetryOrigin;
  };
  temporal: {
    start_ts_sec: number;
    end_ts_sec: number;
    duration_sec: number;
    start_utc: string | null;
    end_utc: string | null;
  };
  source_frame_ids: string[];
  related_observation_ids: string[];
  detections: {
    primary_class: string;
    observation_count: number;
    high_conf_count: number;
    low_conf_count: number;
    mean_confidence: number | null;
    max_confidence: number | null;
    model: string;
  };
  tracking: {
    identity_scope: "intra_clip_tracker";
    tracker_id: number | null;
    track_continuity_score: number;
    track_gaps: number;
  };
  entity_references: string[];
  candidate_matches: HistoricalCandidateMatch[];
  telemetry: {
    telemetry_quality: TelemetryQuality;
    sample_ids: number[];
    mean_altitude_m: number | null;
    lat: number | null;
    lon: number | null;
    heading_deg: number | null;
    drone_speed_mps: number | null;
    battery_pct?: number | null;
  };
  zone: {
    zone_id: string;
    zone_label: string;
    restriction_level: string;
    coordinate_frame: string;
  };
  vlm_context: {
    status: string;
    provider: string;
    scene_summary: string;
    observed_activity: string;
    salient_attributes: string[];
    attribute_certainty: string;
  };
  rule_evaluation: RuleEvaluation;
  triggered_rules: RuleEvaluation[];
  confidence_and_quality: {
    overall_confidence: number;
    evidence_quality: EvidenceQuality;
    degradation_flags: string[];
  };
  alert_history: Array<{
    alert_id: string;
    severity: AlertSeverity;
    status: AlertStatus;
    suppressed_duplicates: number;
    created_at: string;
  }>;
  review_status: {
    current_status: ReviewStatus;
    history: EventReview[];
  };
}

export interface SecurityEvent {
  event_id: string;
  run_id: string;
  tracker_id: number | null;
  primary_class: string;
  zone_id: string;
  start_ts_sec: number;
  end_ts_sec: number;
  duration_sec: number;
  confidence: number;
  evidence_quality: EvidenceQuality;
  degradation_flags: string[];
  review_status: ReviewStatus;
  summary_text: string;
  created_at: string;
  dna: EventDNA;
}

export interface EntityProfile {
  entity_id: string;
  object_label: string;
  identity_status: string;
  canonical_attributes: Record<string, unknown>;
  first_seen_ts_sec: number;
  last_seen_ts_sec: number;
  visit_count: number;
  patrol_ids: string[];
  frame_ids: string[];
  updated_at: string;
}

export interface EntityAppearance {
  appearance_id: string;
  entity_id: string;
  observation_id: string;
  run_id: string;
  frame_id: string;
  timestamp_sec: number;
  match_kind: string;
  identity_confidence: number;
  explanation: string;
}

export interface EventDetailResponse {
  event: SecurityEvent;
  observations: UnifiedObservation[];
  alerts: Alert[];
  alert_incident_workflows: Record<string, AlertIncidentWorkflow>;
  entities: EntityProfile[];
  recommended_actions?: RecommendedAction[];
}

export interface EntityHistoryResponse {
  entity: EntityProfile;
  appearances: EntityAppearance[];
  observations: UnifiedObservation[];
  is_identity_verified: false;
  uncertainty_disclaimer: string;
}

export interface ConversationTurn {
  question: string;
  answer: string;
  intent: string;
  active_zone_id: string | null;
  active_object_label: string | null;
  active_event_ids: string[];
  active_entity_ids: string[];
}

export interface AnalystResponse {
  question: string;
  run_id: string | null;
  intent: string;
  mode_used: AnalystMode;
  answer: string;
  has_sufficient_evidence: boolean;
  cited_event_ids: string[];
  cited_frame_ids: string[];
  cited_observation_ids: string[];
  cited_alert_ids: string[];
  cited_timestamps: number[];
  recommended_actions?: RecommendedAction[];
  tool_calls: Array<{
    tool: string;
    args: Record<string, unknown>;
    found: boolean;
    count: number;
  }>;
  uncertainty_notes: string[];
  evidence_gaps: string[];
  patrol_summary: Record<string, unknown> | null;
  conversation_history: ConversationTurn[];
}

export interface ScenarioRunResponse {
  scenario_name: string;
  run: PatrolRun;
  frames_count: number;
  observations_count: number;
  events_count: number;
  alerts_created_count: number;
  suppressed_alerts_count: number;
  events: SecurityEvent[];
  alerts: Alert[];
  executed_at: string;
}
