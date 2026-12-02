import type {
  Alert,
  AlertIncidentStatus,
  AlertIncidentWorkflow,
  AnalystResponse,
  ConversationTurn,
  DashboardSummary,
  EntityHistoryResponse,
  EventDetailResponse,
  EventDNA,
  EventReview,
  HealthResponse,
  PatrolDetailResponse,
  PatrolFrameItem,
  PatrolRun,
  ReviewStatus,
  ScenarioInfo,
  ScenarioRunResponse,
  SecurityEvent,
  UnifiedObservation,
} from "../types/skytrace";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const payload = await res.json();
      if (payload?.detail) {
        detail = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
      }
    } catch {
      // keep HTTP status fallback
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthResponse>("/health"),
  getDashboardSummary: () => requestJson<DashboardSummary>("/api/dashboard/summary"),
  listPatrols: () => requestJson<PatrolRun[]>("/api/patrols"),
  getPatrolDetail: (runId: string) =>
    requestJson<PatrolDetailResponse>(`/api/patrols/${encodeURIComponent(runId)}`),
  getPatrolFrames: (runId: string) =>
    requestJson<PatrolFrameItem[]>(`/api/patrols/${encodeURIComponent(runId)}/frames`),
  getPatrolObservations: (
    runId: string,
    filters?: {
      object_label?: string;
      start_ts_sec?: number;
      end_ts_sec?: number;
      q?: string;
      limit?: number;
    }
  ) => {
    const params = new URLSearchParams();
    if (filters?.object_label) params.set("object_label", filters.object_label);
    if (filters?.start_ts_sec !== undefined)
      params.set("start_ts_sec", String(filters.start_ts_sec));
    if (filters?.end_ts_sec !== undefined)
      params.set("end_ts_sec", String(filters.end_ts_sec));
    if (filters?.q) params.set("q", filters.q);
    if (filters?.limit !== undefined) params.set("limit", String(filters.limit));
    const qs = params.toString();
    return requestJson<UnifiedObservation[]>(
      `/api/patrols/${encodeURIComponent(runId)}/observations${qs ? `?${qs}` : ""}`
    );
  },
  getPatrolEvents: (runId: string) =>
    requestJson<SecurityEvent[]>(`/api/patrols/${encodeURIComponent(runId)}/events`),
  getPatrolAlerts: (runId: string) =>
    requestJson<Alert[]>(`/api/patrols/${encodeURIComponent(runId)}/alerts`),
  getAlertIncidentWorkflow: (alertId: string) =>
    requestJson<AlertIncidentWorkflow>(
      `/api/alerts/${encodeURIComponent(alertId)}/workflow`
    ),
  transitionAlertIncident: (
    alertId: string,
    body: { new_status: AlertIncidentStatus; investigation_note?: string }
  ) =>
    requestJson<AlertIncidentWorkflow>(
      `/api/alerts/${encodeURIComponent(alertId)}/workflow`,
      {
        method: "POST",
        body: JSON.stringify(body),
      }
    ),
  getEventDetail: (eventId: string) =>
    requestJson<EventDetailResponse>(`/api/events/${encodeURIComponent(eventId)}`),
  getEventDna: (eventId: string) =>
    requestJson<EventDNA>(`/api/events/${encodeURIComponent(eventId)}/dna`),
  submitEventReview: (
    eventId: string,
    body: { new_status: ReviewStatus; reviewer: string; notes: string }
  ) =>
    requestJson<EventReview>(`/api/events/${encodeURIComponent(eventId)}/review`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getEntityHistory: (entityId: string) =>
    requestJson<EntityHistoryResponse>(`/api/entities/${encodeURIComponent(entityId)}/history`),
  askAnalyst: (body: {
    question: string;
    run_id?: string | null;
    conversation_history?: ConversationTurn[];
  }) =>
    requestJson<AnalystResponse>("/api/analyst/ask", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  summarizePatrol: (runId: string) =>
    requestJson<AnalystResponse>("/api/analyst/summary", {
      method: "POST",
      body: JSON.stringify({ run_id: runId }),
    }),
  listScenarios: () => requestJson<ScenarioInfo[]>("/api/scenarios"),
  runScenario: (scenarioName: string, runId?: string) =>
    requestJson<ScenarioRunResponse>(
      `/api/scenarios/${encodeURIComponent(scenarioName)}/run`,
      {
        method: "POST",
        body: JSON.stringify(runId ? { run_id: runId } : {}),
      }
    ),
};
