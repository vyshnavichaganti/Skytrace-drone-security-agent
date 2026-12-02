import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { AlertCircle, FileText, Send, Trash2 } from "lucide-react";
import { apiClient } from "../api/client";
import { ProvenanceBadge, StatePanel } from "../components/Badges";
import type { AnalystMode, AnalystResponse, ConversationTurn, PatrolRun } from "../types/skytrace";

const SAMPLE_QUESTIONS = [
  "What happened near the main gate after midnight?",
  "Show all truck events today.",
  "Did the matching vehicle candidate enter twice? When?",
  "What should the operator do about the HIGH alert?",
  "Was the vehicle identity verified?",
  "Summarize this patrol.",
];

export function AnalystPage() {
  const [patrols, setPatrols] = useState<PatrolRun[]>([]);
  const [patrolsLoading, setPatrolsLoading] = useState(true);
  const [analystMode, setAnalystMode] = useState<AnalystMode | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<AnalystResponse[]>([]);
  const [history, setHistory] = useState<ConversationTurn[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadContext = useCallback(() => {
    setPatrolsLoading(true);
    setError(null);
    Promise.all([apiClient.listPatrols(), apiClient.getHealth().catch(() => null)])
      .then(([list, health]) => {
        setPatrols(list);
        if (health) setAnalystMode(health.analyst_mode);
        setSelectedRunId((prev) => prev || (list[0]?.run_id ?? ""));
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Failed to load patrols");
      })
      .finally(() => {
        setPatrolsLoading(false);
      });
  }, []);

  useEffect(() => {
    loadContext();
  }, [loadContext]);

  async function submitQuestion(text: string) {
    const trimmed = text.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.askAnalyst({
        question: trimmed,
        run_id: selectedRunId || null,
        conversation_history: history,
      });
      setMessages((prev) => [...prev, res]);
      setHistory(res.conversation_history);
      setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analyst query failed");
    } finally {
      setLoading(false);
    }
  }

  async function handleSummarizePatrol() {
    if (!selectedRunId) {
      setError("Select a specific patrol run to generate a patrol summary.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.summarizePatrol(selectedRunId);
      setMessages((prev) => [...prev, res]);
      setHistory(res.conversation_history);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Patrol summary failed");
    } finally {
      setLoading(false);
    }
  }

  function handleFormSubmit(e: FormEvent) {
    e.preventDefault();
    void submitQuestion(question);
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-xl font-semibold text-slate-100">
              AI Security Analyst (Read-Only)
            </h1>
            {analystMode ? (
              <span
                className={`rounded border px-2 py-0.5 text-[11px] font-semibold ${
                  analystMode === "gemini_llm"
                    ? "border-cyan-500/40 bg-cyan-500/10 text-cyan-300"
                    : "border-amber-500/40 bg-amber-500/10 text-amber-300"
                }`}
              >
                {analystMode === "gemini_llm"
                  ? "Mode: Live Gemini LLM"
                  : "Mode: Deterministic Fallback"}
              </span>
            ) : null}
          </div>
          <p className="text-sm text-slate-400">
            Evidence-grounded LangGraph Q&amp;A over stored observations, Event DNA, and deterministic alerts.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Patrol Scope"
            value={selectedRunId}
            onChange={(e) => {
              setSelectedRunId(e.target.value);
              setHistory([]);
            }}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm font-mono text-slate-100"
          >
            <option value="">All Patrols</option>
            {patrols.map((p) => (
              <option key={p.run_id} value={p.run_id}>
                {p.run_id}
              </option>
            ))}
          </select>

          <button
            type="button"
            disabled={loading || !selectedRunId}
            onClick={() => void handleSummarizePatrol()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-semibold text-cyan-300 hover:bg-cyan-500/20 disabled:opacity-40"
          >
            <FileText className="h-3.5 w-3.5" />
            Summarize Patrol
          </button>

          <button
            type="button"
            onClick={() => {
              setMessages([]);
              setHistory([]);
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear
          </button>
        </div>
      </div>

      <div className="flex flex-wrap gap-2">
        {SAMPLE_QUESTIONS.map((q) => (
          <button
            key={q}
            type="button"
            disabled={loading}
            onClick={() => void submitQuestion(q)}
            className="rounded-full border border-slate-700 bg-slate-900/80 px-3 py-1 text-xs text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200 disabled:opacity-50"
          >
            {q}
          </button>
        ))}
      </div>

      {error ? (
        <StatePanel
          tone="error"
          title="Analyst Error"
          message={error}
          action={
            <button
              type="button"
              onClick={loadContext}
              className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              Retry
            </button>
          }
        />
      ) : null}

      {patrolsLoading ? (
        <StatePanel
          tone="loading"
          title="Loading Analyst Context"
          message="Connecting to patrol database and checking LLM engine configuration..."
        />
      ) : null}

      <div className="space-y-4">
        {!patrolsLoading && messages.length === 0 && !loading ? (
          <StatePanel
            title={
              patrols.length === 0
                ? "No Patrol Data Indexed Yet"
                : "Ready for Evidence-Grounded Security Investigation"
            }
            message={
              patrols.length === 0
                ? "Run a simulated scenario from the Operations Overview page first so the analyst has stored patrol evidence to query."
                : "Select a patrol scope above and ask a question or follow-up. All factual claims cite retrieved Event DNA, alerts, and frame IDs; missing evidence triggers explicit abstention."
            }
          />
        ) : (
          messages.map((msg, idx) => (
            <div
              key={idx}
              className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
                <div className="text-sm font-semibold text-slate-100">
                  Q: {msg.question}
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className={`rounded border px-2 py-0.5 text-[11px] font-semibold ${
                      msg.mode_used === "gemini_llm"
                        ? "border-cyan-500/40 bg-cyan-500/10 text-cyan-300"
                        : "border-amber-500/40 bg-amber-500/10 text-amber-300"
                    }`}
                  >
                    {msg.mode_used === "gemini_llm" ? "Live Gemini LLM" : "Deterministic Fallback"}
                  </span>
                  {!msg.has_sufficient_evidence &&
                  msg.intent !== "greeting_or_help" &&
                  msg.intent !== "clarification_needed" ? (
                    <span className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 text-[11px] font-semibold text-rose-300">
                      <AlertCircle className="h-3 w-3" />
                      Insufficient Evidence · Abstained
                    </span>
                  ) : null}
                  <ProvenanceBadge label={`intent:${msg.intent}`} />
                </div>
              </div>

              <pre className="whitespace-pre-wrap break-words font-sans text-sm leading-relaxed text-slate-200">
                {msg.answer}
              </pre>

              {(msg.recommended_actions?.length ?? 0) > 0 ? (
                <div className="space-y-2 border-t border-slate-800 pt-3">
                  <div className="text-xs font-semibold uppercase tracking-wider text-cyan-300">
                    Recommended Operator Action
                  </div>
                  {msg.recommended_actions?.map((rec, rIdx) => (
                    <div
                      key={rIdx}
                      className="rounded-lg border border-cyan-500/30 bg-cyan-950/15 p-3 text-xs space-y-1"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-slate-100">{rec.action}</span>
                        {rec.requires_human_authorization ? (
                          <span className="rounded border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase text-amber-300">
                            Human Authorization Required
                          </span>
                        ) : null}
                      </div>
                      <p className="text-slate-300">{rec.rationale}</p>
                      {rec.uncertainty_caveat ? (
                        <p className="text-[11px] text-amber-300/90">
                          Caveat: {rec.uncertainty_caveat}
                        </p>
                      ) : null}
                      <div className="flex flex-wrap gap-1 pt-0.5">
                        {rec.supporting_ids.map((sid) => (
                          <ProvenanceBadge key={sid} label={sid} />
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              ) : null}

              <div className="grid grid-cols-1 gap-3 border-t border-slate-800 pt-3 text-xs md:grid-cols-2">
                <div className="space-y-1.5">
                  <div className="font-semibold uppercase tracking-wider text-slate-400">
                    Evidence Citations
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {msg.cited_event_ids.length === 0 && msg.cited_alert_ids.length === 0 ? (
                      <span className="text-slate-500">No cited events or alerts</span>
                    ) : (
                      <>
                        {msg.cited_event_ids.map((eid) => (
                          <Link
                            key={eid}
                            to={`/events/${encodeURIComponent(eid)}`}
                            className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-cyan-300 hover:bg-cyan-500/20"
                          >
                            {eid}
                          </Link>
                        ))}
                        {msg.cited_alert_ids.map((aid) => (
                          <ProvenanceBadge key={aid} label={aid} />
                        ))}
                      </>
                    )}
                  </div>
                  {msg.cited_frame_ids.length > 0 ? (
                    <div className="break-all font-mono text-[11px] text-slate-400">
                      Frames: {msg.cited_frame_ids.join(", ")}
                    </div>
                  ) : null}
                  {msg.cited_observation_ids.length > 0 ? (
                    <div className="break-all font-mono text-[11px] text-slate-400">
                      Observations: {msg.cited_observation_ids.join(", ")}
                    </div>
                  ) : null}
                  {msg.cited_timestamps.length > 0 ? (
                    <div className="font-mono text-[11px] text-slate-400">
                      Timestamps: {msg.cited_timestamps.map((t) => `${t}s`).join(", ")}
                    </div>
                  ) : null}
                </div>

                <div className="space-y-1.5">
                  <div className="font-semibold uppercase tracking-wider text-slate-400">
                    Tools Used, Gaps &amp; Uncertainty
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {msg.tool_calls.map((tc, i) => (
                      <ProvenanceBadge
                        key={`${tc.tool}-${i}`}
                        label={`${tc.tool} (${tc.count})`}
                      />
                    ))}
                  </div>
                  {msg.evidence_gaps.length > 0 ? (
                    <ul className="list-disc pl-4 text-[11px] text-rose-300/90">
                      {msg.evidence_gaps.map((g, i) => (
                        <li key={i}>Gap: {g}</li>
                      ))}
                    </ul>
                  ) : null}
                  {msg.uncertainty_notes.length > 0 ? (
                    <ul className="list-disc pl-4 text-[11px] text-amber-300/90">
                      {msg.uncertainty_notes.map((n, i) => (
                        <li key={i}>{n}</li>
                      ))}
                    </ul>
                  ) : null}
                </div>
              </div>
            </div>
          ))
        )}

        {loading ? (
          <StatePanel
            tone="loading"
            title="Analyzing Stored Evidence"
            message="Running read-only SQLite/FTS5 retrieval, citation validation, and grounding checks..."
          />
        ) : null}
      </div>

      <form
        onSubmit={handleFormSubmit}
        className="sticky bottom-4 flex gap-2 rounded-xl border border-slate-700 bg-slate-900/95 p-3 shadow-xl backdrop-blur"
      >
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder={
            history.length > 0
              ? "Ask a follow-up question (e.g., 'Did it remain there for long?')..."
              : "Ask the security analyst about patrols, alerts, or entities..."
          }
          className="flex-1 bg-transparent px-2 text-sm text-slate-100 placeholder-slate-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={loading || !question.trim()}
          className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
        >
          <Send className="h-4 w-4" />
          {loading ? "Analyzing..." : "Ask"}
        </button>
      </form>
    </div>
  );
}
