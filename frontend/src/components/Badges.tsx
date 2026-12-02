import type { ReactNode } from "react";
import type { AlertSeverity, EvidenceQuality, ReviewStatus } from "../types/skytrace";

const SEVERITY_STYLES: Record<AlertSeverity, string> = {
  critical: "border-rose-500/50 bg-rose-500/15 text-rose-300",
  high: "border-orange-500/50 bg-orange-500/15 text-orange-300",
  medium: "border-amber-500/50 bg-amber-500/15 text-amber-300",
  low: "border-sky-500/50 bg-sky-500/15 text-sky-300",
};

const QUALITY_STYLES: Record<EvidenceQuality, string> = {
  high: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
  medium: "border-amber-500/40 bg-amber-500/10 text-amber-300",
  low: "border-orange-500/40 bg-orange-500/10 text-orange-300",
  degraded: "border-rose-500/40 bg-rose-500/10 text-rose-300",
};

const REVIEW_STYLES: Record<ReviewStatus, string> = {
  unreviewed: "border-slate-600 bg-slate-800 text-slate-300",
  confirmed: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
  false_positive: "border-slate-500/50 bg-slate-700/50 text-slate-300",
  escalated: "border-rose-500/50 bg-rose-500/15 text-rose-300",
  needs_context: "border-amber-500/40 bg-amber-500/15 text-amber-300",
};

export function SeverityBadge({ severity }: { severity: AlertSeverity }) {
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-semibold uppercase tracking-wide ${
        SEVERITY_STYLES[severity] ?? SEVERITY_STYLES.low
      }`}
    >
      {severity}
    </span>
  );
}

export function QualityBadge({ quality }: { quality: EvidenceQuality }) {
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium ${
        QUALITY_STYLES[quality] ?? QUALITY_STYLES.medium
      }`}
    >
      quality: {quality}
    </span>
  );
}

export function ReviewBadge({ status }: { status: ReviewStatus }) {
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium ${
        REVIEW_STYLES[status] ?? REVIEW_STYLES.unreviewed
      }`}
    >
      {status.replace("_", " ")}
    </span>
  );
}

export function ProvenanceBadge({ label }: { label: string }) {
  return (
    <span className="inline-flex items-center rounded-md border border-slate-700 bg-slate-800/80 px-2 py-0.5 text-xs text-slate-300">
      {label}
    </span>
  );
}

export function StatePanel({
  title,
  message,
  tone = "neutral",
  action,
}: {
  title: string;
  message: string;
  tone?: "neutral" | "error" | "loading";
  action?: ReactNode;
}) {
  const border =
    tone === "error"
      ? "border-rose-500/40 bg-rose-950/20 text-rose-200"
      : "border-slate-800 bg-slate-900/60 text-slate-300";
  return (
    <div className={`rounded-xl border p-6 ${border}`}>
      <h3 className="text-sm font-semibold">{title}</h3>
      <p className="mt-1 text-sm text-slate-400">{message}</p>
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  );
}
