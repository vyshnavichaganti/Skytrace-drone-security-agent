import type { TelemetryQuality, TelemetrySample } from "../types/skytrace";

/**
 * Extract wall-clock HH:MM directly from an ISO-8601 timestamp string
 * so timezone-aware patrol clocks (e.g. +05:30) display accurately without browser TZ drift.
 */
export function formatWallClockHHMM(isoTs?: string | null): string | null {
  if (!isoTs) return null;
  const match = /T(\d{2}:\d{2})/.exec(isoTs);
  if (match) return match[1];
  const parsed = new Date(isoTs);
  if (Number.isNaN(parsed.getTime())) return null;
  const hh = String(parsed.getHours()).padStart(2, "0");
  const mm = String(parsed.getMinutes()).padStart(2, "0");
  return `${hh}:${mm}`;
}

export interface FormattedTelemetry {
  coords: string;
  altitude: string;
  battery: string;
  heading: string;
  quality: TelemetryQuality;
  origin: string;
  hasAnyNumeric: boolean;
}

export function formatTelemetryMetrics(
  tel?: {
    lat: number | null;
    lon: number | null;
    alt_m?: number | null;
    mean_altitude_m?: number | null;
    battery_pct?: number | null;
    heading_deg: number | null;
    data_origin?: string | null;
  } | null,
  quality: TelemetryQuality = "missing"
): FormattedTelemetry {
  const lat = tel?.lat ?? null;
  const lon = tel?.lon ?? null;
  const alt = tel?.alt_m ?? tel?.mean_altitude_m ?? null;
  const batt = tel?.battery_pct ?? null;
  const heading = tel?.heading_deg ?? null;

  const coords =
    lat !== null && lon !== null ? `${lat.toFixed(5)}, ${lon.toFixed(5)}` : "missing";
  const altitude = alt !== null ? `${alt.toFixed(1)} m` : "missing";
  const battery = batt !== null ? `${batt.toFixed(1)}%` : "missing";
  const headingStr = heading !== null ? `${heading.toFixed(0)}°` : "missing";

  return {
    coords,
    altitude,
    battery,
    heading: headingStr,
    quality,
    origin: tel?.data_origin ?? "none",
    hasAnyNumeric:
      lat !== null || lon !== null || alt !== null || batt !== null || heading !== null,
  };
}

export function telemetryBadgeTone(quality: TelemetryQuality): string {
  switch (quality) {
    case "matched":
      return "border-emerald-500/40 bg-emerald-500/10 text-emerald-300";
    case "interpolated":
      return "border-cyan-500/40 bg-cyan-500/10 text-cyan-300";
    case "stale":
      return "border-amber-500/40 bg-amber-500/10 text-amber-300";
    default:
      return "border-slate-700 bg-slate-900 text-slate-400";
  }
}

export function formatSampleInline(tel?: TelemetrySample | null): string {
  const m = formatTelemetryMetrics(tel, tel ? "matched" : "missing");
  if (!m.hasAnyNumeric) return "missing";
  return `Lat/Lon ${m.coords} · Alt ${m.altitude} · Batt ${m.battery} · Hdg ${m.heading}`;
}
