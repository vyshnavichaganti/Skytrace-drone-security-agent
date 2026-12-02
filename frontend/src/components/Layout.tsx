import { useEffect, useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  Bot,
  Radar,
  ShieldAlert,
  Video,
} from "lucide-react";
import { apiClient, API_BASE_URL } from "../api/client";
import type { HealthResponse } from "../types/skytrace";

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: Activity, end: true },
  { to: "/patrols", label: "Patrol Explorer", icon: Video, end: false },
  { to: "/investigate", label: "Events & Alerts", icon: ShieldAlert, end: false },
  { to: "/analyst", label: "AI Analyst", icon: Bot, end: false },
];

export function Layout({ children }: { children: ReactNode }) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthErr, setHealthErr] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    apiClient
      .getHealth()
      .then((res) => {
        if (active) {
          setHealth(res);
          setHealthErr(null);
        }
      })
      .catch((err) => {
        if (active) {
          setHealthErr(err instanceof Error ? err.message : "Backend unreachable");
        }
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-800 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/10 text-cyan-300">
              <Radar className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-base font-bold tracking-wider text-slate-100">
                  SKYTRACE
                </span>
                <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
                  Security Ops
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Evidence-Grounded Drone Security Intelligence
              </p>
            </div>
          </div>

          <nav
            aria-label="Primary Navigation"
            className="flex w-full items-center gap-1.5 overflow-x-auto pb-1 sm:w-auto sm:pb-0"
          >
            {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  `inline-flex shrink-0 items-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${
                    isActive
                      ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/40"
                      : "text-slate-300 hover:bg-slate-900 hover:text-white border border-transparent"
                  }`
                }
              >
                <Icon className="h-4 w-4" />
                {label}
              </NavLink>
            ))}
          </nav>

          <div className="flex items-center gap-2 text-xs">
            {health ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
                <span className="h-2 w-2 rounded-full bg-emerald-400" />
                API {health.status.toUpperCase()} ·{" "}
                {health.analyst_mode === "gemini_llm" ? "Gemini LLM" : "Deterministic Fallback"}
              </span>
            ) : (
              <span
                title={API_BASE_URL}
                className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/40 bg-rose-500/10 px-2.5 py-1 text-rose-300"
              >
                <span className="h-2 w-2 rounded-full bg-rose-400" />
                {healthErr ? "Backend Offline" : "Checking API..."}
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">{children}</main>
    </div>
  );
}
