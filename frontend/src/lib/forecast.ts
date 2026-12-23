// Forecast engine data (Phase 6). JSON written every evening by scripts/evening.py to the `sensei-data`
// branch (site/*.json) and read straight from GitHub (raw.githubusercontent.com allows CORS).
// Override with NEXT_PUBLIC_FORECAST_DATA_URL. Formatters return "—" for a missing value, never 0.

export const FORECAST_BASE =
  process.env.NEXT_PUBLIC_FORECAST_DATA_URL ?? "https://raw.githubusercontent.com/Mokshitsharma/Sensei/sensei-data/site";

export const SEBI_DISCLAIMER =
  "Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration.";
export const NA = "—";

// Same wording as src/forecast/signals.py (LEGEND, label_note, RR_NOTE). Labels are relative, not absolute.
export const LABEL_LEGEND =
  "Labels are relative to the other stocks in Sensei's 58-stock universe on the same day: Bullish = likely to beat them over the next week; Bearish = likely to lag them, not necessarily to fall; Neutral = no clear edge either way.";
export const RR_NOTE = "Reward:risk is below 1: the stop is further from today's price than the target.";
export function labelNote(l: string): string {
  if (l.includes("Bearish")) return "Likely to lag the other 57 stocks over the next week, not necessarily to fall.";
  if (l.includes("Bullish")) return "Likely to beat the other 57 stocks over the next week; it can still fall if the whole market falls.";
  return "No clear edge against the other 57 stocks this week.";
}

export type Label = "Strong Bullish" | "Bullish" | "Neutral" | "Bearish" | "Strong Bearish";

export interface LadderRow { h: number; side: "up" | "dn"; k: number; price: number; p: number | null }

export interface ForecastCardData {
  signal_date: string;
  ticker: string;
  h: number;
  label: Label;
  strength: number;
  S: number;
  close: number;
  target: number;
  stop: number;
  down_level: number;
  p_up: number;
  p_dn: number;
  p_tb: number;
  reward_risk: number | null;
  label_note?: string;
  rr_note?: string | null;
  model_id: string;
  ladder: LadderRow[];
  reasons: string[];
  track_record_cv: { n?: number; mean_excess?: number; worked?: number; target_first?: number };
}

export interface CallsLatest { asof: string; model_id: string; disclaimer: string; note: string; stocks: ForecastCardData[] }

// Publish time of one day's calls (src/forecast/publication.py). Only "on_time" days count in the headline score.
export interface PublishedDay {
  signal_date: string;
  published_at: string | null;
  first_session_open: string | null;
  status: "on_time" | "late" | "pending" | "unverified";
  evidence?: string | null;
  calls: number;
  scored: number;
}
export const PUBLISH_STATUS: Record<PublishedDay["status"], string> = {
  on_time: "On time",
  late: "Late: void",
  pending: "Late unless the next day is an NSE holiday",
  unverified: "Publish time not confirmed",
};

export interface LabelRow { label: string; n: number; target_first: number; stop_first: number; mean_net: number; hit_up: number }

export interface Scorecard {
  scored: number; // on-time calls only; every other scored call is in `excluded`
  by_label: LabelRow[];
  rule?: string;
  scored_dates?: number;
  on_time_dates?: number;
  excluded?: { scored: number; by_label: LabelRow[] };
  dates?: PublishedDay[];
  by_stock: { ticker: string; n: number; target_first: number; mean_net: number }[];
  calibration_p_up: { bin: string; n: number; mean_p: number; hit_rate: number }[];
}

export interface Paper {
  equity: { date: string; equity: number; nifty: number | null }[];
  trades: { ticker: string; entry_date: string; exit_date: string; outcome: string; net: number }[];
  stats: { start?: string; days?: number; return?: number | null; nifty_return?: number | null; max_drawdown?: number | null; trades?: number; win_rate?: number | null };
  with_late_calls?: { return?: number | null };
  open: { ticker: string; entry_date: string; entry: number; target: number; stop: number }[];
}

export interface Benchmark {
  window_days: number;
  from: string;
  to: string;
  rows: { group: string; calls: number; matured_5: number; mean_excess_5: number | null; hit_5: number | null; matured_21: number; mean_excess_21: number | null }[];
}

export interface Status { started: string; finished?: string; ok: boolean; published?: boolean; steps: Record<string, { ok: boolean }> }

export const istTime = (x?: string | null) =>
  x ? new Date(x).toLocaleString("en-IN", { timeZone: "Asia/Kolkata", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false }) + " IST" : NA;

export async function getForecast<T>(name: string): Promise<T | null> {
  try {
    const r = await fetch(`${FORECAST_BASE}/${name}.json`, { cache: "no-store" });
    if (!r.ok) return null;
    return (await r.json()) as T;
  } catch {
    return null;
  }
}

export const inr = (x?: number | null) =>
  x == null || !Number.isFinite(x) ? NA : `₹${x.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
export const pct = (x?: number | null, d = 0) => (x == null || !Number.isFinite(x) ? NA : `${(x * 100).toFixed(d)}%`);
export const spct = (x?: number | null, d = 2) =>
  x == null || !Number.isFinite(x) ? NA : `${x >= 0 ? "+" : ""}${(x * 100).toFixed(d)}%`;
export const HORIZON_NAME: Record<number, string> = { 1: "1 day", 5: "1 week", 21: "1 month", 63: "3 months", 126: "6 months" };

export function labelTone(l: Label): "green" | "red" | "amber" | "default" {
  return l.includes("Bullish") ? "green" : l.includes("Bearish") ? "red" : "default";
}
