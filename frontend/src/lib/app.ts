// App data (precomputed nightly, served by /api/app/*) and the unlock API.
//
// Caching, matched to the API's Cache-Control (data changes once a day at
// 16:30 IST):
// - Server components fetch with ISR (`revalidate: REVALIDATE_S`), so pages are
//   rebuilt in the background at most every 10 minutes and never wait on the API.
// - Client components use useAppData(): an in-memory cache with the same stale
//   time, request dedupe and background revalidation (SWR-style, no extra package).
// - Unlock / predictions calls are per-user: never cached anywhere.

export const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
export const REVALIDATE_S = 600;
export const STALE_MS = REVALIDATE_S * 1000;
export const DISCLAIMER = "Research tool. Not investment advice. Past performance doesn't guarantee future results.";

export type Level = { price: number; touches: number; distance_pct: number; first_seen: string; last_touched: string };
export type Levels = { supports: Level[]; resistances: Level[] };
export type Bar = [string, number, number, number, number];

export type StockRow = {
  ticker: string; symbol: string; slug: string; name: string; sector: string | null;
  close: number; prev_close: number | null; change: number | null; change_pct: number | null;
  high_52w: number | null; low_52w: number | null; trend: "above" | "below" | null; dist_sma200: number | null;
  dist_support: number | null; dist_resistance: number | null;
  has_intraday: boolean; intraday_direction: "up" | "down" | null;
  has_swing: boolean; swing_direction: "up" | "down" | null; swing_horizons?: string[]; has_long_term?: boolean;
};

export type Market = {
  data_date: string; regime: "bull" | "bear" | "mixed" | null; regime_rule: string;
  indices: Record<string, { value: number | null; change_pct: number | null }>; stocks: StockRow[];
};

export type StockData = {
  ticker: string; symbol: string; slug: string; name: string; sector: string | null; data_date: string;
  quote: { close: number; prev_close: number | null; change: number | null; change_pct: number | null; open: number; high: number; low: number;
    high_52w: number | null; low_52w: number | null };
  trend: { dist_sma200: number | null; state: "above" | "below" | null; ret_63: number | null };
  regime: "bull" | "bear" | "mixed" | null;
  prev_day: { high: number; low: number; close: number };
  levels: Levels;
  flags: { has_intraday: boolean; intraday_direction: "up" | "down" | null; has_swing: boolean; swing_horizons?: string[]; has_long_term?: boolean };
};

export type AccuracyRow = {
  key: string; horizon: number; label: string; kind?: string; period?: string; n?: number; n_buy?: number;
  hit_rate?: number | null; baseline?: number | null; edge?: number | null; edge_lo?: number | null; edge_hi?: number | null;
  range80_coverage?: number | null; range80_n?: number; note: string;
};
export type Accuracy = { source: string; rows: AccuracyRow[] };

export type HorizonKey = "intraday" | "1W" | "2W" | "1M" | "long_term";
export const HORIZONS: { key: HorizonKey; label: string; tab: "intraday" | "swing" | "long_term" }[] = [
  { key: "intraday", label: "Intraday (next session)", tab: "intraday" },
  { key: "1W", label: "Swing 1 week", tab: "swing" },
  { key: "2W", label: "Swing 2 weeks", tab: "swing" },
  { key: "1M", label: "Swing 1 month", tab: "swing" },
  { key: "long_term", label: "Long-term ranges", tab: "long_term" },
];

export type Intraday = {
  available: boolean; note: string; expires_at: string; data_date: string;
  target: { direction: "up" | "down"; price: number; distance_pct: number; probability: number } | null;
  range80: { low: number; high: number } | null;
  prev_day: { high: number; low: number; close: number };
  support: Level | null; resistance: Level | null;
};
export type Swing = {
  horizon: string; horizon_days: number; holding_days: number; probability?: number; reason: string | null; expires_at: string;
  setup: { direction: "up"; entry_zone: [number, number]; target: number; stop: number; risk_reward: number | null; atr: number;
    target_source: string; stop_source: string } | null;
  backtest: { hit_rate: number | null; base_rate: number | null; edge: number | null; edge_lo: number | null; edge_hi: number | null; n: number | null; period: string | null };
};
export type LongRange = {
  horizon: string; horizon_days: number; expires_at: string; data_date: string;
  range80: { low: number; high: number } | null; range50: { low: number; high: number } | null;
  coverage: number | null; period: string | null; note: string;
};
export type Unlocked = {
  ticker: string; horizon: HorizonKey; label: string; experimental: true; expires_at: string; source: string;
  prediction: Intraday | Swing | LongRange[]; disclaimer: string;
};
export type UserPredictions = { ticker: string; unlocked: Partial<Record<HorizonKey, Unlocked>>; locked: HorizonKey[]; remaining_today: number; free_per_day: number };
export type MyUnlocks = { unlocks: { ticker: string; horizon: HorizonKey; data_date: string; expires_at: string; source: string }[];
  remaining_today: number; free_per_day: number };

// ---------------------------------------------------------------- server (ISR)

/** Server components: cached by Next (ISR) for REVALIDATE_S, then refreshed in the background. */
export async function serverGet<T>(path: string): Promise<T> {
  const r = await fetch(`${API_BASE}${path}`, { next: { revalidate: REVALIDATE_S } });
  if (!r.ok) throw new Error(`API ${path} failed: ${r.status}`);
  return r.json() as Promise<T>;
}

// ---------------------------------------------------------------- per-user (never cached)

export async function authed<T>(path: string, token: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`${API_BASE}${path}`, {
    ...init, cache: "no-store",
    headers: { ...(init?.headers ?? {}), Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
  });
  if (!r.ok) {
    let msg = `Request failed (${r.status})`;
    try { msg = (await r.json()).detail ?? msg; } catch { /* keep status */ }
    const err = new Error(msg) as Error & { status?: number };
    err.status = r.status;
    throw err;
  }
  return r.json() as Promise<T>;
}

// ---------------------------------------------------------------- formatting

export const NA = "Not available";
const ok = (x: number | null | undefined): x is number => x != null && Number.isFinite(x);
export const inr = (x: number | null | undefined, d = 2) =>
  ok(x) ? `₹${x.toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d })}` : NA;
export const pct = (x: number | null | undefined, d = 1) => (ok(x) ? `${(x * 100).toFixed(d)}%` : NA);
export const spct = (x: number | null | undefined, d = 2) => {
  if (!ok(x)) return NA;
  const v = Math.abs(x * 100).toFixed(d);
  return Number(v) === 0 ? `${v}%` : `${x > 0 ? "+" : "−"}${v}%`;
};
export const pp = (x: number | null | undefined) => (ok(x) ? `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(1)} pp` : NA);
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export function day(iso: string | null | undefined, year = true): string {
  if (!iso) return NA;
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  return y && m && d ? (year ? `${d} ${MONTHS[m - 1]} ${y}` : `${d} ${MONTHS[m - 1]}`) : NA;
}
export function until(iso: string): string {
  const t = new Date(iso);
  return `${t.toLocaleString("en-IN", { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "Asia/Kolkata" })} IST`;
}
export function edgeVerdict(lo?: number | null, hi?: number | null): string {
  if (!ok(lo) || !ok(hi)) return "Too few cases for an interval";
  if (lo > 0) return "Edge above zero at 95% confidence";
  if (hi < 0) return "Worse than the baseline at 95% confidence";
  return "Edge not distinguishable from zero";
}
