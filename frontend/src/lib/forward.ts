// Forward test (Track Record) and Tool Verifier: types, fetch and formatting.
// Data comes from the API's /api/v2/* routes (JSON written daily by
// scripts/export_web.py) and POST /api/verify. Every formatter returns "—"
// for a missing value, never 0, so an absent metric can't pass as measured.

export const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
export const DISCLAIMER = "Research tool. Not investment advice. Past performance doesn't guarantee future results.";
export const NA = "—";

export type Direction = "up" | "down";

export interface TouchMetrics {
  n: number;
  coverage: number;
  win_rate?: number | null;
  best_baseline?: number | null;
  edge?: number | null;
  edge_lo?: number | null;
  edge_hi?: number | null;
}

export interface Trade {
  date: string;
  ticker: string;
  direction: Direction;
  target: number | null;
  exit_reason: string;
  hit: boolean | null;
  net: number | null;
}

export interface Pending {
  date: string;
  ticker: string;
  direction: Direction;
  target: number | null;
  close: number | null;
  probability: number | null;
}

export interface Arm {
  rule: string;
  issued: number;
  resolved: number;
  excluded_logged_late: number;
  trades: Trade[];
  pending: Pending[];
  touch: TouchMetrics | null;
  pnl: { trades: number; sum_net: number; avg_net: number; win_rate: number } | null;
  weekly: { week_end: string; n: number; hit_rate: number; baseline: number | null }[];
  equity: { date: string; cum_net: number }[];
}

export interface Track {
  registered: string;
  horizon: number;
  cost_per_side: number;
  primary_entry: string;
  start: string | null;
  last_logged: string | null;
  trading_days_logged: number;
  arms: Record<string, Arm>;
}

export interface MarketStock {
  ticker: string;
  symbol: string;
  name: string;
  close: number;
  target: { direction: Direction; price: number; distance_pct: number; probability: number } | null;
  range80: { low: number; high: number } | null;
}

export interface Market {
  as_of: string;
  range80_test_coverage: number | null;
  range80_test_n: number | null;
  stocks: MarketStock[];
}

export async function getData<T>(name: string): Promise<T> {
  const r = await fetch(`${API_BASE}/api/v2/${name}`, { cache: "no-store" });
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  return r.json() as Promise<T>;
}

const ok = (x: number | null | undefined): x is number => x != null && Number.isFinite(x);

export function inr(x: number | null | undefined): string {
  return ok(x) ? `₹${x.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : NA;
}

export function num(x: number | null | undefined): string {
  return ok(x) ? x.toLocaleString("en-IN") : NA;
}

export function pct(x: number | null | undefined, digits = 1): string {
  return ok(x) ? `${(x * 100).toFixed(digits)}%` : NA;
}

/** Signed percent with a real minus sign: +1.24% / −0.80% */
export function spct(x: number | null | undefined, digits = 2): string {
  if (!ok(x)) return NA;
  const v = Math.abs(x * 100).toFixed(digits);
  return Number(v) === 0 ? `${v}%` : `${x > 0 ? "+" : "−"}${v}%`;
}

/** Percentage points: +18.9 pp */
export function pp(x: number | null | undefined): string {
  return ok(x) ? `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(1)} pp` : NA;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "2026-11-09" -> "9 Nov 2026" (NSE dates: no timezone conversion) */
export function day(iso: string | null | undefined): string {
  if (!iso) return NA;
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  return y && m && d ? `${d} ${MONTHS[m - 1]} ${y}` : NA;
}

/** Edge with its 95% interval, and whether the interval excludes zero. */
export function edgeText(edge?: number | null, lo?: number | null, hi?: number | null): { text: string; tone: "green" | "red" | "default" } {
  if (!ok(edge)) return { text: NA, tone: "default" };
  if (!ok(lo) || !ok(hi)) return { text: `${pp(edge)} (too few for an interval)`, tone: "default" };
  const sig = lo > 0 || hi < 0;
  return {
    text: `${pp(edge)} (95% CI ${pp(lo).replace(" pp", "")} to ${pp(hi)})${sig ? "" : ", not distinguishable from zero"}`,
    tone: sig ? (edge > 0 ? "green" : "red") : "default",
  };
}
