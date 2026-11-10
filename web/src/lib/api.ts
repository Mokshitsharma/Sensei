export const API_BASE = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export type Signal = "BUY" | "SELL" | "HOLD";

export interface TradePlan {
  entry_lo: number;
  entry_hi: number;
  t1: number;
  t2: number;
  sl: number;
  rr: number;
  valid: boolean;
}

export interface TrackRecord {
  n: number;
  t1_hit: number;
  sl_hit: number;
  avg_return: number;
  period: string;
}

export interface HorizonSignal {
  horizon: number;
  label: string;
  target_date_est: string;
  probability: number;
  signal: Signal;
  model_signal: Signal;
  held_reason: string | null;
  confidence: number | null;
  confidence_band: "High" | "Medium" | "Low" | null;
  band_edges: { high: number; medium: number };
  price_low: number;
  price_mid: number;
  price_high: number;
  band50_low?: number;
  band50_high?: number;
  band80_low?: number;
  band80_high?: number;
  plan: TradePlan | null;
  rr_min: number;
  track_record: TrackRecord | null;
  model_kind: string;
  buy_threshold: number;
  regime_calm_prob: number;
  evidence_mode: string | null;
  evidence_buy_precision: number | null;
  evidence_buy_coverage: number | null;
  evidence_base_rate: number | null;
  evidence_period: string;
}

export interface TickerSignals {
  ticker: string;
  company: string;
  as_of: string;
  close: number;
  horizons: HorizonSignal[];
}

export interface SignalsResponse {
  generated_at: string | null;
  as_of: string | null;
  disclaimer: string;
  tickers: TickerSignals[];
}

export interface Metrics {
  n?: number;
  n_cutoffs?: number;
  n_stocks?: number;
  start?: string;
  end?: string;
  base_rate?: number;
  share_up?: number;
  buy_precision?: number | null;
  buy_precision_lo?: number | null;
  buy_precision_hi?: number | null;
  buy_edge?: number | null;
  buy_edge_lo?: number | null;
  buy_edge_hi?: number | null;
  buy_coverage?: number;
  n_buy?: number;
  sell_precision?: number | null;
  sell_coverage?: number;
  share_down_cost?: number;
  mae?: number;
  mape?: number;
  flat_mae?: number;
  flat_mape?: number;
  direction_accuracy?: number;
  always_up_direction_accuracy?: number;
  interval_coverage?: number;
  avg_return_buy?: number | null;
  median_return_buy?: number | null;
  avg_return_all?: number;
  sma_buy_precision?: number | null;
  sma_buy_coverage?: number;
  avg_return_sma_buy?: number | null;
}

export interface Split {
  mode: "held_out_test" | "validation_only";
  val_start: string;
  val_end: string;
  test_start: string | null;
  test_end: string | null;
}

export interface Rule {
  buy_threshold: number;
  sell_threshold: number;
  use_regime: boolean;
  buy_target_met: boolean;
}

export interface BandStats {
  n: number;
  raw_10_90_hit?: number;
  raw_10_90_width_pct?: number;
  conformal_80_hit?: number;
  conformal_80_width_pct?: number;
  conformal_50_hit?: number;
  conformal_50_width_pct?: number;
}

export interface HorizonResult {
  label: string;
  split: Split;
  rule: Rule;
  validation: Metrics;
  test: Metrics;
  intervals?: { validation: BandStats; test: BandStats };
  model_kind?: string;
}

export interface PlanStats {
  n_trades: number;
  t1_hit: number;
  t2_hit: number;
  sl_hit: number;
  expired_no_target: number;
  avg_days_to_t1: number | null;
  avg_return: number;
  win_rate: number;
  profit_factor: number | null;
  max_drawdown: number;
  signal_hold_return?: number;
  by_band?: Record<string, PlanStats>;
}

export interface ReliabilityRow { bucket: string; n: number; predicted?: number; actual?: number; gap_pts?: number; miscalibrated?: boolean }

export interface TradePlanHorizon {
  label: string;
  rr_min: number;
  band_edges: { high: number; medium: number };
  reliability: Record<string, ReliabilityRow[]>;
  periods: Record<string, { BUY?: PlanStats; SELL?: PlanStats; buy_and_hold_avg_return: number }>;
}

export interface ResultsResponse {
  run_id: string;
  finished_at: string;
  config: { cost: number; target_precision: number; min_coverage: number; horizons: number[]; refit_every: number; cutoff_every: number };
  data: { n_stocks: number; n_former: number; start: string; end: string };
  horizons: Record<string, HorizonResult>;
  tradeplan?: { horizons: Record<string, TradePlanHorizon> } | null;
}

export interface CurvePoint { threshold: number; precision: number; coverage: number; n: number }

export interface HorizonDetail extends HorizonResult {
  curve_validation: CurvePoint[];
  curve_test: CurvePoint[];
  n_refits: number;
  per_stock: (Metrics & { ticker: string })[];
  tradeplan?: TradePlanHorizon | null;
}

export interface SeriesRow {
  date: string;
  period: string;
  close: number;
  p_cal: number;
  signal: Signal;
  price_lo: number;
  pred_price: number;
  price_hi: number;
  end: string | null;
  actual_price: number | null;
}

export interface ReplayRow {
  horizon: number;
  period: string;
  p_cal: number;
  signal: Signal;
  price_lo: number;
  pred_price: number;
  price_hi: number;
  end: string | null;
  actual_price: number | null;
  fwd: number | null;
  resolved: boolean;
  inside_band: boolean | null;
}

export interface ReplayResponse {
  ticker: string;
  company?: string;
  requested: string;
  date: string | null;
  close?: number;
  rows: ReplayRow[];
}

// Static JSON written by the nightly job / demo bundle (web/public/data). The
// site reads these first so it works while the API sleeps; the API is only
// needed for replay and for anything newer than the static copy.
async function getStatic<T>(path: string): Promise<T | null> {
  try {
    const res = await fetch(`/data/${path}`, { cache: "no-cache" });
    return res.ok ? ((await res.json()) as T) : null;
  } catch {
    return null;
  }
}

async function staticFirst<T>(staticPath: string, apiPath: string): Promise<T> {
  const s = await getStatic<T>(staticPath);
  if (s) return s;
  return get<T>(apiPath);
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { cache: "no-store" });
  if (!res.ok) {
    let detail = `${res.status}`;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {}
    throw new Error(`${path}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  signals: () => staticFirst<SignalsResponse>("signals/index.json", "/api/v2/signals"),
  // newer signals from the live API, if it is awake (null otherwise)
  liveSignals: () => get<SignalsResponse>("/api/v2/signals").catch(() => null),
  results: () => staticFirst<ResultsResponse>("backtest/summary.json", "/api/backtest/results"),
  result: (h: number) => staticFirst<HorizonDetail>(`backtest/${h}.json`, `/api/backtest/results/${h}`),
  series: (ticker: string, h: number) =>
    staticFirst<{ rows: SeriesRow[] }>(
      `series/${ticker}_${h}.json`,
      `/api/backtest/series?ticker=${encodeURIComponent(ticker)}&horizon=${h}`,
    ),
  replay: (ticker: string, date: string) =>
    get<ReplayResponse>(`/api/backtest/replay?ticker=${encodeURIComponent(ticker)}&date=${date}`),
};

export const pct = (x: number | null | undefined, d = 1) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
export const pp = (x: number | null | undefined) => (x == null ? "–" : `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(1)} pp`);
export const inr = (x: number | null | undefined) =>
  x == null ? "–" : `₹${x.toLocaleString("en-IN", { maximumFractionDigits: x >= 1000 ? 0 : 2 })}`;
export const shortTicker = (t: string) => t.replace(/\.NS$/, "");
