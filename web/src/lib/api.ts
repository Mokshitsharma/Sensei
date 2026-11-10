export const API_BASE = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export type Signal = "BUY" | "SELL" | "HOLD";

export interface HorizonSignal {
  horizon: number;
  label: string;
  target_date_est: string;
  probability: number;
  signal: Signal;
  price_low: number;
  price_mid: number;
  price_high: number;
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

export interface HorizonResult {
  label: string;
  split: Split;
  rule: Rule;
  validation: Metrics;
  test: Metrics;
}

export interface ResultsResponse {
  run_id: string;
  finished_at: string;
  config: { cost: number; target_precision: number; min_coverage: number; horizons: number[]; refit_every: number; cutoff_every: number };
  data: { n_stocks: number; n_former: number; start: string; end: string };
  horizons: Record<string, HorizonResult>;
}

export interface CurvePoint { threshold: number; precision: number; coverage: number; n: number }

export interface HorizonDetail extends HorizonResult {
  curve_validation: CurvePoint[];
  curve_test: CurvePoint[];
  n_refits: number;
  per_stock: (Metrics & { ticker: string })[];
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
  signals: () => get<SignalsResponse>("/api/v2/signals"),
  results: () => get<ResultsResponse>("/api/backtest/results"),
  result: (h: number) => get<HorizonDetail>(`/api/backtest/results/${h}`),
  series: (ticker: string, h: number) =>
    get<{ rows: SeriesRow[] }>(`/api/backtest/series?ticker=${encodeURIComponent(ticker)}&horizon=${h}`),
  replay: (ticker: string, date: string) =>
    get<ReplayResponse>(`/api/backtest/replay?ticker=${encodeURIComponent(ticker)}&date=${date}`),
};

export const pct = (x: number | null | undefined, d = 1) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
export const pp = (x: number | null | undefined) => (x == null ? "–" : `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(1)} pp`);
export const inr = (x: number | null | undefined) =>
  x == null ? "–" : `₹${x.toLocaleString("en-IN", { maximumFractionDigits: x >= 1000 ? 0 : 2 })}`;
export const shortTicker = (t: string) => t.replace(/\.NS$/, "");
