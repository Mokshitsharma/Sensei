// Shapes of web/public/data/v2/*.json, written by scripts/export_web.py.
// Every field can be null: the exporter never fills in a missing value.

export type Direction = "up" | "down";
export type Regime = "bull" | "bear" | "mixed" | null;

export interface Quote {
  value: number | null;
  change_pct: number | null;
  date: string | null;
}

export interface Range {
  low: number;
  high: number;
}

export interface Target {
  direction: Direction;
  price: number;
  distance_pct: number;
  probability: number | null;
  k_sigma: number | null;
}

export interface StockRow {
  ticker: string;
  symbol: string;
  slug: string;
  name: string;
  sector: string | null;
  close: number;
  day_pct: number | null;
  dist_sma200: number | null;
  dist_support: number | null;
  dist_resistance: number | null;
  range80: Range | null;
  range_mid: Range | null;
  target: Target | null;
  logged: boolean;
}

export interface Market {
  as_of: string;
  generated_at: string;
  source: string;
  disclaimer: string;
  nifty: Quote;
  vix: Quote & { bucket: string | null };
  regime: Regime;
  regime_rule: string;
  forward_logged_for_asof: boolean;
  range80_test_coverage: number | null;
  range80_test_n: number | null;
  stocks: StockRow[];
}

export interface Level {
  price: number;
  touches: number;
  distance_pct: number;
  first_seen: string;
  last_touched: string;
}

export interface Trade {
  date: string;
  ticker: string;
  direction: Direction;
  target: number | null;
  entry?: number | null;
  exit?: number | null;
  exit_date?: string | null;
  exit_reason: string;
  hit: boolean | null;
  net: number | null;
  probability: number | null;
  vix: number | null;
}

export interface Pending {
  date: string;
  ticker: string;
  direction: Direction;
  target: number | null;
  close: number | null;
  probability: number | null;
}

export interface StockDetail extends StockRow {
  as_of: string;
  disclaimer: string;
  regime: Regime;
  vix: Quote & { bucket: string | null };
  bars: [string, number, number, number, number][];
  levels: {
    supports: Level[];
    resistances: Level[];
    rules: { pivot_half_window: number; cluster_tol: number; break: number; max_age: number };
  };
  today: {
    logged_at: string;
    model_id: string;
    range80: Range | null;
    range_mid: Range | null;
    median_price: number | null;
    target: Target | null;
  } | null;
  range80_test_coverage: number | null;
  range80_test_n: number | null;
  track: { arm: string; issued: number; resolved: number; hits: number; trades: Trade[]; pending: Pending[] };
}

export interface TouchMetrics {
  n: number;
  coverage: number;
  win_rate?: number | null;
  best_baseline?: number | null;
  baseline_always_up?: number | null;
  baseline_random?: number | null;
  edge?: number | null;
  edge_lo?: number | null;
  edge_hi?: number | null;
  avg_distance_pct?: number | null;
  avg_k_sigma?: number | null;
}

export interface Arm {
  rule: string;
  vix_min: number | null;
  issued: number;
  resolved: number;
  excluded_logged_late: number;
  trades: Trade[];
  pending: Pending[];
  touch: TouchMetrics | null;
  pnl: {
    trades: number;
    sum_net: number;
    avg_net: number;
    win_rate: number;
    profit_factor: number | null;
    skipped_open_beyond_target: number;
    entry: string;
  } | null;
  weekly: { week_end: string; n: number; hit_rate: number; baseline: number | null }[];
  equity: { date: string; cum_net: number }[];
}

export interface Track {
  registered: string;
  horizon: number;
  cost_per_side: number;
  primary_entry: string;
  exit_rule: string;
  start: string | null;
  last_logged: string | null;
  trading_days_logged: number;
  arms: Record<string, Arm>;
}

export interface NearMetrics {
  n: number;
  x: number;
  win_rate: number | null;
  best_baseline: number | null;
  edge: number | null;
  edge_lo: number | null;
  edge_hi: number | null;
  avg_distance_pct?: number | null;
}

export interface RangeMetrics {
  n: number;
  win_rate: number | null;
  baseline_flat_same_width: number | null;
  edge: number | null;
  edge_lo: number | null;
  edge_hi: number | null;
  avg_width_pct: number | null;
}

export interface TargetHorizon {
  test: { A: TouchMetrics | null; B: Record<string, NearMetrics | null>; C: RangeMetrics | null };
  cv: { A: TouchMetrics | null; B: Record<string, NearMetrics | null>; C: RangeMetrics | null };
  test_window: { start: string; end: string; rows: number; stocks: number } | null;
}

export interface TradeStats {
  trades: number;
  win_rate?: number;
  target_hit_rate?: number;
  expectancy?: number;
  expectancy_gross?: number;
  profit_factor?: number | null;
  total_return?: number;
  max_drawdown?: number;
  sharpe?: number | null;
  days?: number;
  start?: string;
  end?: string;
}

export interface SegmentRow {
  n: number;
  coverage: number;
  win_rate: number;
  best_baseline: number;
  edge: number;
  edge_lo: number | null;
  edge_hi: number | null;
  avg_net: number | null;
  [key: string]: string | number | null;
}

export interface DirectionRow {
  h: number;
  label: string;
  mode: "held_out_test" | "validation_only";
  test_start: string | null;
  test_end: string | null;
  n: number | null;
  buy_precision: number | null;
  buy_precision_lo: number | null;
  buy_precision_hi: number | null;
  base_rate: number | null;
  buy_edge: number | null;
  buy_edge_lo: number | null;
  buy_edge_hi: number | null;
  buy_coverage: number | null;
  n_buy: number | null;
}

export interface Accuracy {
  price_targets: Record<string, TargetHorizon | null>;
  config: { cost_per_side: number; stress_cost_per_side: number; horizons: number[] } | null;
  trading: Record<string, Record<string, TradeStats | number>>;
  concentration: {
    top5_stocks: string[];
    top5_stocks_share_of_net: number;
    stocks_positive_edge: number;
    stocks_with_n_ge_10: number;
    months_positive_edge: number;
    months_with_n_ge_10: number;
    stocks_positive_net: number;
    stocks_traded: number;
    months_positive_net: number;
  } | null;
  stability: Record<"year" | "sector" | "vix_bucket" | "regime", SegmentRow[]>;
  direction: DirectionRow[];
  direction_run: { run_id: string; data: { n_stocks: number; n_former?: number; start: string; end: string; source: string }; cost: number };
}
