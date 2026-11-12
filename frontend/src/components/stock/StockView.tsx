"use client";

import { useCallback, useState } from "react";
import { SenseiChart, type Overlay } from "@/components/chart/SenseiChart";
import { AdvancedChart, HowToRead } from "@/components/chart/AdvancedChart";
import { PredictionPanel, type Tab } from "./PredictionPanel";
import { PaperTradePanel } from "@/components/PaperTradePanel";
import {
  day, inr, NA, pct, spct,
  type Accuracy, type Bar, type HorizonKey, type Intraday, type StockData, type Swing, type Unlocked,
} from "@/lib/app";
import { useAppData } from "@/lib/useAppData";

const REGIME: Record<string, string> = { bull: "Bullish", bear: "Bearish", mixed: "Neutral" };

function Fact({ k, v, sub }: { k: string; v: string; sub?: string }) {
  return (
    <div className="border-b border-border py-2 last:border-0">
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-xs text-muted">{k}</span>
        <span className="font-mono text-sm">{v}</span>
      </div>
      {sub && <p className="mt-0.5 text-[11px] text-muted">{sub}</p>}
    </div>
  );
}

export function StockView({ stock, bars: initialBars, accuracy: initialAcc }: { stock: StockData; bars: Bar[]; accuracy?: Accuracy }) {
  // The page ships the last year of bars; the full 5 years load after first paint.
  const { data: chart } = useAppData<{ bars: Bar[] }>(`/api/app/chart/${encodeURIComponent(stock.ticker)}`);
  const { data: accuracy } = useAppData<Accuracy>("/api/app/accuracy", initialAcc);
  const [tab, setTab] = useState<Tab>("intraday");
  const [unlocked, setUnlocked] = useState<Partial<Record<HorizonKey, Unlocked>>>({});
  const onUnlocked = useCallback((u: Partial<Record<HorizonKey, Unlocked>>) => setUnlocked(u), []);

  // Overlay the prediction for the tab being viewed, once it is unlocked.
  const overlay: Overlay | null = (() => {
    if (tab === "intraday" && unlocked.intraday) {
      const p = unlocked.intraday.prediction as Intraday;
      return { target: p.target?.price ?? null, range80: p.range80, label: "Next session" };
    }
    if (tab === "swing") {
      for (const h of ["1W", "2W", "1M"] as const) {
        const s = (unlocked[h]?.prediction as Swing | undefined)?.setup;
        if (s) return { entry: s.entry_zone, target: s.target, stop: s.stop, label: h };
      }
    }
    return null;
  })();

  const q = stock.quote;
  const t = stock.trend;
  return (
    <div className="grid items-start gap-6 lg:grid-cols-3">
      <div className="min-w-0 space-y-6 lg:col-span-2">
        <div className="rounded-xl border border-border bg-surface">
          <SenseiChart bars={chart?.bars ?? initialBars} levels={stock.levels} overlay={overlay} ticker={stock.symbol} />
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 pb-4">
            <HowToRead />
            <AdvancedChart symbol={stock.symbol} />
          </div>
        </div>
        <PredictionPanel stock={stock} accuracy={accuracy} tab={tab} onTab={setTab} onUnlocked={onUnlocked} />
      </div>
      <div className="space-y-6">
      <aside className="rounded-xl border border-border bg-surface p-4">
        <h2 className="text-sm font-semibold">At a glance</h2>
        <p className="mb-2 text-xs text-muted">As of close, {day(stock.data_date)}</p>
        <Fact k="Previous session" v={`${inr(stock.prev_day.low)} – ${inr(stock.prev_day.high)}`} sub={`Open ${inr(q.open)}, close ${inr(q.close)}`} />
        <Fact k="52-week range" v={`${inr(q.low_52w, 0)} – ${inr(q.high_52w, 0)}`} />
        <Fact k="Trend" v={t.state ? (t.state === "above" ? "Above 200-day average" : "Below 200-day average") : NA}
          sub={t.dist_sma200 == null ? undefined : `${spct(t.dist_sma200)} from the 200-day average`} />
        <Fact k="3-month return" v={spct(t.ret_63)} />
        <Fact k="Market regime" v={stock.regime ? REGIME[stock.regime] : NA} sub="NIFTY 50 vs its 200-day average and 3-month return" />
        <Fact k="Nearest support" v={inr(stock.levels.supports[0]?.price)}
          sub={stock.levels.supports[0] ? `${pct(-stock.levels.supports[0].distance_pct)} below, ${stock.levels.supports[0].touches} touches` : undefined} />
        <Fact k="Nearest resistance" v={inr(stock.levels.resistances[0]?.price)}
          sub={stock.levels.resistances[0] ? `${pct(stock.levels.resistances[0].distance_pct)} above, ${stock.levels.resistances[0].touches} touches` : undefined} />
      </aside>
      <PaperTradePanel ticker={stock.ticker} currentPrice={q.close} />
      </div>
    </div>
  );
}
