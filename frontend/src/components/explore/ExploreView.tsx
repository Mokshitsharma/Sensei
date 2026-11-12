"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useMemo } from "react";
import clsx from "clsx";
import { day, inr, NA, spct, type Market, type StockRow } from "@/lib/app";
import { prefetchAppData, useAppData } from "@/lib/useAppData";

const SECTOR: Record<string, string> = {
  FIN: "Financials", IT: "IT", AUTO: "Auto", FMCG: "FMCG", HEALTH: "Healthcare", METALS: "Metals", ENERGY: "Energy",
  MATERIALS: "Materials", INDUSTRIALS: "Industrials", CONSUMER: "Consumer", TELECOM: "Telecom",
};

function useWarm() {
  const router = useRouter();
  return (t: string) => {
    router.prefetch(`/stock/${encodeURIComponent(t)}`);
    prefetchAppData(`/api/app/chart/${encodeURIComponent(t)}`);
  };
}

function Movers({ title, rows }: { title: string; rows: StockRow[] }) {
  const warm = useWarm();
  return (
    <div className="rounded-xl border border-border bg-surface p-4">
      <h2 className="mb-2 text-sm font-semibold">{title}</h2>
      <ol className="space-y-1">
        {rows.map((r) => (
          <li key={r.ticker}>
            <Link href={`/stock/${encodeURIComponent(r.ticker)}`} onMouseEnter={() => warm(r.ticker)} onFocus={() => warm(r.ticker)}
              className="flex items-baseline justify-between gap-3 rounded-md px-2 py-1.5 hover:bg-surface-2">
              <span className="min-w-0 truncate text-sm"><span className="font-semibold">{r.symbol}</span> <span className="text-muted">{r.name}</span></span>
              <span className="whitespace-nowrap font-mono text-sm">
                {inr(r.close)} <span className={(r.change_pct ?? 0) >= 0 ? "text-green" : "text-red"}>{spct(r.change_pct)}</span>
              </span>
            </Link>
          </li>
        ))}
      </ol>
    </div>
  );
}

const SELECT = "rounded-lg border border-border bg-surface px-2.5 py-1.5 text-sm";

export function ExploreView({ initial }: { initial: Market }) {
  const { data } = useAppData<Market>("/api/app/market", initial);
  const m = data ?? initial;
  const params = useSearchParams();
  const router = useRouter();
  const warm = useWarm();
  const f = {
    q: params.get("q") ?? "", sector: params.get("sector") ?? "", trend: params.get("trend") ?? "",
    intraday: params.get("intraday") === "1", swing: params.get("swing") === "1", dir: params.get("dir") ?? "",
    sort: params.get("sort") ?? "change",
  };
  const set = (k: string, v: string | null) => {
    const p = new URLSearchParams(params.toString());
    if (v) p.set(k, v); else p.delete(k);
    router.replace(`/explore${p.toString() ? `?${p}` : ""}`, { scroll: false });
  };

  const sorted = useMemo(() => [...m.stocks].sort((a, b) => (b.change_pct ?? 0) - (a.change_pct ?? 0)), [m.stocks]);
  const sectors = useMemo(() => [...new Set(m.stocks.map((s) => s.sector).filter(Boolean))].sort() as string[], [m.stocks]);
  const rows = useMemo(() => {
    const q = f.q.trim().toLowerCase();
    const out = m.stocks.filter((s) =>
      (!q || s.symbol.toLowerCase().includes(q) || s.name.toLowerCase().includes(q)) &&
      (!f.sector || s.sector === f.sector) && (!f.trend || s.trend === f.trend) &&
      (!f.intraday || s.has_intraday) && (!f.swing || s.has_swing) &&
      (!f.dir || s.intraday_direction === f.dir || s.swing_direction === f.dir));
    const key = (s: StockRow) => (f.sort === "name" ? 0 : f.sort === "support" ? -(s.dist_support ?? 9) : f.sort === "resistance" ? -(s.dist_resistance ?? 9) : s.change_pct ?? 0);
    return f.sort === "name" ? out.sort((a, b) => a.symbol.localeCompare(b.symbol)) : out.sort((a, b) => key(b) - key(a));
  }, [m.stocks, f.q, f.sector, f.trend, f.intraday, f.swing, f.dir, f.sort]);

  return (
    <div className="space-y-6">
      <div className="grid gap-4 md:grid-cols-2">
        <Movers title="Top gainers today" rows={sorted.slice(0, 5)} />
        <Movers title="Top losers today" rows={sorted.slice(-5).reverse()} />
      </div>

      <section className="rounded-xl border border-border bg-surface">
        <div className="flex flex-wrap items-center gap-2 border-b border-border p-3">
          <input type="search" value={f.q} onChange={(e) => set("q", e.target.value || null)} placeholder="Filter by name"
            aria-label="Filter by name" className={clsx(SELECT, "w-40")} />
          <select aria-label="Sector" value={f.sector} onChange={(e) => set("sector", e.target.value || null)} className={SELECT}>
            <option value="">All sectors</option>
            {sectors.map((s) => <option key={s} value={s}>{SECTOR[s] ?? s}</option>)}
          </select>
          <select aria-label="Trend" value={f.trend} onChange={(e) => set("trend", e.target.value || null)} className={SELECT}>
            <option value="">Any trend</option>
            <option value="above">Above 200-day average</option>
            <option value="below">Below 200-day average</option>
          </select>
          <select aria-label="Prediction direction" value={f.dir} onChange={(e) => set("dir", e.target.value || null)} className={SELECT}>
            <option value="">Any direction</option>
            <option value="up">Up</option>
            <option value="down">Down</option>
          </select>
          <label className="inline-flex items-center gap-1.5 text-sm">
            <input type="checkbox" checked={f.intraday} onChange={(e) => set("intraday", e.target.checked ? "1" : null)} className="accent-[var(--accent)]" />
            Has intraday target tomorrow
          </label>
          <label className="inline-flex items-center gap-1.5 text-sm">
            <input type="checkbox" checked={f.swing} onChange={(e) => set("swing", e.target.checked ? "1" : null)} className="accent-[var(--accent)]" />
            Has swing setup
          </label>
          <select aria-label="Sort" value={f.sort} onChange={(e) => set("sort", e.target.value === "change" ? null : e.target.value)} className={clsx(SELECT, "ml-auto")}>
            <option value="change">Sort: day change</option>
            <option value="support">Sort: nearest to support</option>
            <option value="resistance">Sort: nearest to resistance</option>
            <option value="name">Sort: name</option>
          </select>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-border text-left text-xs text-muted">
                <th className="px-4 py-2 font-medium">Stock</th>
                <th className="px-3 py-2 text-right font-medium">Close</th>
                <th className="px-3 py-2 text-right font-medium">Day</th>
                <th className="hidden px-3 py-2 font-medium sm:table-cell">Trend</th>
                <th className="hidden px-3 py-2 text-right font-medium md:table-cell">To support</th>
                <th className="hidden px-3 py-2 text-right font-medium md:table-cell">To resistance</th>
                <th className="px-4 py-2 font-medium">Predictions</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((s) => (
                <tr key={s.ticker} className="cursor-pointer border-b border-border last:border-0 hover:bg-surface-2"
                  onMouseEnter={() => warm(s.ticker)} onClick={() => router.push(`/stock/${encodeURIComponent(s.ticker)}`)}>
                  <td className="px-4 py-2.5">
                    <Link href={`/stock/${encodeURIComponent(s.ticker)}`} onFocus={() => warm(s.ticker)} className="font-semibold hover:text-accent">{s.symbol}</Link>
                    <div className="max-w-[12rem] truncate text-xs text-muted">{s.name}</div>
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono">{inr(s.close)}</td>
                  <td className={clsx("px-3 py-2.5 text-right font-mono", (s.change_pct ?? 0) >= 0 ? "text-green" : "text-red")}>{spct(s.change_pct)}</td>
                  <td className="hidden px-3 py-2.5 text-xs sm:table-cell">{s.trend ? (s.trend === "above" ? "▲ Above 200-DMA" : "▼ Below 200-DMA") : NA}</td>
                  <td className="hidden px-3 py-2.5 text-right font-mono text-xs md:table-cell">{s.dist_support == null ? NA : spct(-s.dist_support)}</td>
                  <td className="hidden px-3 py-2.5 text-right font-mono text-xs md:table-cell">{s.dist_resistance == null ? NA : spct(s.dist_resistance)}</td>
                  <td className="px-4 py-2.5 text-xs">
                    <span className="inline-flex flex-wrap gap-1">
                      {s.has_intraday && <span className="rounded border border-border px-1.5 py-0.5">Intraday {s.intraday_direction === "up" ? "▲" : "▼"} 🔒</span>}
                      {s.has_swing && <span className="rounded border border-border px-1.5 py-0.5">Swing {s.swing_direction === "up" ? "▲" : "▼"} 🔒</span>}
                      {!s.has_intraday && !s.has_swing && <span className="text-muted">None today</span>}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {rows.length === 0 && (
            <p className="p-6 text-center text-sm text-muted">
              No stock matches these filters. <button type="button" className="underline" onClick={() => router.replace("/explore")}>Clear filters</button>
            </p>
          )}
        </div>
        <p className="border-t border-border px-4 py-2 text-xs text-muted">
          {rows.length} of {m.stocks.length} stocks. As of close, {day(m.data_date)}. Prediction prices stay locked until you unlock them.
        </p>
      </section>
    </div>
  );
}
