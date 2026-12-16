import Link from "next/link";
import { notFound } from "next/navigation";
import type { Metadata } from "next";
import { api } from "@/lib/api";
import { AppShell } from "@/components/AppShell";
import { RecentlyVisitedTracker } from "@/components/RecentlyVisitedTracker";
import { StockView } from "@/components/stock/StockView";
import { ForecastCard } from "@/components/stock/ForecastCard";
import { LiveQuote } from "@/components/stock/LiveQuote";
import { inr, serverGet, spct, type Accuracy, type Bar, type Market, type StockData } from "@/lib/app";

// Public data only (prices, chart, levels, trend). Rebuilt in the background at
// most every 10 minutes; the data itself changes once a day at 16:30 IST.
export const revalidate = 600;

type Props = { params: Promise<{ ticker: string }> };

// Every stock in the precomputed universe is built ahead of time and then kept
// fresh by ISR; a ticker outside it is a 404.
export async function generateStaticParams() {
  const m = await serverGet<Market>("/api/app/market");
  return m.stocks.map((s) => ({ ticker: s.ticker }));
}
export const dynamicParams = false;

export async function generateMetadata(props: Props): Promise<Metadata> {
  const ticker = decodeURIComponent((await props.params).ticker);
  try {
    const s = await serverGet<StockData>(`/api/app/stocks/${encodeURIComponent(ticker)}`);
    return {
      title: `${s.name} (${s.symbol}) | Sensei`,
      description: `${s.name}: daily chart, support and resistance, trend, and Intraday, Swing and Long-term predictions.`,
    };
  } catch {
    return { title: "Stock not found | Sensei" };
  }
}

export default async function StockDetailPage(props: Props) {
  const ticker = decodeURIComponent((await props.params).ticker);
  const [indices, stocks] = await Promise.all([api.indices(), api.stocks()]);
  if (!stocks.some((s) => s.ticker === ticker)) notFound();

  const [stock, chart, accuracy] = await Promise.all([
    serverGet<StockData>(`/api/app/stocks/${encodeURIComponent(ticker)}`),
    serverGet<{ bars: Bar[] }>(`/api/app/chart/${encodeURIComponent(ticker)}`),
    serverGet<Accuracy>("/api/app/accuracy").catch(() => undefined),
  ]);
  const q = stock.quote;
  const up = (q.change ?? 0) >= 0;

  return (
    <AppShell indices={indices} stocks={stocks}>
      <RecentlyVisitedTracker ticker={ticker} name={stock.name} />
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 sm:py-8">
        <Link href="/explore" className="text-sm text-muted hover:text-foreground">← Back to Explore</Link>
        <div className="mb-5 mt-3 flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <h1 className="text-2xl font-bold">{stock.name}</h1>
          <span className="font-mono text-xs text-muted">{ticker}</span>
          <span className="font-mono text-xl font-semibold">{inr(q.close)}</span>
          <span className={`font-mono text-sm ${up ? "text-green" : "text-red"}`}>
            {up ? "▲" : "▼"} {inr(Math.abs(q.change ?? 0))} ({spct(q.change_pct)})
          </span>
          <span className="text-xs text-muted">as of close, {stock.data_date}</span>
        </div>
        <LiveQuote ticker={ticker} />
        <StockView stock={stock} bars={chart.bars.slice(-260)} accuracy={accuracy} />
        <ForecastCard ticker={ticker} />
        <p className="mt-8 text-xs text-muted">
          Research tool. Not investment advice. Past performance doesn&apos;t guarantee future results.
          Distributing stock recommendations in India may require SEBI Research Analyst registration.
        </p>
      </div>
    </AppShell>
  );
}
