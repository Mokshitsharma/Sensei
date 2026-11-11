import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { PriceChart } from "@/components/PriceChart";
import {
  Badge, Change, DirectionBadge, Disclaimer, Empty, Experimental, InfoTip, Note, OutcomeBadge, Panel, RegimeBadge,
} from "@/components/ui";
import { loadMarket, loadStock } from "@/lib/data";
import { date, inr, NA, num, pct, sectorLabel, spct } from "@/lib/format";
import type { Level, StockDetail } from "@/lib/types";

export const dynamicParams = false;

export function generateStaticParams() {
  return (loadMarket()?.stocks ?? []).map((s) => ({ slug: s.slug }));
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params;
  const s = loadStock(slug);
  return { title: s ? `${s.symbol} ${s.name}` : "Stock" };
}

function RangeCard({ s }: { s: StockDetail }) {
  const r80 = s.today?.range80;
  if (!s.today || !r80) {
    return (
      <Panel title="Next-day range">
        <Empty title="Not available">
          {s.today ? "Today's log row has no range." : `The forward log for ${date(s.as_of)} has not been written yet. Ranges appear after the 16:30 IST run.`}
        </Empty>
      </Panel>
    );
  }
  const lo = Math.min(r80.low, s.close);
  const hi = Math.max(r80.high, s.close);
  const pad = (hi - lo) * 0.06;
  const x = (v: number) => `${((v - (lo - pad)) / (hi - lo + 2 * pad)) * 100}%`;
  return (
    <Panel title="Next-day range" sub={`For the session after ${date(s.as_of)}`}
      actions={<InfoTip end text="An 80% range should contain the next close about 8 times in 10. On the held-out test it did so for the share shown below. It is an estimate, not a boundary: the price can and will close outside it." />}>
      <div className="panel-body">
        <div className="range-viz" role="img"
          aria-label={`80% range ${inr(r80.low)} to ${inr(r80.high)}; last close ${inr(s.close)}`}>
          <div className="r80" style={{ left: x(r80.low), width: `calc(${x(r80.high)} - ${x(r80.low)})` }} />
          <div className="close" style={{ left: x(s.close) }} />
          <span className="lab num" style={{ left: x(s.close) }}>Close {inr(s.close)}</span>
        </div>
        <div className="kv"><span>80% range</span><span className="num">{inr(r80.low)} – {inr(r80.high)}</span></div>
        <div className="kv"><span>Median estimate</span><span className="num">{inr(s.today.median_price)}</span></div>
        <div className="kv"><span>Last close</span><span className="num">{inr(s.close)}</span></div>
      </div>
      <div className="panel-foot">
        {s.range80_test_coverage != null
          ? `On held-out data the 80% range contained the next close ${pct(s.range80_test_coverage)} of the time (n = ${num(s.range80_test_n)} stock-days, all stocks).`
          : "Held-out coverage of this range is not available."}
      </div>
    </Panel>
  );
}

function TargetCard({ s }: { s: StockDetail }) {
  const t = s.today?.target;
  return (
    <Panel title="Next-day target" actions={<Experimental />} foot={<Disclaimer />}>
      {!s.today ? (
        <Empty title="Not logged yet">Targets for {date(s.as_of)} are logged after the close. Nothing is shown before that.</Empty>
      ) : !t ? (
        <Empty title="No target for this stock today">The model only publishes when confidence clears its threshold.</Empty>
      ) : (
        <div className="panel-body">
          <div className="kv"><span>Direction</span><DirectionBadge d={t.direction} /></div>
          <div className="kv"><span>Target price</span><span className="num">{inr(t.price)}</span></div>
          <div className="kv"><span>Distance from close</span><span className="num">{spct(t.distance_pct)}</span></div>
          <div className="kv">
            <span>Hit probability <InfoTip text="The model's calibrated chance that the price touches the target during the next session. Calibrated on past data; live results are on the Track Record page." /></span>
            <span className="num">{pct(t.probability, 0)}</span>
          </div>
          <div className="kv"><span>Logged</span><span className="num small">{s.today.logged_at.replace("T", " ").slice(0, 16)} UTC</span></div>
        </div>
      )}
    </Panel>
  );
}

function Strength({ n }: { n: number }) {
  const on = Math.min(n, 5);
  return (
    <span className="strength" role="img" aria-label={`${n} touches`} title={`${n} touches`}>
      {Array.from({ length: 5 }, (_, i) => <i key={i} className={i < on ? "on" : undefined} />)}
    </span>
  );
}

function LevelRows({ items, kind, farFirst }: { items: Level[]; kind: "S" | "R"; farFirst?: boolean }) {
  if (!items.length) return <p className="small t2" style={{ padding: "6px 0" }}>No active {kind === "S" ? "support below" : "resistance above"} the close.</p>;
  return (
    <>
      {(farFirst ? items.map((l, i) => ({ l, i })).reverse() : items.map((l, i) => ({ l, i }))).map(({ l, i }) => (
        <div key={l.price} className="lvl-row">
          <Badge tone={kind === "S" ? "pos" : "neg"}>{kind}{i + 1}</Badge>
          <span className="num">{inr(l.price)}</span>
          <Strength n={l.touches} />
          <span className="num t2" style={{ minWidth: 56, textAlign: "right" }}>{spct(l.distance_pct, 1)}</span>
        </div>
      ))}
    </>
  );
}

function TrackCard({ s }: { s: StockDetail }) {
  const t = s.track;
  const rate = t.resolved ? t.hits / t.resolved : null;
  return (
    <Panel title="This stock's live record" sub="Arm A, next-day targets">
      <div className="panel-body">
        <div className="kv"><span>Targets issued</span><span className="num">{t.issued}</span></div>
        <div className="kv"><span>Resolved</span><span className="num">{t.resolved}</span></div>
        <div className="kv"><span>Hit rate</span><span className="num">{rate == null ? NA : `${pct(rate, 0)} (${t.hits} of ${t.resolved})`}</span></div>
        {t.resolved < 20 && (
          <p className="small t2" style={{ marginTop: 8 }}>
            {t.resolved === 0 ? "No resolved targets for this stock yet." : `Only ${t.resolved} resolved. One stock's record needs far more before it says anything.`}
          </p>
        )}
      </div>
      {(t.trades.length > 0 || t.pending.length > 0) && (
        <div className="panel-body" style={{ borderTop: "1px solid var(--border)", paddingTop: 4 }}>
          <h3 className="small t2" style={{ fontWeight: 500, padding: "6px 0" }}>Last outcomes</h3>
          {t.pending.map((p) => (
            <div key={`p${p.date}`} className="outcome">
              <span className="num t2">{date(p.date)}</span>
              <span><DirectionBadge d={p.direction} /></span>
              <span className="num">{inr(p.target)}</span>
              <OutcomeBadge hit={null} />
            </div>
          ))}
          {t.trades.map((x) => (
            <div key={x.date} className="outcome">
              <span className="num t2">{date(x.date)}</span>
              <span><DirectionBadge d={x.direction} /></span>
              <span className="num">{inr(x.target)}</span>
              <OutcomeBadge hit={x.hit} />
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}

export default async function StockPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const s = loadStock(slug);
  if (!s) notFound();
  return (
    <>
      <nav className="crumb" aria-label="Breadcrumb">
        <Link href="/">Dashboard</Link><span aria-hidden>/</span><span aria-current="page">{s.symbol}</span>
      </nav>
      <header className="stock-head">
        <div>
          <h1>{s.name}</h1>
          <div className="small t2" style={{ display: "flex", gap: 8, alignItems: "center", marginTop: 4 }}>
            <span className="num">{s.ticker}</span><span aria-hidden>/</span><span>{sectorLabel(s.sector)}</span>
          </div>
        </div>
        <div>
          <div className="small t2">Last close, {date(s.as_of)}</div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 10 }}>
            <span className="price">{inr(s.close)}</span>
            <Change x={s.day_pct} />
          </div>
        </div>
        <div>
          <div className="small t2">Market regime</div>
          <div style={{ marginTop: 4 }}><RegimeBadge r={s.regime} /></div>
        </div>
      </header>

      <div className="split">
        <Panel title="Price" sub="Daily bars, end of day">
          <PriceChart bars={s.bars} supports={s.levels.supports} resistances={s.levels.resistances}
            range80={s.today?.range80 ?? null} asOf={s.as_of} />
        </Panel>
        <div className="stack">
          <RangeCard s={s} />
          <TargetCard s={s} />
        </div>
      </div>

      <div className="grid-3 section">
        <Panel title="Support and resistance"
          actions={<InfoTip end text={`Levels come from swing highs and lows (±${s.levels.rules.pivot_half_window} days), merged within ${(s.levels.rules.cluster_tol * 100).toFixed(1)}%. Strength = times the price turned there. A close ${(s.levels.rules.break * 100).toFixed(0)}% beyond a level retires it.`} />}>
          <div className="panel-body">
            <LevelRows items={s.levels.resistances} kind="R" farFirst />
            <div style={{ borderTop: "1px dashed var(--border-strong)", margin: "4px 0", padding: "6px 0" }} className="small t2 num">
              Close {inr(s.close)}
            </div>
            <LevelRows items={s.levels.supports} kind="S" />
          </div>
        </Panel>
        <Panel title="Regime and volatility">
          <div className="panel-body">
            <div className="kv"><span>Market regime</span><RegimeBadge r={s.regime} /></div>
            <div className="kv"><span>India VIX</span><span className="num">{num(s.vix.value, 2)}</span></div>
            <div className="kv"><span>VIX band</span><span className="num">{s.vix.bucket ?? NA}</span></div>
            <div className="kv"><span>Trend <InfoTip text="Close above or below the stock's 200-day moving average. A simple trend read, not a model output." /></span>
              <span className={`num ${s.dist_sma200 == null ? "t2" : s.dist_sma200 >= 0 ? "up" : "down"}`}>{s.dist_sma200 == null ? NA : `${s.dist_sma200 >= 0 ? "▲ Above" : "▼ Below"} 200-DMA ${spct(s.dist_sma200, 1)}`}</span></div>
            <p className="small t2" style={{ marginTop: 8 }}>
              The regime is market-wide, from the Nifty 50. Arm B of the live test only counts targets when India VIX is 20 or above.
            </p>
          </div>
        </Panel>
        <TrackCard s={s} />
      </div>

      <div className="section">
        <Note>Prices are end-of-day closes from Yahoo Finance, as of {date(s.as_of)}. Nothing here is real-time.</Note>
      </div>
    </>
  );
}
