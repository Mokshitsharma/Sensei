"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import type { Market, StockRow, Track } from "@/lib/types";
import { date, inr, NA, pct, sectorLabel, spct } from "@/lib/format";
import { Change, DirectionBadge, Disclaimer, Empty, Experimental, Icon, InfoTip, Panel } from "./ui";

function Trend({ x }: { x: number | null }) {
  if (x == null) return <span className="t2">{NA}</span>;
  const up = x >= 0;
  return (
    <span className={`num nowrap ${up ? "up" : "down"}`}>
      <Icon name={up ? "up" : "down"} size={10} /> {up ? "Above" : "Below"} <span className="t2">{spct(x, 1)}</span>
    </span>
  );
}

type Show = "all" | "target" | "up" | "down";
type SortKey = "name" | "day" | "sup" | "res" | "prob" | "close";
type Dir = "asc" | "desc";
interface State { sector: string; show: Show; sort: SortKey; dir: Dir }
const DEFAULT: State = { sector: "all", show: "all", sort: "name", dir: "asc" };
const SORTS: { key: SortKey; label: string; dir: Dir }[] = [
  { key: "name", label: "Ticker", dir: "asc" },
  { key: "day", label: "Day %", dir: "desc" },
  { key: "sup", label: "Distance to support", dir: "asc" },
  { key: "res", label: "Distance to resistance", dir: "asc" },
  { key: "prob", label: "Hit probability", dir: "desc" },
];

function readUrl(): State {
  if (typeof window === "undefined") return DEFAULT;
  const p = new URLSearchParams(window.location.search);
  const show = p.get("show") as Show | null;
  const sort = p.get("sort") as SortKey | null;
  const dir = p.get("dir") as Dir | null;
  return {
    sector: p.get("sector") || "all",
    show: show && ["all", "target", "up", "down"].includes(show) ? show : "all",
    sort: sort && ["name", "day", "sup", "res", "prob", "close"].includes(sort) ? sort : "name",
    dir: dir === "desc" ? "desc" : dir === "asc" ? "asc" : (SORTS.find((s) => s.key === sort)?.dir ?? "asc"),
  };
}

function writeUrl(s: State) {
  const p = new URLSearchParams();
  if (s.sector !== "all") p.set("sector", s.sector);
  if (s.show !== "all") p.set("show", s.show);
  if (s.sort !== "name" || s.dir !== "asc") {
    p.set("sort", s.sort);
    p.set("dir", s.dir);
  }
  const q = p.toString();
  window.history.replaceState(null, "", q ? `?${q}` : window.location.pathname);
}

const val = (r: StockRow, k: SortKey): number | string | null => {
  switch (k) {
    case "name": return r.symbol;
    case "day": return r.day_pct;
    case "sup": return r.dist_support;
    case "res": return r.dist_resistance;
    case "prob": return r.target?.probability ?? null;
    case "close": return r.close;
  }
};

function RangeCell({ r }: { r: StockRow }) {
  const g = r.range80;
  if (!g) return <span className="t2" title={r.logged ? "No range in today's log row" : "Today's forward log has not been written yet"}>{NA}</span>;
  const pos = Math.max(0, Math.min(100, ((r.close - g.low) / (g.high - g.low)) * 100));
  return (
    <span className="rng">
      <span className="num">{inr(g.low)} – {inr(g.high)}</span>
      <span className="rng-bar" aria-hidden><i style={{ left: `${pos}%` }} /></span>
    </span>
  );
}

function TargetCell({ r }: { r: StockRow }) {
  if (!r.logged) return <span className="t2">Not logged</span>;
  if (!r.target) return <span className="t2">None</span>;
  return (
    <span style={{ display: "inline-flex", gap: 8, alignItems: "center" }}>
      <DirectionBadge d={r.target.direction} />
      <span className="num">{pct(r.target.probability, 0)}</span>
    </span>
  );
}

function SortHead({ k, label, s, set, right, tip }: { k: SortKey; label: string; s: State; set: (k: SortKey) => void; right?: boolean; tip?: string }) {
  const on = s.sort === k;
  return (
    <th scope="col" className={right ? "r" : undefined} aria-sort={on ? (s.dir === "asc" ? "ascending" : "descending") : "none"}>
      <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
        <button type="button" className="sort-btn" onClick={() => set(k)}>
          {label}
          <span aria-hidden className={on ? undefined : "t2"} style={{ opacity: on ? 1 : 0.35, fontSize: 10 }}>
            {on ? (s.dir === "asc" ? "▲" : "▼") : "▲"}
          </span>
        </button>
        {tip && <InfoTip below text={tip} />}
      </span>
    </th>
  );
}

function Summary({ m, track }: { m: Market; track: Track | null }) {
  const n = m.stocks.length;
  const ups = m.stocks.filter((s) => (s.day_pct ?? 0) > 0).length;
  const downs = m.stocks.filter((s) => (s.day_pct ?? 0) < 0).length;
  const tg = m.stocks.filter((s) => s.target);
  const widths = m.stocks.filter((s) => s.range80).map((s) => (s.range80!.high - s.range80!.low) / 2 / s.close).sort((a, b) => a - b);
  const medW = widths.length ? widths[Math.floor(widths.length / 2)] : null;
  const a = track?.arms?.A;
  const res = a?.touch?.n ?? 0;
  return (
    <div className="summary-bar" role="group" aria-label="Summary">
      <div>
        <span className="lab">Targets published today</span>
        {m.forward_logged_for_asof ? (
          <>
            <span className="val">{tg.length}</span>
            <span className="ctx">
              {tg.filter((s) => s.target!.direction === "up").length} up, {tg.filter((s) => s.target!.direction === "down").length} down, of {n} stocks
            </span>
          </>
        ) : (
          <>
            <span className="val na">Not logged yet</span>
            <span className="ctx">The forward log for {date(m.as_of)} has not been written</span>
          </>
        )}
      </div>
      <div>
        <span className="lab">Breadth</span>
        <span className="val">{ups} up, {downs} down</span>
        <span className="ctx">Day change across {n} stocks</span>
      </div>
      <div>
        <span className="lab">Typical next-day 80% range</span>
        <span className="val">{medW == null ? NA : `±${(medW * 100).toFixed(1)}%`}</span>
        <span className="ctx">
          {m.range80_test_coverage != null
            ? `Median half-width. Held-out coverage ${pct(m.range80_test_coverage)} (n = ${m.range80_test_n?.toLocaleString("en-IN")})`
            : "Median half-width of today's ranges"}
        </span>
      </div>
      <div>
        <span className="lab">Live track record (Arm A)</span>
        {res > 0 && a?.touch ? (
          <>
            <span className="val">{pct(a.touch.win_rate)} <span className="t2 small">vs {pct(a.touch.best_baseline)} baseline</span></span>
            <span className="ctx">n = {res} resolved{res < 100 ? ", not yet meaningful" : ""}. <Link className="link" href="/track-record/">Details</Link></span>
          </>
        ) : (
          <>
            <span className="val na">No resolved targets yet</span>
            <span className="ctx">{track?.start ? `Logging since ${date(track.start)}` : "Logging starts with the first daily run"}. <Link className="link" href="/track-record/">Details</Link></span>
          </>
        )}
      </div>
    </div>
  );
}

function TodayTargets({ m }: { m: Market }) {
  const rows = m.stocks.filter((s) => s.target).sort((a, b) => (b.target!.probability ?? 0) - (a.target!.probability ?? 0));
  return (
    <Panel id="targets" title="Today's targets" sub={`Next trading day, from the ${date(m.as_of)} close`} actions={<Experimental />}
      foot={<Disclaimer />}>
      {!m.forward_logged_for_asof ? (
        <Empty title="Today's targets are not logged yet">
          The forward test logs targets after the close (from 16:00 IST). Nothing is shown until that log row exists.
        </Empty>
      ) : rows.length === 0 ? (
        <Empty title="No targets published today">
          The model only publishes when confidence clears its threshold.
        </Empty>
      ) : (
        <div>
          {rows.map((r) => (
            <Link key={r.ticker} prefetch={false} href={`/stock/${r.slug}/`} className="target-row">
              <span className="stock-cell">
                <b>{r.name}</b>
                <span className="num">{r.symbol}</span>
              </span>
              <span><span className="lbl">Direction</span><DirectionBadge d={r.target!.direction} /></span>
              <span className="r"><span className="lbl">Target</span><span className="num">{inr(r.target!.price)}</span>
                <span className="num t2 small"> {spct(r.target!.distance_pct)}</span></span>
              <span className="r"><span className="lbl">Hit probability</span><span className="num">{pct(r.target!.probability, 0)}</span></span>
            </Link>
          ))}
        </div>
      )}
    </Panel>
  );
}

export function Dashboard({ m, track }: { m: Market; track: Track | null }) {
  const router = useRouter();
  const [s, setS] = useState<State>(DEFAULT);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    // URL is the source of truth for filters; read it once after hydration
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setS(readUrl());
    setReady(true);
  }, []);
  useEffect(() => {
    if (ready) writeUrl(s);
  }, [s, ready]);

  const sectors = useMemo(() => [...new Set(m.stocks.map((r) => r.sector).filter(Boolean) as string[])].sort(), [m.stocks]);
  const rows = useMemo(() => {
    let r = m.stocks;
    if (s.sector !== "all") r = r.filter((x) => x.sector === s.sector);
    if (s.show === "target") r = r.filter((x) => x.target);
    if (s.show === "up") r = r.filter((x) => x.target?.direction === "up");
    if (s.show === "down") r = r.filter((x) => x.target?.direction === "down");
    const mul = s.dir === "asc" ? 1 : -1;
    return [...r].sort((a, b) => {
      const va = val(a, s.sort);
      const vb = val(b, s.sort);
      if (va == null && vb == null) return a.symbol.localeCompare(b.symbol);
      if (va == null) return 1; // missing values always last
      if (vb == null) return -1;
      if (typeof va === "string" || typeof vb === "string") return String(va).localeCompare(String(vb)) * mul;
      return (va - vb) * mul || a.symbol.localeCompare(b.symbol);
    });
  }, [m.stocks, s]);

  const setSort = (k: SortKey) =>
    setS((p) => (p.sort === k ? { ...p, dir: p.dir === "asc" ? "desc" : "asc" } : { ...p, sort: k, dir: SORTS.find((x) => x.key === k)?.dir ?? "asc" }));
  const open = (r: StockRow) => router.push(`/stock/${r.slug}/`);
  const filtered = s.sector !== "all" || s.show !== "all";

  return (
    <>
      <Summary m={m} track={track} />
      <TodayTargets m={m} />

      <section className="section" aria-labelledby="all-h">
        <div className="panel">
          <div className="panel-head">
            <div>
              <h2 id="all-h">All stocks</h2>
              <div className="sub">{rows.length} of {m.stocks.length} shown. Close, change and ranges as of {date(m.as_of)}.</div>
            </div>
          </div>
          <div className="toolbar">
            <label className="field">
              Sector
              <select className="select" value={s.sector} onChange={(e) => setS({ ...s, sector: e.target.value })}>
                <option value="all">All sectors</option>
                {sectors.map((x) => <option key={x} value={x}>{sectorLabel(x)}</option>)}
              </select>
            </label>
            <div className="field">
              Targets
              <div className="seg" role="group" aria-label="Filter by target">
                {([["all", "All"], ["target", "Has target today"], ["up", "Up targets"], ["down", "Down targets"]] as [Show, string][]).map(([k, l]) => (
                  <button key={k} type="button" aria-pressed={s.show === k} onClick={() => setS({ ...s, show: k })}>{l}</button>
                ))}
              </div>
            </div>
            <label className="field">
              Sort by
              <select className="select" value={`${s.sort}:${s.dir}`}
                onChange={(e) => { const [k, d] = e.target.value.split(":"); setS({ ...s, sort: k as SortKey, dir: d as Dir }); }}>
                {SORTS.map((o) => (
                  <option key={o.key} value={`${o.key}:${o.dir}`}>{o.label}</option>
                ))}
                {!SORTS.some((o) => o.key === s.sort && o.dir === s.dir) && (
                  <option value={`${s.sort}:${s.dir}`}>{SORTS.find((o) => o.key === s.sort)?.label ?? "Custom"} ({s.dir === "asc" ? "ascending" : "descending"})</option>
                )}
              </select>
            </label>
            <span className="spacer" />
            {filtered && <button type="button" className="btn ghost" onClick={() => setS({ ...DEFAULT, sort: s.sort, dir: s.dir })}>Clear filters</button>}
          </div>

          {rows.length === 0 ? (
            <Empty title="No stocks match these filters"
              action={<button type="button" className="btn" onClick={() => setS(DEFAULT)}>Clear filters</button>}>
              {s.show !== "all" && !m.stocks.some((x) => x.target) ? "No targets were published today." : "Try another sector or target filter."}
            </Empty>
          ) : (
            <>
              <div className="table-wrap tall table-desktop">
                <table className="t">
                  <thead>
                    <tr>
                      <SortHead k="name" label="Stock" s={s} set={setSort} />
                      <th scope="col">Ticker</th>
                      <SortHead k="close" label="Last close" s={s} set={setSort} right />
                      <SortHead k="day" label="Day %" s={s} set={setSort} right />
                      <th scope="col" className="r">
                        <span style={{ display: "inline-flex", gap: 4, alignItems: "center" }}>
                          Trend
                          <InfoTip below end text="Whether the close is above or below the stock's 200-day moving average, and by how much. A simple trend read, not a model output. The market-wide regime is in the strip above." />
                        </span>
                      </th>
                      <SortHead k="sup" label="To support" s={s} set={setSort} right tip="Distance from the close down to the nearest active support level." />
                      <SortHead k="res" label="To resistance" s={s} set={setSort} right tip="Distance from the close up to the nearest active resistance level." />
                      <th scope="col">
                        <span style={{ display: "inline-flex", gap: 4, alignItems: "center" }}>
                          Next-day 80% range
                          <InfoTip below end text={`Calibrated range for the next close: it should contain it about 8 times in 10.${m.range80_test_coverage != null ? ` On held-out data it did ${pct(m.range80_test_coverage)} of the time (n = ${m.range80_test_n?.toLocaleString("en-IN")}).` : ""} An estimate, not a boundary.`} />
                        </span>
                      </th>
                      <SortHead k="prob" label="Target" s={s} set={setSort} tip="Published next-day target: direction and the model's calibrated hit probability. Experimental." />
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.ticker} className="click" tabIndex={0} onClick={() => open(r)}
                        onKeyDown={(e) => { if (e.key === "Enter") open(r); }} aria-label={`${r.name}, open details`}>
                        <td>
                          <span className="stock-cell">
                            <b><Link prefetch={false} href={`/stock/${r.slug}/`} onClick={(e) => e.stopPropagation()} tabIndex={-1}>{r.name}</Link></b>
                            <span>{sectorLabel(r.sector)}</span>
                          </span>
                        </td>
                        <td className="n">{r.symbol}</td>
                        <td className="r">{inr(r.close)}</td>
                        <td className="r"><Change x={r.day_pct} /></td>
                        <td className="r"><Trend x={r.dist_sma200} /></td>
                        <td className="r">{r.dist_support == null ? NA : pct(r.dist_support, 1)}</td>
                        <td className="r">{r.dist_resistance == null ? NA : pct(r.dist_resistance, 1)}</td>
                        <td><RangeCell r={r} /></td>
                        <td><TargetCell r={r} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="cards-m">
                {rows.map((r) => (
                  <Link key={r.ticker} prefetch={false} href={`/stock/${r.slug}/`} className="card-m">
                    <span className="row">
                      <span className="stock-cell"><b>{r.name}</b><span><span className="num">{r.symbol}</span>, {sectorLabel(r.sector)}</span></span>
                      <span style={{ textAlign: "right" }}>
                        <span className="num" style={{ display: "block" }}>{inr(r.close)}</span>
                        <Change x={r.day_pct} />
                      </span>
                    </span>
                    <span className="row small">
                      <span className="t2">80% range <RangeCell r={r} /></span>
                      <TargetCell r={r} />
                    </span>
                  </Link>
                ))}
              </div>
            </>
          )}
          <div className="panel-foot" style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
            <Icon name="clock" size={12} /> End-of-day data. Prices are closing prices, not live quotes.
          </div>
        </div>
      </section>
    </>
  );
}
