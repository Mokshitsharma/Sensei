"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import type { Arm, Track } from "@/lib/types";
import { date, inr, NA, pct, spct } from "@/lib/format";
import { EquityChart, WeeklyBars } from "./Charts";
import {
  DirectionBadge, Disclaimer, EdgeText, Empty, EvidenceBar, EvidenceLegend, Kpi, Note, OutcomeBadge, Panel,
} from "./ui";

const MEANINGFUL = 100;

function readArm(arms: string[]): string {
  try {
    const a = new URLSearchParams(window.location.search).get("arm")?.toUpperCase();
    return a && arms.includes(a) ? a : arms[0];
  } catch {
    return arms[0];
  }
}

function SmallSample({ n }: { n: number }) {
  if (n >= MEANINGFUL) return null;
  return (
    <Note tone="warn">
      <strong>Early data — n = {n} target{n === 1 ? "" : "s"}.</strong> Results are not yet statistically meaningful (need ~{MEANINGFUL}+).
      {n > 0 && " A few lucky or unlucky days can swing every number on this page."}
    </Note>
  );
}

function Signals({ a, symbols }: { a: Arm; symbols: Record<string, string> }) {
  const rows = [
    ...a.pending.map((p) => ({ key: `p-${p.ticker}-${p.date}`, date: p.date, ticker: p.ticker, direction: p.direction, target: p.target, hit: null as boolean | null, net: null as number | null, note: "Resolves after the next close" })),
    ...a.trades.map((t) => ({ key: `t-${t.ticker}-${t.date}`, date: t.date, ticker: t.ticker, direction: t.direction, target: t.target, hit: t.hit, net: t.net,
      note: t.exit_reason === "not_traded_open_beyond_target" ? "Not traded: opened beyond target" : t.exit_reason === "horizon" ? "Exited at close" : t.exit_reason === "target_gap" ? "Target reached at the open" : t.exit_reason === "target" ? "Target reached" : "" })),
  ].sort((x, y) => (x.date < y.date ? 1 : x.date > y.date ? -1 : x.ticker.localeCompare(y.ticker))).slice(0, 20);
  const sym = (t: string) => symbols[t] ?? t.replace(".NS", "");
  if (!rows.length) {
    return <Empty title="No signals logged for this arm yet">Each published target appears here the evening it is logged, then gets its outcome after the next close.</Empty>;
  }
  return (
    <>
      <div className="table-wrap table-desktop">
        <table className="t">
          <thead>
            <tr>
              <th scope="col">Signal date</th><th scope="col">Stock</th><th scope="col">Direction</th>
              <th scope="col" className="r">Target</th><th scope="col">Outcome</th><th scope="col" className="r">P&amp;L after costs</th><th scope="col">Note</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key}>
                <td className="n">{date(r.date)}</td>
                <td className="n"><Link className="link" prefetch={false} href={`/stock/${sym(r.ticker).replace("&", "_").toLowerCase()}/`}>{sym(r.ticker)}</Link></td>
                <td><DirectionBadge d={r.direction} /></td>
                <td className="r">{inr(r.target)}</td>
                <td><OutcomeBadge hit={r.hit} /></td>
                <td className="r"><span className={r.net == null ? "t2" : r.net > 0 ? "up" : r.net < 0 ? "down" : undefined}>{r.net == null ? NA : spct(r.net)}</span></td>
                <td className="small t2">{r.note}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="cards-m">
        {rows.map((r) => (
          <div key={r.key} className="card-m">
            <span className="row"><span className="num">{sym(r.ticker)}</span><OutcomeBadge hit={r.hit} /></span>
            <span className="row small">
              <span className="t2 num">{date(r.date)}</span>
              <span style={{ display: "inline-flex", gap: 8, alignItems: "center" }}><DirectionBadge d={r.direction} /><span className="num">{inr(r.target)}</span></span>
            </span>
            <span className="row small"><span className="t2">P&amp;L after costs</span><span className="num">{r.net == null ? NA : spct(r.net)}</span></span>
          </div>
        ))}
      </div>
    </>
  );
}

export function TrackView({ t, symbols }: { t: Track; symbols: Record<string, string> }) {
  const names = Object.keys(t.arms);
  const [arm, setArm] = useState(names[0] ?? "A");
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setArm(readArm(names));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const choose = (a: string) => {
    setArm(a);
    window.history.replaceState(null, "", a === names[0] ? window.location.pathname : `?arm=${a}`);
  };
  const a = t.arms[arm];
  if (!a) return <Panel><Empty title="No arm data in the latest export" /></Panel>;
  const n = a.touch?.n ?? 0;
  const cost = `${(t.cost_per_side * 100).toFixed(1)}% per side`;

  return (
    <div className="stack">
      <div className="toolbar panel" style={{ borderBottom: "1px solid var(--border)" }}>
        <div className="field">
          Arm
          <div className="seg wrap" role="group" aria-label="Forward-test arm">
            {names.map((k) => (
              <button key={k} type="button" aria-pressed={arm === k} onClick={() => choose(k)}>
                {k === "A" ? "Arm A: all next-day targets" : k === "B" ? "Arm B: only when India VIX ≥ 20" : `Arm ${k}`}
              </button>
            ))}
          </div>
        </div>
        <p className="small t2" style={{ maxWidth: "56ch" }}>
          Rule: {a.rule}. Pre-registered on {date(t.registered)}, before the first row was logged.
        </p>
      </div>

      <SmallSample n={n} />

      <div className="grid-4">
        <Kpi label="Trading days logged" value={t.trading_days_logged}
          ctx={t.start ? `${date(t.start)} to ${date(t.last_logged)}` : "Starts with the first daily run"} />
        <Kpi label="Targets issued" value={a.issued}
          ctx={`${a.resolved} resolved, ${a.pending.length} waiting for the next close${a.excluded_logged_late ? `, ${a.excluded_logged_late} excluded (logged late)` : ""}`} />
        <Kpi label="Hit rate vs baseline" na={!n}
          tip="Share of targets the price touched during the next session, against a same-distance baseline: how often a target that far away is touched with no model, over every logged stock-day."
          value={n ? pct(a.touch!.win_rate) : "No resolved targets yet"}
          ctx={n ? <>vs {pct(a.touch!.best_baseline)} baseline, n = {n}. Edge <EdgeText edge={a.touch!.edge} lo={a.touch!.edge_lo} hi={a.touch!.edge_hi} /></> : "Needs at least one resolved target"}>
          {n > 0 && <EvidenceBar label="Live hit rate" value={a.touch!.win_rate} baseline={a.touch!.best_baseline} edgeLo={a.touch!.edge_lo} edgeHi={a.touch!.edge_hi} />}
        </Kpi>
        <Kpi label="P&L after costs" na={!a.pnl}
          tip={`Each target traded once: enter at the ${t.primary_entry} after the signal, exit at the target or at the next close. Costs ${cost}. Shown as the sum of per-trade returns, not a portfolio.`}
          value={a.pnl ? spct(a.pnl.sum_net) : "No closed trades yet"}
          ctx={a.pnl ? `${a.pnl.trades} trades, avg ${spct(a.pnl.avg_net, 3)} each. Costs ${cost}, entry at ${t.primary_entry}.` : `Costs ${cost}, entry at the ${t.primary_entry}.`} />
      </div>

      <div className="grid-2">
        <Panel title="Cumulative P&L after costs" sub="Sum of per-trade returns, booked on the exit day">
          <div className="panel-body">
            {a.equity.length ? (
              <EquityChart label="Cumulative P&L after costs" points={a.equity.map((p) => ({ date: p.date, y: p.cum_net }))} />
            ) : (
              <Empty title="No closed trades yet">The curve starts after the first target resolves.</Empty>
            )}
          </div>
        </Panel>
        <Panel title="Weekly hit rate" sub="Bars: Sensei. Dashed line: same-distance baseline that week">
          <div className="panel-body">
            {a.weekly.length ? (
              <>
                <WeeklyBars weeks={a.weekly} />
                <p className="small t2" style={{ marginTop: 6 }}>{a.weekly.map((w) => `n = ${w.n}`).join(", ")} per week.</p>
              </>
            ) : (
              <Empty title="No full week resolved yet">Weekly bars appear once targets start resolving.</Empty>
            )}
          </div>
        </Panel>
      </div>

      <Panel title="Last 20 signals" sub="Newest first. Forward-test rows only; backtest data never appears here." foot={<Disclaimer />}>
        <Signals a={a} symbols={symbols} />
      </Panel>
      {n > 0 && <EvidenceLegend />}
    </div>
  );
}
