"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import clsx from "clsx";
import { Card } from "./ui/Card";
import { Badge } from "./ui/Badge";
import {
  DISCLAIMER, NA, day, edgeText, getData, inr, pct, spct,
  type Arm, type Market, type Track,
} from "@/lib/forward";

const MEANINGFUL = 100;
const ARM_LABEL: Record<string, string> = { A: "Arm A: every next-day target", B: "Arm B: only when India VIX ≥ 20" };

function Stat({ label, value, ctx, tone = "default" }: { label: string; value: string; ctx: string; tone?: "green" | "red" | "default" }) {
  return (
    <div className="rounded-lg border border-border bg-surface-2 px-4 py-3">
      <div className="text-xs text-muted font-medium">{label}</div>
      <div className={clsx("mt-1 text-lg font-semibold font-mono", tone === "green" ? "text-green" : tone === "red" ? "text-red" : "text-foreground")}>{value}</div>
      <div className="mt-1 text-xs text-muted leading-relaxed">{ctx}</div>
    </div>
  );
}

function Outcome({ hit }: { hit: boolean | null }) {
  if (hit == null) return <Badge>Pending</Badge>;
  return hit ? <Badge tone="green">Hit</Badge> : <Badge tone="red">Missed</Badge>;
}

const stockHref = (ticker: string) => `/stock/${encodeURIComponent(ticker)}`;

function TodayTargets({ m }: { m: Market }) {
  const rows = m.stocks.filter((s) => s.target);
  return (
    <Card title={<>Today&apos;s targets <Badge tone="amber">Experimental — under live validation</Badge></>}
      badge={<span className="text-xs text-muted">as of close, {day(m.as_of)}</span>}>
      {rows.length === 0 ? (
        <p className="text-sm text-muted">No target passed the publishing rules today. Days without a target are normal.</p>
      ) : (
        <div className="overflow-x-auto -mx-5">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-muted border-b border-border">
                <th className="px-5 py-2 font-medium">Stock</th>
                <th className="px-3 py-2 font-medium">Direction</th>
                <th className="px-3 py-2 font-medium text-right">Close</th>
                <th className="px-3 py-2 font-medium text-right">Target</th>
                <th className="px-5 py-2 font-medium text-right">Next-day 80% range</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((s) => (
                <tr key={s.ticker} className="border-b border-border last:border-0">
                  <td className="px-5 py-2.5"><Link className="font-medium hover:text-accent" href={stockHref(s.ticker)}>{s.symbol}</Link></td>
                  <td className="px-3 py-2.5">{s.target!.direction === "up" ? <Badge tone="green">▲ Up</Badge> : <Badge tone="red">▼ Down</Badge>}</td>
                  <td className="px-3 py-2.5 text-right font-mono">{inr(s.close)}</td>
                  <td className="px-3 py-2.5 text-right font-mono">{inr(s.target!.price)} <span className="text-muted text-xs">({spct(s.target!.direction === "up" ? s.target!.distance_pct : -s.target!.distance_pct)})</span></td>
                  <td className="px-5 py-2.5 text-right font-mono whitespace-nowrap">{s.range80 ? `${inr(s.range80.low)} – ${inr(s.range80.high)}` : NA}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="mt-4 text-xs text-muted">
        80% range held-out coverage: {pct(m.range80_test_coverage)} (n = {m.range80_test_n?.toLocaleString("en-IN") ?? NA}, test period).{" "}
        {DISCLAIMER}
      </p>
    </Card>
  );
}

function Signals({ a }: { a: Arm }) {
  const rows = [
    ...a.pending.map((p) => ({ key: `p-${p.ticker}-${p.date}`, date: p.date, ticker: p.ticker, direction: p.direction, target: p.target, hit: null, net: null, note: "Resolves after the next close" })),
    ...a.trades.map((t) => ({
      key: `t-${t.ticker}-${t.date}`, date: t.date, ticker: t.ticker, direction: t.direction, target: t.target, hit: t.hit, net: t.net,
      note: t.exit_reason === "not_traded_open_beyond_target" ? "Not traded: opened beyond target" : t.exit_reason === "horizon" ? "Exited at close"
        : t.exit_reason === "target_gap" ? "Target reached at the open" : t.exit_reason === "target" ? "Target reached" : "",
    })),
  ].sort((x, y) => (x.date < y.date ? 1 : x.date > y.date ? -1 : x.ticker.localeCompare(y.ticker))).slice(0, 20);
  if (!rows.length) return <p className="text-sm text-muted">No signals logged for this arm yet. Each target appears the evening it is logged, then gets its outcome after the next close.</p>;
  return (
    <div className="overflow-x-auto -mx-5">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-xs text-muted border-b border-border">
            <th className="px-5 py-2 font-medium">Signal date</th><th className="px-3 py-2 font-medium">Stock</th><th className="px-3 py-2 font-medium">Direction</th>
            <th className="px-3 py-2 font-medium text-right">Target</th><th className="px-3 py-2 font-medium">Outcome</th>
            <th className="px-3 py-2 font-medium text-right">P&amp;L after costs</th><th className="px-5 py-2 font-medium">Note</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key} className="border-b border-border last:border-0">
              <td className="px-5 py-2.5 whitespace-nowrap">{day(r.date)}</td>
              <td className="px-3 py-2.5"><Link className="font-medium hover:text-accent" href={stockHref(r.ticker)}>{r.ticker.replace(".NS", "")}</Link></td>
              <td className="px-3 py-2.5">{r.direction === "up" ? "▲ Up" : "▼ Down"}</td>
              <td className="px-3 py-2.5 text-right font-mono">{inr(r.target)}</td>
              <td className="px-3 py-2.5"><Outcome hit={r.hit} /></td>
              <td className={clsx("px-3 py-2.5 text-right font-mono", r.net == null ? "text-muted" : r.net > 0 ? "text-green" : r.net < 0 ? "text-red" : "")}>{r.net == null ? NA : spct(r.net)}</td>
              <td className="px-5 py-2.5 text-xs text-muted">{r.note}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function TrackRecordView() {
  const [t, setT] = useState<Track | null>(null);
  const [m, setM] = useState<Market | null>(null);
  const [err, setErr] = useState(false);
  const [arm, setArm] = useState("A");

  useEffect(() => {
    const q = new URLSearchParams(window.location.search).get("arm")?.toUpperCase();
    Promise.all([getData<Track>("track"), getData<Market>("market")])
      .then(([tr, mk]) => {
        setT(tr);
        setM(mk);
        const names = Object.keys(tr.arms);
        setArm(q && names.includes(q) ? q : names[0] ?? "A");
      })
      .catch(() => setErr(true));
  }, []);

  if (err) return <Card><p className="text-sm">Couldn&apos;t load the track record from the API. If the server was asleep, reload in a minute.</p></Card>;
  if (!t || !m) return <div className="h-64 rounded-xl border border-border bg-surface animate-pulse" aria-label="Loading" />;

  const names = Object.keys(t.arms);
  const a = t.arms[arm];
  const n = a?.touch?.n ?? 0;
  const cost = `${(t.cost_per_side * 100).toFixed(1)}% per side`;
  const choose = (k: string) => {
    setArm(k);
    window.history.replaceState(null, "", k === names[0] ? window.location.pathname : `?arm=${k}`);
  };
  const edge = edgeText(a?.touch?.edge, a?.touch?.edge_lo, a?.touch?.edge_hi);

  return (
    <div className="space-y-6">
      <TodayTargets m={m} />

      <div className="flex flex-wrap items-center gap-3">
        <div className="inline-flex flex-wrap rounded-lg border border-border bg-surface p-1" role="group" aria-label="Forward-test arm">
          {names.map((k) => (
            <button key={k} type="button" aria-pressed={arm === k} onClick={() => choose(k)}
              className={clsx("rounded-md px-3 py-1.5 text-sm font-medium", arm === k ? "bg-surface-2 text-foreground" : "text-muted hover:text-foreground")}>
              {ARM_LABEL[k] ?? `Arm ${k}`}
            </button>
          ))}
        </div>
        {a && <p className="text-xs text-muted max-w-xl">Rule: {a.rule}. Pre-registered on {day(t.registered)}, before the first row was logged.</p>}
      </div>

      {!a ? <Card><p className="text-sm text-muted">No data for this arm in the latest export.</p></Card> : (
        <>
          {n < MEANINGFUL && (
            <div className="rounded-lg border border-amber/30 bg-amber/10 px-4 py-3 text-sm">
              <strong>Early data — n = {n} resolved target{n === 1 ? "" : "s"}.</strong> Not yet statistically meaningful (needs ~{MEANINGFUL}+).
              {n > 0 && " A few lucky or unlucky days can swing every number here."}
            </div>
          )}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            <Stat label="Trading days logged" value={String(t.trading_days_logged)} ctx={t.start ? `${day(t.start)} to ${day(t.last_logged)}` : "Starts with the first daily run"} />
            <Stat label="Targets issued" value={String(a.issued)}
              ctx={`${a.resolved} resolved, ${a.pending.length} waiting for the next close${a.excluded_logged_late ? `, ${a.excluded_logged_late} excluded (logged late)` : ""}`} />
            <Stat label="Hit rate vs baseline" value={n ? pct(a.touch!.win_rate) : "No resolved targets yet"} tone={edge.tone}
              ctx={n ? `vs ${pct(a.touch!.best_baseline)} same-distance baseline, n = ${n}. Edge ${edge.text}` : "Needs at least one resolved target"} />
            <Stat label="P&L after costs" value={a.pnl ? spct(a.pnl.sum_net) : "No closed trades yet"}
              tone={a.pnl ? (a.pnl.sum_net > 0 ? "green" : a.pnl.sum_net < 0 ? "red" : "default") : "default"}
              ctx={a.pnl ? `${a.pnl.trades} trades, avg ${spct(a.pnl.avg_net, 3)} each. Costs ${cost}, entry at the ${t.primary_entry}. Sum of per-trade returns.` : `Costs ${cost}, entry at the ${t.primary_entry}.`} />
          </div>

          {a.weekly.length > 0 && (
            <Card title="Weekly hit rate" badge={<span className="text-xs text-muted">vs same-distance baseline</span>}>
              <div className="space-y-2">
                {a.weekly.map((w) => (
                  <div key={w.week_end} className="grid grid-cols-[7rem_1fr_9rem] items-center gap-3 text-xs">
                    <span className="text-muted">w/e {day(w.week_end)}</span>
                    <span className="relative h-2.5 rounded bg-surface-2">
                      <span className="absolute inset-y-0 left-0 rounded bg-accent" style={{ width: `${Math.min(100, w.hit_rate * 100)}%` }} />
                      {w.baseline != null && <span className="absolute -inset-y-1 w-0.5 bg-foreground" style={{ left: `${w.baseline * 100}%` }} title="Baseline" />}
                    </span>
                    <span className="font-mono text-right">{pct(w.hit_rate, 0)} vs {pct(w.baseline, 0)}, n = {w.n}</span>
                  </div>
                ))}
              </div>
            </Card>
          )}

          <Card title="Last 20 signals" badge={<span className="text-xs text-muted">Forward-test rows only, never backtest</span>}>
            <Signals a={a} />
            <p className="mt-4 text-xs text-muted">{DISCLAIMER}</p>
          </Card>
        </>
      )}
    </div>
  );
}
