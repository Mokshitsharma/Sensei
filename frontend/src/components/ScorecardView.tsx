"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { Card } from "./ui/Card";
import { Badge } from "./ui/Badge";
import { StatTile } from "./ui/StatTile";
import {
  LABEL_LEGEND, NA, PUBLISH_STATUS, SEBI_DISCLAIMER, getForecast, istTime, pct, spct,
  type Benchmark, type LabelRow, type Paper, type PublishedDay, type Scorecard, type Status,
} from "@/lib/forecast";

function LabelTable({ rows }: { rows: LabelRow[] }) {
  return (
    <div className="overflow-x-auto -mx-5">
      <table className="w-full text-sm">
        <thead><tr className="text-left text-xs text-muted border-b border-border">
          <th className="px-5 py-2 font-medium">Label</th><th className="px-3 py-2 font-medium text-right">Calls</th>
          <th className="px-3 py-2 font-medium text-right">Target first</th><th className="px-3 py-2 font-medium text-right">Stop first</th>
          <th className="px-3 py-2 font-medium text-right">1σ target touched</th><th className="px-5 py-2 font-medium text-right">Mean net</th>
        </tr></thead>
        <tbody>{rows.map((r) => (
          <tr key={r.label} className="border-b border-border last:border-0">
            <td className="px-5 py-2">{r.label}</td><td className="px-3 py-2 text-right font-mono">{r.n}</td>
            <td className="px-3 py-2 text-right font-mono">{pct(r.target_first, 1)}</td><td className="px-3 py-2 text-right font-mono">{pct(r.stop_first, 1)}</td>
            <td className="px-3 py-2 text-right font-mono">{pct(r.hit_up, 1)}</td><td className="px-5 py-2 text-right font-mono">{spct(r.mean_net)}</td>
          </tr>))}
        </tbody>
      </table>
    </div>
  );
}

function PublishTimes({ rows }: { rows: PublishedDay[] }) {
  return (
    <div className="overflow-x-auto -mx-5">
      <table className="w-full text-sm">
        <thead><tr className="text-left text-xs text-muted border-b border-border">
          <th className="px-5 py-2 font-medium">Calls from the close of</th><th className="px-3 py-2 font-medium">Published</th>
          <th className="px-3 py-2 font-medium">First session opened</th><th className="px-3 py-2 font-medium text-right">Calls</th>
          <th className="px-5 py-2 font-medium">Status</th>
        </tr></thead>
        <tbody>{rows.map((r) => (
          <tr key={r.signal_date} className="border-b border-border last:border-0">
            <td className="px-5 py-2 font-mono">{r.signal_date}</td><td className="px-3 py-2">{istTime(r.published_at)}</td>
            <td className="px-3 py-2">{istTime(r.first_session_open)}</td><td className="px-3 py-2 text-right font-mono">{r.calls}</td>
            <td className="px-5 py-2"><Badge tone={r.status === "on_time" ? "green" : "amber"}>{PUBLISH_STATUS[r.status]}</Badge></td>
          </tr>))}
        </tbody>
      </table>
    </div>
  );
}

function Calibration({ rows }: { rows: Scorecard["calibration_p_up"] }) {
  const W = 320, H = 220, P = 32;
  const x = (v: number) => P + v * (W - 2 * P);
  const y = (v: number) => H - P - v * (H - 2 * P);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-md" role="img" aria-label="Predicted vs observed chance of reaching the 1-week target">
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="stroke-border" strokeDasharray="4 4" />
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(0)} className="stroke-border" />
      <line x1={x(0)} y1={y(0)} x2={x(0)} y2={y(1)} className="stroke-border" />
      {[0, 0.5, 1].map((t) => (
        <g key={t}>
          <text x={x(t)} y={H - 10} textAnchor="middle" className="fill-muted text-[10px]">{pct(t)}</text>
          <text x={8} y={y(t) + 3} className="fill-muted text-[10px]">{pct(t)}</text>
        </g>
      ))}
      {rows.map((r) => (
        <circle key={r.bin} cx={x(r.mean_p)} cy={y(r.hit_rate)} r={Math.max(3, Math.min(10, Math.sqrt(r.n)))} className="fill-accent/70">
          <title>{`${r.bin}: predicted ${pct(r.mean_p, 1)}, observed ${pct(r.hit_rate, 1)} (${r.n} calls)`}</title>
        </circle>
      ))}
      <text x={W / 2} y={12} textAnchor="middle" className="fill-muted text-[10px]">predicted (x) vs observed (y); on the dashed line = calibrated</text>
    </svg>
  );
}

function Equity({ p }: { p: Paper }) {
  const pts = p.equity;
  if (pts.length < 2) return <p className="text-sm text-muted">The curve appears after the first two sessions.</p>;
  const W = 640, H = 220, P = 30;
  const vals = pts.flatMap((d) => [d.equity, d.nifty ?? d.equity]);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const x = (i: number) => P + (i / (pts.length - 1)) * (W - 2 * P);
  const y = (v: number) => H - P - ((v - lo) / (hi - lo || 1)) * (H - 2 * P);
  const line = (f: (d: Paper["equity"][number]) => number | null) =>
    pts.map((d, i) => (f(d) == null ? "" : `${i ? "L" : "M"}${x(i).toFixed(1)},${y(f(d)!).toFixed(1)}`)).join("");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Paper portfolio vs Nifty 50">
      <path d={line((d) => d.nifty)} className="stroke-muted" fill="none" strokeWidth={1.5} strokeDasharray="5 4" />
      <path d={line((d) => d.equity)} className="stroke-accent" fill="none" strokeWidth={2} />
      <text x={P} y={14} className="fill-muted text-[10px]">solid: paper portfolio · dashed: Nifty 50 (same start)</text>
      <text x={P} y={H - 8} className="fill-muted text-[10px]">{pts[0].date}</text>
      <text x={W - P} y={H - 8} textAnchor="end" className="fill-muted text-[10px]">{pts[pts.length - 1].date}</text>
    </svg>
  );
}

export function ScorecardView() {
  const [sc, setSc] = useState<Scorecard | null>();
  const [paper, setPaper] = useState<Paper | null>();
  const [bm, setBm] = useState<Benchmark | null>();
  const [st, setSt] = useState<Status | null>();
  useEffect(() => {
    getForecast<Scorecard>("scorecard").then(setSc);
    getForecast<Paper>("paper").then(setPaper);
    getForecast<Benchmark>("benchmark").then(setBm);
    getForecast<Status>("status").then(setSt);
  }, []);
  const loading = sc === undefined;

  return (
    <div className="space-y-6">
      {st && (
        <p className="text-xs text-muted">
          Last evening run: {st.finished ?? st.started}{" "}
          {st.ok ? <Badge tone="green">OK</Badge> : <Badge tone="red">had failures</Badge>}{" "}
          {st.published === false && "(no new session to publish)"}
        </p>
      )}
      <Card title="How to read labels">
        <p className="text-sm">{LABEL_LEGEND}</p>
        <ul className="mt-2 list-disc pl-5 text-sm text-muted space-y-0.5">
          <li>Strength 1-5 says how far the stock sits from the middle of today&apos;s ranking, not how big the move will be.</li>
          <li>Probabilities are calibrated on cross-validation: for the 1-week models, predicted and observed hit rates differ by at most 3 percentage points on average (ECE ≤ 0.03; reports/FORECAST_ENGINE.md). The live check is the calibration chart below.</li>
          <li>Reward:risk compares the 1σ target with the ATR stop. Its median is below 1, so a typical stop is further away than the target; read it together with the probability.</li>
        </ul>
      </Card>

      <Card title="Live hit rates by label (1-week calls, net of 0.30% round trip)">
        {loading ? <p className="text-sm text-muted">Loading…</p> : !sc?.scored ? (
          <p className="text-sm text-muted">No call has been scored yet. A call is scored automatically 5 sessions after it is made.</p>
        ) : (
          <>
            <LabelTable rows={sc.by_label} />
            {sc.scored_dates ? (
              <p className="mt-3 text-xs text-muted">
                Only calls published before 09:15 IST on their first trading day: {sc.on_time_dates} of {sc.scored_dates} scored
                dates. All stocks move with the market on the same day, so a handful of dates says little about skill.
              </p>
            ) : null}
          </>
        )}
      </Card>

      {sc?.excluded?.scored ? (
        <Card title={`Void: ${sc.excluded.scored} calls not counted above`}>
          <p className="text-sm text-muted mb-3">
            These calls became public after the market had opened, or their publish time is not confirmed. They are kept
            and scored by the same rules, but nobody could have used them at that open.
          </p>
          <LabelTable rows={sc.excluded.by_label} />
        </Card>
      ) : null}

      {sc?.dates?.length ? <Card title="When each day's calls were published"><PublishTimes rows={sc.dates} /></Card> : null}

      <Card title="Calibration: does “x% chance” come true x% of the time?">
        {sc?.calibration_p_up?.length ? <Calibration rows={sc.calibration_p_up} /> :
          <p className="text-sm text-muted">Shown once live calls have been scored. Cross-validation calibration is in reports/FORECAST_ENGINE.md.</p>}
      </Card>

      <Card title="Paper portfolio vs Nifty 50" badge={<span className="text-xs text-muted">follows Strong Bullish calls, 5 slots, full Indian costs</span>}>
        {paper?.stats?.days ? (
          <>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 mb-4">
              <StatTile label={`Return since ${paper.stats.start}`} value={spct(paper.stats.return)} color={(paper.stats.return ?? 0) >= 0 ? "green" : "red"} />
              <StatTile label="Nifty 50, same dates" value={spct(paper.stats.nifty_return)} />
              <StatTile label="Max drawdown" value={spct(paper.stats.max_drawdown)} color="red" />
              <StatTile label="Closed trades · winners" value={`${paper.stats.trades ?? NA} · ${pct(paper.stats.win_rate)}`} />
            </div>
            <Equity p={paper} />
            {paper.with_late_calls && (
              <p className="mt-2 text-xs text-muted">
                Trades on-time calls only; both lines start at the open of the first day. With the late calls included, which
                could not have been bought at that open, the return would be {spct(paper.with_late_calls.return)}.
              </p>
            )}
          </>
        ) : <p className="text-sm text-muted">No paper trades yet.</p>}
      </Card>

      <Card title={`Sensei vs analysts (last ${bm?.window_days ?? 90} days)`}>
        {bm?.rows?.length ? (
          <div className="overflow-x-auto -mx-5">
            <table className="w-full text-sm">
              <thead><tr className="text-left text-xs text-muted border-b border-border">
                <th className="px-5 py-2 font-medium">Group</th><th className="px-3 py-2 font-medium text-right">Calls</th>
                <th className="px-3 py-2 font-medium text-right">5-day excess</th><th className="px-3 py-2 font-medium text-right">5-day hit</th>
                <th className="px-5 py-2 font-medium text-right">21-day excess</th>
              </tr></thead>
              <tbody>{bm.rows.map((r) => (
                <tr key={r.group} className="border-b border-border last:border-0">
                  <td className="px-5 py-2">{r.group}</td><td className="px-3 py-2 text-right font-mono">{r.calls}</td>
                  <td className="px-3 py-2 text-right font-mono">{spct(r.mean_excess_5)} <span className="text-xs text-muted">n={r.matured_5}</span></td>
                  <td className="px-3 py-2 text-right font-mono">{pct(r.hit_5)}</td>
                  <td className="px-5 py-2 text-right font-mono">{spct(r.mean_excess_21)} <span className="text-xs text-muted">n={r.matured_21}</span></td>
                </tr>))}
              </tbody>
            </table>
          </div>
        ) : <p className="text-sm text-muted">No calls in the window yet. Analyst calls come from publisher feeds that stay off until their terms are reviewed.</p>}
      </Card>

      {sc?.by_stock?.length ? (
        <Card title="By stock">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 text-sm">
            {sc.by_stock.map((r) => (
              <Link key={r.ticker} href={`/stock/${encodeURIComponent(r.ticker)}`} className="rounded-lg border border-border bg-surface-2 px-3 py-2 hover:border-accent">
                <div className="font-medium">{r.ticker.replace(".NS", "")}</div>
                <div className="text-xs text-muted font-mono">{r.n} calls · {pct(r.target_first)} target first · {spct(r.mean_net)}</div>
              </Link>
            ))}
          </div>
        </Card>
      ) : null}
      <p className="text-xs text-muted">{SEBI_DISCLAIMER}</p>
    </div>
  );
}
