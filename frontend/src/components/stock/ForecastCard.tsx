"use client";

import { useEffect, useState } from "react";
import { Card } from "../ui/Card";
import { Badge } from "../ui/Badge";
import { StatTile } from "../ui/StatTile";
import {
  HORIZON_NAME, LABEL_LEGEND, NA, PUBLISH_STATUS, RR_NOTE, SEBI_DISCLAIMER, getForecast, inr, istTime, labelNote, labelTone,
  pct, spct, type CallsLatest, type ForecastCardData, type PublishedDay,
} from "@/lib/forecast";

function Strength({ n }: { n: number }) {
  return (
    <span aria-label={`strength ${n} of 5`} className="font-mono text-sm tracking-widest">
      {"●".repeat(n)}<span className="text-muted">{"○".repeat(5 - n)}</span>
    </span>
  );
}

function Ladder({ c }: { c: ForecastCardData }) {
  const hs = Array.from(new Set(c.ladder.map((r) => r.h))).sort((a, b) => a - b);
  const cell = (h: number, side: "up" | "dn", k: number) => {
    const r = c.ladder.find((x) => x.h === h && x.side === side && x.k === k);
    if (!r) return <td className="px-3 py-2 text-right text-muted">{NA}</td>;
    return (
      <td className="px-3 py-2 text-right font-mono whitespace-nowrap">
        {inr(r.price)}{" "}
        {r.p == null ? <span className="text-xs text-muted" title="This model did not pass the calibration bar">research</span>
          : <span className={side === "up" ? "text-green" : "text-red"}>{pct(r.p)}</span>}
      </td>
    );
  };
  return (
    <div className="overflow-x-auto -mx-5">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-xs text-muted border-b border-border">
            <th className="px-5 py-2 font-medium">Within</th>
            <th className="px-3 py-2 font-medium text-right">Up +1σ</th>
            <th className="px-3 py-2 font-medium text-right">Up +1.5σ</th>
            <th className="px-3 py-2 font-medium text-right">Up +2σ</th>
            <th className="px-3 py-2 font-medium text-right">Down −1σ</th>
            <th className="px-3 py-2 font-medium text-right">Down −1.5σ</th>
            <th className="px-3 py-2 font-medium text-right">Down −2σ</th>
          </tr>
        </thead>
        <tbody>
          {hs.map((h) => (
            <tr key={h} className="border-b border-border last:border-0">
              <td className="px-5 py-2 font-medium whitespace-nowrap">{HORIZON_NAME[h] ?? `${h} sessions`}</td>
              {cell(h, "up", 1)}{cell(h, "up", 1.5)}{cell(h, "up", 2)}
              {cell(h, "dn", 1)}{cell(h, "dn", 1.5)}{cell(h, "dn", 2)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ForecastCard({ ticker }: { ticker: string }) {
  const [data, setData] = useState<CallsLatest | null | undefined>(undefined);
  const [days, setDays] = useState<PublishedDay[]>([]);
  useEffect(() => {
    getForecast<CallsLatest>("calls_latest").then(setData);
    getForecast<{ rows: PublishedDay[] }>("publications").then((p) => setDays(p?.rows ?? []));
  }, []);
  const c = data?.stocks.find((s) => s.ticker === ticker);
  const day = days.find((d) => d.signal_date === c?.signal_date.slice(0, 10));

  return (
    <Card
      className="mt-6"
      title={<>Forecast <Badge tone="amber">Calibrated research, live since its first call</Badge></>}
      badge={<span className="text-xs text-muted">{c ? `as of close, ${c.signal_date}${day?.published_at ? ` · published ${istTime(day.published_at)}` : ""}` : ""}</span>}
    >
      {data === undefined ? (
        <p className="text-sm text-muted">Loading…</p>
      ) : !c ? (
        <p className="text-sm text-muted">No forecast published for this stock yet. Calls are made each evening after the close.</p>
      ) : (
        <div className="space-y-5">
          {day && day.status !== "on_time" && (
            <p className="text-sm"><Badge tone="amber">{PUBLISH_STATUS[day.status]}</Badge> This forecast is not counted in the live score.</p>
          )}
          <div className="flex flex-wrap items-center gap-3">
            <span title={LABEL_LEGEND} className="cursor-help"><Badge tone={labelTone(c.label)}>{c.label}</Badge></span>
            <Strength n={c.strength} />
            <span className="text-sm">{c.label_note ?? labelNote(c.label)}</span>
          </div>
          <p className="text-xs text-muted -mt-3">{LABEL_LEGEND}</p>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <StatTile label={`Target in 1 week (${pct(c.p_up)} chance)`} value={inr(c.target)} color="green" />
            <StatTile label={`Down level (${pct(c.p_dn)} chance)`} value={inr(c.down_level)} color="red" />
            <StatTile label="Stop-loss (1 × ATR × √5)" value={inr(c.stop)} />
            <StatTile label="Target before stop · reward:risk" value={`${pct(c.p_tb)} · ${c.reward_risk == null ? NA : c.reward_risk.toFixed(2)}`} />
          </div>
          {c.reward_risk != null && c.reward_risk < 1 && (
            <p className="text-xs text-muted -mt-2">{c.rr_note ?? RR_NOTE}</p>
          )}
          <div>
            <div className="text-xs font-medium text-muted mb-2">Target ladder: chance the price touches each level within the period</div>
            <Ladder c={c} />
          </div>
          <div>
            <div className="text-xs font-medium text-muted mb-1">Why (largest model contributions)</div>
            <ul className="list-disc pl-5 text-sm space-y-0.5">{c.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
          </div>
          {c.track_record_cv?.n ? (
            <p className="text-sm">
              <span className="text-muted">Track record for {c.label} on this stock (cross-validation, before costs): </span>
              {c.track_record_cv.n.toLocaleString("en-IN")} past calls, worked {pct(c.track_record_cv.worked)}, mean excess{" "}
              {spct(c.track_record_cv.mean_excess)} vs. the 58-stock average.
            </p>
          ) : null}
          <p className="text-xs text-muted">Model {c.model_id}. Probabilities shown only for models that passed the calibration bar; others are marked “research”.</p>
        </div>
      )}
      <p className="mt-4 text-xs text-muted">{SEBI_DISCLAIMER}</p>
    </Card>
  );
}
