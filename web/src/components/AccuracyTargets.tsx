"use client";

import { useState } from "react";
import type { Accuracy } from "@/lib/types";
import { NA, num, pct } from "@/lib/format";
import { EdgeText, Empty, EvidenceBar, InfoTip } from "./ui";

const H_LABEL: Record<string, string> = { "1": "1 day", "5": "5 days", "10": "10 days", "21": "21 days" };
const DEFS = {
  A: { label: "A: Target touched", text: "The price reaches the target at any point within the horizon (the day's high for an up target, the low for a down target)." },
  B: { label: "B: Close near target", text: "The close at the end of the horizon lands within ±X of the model's median price." },
  C: { label: "C: Close inside range", text: "The close at the end of the horizon lands inside the model's 80% range." },
} as const;

export const TIPS = {
  baseline: "What you'd get with no model: the hit rate of a target at the same distance (or a range of the same width) on every stock-day of the period.",
  edge: "Win rate minus baseline, in percentage points. Positive means the model adds something over the no-model rule.",
  ci: "95% confidence interval of the edge, by bootstrap over dates. If it excludes 0, the edge is unlikely to be luck.",
  coverage: "Share of stock-days on which the model published a target. Lower coverage means it only speaks when confident.",
};

export function AccuracyTargets({ a }: { a: Accuracy }) {
  const [def, setDef] = useState<"A" | "B" | "C">("A");
  const [period, setPeriod] = useState<"test" | "cv">("test");
  const [x, setX] = useState("x=0.01");
  const hs = Object.keys(a.price_targets).sort((p, q) => Number(p) - Number(q));
  const xs = Object.keys(a.price_targets[hs[0]]?.[period]?.B ?? {});
  return (
    <>
      <div className="toolbar">
        <div className="field">
          Definition
          <div className="seg" role="tablist" aria-label="Win definition">
            {(Object.keys(DEFS) as (keyof typeof DEFS)[]).map((k) => (
              <button key={k} type="button" role="tab" aria-selected={def === k} onClick={() => setDef(k)}>{DEFS[k].label}</button>
            ))}
          </div>
        </div>
        <div className="field">
          Data
          <div className="seg" role="group" aria-label="Period">
            <button type="button" aria-pressed={period === "test"} onClick={() => setPeriod("test")}>Held-out test</button>
            <button type="button" aria-pressed={period === "cv"} onClick={() => setPeriod("cv")}>Cross-validation</button>
          </div>
        </div>
        {def === "B" && xs.length > 0 && (
          <label className="field">
            Within
            <select className="select" value={x} onChange={(e) => setX(e.target.value)}>
              {xs.map((k) => <option key={k} value={k}>±{(Number(k.slice(2)) * 100).toFixed(1)}%</option>)}
            </select>
          </label>
        )}
      </div>
      <p className="small t2" style={{ padding: "10px 16px 0" }}>{DEFS[def].text}{period === "cv" && " Cross-validation is the tuning data; the held-out test is the honest number."}</p>
      <div className="table-wrap">
        <table className="t">
          <thead>
            <tr>
              <th scope="col">Horizon</th>
              <th scope="col" className="r">Win rate</th>
              <th scope="col" className="r"><span style={{ display: "inline-flex", gap: 4 }}>Baseline <InfoTip below text={TIPS.baseline} /></span></th>
              <th scope="col" style={{ minWidth: 140 }}><span className="sr-only">Win rate against baseline</span></th>
              <th scope="col" className="r"><span style={{ display: "inline-flex", gap: 4 }}>Edge (95% CI) <InfoTip below text={`${TIPS.edge} ${TIPS.ci}`} /></span></th>
              <th scope="col" className="r"><span style={{ display: "inline-flex", gap: 4 }}>{def === "A" ? "Coverage" : "n"} {def === "A" && <InfoTip below end text={TIPS.coverage} />}</span></th>
              <th scope="col" className="r">{def === "A" ? "Avg target distance" : def === "B" ? "Avg distance" : "Avg range width"}</th>
              {def === "A" && <th scope="col" className="r">n</th>}
            </tr>
          </thead>
          <tbody>
            {hs.map((h) => {
              const r = a.price_targets[h]?.[period];
              const m = !r ? null : def === "A" ? r.A : def === "B" ? r.B?.[x] : r.C;
              if (!m || !m.n) {
                return (
                  <tr key={h} className="dim">
                    <td>{H_LABEL[h] ?? `${h} days`}</td>
                    <td colSpan={def === "A" ? 7 : 6} className="t2">{m && def === "A" ? "Nothing published: no target cleared its threshold" : "Not available"}</td>
                  </tr>
                );
              }
              const base = def === "C" ? (m as { baseline_flat_same_width: number | null }).baseline_flat_same_width : (m as { best_baseline?: number | null }).best_baseline;
              const extra = def === "A" ? (m as { avg_distance_pct?: number | null }).avg_distance_pct
                : def === "B" ? (m as { avg_distance_pct?: number | null }).avg_distance_pct : (m as { avg_width_pct: number | null }).avg_width_pct;
              return (
                <tr key={h}>
                  <td>{H_LABEL[h] ?? `${h} days`}</td>
                  <td className="r">{pct(m.win_rate)}</td>
                  <td className="r t2">{pct(base)}</td>
                  <td><EvidenceBar label={`${H_LABEL[h]} win rate`} value={m.win_rate} baseline={base} edgeLo={m.edge_lo} edgeHi={m.edge_hi} /></td>
                  <td className="r"><EdgeText edge={m.edge} lo={m.edge_lo} hi={m.edge_hi} /></td>
                  <td className="r">{def === "A" ? pct((m as { coverage: number }).coverage) : num(m.n)}</td>
                  <td className="r">{extra == null ? NA : pct(extra, 2)}</td>
                  {def === "A" && <td className="r">{num(m.n)}</td>}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {hs.length === 0 && <Empty title="Not available">No price-target results in the export.</Empty>}
    </>
  );
}
