"use client";

import { useState } from "react";
import { date, pct, spct } from "@/lib/format";

const W = 640;
const PAD = { l: 48, r: 12, t: 12, b: 26 };

function ticks(lo: number, hi: number, n = 4): number[] {
  if (lo === hi) return [lo];
  const step = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(step));
  const s = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((m) => m >= step) ?? step;
  const out = [];
  for (let v = Math.ceil(lo / s) * s; v <= hi + 1e-12; v += s) out.push(Number(v.toFixed(10)));
  return out;
}

/** Cumulative P&L line with a zero line. y values are fractions (0.01 = 1%). */
export function EquityChart({ points, label }: { points: { date: string; y: number }[]; label: string }) {
  const [hi, setHi] = useState<number | null>(null);
  const H = 200;
  if (!points.length) return null;
  const ys = points.map((p) => p.y);
  let y0 = Math.min(0, ...ys);
  let y1 = Math.max(0, ...ys);
  if (y0 === y1) { y0 -= 0.005; y1 += 0.005; }
  const padY = (y1 - y0) * 0.1;
  y0 -= padY; y1 += padY;
  const X = (i: number) => PAD.l + (points.length === 1 ? (W - PAD.l - PAD.r) / 2 : (i / (points.length - 1)) * (W - PAD.l - PAD.r));
  const Y = (v: number) => PAD.t + (1 - (v - y0) / (y1 - y0)) * (H - PAD.t - PAD.b);
  const d = points.map((p, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(p.y).toFixed(1)}`).join("");
  const tk = ticks(y0, y1);
  const last = points[points.length - 1];
  const sel = hi != null ? points[hi] : null;
  return (
    <div style={{ position: "relative" }}>
      <svg className="svg-chart" viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label={`${label}: ${points.length} points from ${date(points[0].date)} to ${date(last.date)}, latest ${spct(last.y)}`}
        onMouseLeave={() => setHi(null)}
        onMouseMove={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const x = ((e.clientX - r.left) / r.width) * W;
          let best = 0;
          points.forEach((_, i) => { if (Math.abs(X(i) - x) < Math.abs(X(best) - x)) best = i; });
          setHi(best);
        }}>
        <g className="grid">
          {tk.map((v) => <line key={v} x1={PAD.l} x2={W - PAD.r} y1={Y(v)} y2={Y(v)} />)}
        </g>
        {tk.map((v) => <text key={v} x={PAD.l - 6} y={Y(v) + 4} textAnchor="end">{`${(v * 100).toFixed(1)}%`}</text>)}
        <line className="zero" x1={PAD.l} x2={W - PAD.r} y1={Y(0)} y2={Y(0)} />
        <text x={PAD.l} y={H - 6}>{date(points[0].date, false)}</text>
        <text x={W - PAD.r} y={H - 6} textAnchor="end">{date(last.date, false)}</text>
        <path d={d} fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinejoin="round" />
        {points.length <= 40 && points.map((p, i) => (
          <circle key={i} cx={X(i)} cy={Y(p.y)} r={2.5} fill="var(--accent)" />
        ))}
        {sel && hi != null && (
          <>
            <line x1={X(hi)} x2={X(hi)} y1={PAD.t} y2={H - PAD.b} stroke="var(--border-strong)" />
            <circle cx={X(hi)} cy={Y(sel.y)} r={4} fill="var(--accent)" stroke="var(--surface)" strokeWidth="2" />
          </>
        )}
      </svg>
      {sel && hi != null && (
        <div className="chart-tip num" style={{ left: `${(X(hi) / W) * 100}%`, top: `${(Y(sel.y) / H) * 100}%` }}>
          {date(sel.date)}: {spct(sel.y)}
        </div>
      )}
    </div>
  );
}

/** Weekly hit rate bars against each week's same-distance baseline (tick). */
export function WeeklyBars({ weeks }: { weeks: { week_end: string; n: number; hit_rate: number; baseline: number | null }[] }) {
  const [hi, setHi] = useState<number | null>(null);
  const H = 200;
  if (!weeks.length) return null;
  const bw = Math.min(48, (W - PAD.l - PAD.r) / weeks.length - 8);
  const X = (i: number) => PAD.l + ((i + 0.5) / weeks.length) * (W - PAD.l - PAD.r);
  const Y = (v: number) => PAD.t + (1 - v) * (H - PAD.t - PAD.b);
  const sel = hi != null ? weeks[hi] : null;
  return (
    <div style={{ position: "relative" }}>
      <svg className="svg-chart" viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label={`Weekly hit rate: ${weeks.map((w) => `week ending ${date(w.week_end)} ${pct(w.hit_rate, 0)} of ${w.n}, baseline ${pct(w.baseline, 0)}`).join("; ")}`}>
        <g className="grid">
          {[0, 0.25, 0.5, 0.75, 1].map((v) => <line key={v} x1={PAD.l} x2={W - PAD.r} y1={Y(v)} y2={Y(v)} />)}
        </g>
        {[0, 0.5, 1].map((v) => <text key={v} x={PAD.l - 6} y={Y(v) + 4} textAnchor="end">{`${v * 100}%`}</text>)}
        {weeks.map((w, i) => (
          <g key={w.week_end} onMouseEnter={() => setHi(i)} onMouseLeave={() => setHi(null)}>
            <rect x={X(i) - bw / 2 - 4} y={PAD.t} width={bw + 8} height={H - PAD.t - PAD.b} fill="transparent" />
            <rect x={X(i) - bw / 2} y={Y(w.hit_rate)} width={bw} height={Y(0) - Y(w.hit_rate)} rx={2}
              fill={hi === i ? "var(--accent)" : "color-mix(in srgb, var(--accent) 70%, transparent)"} />
            {w.baseline != null && (
              <line x1={X(i) - bw / 2 - 3} x2={X(i) + bw / 2 + 3} y1={Y(w.baseline)} y2={Y(w.baseline)} stroke="var(--text)" strokeWidth="2" strokeDasharray="4 2" />
            )}
            {weeks.length <= 16 && <text x={X(i)} y={H - 6} textAnchor="middle">{date(w.week_end, false)}</text>}
          </g>
        ))}
      </svg>
      {sel && hi != null && (
        <div className="chart-tip num" style={{ left: `${(X(hi) / W) * 100}%`, top: `${(Y(sel.hit_rate) / H) * 100}%` }}>
          Week to {date(sel.week_end)}: {pct(sel.hit_rate, 0)} of {sel.n} vs {pct(sel.baseline, 0)} baseline
        </div>
      )}
    </div>
  );
}
