"use client";

import { useMemo, useRef, useState } from "react";

export interface Series {
  name: string;
  color: string; // CSS var, e.g. "var(--s1)"
  points: { x: number; y: number | null }[];
  dash?: string;
}

export interface RefLine {
  y: number;
  label: string;
  color: string;
}

interface Props {
  series: Series[];
  band?: { x: number; lo: number; hi: number }[];
  refLines?: RefLine[];
  marker?: { x: number; y: number; label: string };
  xFormat: (x: number) => string;
  yFormat: (y: number) => string;
  yDomain?: [number, number];
  height?: number;
  ariaLabel: string;
}

const W = 560;
const M = { t: 12, r: 16, b: 28, l: 56 };

function ticks(lo: number, hi: number, n = 4) {
  const step = (hi - lo) / n;
  return Array.from({ length: n + 1 }, (_, i) => lo + i * step);
}

export function LineChart({ series, band, refLines = [], marker, xFormat, yFormat, yDomain, height = 260, ariaLabel }: Props) {
  const ref = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const H = height;
  const xs = useMemo(() => {
    const all = new Set<number>();
    series.forEach((s) => s.points.forEach((p) => all.add(p.x)));
    band?.forEach((b) => all.add(b.x));
    return [...all].sort((a, b) => a - b);
  }, [series, band]);

  if (!xs.length) return <p className="muted small">No data for this selection.</p>;

  const ys: number[] = [];
  series.forEach((s) => s.points.forEach((p) => p.y != null && ys.push(p.y)));
  band?.forEach((b) => ys.push(b.lo, b.hi));
  refLines.forEach((r) => ys.push(r.y));
  let [y0, y1] = yDomain ?? [Math.min(...ys), Math.max(...ys)];
  if (!yDomain) {
    const pad = (y1 - y0) * 0.06 || 1;
    y0 -= pad;
    y1 += pad;
  }
  const x0 = xs[0], x1 = xs[xs.length - 1] === x0 ? x0 + 1 : xs[xs.length - 1];
  const sx = (x: number) => M.l + ((x - x0) / (x1 - x0)) * (W - M.l - M.r);
  const sy = (y: number) => M.t + (1 - (y - y0) / (y1 - y0)) * (H - M.t - M.b);

  const path = (pts: { x: number; y: number | null }[]) => {
    let d = "";
    let pen = false;
    for (const p of pts) {
      if (p.y == null) { pen = false; continue; }
      d += `${pen ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  const bandPath = band?.length
    ? `M${band.map((b) => `${sx(b.x).toFixed(1)},${sy(b.hi).toFixed(1)}`).join("L")}L${[...band].reverse().map((b) => `${sx(b.x).toFixed(1)},${sy(b.lo).toFixed(1)}`).join("L")}Z`
    : "";

  const onMove = (e: React.PointerEvent) => {
    const r = ref.current?.getBoundingClientRect();
    if (!r) return;
    const px = ((e.clientX - r.left) / r.width) * W;
    let best = 0;
    for (let i = 1; i < xs.length; i++) if (Math.abs(sx(xs[i]) - px) < Math.abs(sx(xs[best]) - px)) best = i;
    setHover(best);
  };

  const hx = hover != null ? xs[hover] : null;
  const xt = xs.length > 1 ? ticks(x0, x1, 4) : [x0];
  return (
    <div style={{ position: "relative" }}>
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={ariaLabel}
        onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
        <g className="axis">
          {ticks(y0, y1).map((t) => (
            <g key={t}>
              <line className="grid-l" x1={M.l} x2={W - M.r} y1={sy(t)} y2={sy(t)} />
              <text x={M.l - 8} y={sy(t) + 4} textAnchor="end">{yFormat(t)}</text>
            </g>
          ))}
          {xt.map((t) => (
            <text key={t} x={sx(t)} y={H - 8} textAnchor="middle">{xFormat(t)}</text>
          ))}
        </g>
        {bandPath && <path d={bandPath} fill="var(--band)" stroke="none" />}
        {refLines.map((r) => (
          <g key={r.label}>
            <line x1={M.l} x2={W - M.r} y1={sy(r.y)} y2={sy(r.y)} stroke={r.color} strokeWidth={1.5} strokeDasharray="5 4" />
            <text x={W - M.r} y={sy(r.y) - 5} textAnchor="end" fontSize={11} fill="var(--ink-2)">{r.label}</text>
          </g>
        ))}
        {series.map((s) => (
          <path key={s.name} d={path(s.points)} fill="none" stroke={s.color} strokeWidth={2}
            strokeDasharray={s.dash} strokeLinejoin="round" strokeLinecap="round" />
        ))}
        {marker && (
          <g>
            <circle cx={sx(marker.x)} cy={sy(marker.y)} r={5} fill="var(--sheet)" stroke="var(--ink)" strokeWidth={2} />
            <text x={sx(marker.x) + 9} y={sy(marker.y) + 4} fontSize={11} fill="var(--ink)">{marker.label}</text>
          </g>
        )}
        {hx != null && (
          <g pointerEvents="none">
            <line x1={sx(hx)} x2={sx(hx)} y1={M.t} y2={H - M.b} stroke="var(--ink-3)" strokeWidth={1} />
            {series.map((s) => {
              const p = s.points.find((q) => q.x === hx);
              return p?.y != null ? (
                <circle key={s.name} cx={sx(hx)} cy={sy(p.y)} r={4} fill={s.color} stroke="var(--sheet)" strokeWidth={2} />
              ) : null;
            })}
          </g>
        )}
        <rect x={M.l} y={M.t} width={W - M.l - M.r} height={H - M.t - M.b} fill="transparent" />
      </svg>
      {hx != null && (
        <div className="tip" style={{ left: `${(sx(hx) / W) * 100}%`, top: 0, transform: sx(hx) > W / 2 ? "translateX(-105%)" : "translateX(5%)" }}>
          <div>{xFormat(hx)}</div>
          {series.map((s) => {
            const p = s.points.find((q) => q.x === hx);
            return p?.y != null ? <div key={s.name}>{s.name}: {yFormat(p.y)}</div> : null;
          })}
          {band && (() => {
            const b = band.find((q) => q.x === hx);
            return b ? <div>Range: {yFormat(b.lo)}–{yFormat(b.hi)}</div> : null;
          })()}
        </div>
      )}
    </div>
  );
}
