"use client";

// Sensei's own price chart: canvas, no chart library, no TradingView on load.
// Two layers: the base (price, levels, overlays) redraws only when data,
// period, size or theme change; the top layer holds the crosshair, so moving
// the pointer costs one small redraw.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import clsx from "clsx";
import type { Bar, Level, Levels } from "@/lib/app";
import { day, inr, spct } from "@/lib/app";

export type Overlay = {
  entry?: [number, number] | null;
  target?: number | null;
  stop?: number | null;
  range80?: { low: number; high: number } | null;
  label?: string;
};

const PERIODS = [
  { key: "1D", n: 1 }, { key: "1W", n: 5 }, { key: "1M", n: 21 }, { key: "3M", n: 63 },
  { key: "6M", n: 126 }, { key: "1Y", n: 252 }, { key: "5Y", n: 100000 },
] as const;
type PeriodKey = (typeof PERIODS)[number]["key"];

const AXIS_W = 70;
const PAD_T = 14;
const PAD_B = 26;

type Zone = { kind: "support" | "resistance"; rank: number; level: Level };

function css(name: string, fallback: string) {
  if (typeof window === "undefined") return fallback;
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

function rgba(hex: string, a: number) {
  const h = hex.replace("#", "");
  if (h.length !== 6) return hex;
  const n = parseInt(h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

export function levelSentence(z: Zone): string {
  const p = inr(z.level.price);
  const n = z.level.touches;
  return z.kind === "support"
    ? `Support ${p}: price bounced up from here ${n} time${n === 1 ? "" : "s"}. Buyers have stepped in near this level before.`
    : `Resistance ${p}: price turned down here ${n} time${n === 1 ? "" : "s"}. Sellers have stepped in near this level before.`;
}

export function SenseiChart({ bars, levels, overlay, ticker }: { bars: Bar[]; levels: Levels; overlay?: Overlay | null; ticker: string }) {
  const wrap = useRef<HTMLDivElement>(null);
  const base = useRef<HTMLCanvasElement>(null);
  const top = useRef<HTMLCanvasElement>(null);
  const [period, setPeriod] = useState<PeriodKey>("6M");
  const [kind, setKind] = useState<"area" | "candles">("area");
  const [showLevels, setShowLevels] = useState(true);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [theme, setTheme] = useState(0);
  const [hover, setHover] = useState<{ i: number; x: number; y: number } | null>(null);
  const [tip, setTip] = useState<{ z: Zone; x: number; y: number } | null>(null);
  const [focusZone, setFocusZone] = useState<string | null>(null);

  const shown = useMemo(() => {
    const n = PERIODS.find((p) => p.key === period)!.n;
    return bars.slice(-n);
  }, [bars, period]);
  const first = shown[0];
  const last = shown[shown.length - 1];
  const startRef = period === "1D" ? (bars[bars.length - 2]?.[4] ?? first?.[1]) : first?.[4];
  const change = last && startRef ? last[4] / startRef - 1 : 0;
  const up = change >= 0;

  const zones: Zone[] = useMemo(() => [
    ...levels.supports.map((level, i) => ({ kind: "support" as const, rank: i + 1, level })),
    ...levels.resistances.map((level, i) => ({ kind: "resistance" as const, rank: i + 1, level })),
  ], [levels]);

  // Price range: visible bars, the nearest support/resistance and any overlay,
  // so a beginner always sees where the closest levels are.
  const scale = useMemo(() => {
    if (!shown.length || !size.w) return null;
    let lo = Math.min(...shown.map((b) => b[3]));
    let hi = Math.max(...shown.map((b) => b[2]));
    const extra: number[] = [];
    if (showLevels) {
      if (levels.supports[0]) extra.push(levels.supports[0].price);
      if (levels.resistances[0]) extra.push(levels.resistances[0].price);
    }
    if (overlay) {
      extra.push(...[overlay.target, overlay.stop, overlay.entry?.[0], overlay.entry?.[1], overlay.range80?.low, overlay.range80?.high]
        .filter((v): v is number => v != null));
    }
    for (const v of extra) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const pad = (hi - lo) * 0.06 || hi * 0.01;
    lo -= pad; hi += pad;
    const rightRoom = overlay?.range80 ? 96 : 12;
    const plotW = size.w - AXIS_W - rightRoom;
    const plotH = size.h - PAD_T - PAD_B;
    const n = period === "1D" ? 1 : shown.length;
    const step = plotW / Math.max(n, 1);
    return {
      lo, hi, plotW, plotH, step, rightRoom,
      x: (i: number) => (period === "1D" ? plotW / 2 : step * i + step / 2),
      y: (p: number) => PAD_T + (1 - (p - lo) / (hi - lo)) * plotH,
      p: (y: number) => lo + (1 - (y - PAD_T) / plotH) * (hi - lo),
    };
  }, [shown, size, levels, showLevels, overlay, period]);

  // size + theme observers
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    const mo = new MutationObserver(() => setTheme((t) => t + 1));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
    return () => { ro.disconnect(); mo.disconnect(); };
  }, []);

  const prep = (c: HTMLCanvasElement | null) => {
    if (!c || !size.w) return null;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(size.w * dpr);
    c.height = Math.round(size.h * dpr);
    c.style.width = `${size.w}px`;
    c.style.height = `${size.h}px`;
    const g = c.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, size.w, size.h);
    return g;
  };

  // base layer
  useEffect(() => {
    const g = prep(base.current);
    if (!g || !scale || !shown.length) return;
    const C = {
      green: css("--green", "#5cc28a"), red: css("--red", "#e5675a"), accent: css("--accent", "#f0b43c"),
      muted: css("--muted", "#8a8a8a"), border: css("--border", "#2a2a2a"), fg: css("--foreground", "#e5e5e5"),
      surface: css("--surface", "#171717"),
    };
    const font = `11px ${css("--font-geist-mono", "ui-monospace")}, ui-monospace, monospace`;
    const { x, y, plotW, lo, hi, step } = scale;
    g.font = font;

    // grid + price axis
    const ticks = 5;
    g.strokeStyle = C.border;
    g.lineWidth = 1;
    g.fillStyle = C.muted;
    g.textAlign = "left";
    g.textBaseline = "middle";
    for (let k = 0; k <= ticks; k++) {
      const p = lo + ((hi - lo) * k) / ticks;
      const yy = Math.round(y(p)) + 0.5;
      g.globalAlpha = 0.5;
      g.beginPath(); g.moveTo(0, yy); g.lineTo(plotW + scale.rightRoom, yy); g.stroke();
      g.globalAlpha = 1;
      g.fillText(inr(p, p > 1000 ? 0 : 2), plotW + scale.rightRoom + 6, yy);
    }

    // date axis
    g.textAlign = "center";
    g.textBaseline = "alphabetic";
    if (period !== "1D") {
      const labels = Math.min(5, shown.length);
      for (let k = 0; k < labels; k++) {
        const i = Math.round((k * (shown.length - 1)) / Math.max(labels - 1, 1));
        g.fillText(day(shown[i][0], period === "5Y" || period === "1Y"), Math.min(Math.max(x(i), 30), plotW - 30), size.h - 8);
      }
    }

    // support / resistance zones
    if (showLevels) {
      for (const z of zones) {
        const p = z.level.price;
        if (p < lo || p > hi) continue;
        const half = Math.max(3, (y(p * 0.998) - y(p * 1.002)) / 2);
        const col = z.kind === "support" ? C.green : C.red;
        const strength = Math.min(z.level.touches, 10);
        const focused = focusZone === `${z.kind}-${z.rank}`;
        const nearest = z.rank === 1;
        g.fillStyle = rgba(col, (nearest ? 0.16 : 0.08) + strength * 0.012 + (focused ? 0.12 : 0));
        g.fillRect(0, y(p) - half, plotW + scale.rightRoom, half * 2);
        if (nearest || focused) {
          g.strokeStyle = rgba(col, 0.7);
          g.setLineDash([]);
          g.beginPath(); g.moveTo(0, Math.round(y(p)) + 0.5); g.lineTo(plotW + scale.rightRoom, Math.round(y(p)) + 0.5); g.stroke();
        }
        const tag = `${z.kind === "support" ? "S" : "R"}${z.rank} ${inr(p)}`;
        g.textAlign = "left";
        g.textBaseline = "middle";
        g.font = `${nearest ? "600 " : ""}${font}`;
        const tw = g.measureText(tag).width;
        const dots = Math.min(5, Math.max(1, Math.round(z.level.touches / 2)));
        g.fillStyle = rgba(C.surface, 0.85);
        g.fillRect(4, y(p) - 8, tw + 12 + dots * 6, 16);
        g.fillStyle = col;
        g.fillText(tag, 8, y(p));
        for (let d = 0; d < dots; d++) {
          g.beginPath(); g.arc(14 + tw + d * 6, y(p), 2, 0, Math.PI * 2); g.fill();
        }
        g.font = font;
      }
    }

    // price
    const col = up ? C.green : C.red;
    if (period === "1D") {
      const b = bars[bars.length - 1];
      const cx = x(0);
      const bw = Math.min(60, plotW / 6);
      const bull = b[4] >= b[1];
      g.strokeStyle = bull ? C.green : C.red;
      g.fillStyle = bull ? C.green : C.red;
      g.lineWidth = 2;
      g.beginPath(); g.moveTo(cx, y(b[2])); g.lineTo(cx, y(b[3])); g.stroke();
      g.fillRect(cx - bw / 2, Math.min(y(b[1]), y(b[4])), bw, Math.max(2, Math.abs(y(b[1]) - y(b[4]))));
      g.fillStyle = C.fg;
      g.textAlign = "left";
      g.textBaseline = "middle";
      const lab = [["Open", b[1]], ["High", b[2]], ["Low", b[3]], ["Close", b[4]]] as const;
      for (const [name, v] of lab) g.fillText(`${name} ${inr(v)}`, cx + bw / 2 + 14, y(v));
    } else if (kind === "area") {
      g.beginPath();
      shown.forEach((b, i) => (i ? g.lineTo(x(i), y(b[4])) : g.moveTo(x(i), y(b[4]))));
      g.strokeStyle = col;
      g.lineWidth = 2;
      g.lineJoin = "round";
      g.stroke();
      g.lineTo(x(shown.length - 1), PAD_T + scale.plotH);
      g.lineTo(x(0), PAD_T + scale.plotH);
      g.closePath();
      const grad = g.createLinearGradient(0, PAD_T, 0, PAD_T + scale.plotH);
      grad.addColorStop(0, rgba(col, 0.22));
      grad.addColorStop(1, rgba(col, 0));
      g.fillStyle = grad;
      g.fill();
    } else {
      const bw = Math.max(1, step * 0.7);
      shown.forEach((b, i) => {
        const bull = b[4] >= b[1];
        g.strokeStyle = g.fillStyle = bull ? C.green : C.red;
        g.lineWidth = 1;
        const cx = Math.round(x(i)) + 0.5;
        g.beginPath(); g.moveTo(cx, y(b[2])); g.lineTo(cx, y(b[3])); g.stroke();
        g.fillRect(x(i) - bw / 2, Math.min(y(b[1]), y(b[4])), bw, Math.max(1, Math.abs(y(b[1]) - y(b[4]))));
      });
    }

    // unlocked prediction overlays
    if (overlay) {
      const line = (p: number, color: string, text: string) => {
        g.strokeStyle = color;
        g.lineWidth = 1.5;
        g.setLineDash([6, 4]);
        g.beginPath(); g.moveTo(0, y(p)); g.lineTo(plotW, y(p)); g.stroke();
        g.setLineDash([]);
        g.font = `600 ${font}`;
        const tw = g.measureText(text).width;
        g.fillStyle = rgba(C.surface, 0.9);
        g.fillRect(plotW - tw - 10, y(p) - 9, tw + 8, 18);
        g.fillStyle = color;
        g.textAlign = "right";
        g.textBaseline = "middle";
        g.fillText(text, plotW - 6, y(p));
        g.font = font;
      };
      if (overlay.entry) {
        g.fillStyle = rgba(C.accent, 0.12);
        g.fillRect(0, y(overlay.entry[1]), plotW, y(overlay.entry[0]) - y(overlay.entry[1]));
        line(overlay.entry[1], C.accent, `Entry zone ${inr(overlay.entry[0])}–${inr(overlay.entry[1])}`);
      }
      if (overlay.target != null) line(overlay.target, C.green, `Target ${inr(overlay.target)}`);
      if (overlay.stop != null) line(overlay.stop, C.red, `Stop ${inr(overlay.stop)}`);
      if (overlay.range80) {
        const r = overlay.range80;
        const bx = plotW + 18;
        g.strokeStyle = C.accent;
        g.fillStyle = rgba(C.accent, 0.14);
        g.lineWidth = 2;
        g.fillRect(bx, y(r.high), 10, y(r.low) - y(r.high));
        g.beginPath(); g.moveTo(bx, y(r.high)); g.lineTo(bx + 10, y(r.high)); g.lineTo(bx + 10, y(r.low)); g.lineTo(bx, y(r.low)); g.stroke();
        g.fillStyle = C.fg;
        g.textAlign = "left";
        g.textBaseline = "middle";
        g.fillText(inr(r.high, 0), bx + 14, y(r.high));
        g.fillText(inr(r.low, 0), bx + 14, y(r.low));
        g.fillStyle = C.muted;
        g.fillText("80%", bx + 14, (y(r.high) + y(r.low)) / 2);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scale, shown, kind, showLevels, zones, overlay, theme, focusZone, period, up]);

  // crosshair layer
  useEffect(() => {
    const g = prep(top.current);
    if (!g || !scale || !hover || period === "1D") return;
    const fg = css("--foreground", "#e5e5e5");
    g.strokeStyle = rgba(fg.startsWith("#") ? fg : "#888888", 0.45);
    g.setLineDash([3, 3]);
    g.lineWidth = 1;
    const cx = Math.round(scale.x(hover.i)) + 0.5;
    g.beginPath(); g.moveTo(cx, PAD_T); g.lineTo(cx, PAD_T + scale.plotH); g.stroke();
    const cy = Math.round(hover.y) + 0.5;
    g.beginPath(); g.moveTo(0, cy); g.lineTo(scale.plotW + scale.rightRoom, cy); g.stroke();
    g.setLineDash([]);
    g.fillStyle = css("--accent", "#f0b43c");
    g.beginPath(); g.arc(scale.x(hover.i), scale.y(shown[hover.i][4]), 4, 0, Math.PI * 2); g.fill();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hover, scale, shown, period]);

  const locate = useCallback((clientX: number, clientY: number) => {
    const el = wrap.current;
    if (!el || !scale || !shown.length) return;
    const r = el.getBoundingClientRect();
    const px = clientX - r.left;
    const py = clientY - r.top;
    const i = Math.max(0, Math.min(shown.length - 1, Math.floor(px / scale.step)));
    setHover(period === "1D" ? null : { i, x: px, y: Math.max(PAD_T, Math.min(PAD_T + scale.plotH, py)) });
    let hit: Zone | null = null;
    if (showLevels) {
      for (const z of zones) {
        const yy = scale.y(z.level.price);
        if (Math.abs(py - yy) <= Math.max(6, (scale.y(z.level.price * 0.998) - scale.y(z.level.price * 1.002)) / 2)) { hit = z; break; }
      }
    }
    setTip(hit ? { z: hit, x: px, y: py } : null);
  }, [scale, shown, zones, showLevels, period]);

  const point = hover ? shown[hover.i] : last;
  const pointChange = point && startRef ? point[4] / startRef - 1 : null;

  return (
    <div>
      <div className="flex flex-wrap items-center gap-2 px-3 pt-3">
        <div className="inline-flex rounded-lg border border-border p-0.5" role="group" aria-label="Chart period">
          {PERIODS.map((p) => (
            <button key={p.key} type="button" aria-pressed={period === p.key} onClick={() => { setPeriod(p.key); setHover(null); }}
              className={clsx("rounded-md px-2.5 py-1 text-xs font-semibold", period === p.key ? "bg-surface-2 text-foreground" : "text-muted hover:text-foreground")}>
              {p.key}
            </button>
          ))}
        </div>
        <div className="inline-flex rounded-lg border border-border p-0.5" role="group" aria-label="Chart type">
          {(["area", "candles"] as const).map((k) => (
            <button key={k} type="button" aria-pressed={kind === k} onClick={() => setKind(k)} disabled={period === "1D"}
              className={clsx("rounded-md px-2.5 py-1 text-xs font-semibold disabled:opacity-40", kind === k ? "bg-surface-2 text-foreground" : "text-muted hover:text-foreground")}>
              {k === "area" ? "Line" : "Candles"}
            </button>
          ))}
        </div>
        <label className="ml-auto inline-flex cursor-pointer items-center gap-2 text-xs text-muted">
          <input type="checkbox" checked={showLevels} onChange={(e) => setShowLevels(e.target.checked)} className="accent-[var(--accent)]" />
          Show levels
        </label>
      </div>

      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1 px-4 pt-3 font-mono text-sm" aria-live="off">
        <span className="text-muted">{point ? day(point[0]) : ""}</span>
        <span className="text-base font-semibold">{inr(point?.[4])}</span>
        <span className={clsx((pointChange ?? 0) >= 0 ? "text-green" : "text-red")}>
          {spct(pointChange)} <span className="text-muted">{period === "1D" ? "vs previous close" : `since ${day(first?.[0], period === "5Y")}`}</span>
        </span>
      </div>

      <div ref={wrap} className="relative h-[300px] sm:h-[360px] touch-none select-none"
        role="img"
        aria-label={`${ticker} daily price, ${period}: ${spct(change)} from ${inr(startRef)} to ${inr(last?.[4])}. ${showLevels ? `${levels.supports.length} support and ${levels.resistances.length} resistance levels shown.` : ""}`}
        onPointerMove={(e) => locate(e.clientX, e.clientY)}
        onPointerDown={(e) => { (e.target as Element).setPointerCapture?.(e.pointerId); locate(e.clientX, e.clientY); }}
        onPointerLeave={(e) => { if (e.pointerType === "mouse") { setHover(null); setTip(null); } }}>
        <canvas ref={base} className="absolute inset-0" />
        <canvas ref={top} className="absolute inset-0" />
        {tip && (
          <div role="tooltip" className="pointer-events-none absolute z-10 max-w-[260px] rounded-lg border border-border bg-surface px-3 py-2 text-xs leading-relaxed shadow-lg"
            style={{ left: Math.min(Math.max(tip.x - 130, 4), Math.max(4, size.w - 264)), top: tip.y > size.h / 2 ? tip.y - 84 : tip.y + 14 }}>
            {levelSentence(tip.z)}
          </div>
        )}
      </div>

      {showLevels && zones.length > 0 && (
        <ul className="flex flex-wrap gap-2 px-3 pb-3 pt-1" aria-label="Support and resistance levels">
          {zones.map((z) => {
            const id = `${z.kind}-${z.rank}`;
            return (
              <li key={id}>
                <button type="button" title={levelSentence(z)} aria-label={levelSentence(z)}
                  onMouseEnter={() => setFocusZone(id)} onMouseLeave={() => setFocusZone(null)}
                  onFocus={() => setFocusZone(id)} onBlur={() => setFocusZone(null)}
                  onClick={() => setFocusZone((f) => (f === id ? null : id))}
                  className={clsx("rounded-md border px-2 py-1 font-mono text-xs",
                    z.kind === "support" ? "border-green/30 text-green" : "border-red/30 text-red", focusZone === id && "bg-surface-2")}>
                  {z.kind === "support" ? "S" : "R"}{z.rank} {inr(z.level.price)}
                  <span className="ml-1.5 text-muted">{z.level.touches}×</span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
      {focusZone && (() => {
        const z = zones.find((x) => `${x.kind}-${x.rank}` === focusZone);
        return z ? <p className="px-4 pb-3 text-xs text-muted">{levelSentence(z)}</p> : null;
      })()}
    </div>
  );
}
