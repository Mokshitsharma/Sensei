"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { Level, Range } from "@/lib/types";
import { date, inr } from "@/lib/format";
import { Skeleton } from "./ui";

type Bar = [string, number, number, number, number];
const SPANS = [
  { key: "1M", n: 21 },
  { key: "3M", n: 63 },
  { key: "6M", n: 126 },
  { key: "1Y", n: 252 },
] as const;

function nextWeekday(iso: string): string {
  const d = new Date(`${iso}T00:00:00Z`);
  do d.setUTCDate(d.getUTCDate() + 1);
  while (d.getUTCDay() === 0 || d.getUTCDay() === 6);
  return d.toISOString().slice(0, 10);
}

function alpha(hex: string, a: number): string {
  const h = hex.replace("#", "");
  if (h.length !== 6) return hex;
  const n = parseInt(h, 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
}

function tokens() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n: string) => cs.getPropertyValue(n).trim();
  return {
    bg: v("--surface"), text: v("--text-2"), grid: v("--grid"), border: v("--border"), accent: v("--accent"),
    pos: v("--positive"), neg: v("--negative"), textMain: v("--text"), font: v("--font-num") || "monospace",
  };
}

export function PriceChart({ bars, supports, resistances, range80, asOf }: {
  bars: Bar[]; supports: Level[]; resistances: Level[]; range80: Range | null; asOf: string;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [span, setSpan] = useState<(typeof SPANS)[number]["key"]>("6M");
  const [kind, setKind] = useState<"candles" | "line">("candles");
  const [ready, setReady] = useState(false);
  const [hover, setHover] = useState<Bar | null>(null);
  const [theme, setTheme] = useState(0);
  const shown = useMemo(() => bars.slice(-(SPANS.find((s) => s.key === span)?.n ?? 126)), [bars, span]);
  const last = bars[bars.length - 1];

  useEffect(() => {
    const on = () => setTheme((t) => t + 1);
    window.addEventListener("sensei-theme", on);
    return () => window.removeEventListener("sensei-theme", on);
  }, []);

  useEffect(() => {
    const el = box.current;
    if (!el || !shown.length) return;
    let disposed = false;
    let cleanup = () => {};
    import("lightweight-charts").then((LC) => {
      if (disposed || !el) return;
      const c = tokens();
      const chart = LC.createChart(el, {
        autoSize: true,
        layout: { background: { type: LC.ColorType.Solid, color: c.bg }, textColor: c.text, fontFamily: c.font, fontSize: 11 },
        grid: { vertLines: { color: c.grid }, horzLines: { color: c.grid } },
        rightPriceScale: { borderColor: c.border, scaleMargins: { top: 0.08, bottom: 0.08 } },
        timeScale: { borderColor: c.border, rightOffset: 4, fixLeftEdge: true, lockVisibleTimeRangeOnResize: true },
        crosshair: { mode: LC.CrosshairMode.Normal },
        localization: { priceFormatter: (p: number) => inr(p) },
        handleScroll: false,
        handleScale: false,
      });
      const data = shown.map(([t, o, h, l, cl]) => ({ time: t, open: o, high: h, low: l, close: cl }));
      const main =
        kind === "candles"
          ? chart.addSeries(LC.CandlestickSeries, {
              upColor: c.pos, downColor: c.neg, borderUpColor: c.pos, borderDownColor: c.neg, wickUpColor: c.pos, wickDownColor: c.neg,
              priceLineVisible: false, lastValueVisible: true,
            })
          : chart.addSeries(LC.LineSeries, { color: c.textMain, lineWidth: 2, priceLineVisible: false, lastValueVisible: true });
      if (kind === "candles") main.setData(data);
      else main.setData(data.map((d) => ({ time: d.time, value: d.close })));

      supports.forEach((s, i) =>
        main.createPriceLine({ price: s.price, color: c.pos, lineWidth: 1, lineStyle: LC.LineStyle.Dotted, axisLabelVisible: true, title: `S${i + 1}` }),
      );
      resistances.forEach((s, i) =>
        main.createPriceLine({ price: s.price, color: c.neg, lineWidth: 1, lineStyle: LC.LineStyle.Dotted, axisLabelVisible: true, title: `R${i + 1}` }),
      );

      // Estimated next-day range, drawn after the last bar from the last close
      const t0 = shown[shown.length - 1][0];
      const c0 = shown[shown.length - 1][4];
      const t1 = nextWeekday(t0);
      const band = (r: Range, style: number, width: 1 | 2, a: number, title: string) => {
        for (const [p, ttl] of [[r.high, title], [r.low, ""]] as const) {
          const s = chart.addSeries(LC.LineSeries, {
            color: alpha(c.accent, a), lineWidth: width, lineStyle: style,
            priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, title: ttl,
          });
          s.setData([{ time: t0, value: c0 }, { time: t1, value: p }]);
        }
      };
      if (range80) band(range80, LC.LineStyle.Dashed, 1, 1, "Estimated range 80%");

      chart.timeScale().fitContent();
      chart.subscribeCrosshairMove((p) => {
        if (!p.time) return setHover(null);
        const b = shown.find((x) => x[0] === p.time);
        setHover(b ?? null);
      });
      setReady(true);
      cleanup = () => chart.remove();
    });
    return () => {
      disposed = true;
      cleanup();
    };
  }, [shown, kind, supports, resistances, range80, theme]);

  const b = hover ?? last;
  return (
    <div>
      <div className="toolbar" style={{ borderBottom: 0, paddingBottom: 4 }}>
        <div className="seg" role="group" aria-label="Chart period">
          {SPANS.map((s) => (
            <button key={s.key} type="button" aria-pressed={span === s.key} onClick={() => setSpan(s.key)}>{s.key}</button>
          ))}
        </div>
        <div className="seg" role="group" aria-label="Chart type">
          <button type="button" aria-pressed={kind === "candles"} onClick={() => setKind("candles")}>Candles</button>
          <button type="button" aria-pressed={kind === "line"} onClick={() => setKind("line")}>Line</button>
        </div>
        <span className="spacer" />
        {b && (
          <span className="small t2 num" aria-live="off">
            {date(b[0])} O {inr(b[1])} H {inr(b[2])} L {inr(b[3])} C <span style={{ color: "var(--text)" }}>{inr(b[4])}</span>
          </span>
        )}
      </div>
      <div className="chart-box" ref={box} role="img"
        aria-label={`Daily price chart, last ${span}, closing at ${inr(last?.[4])} on ${date(asOf)}, with ${supports.length} support and ${resistances.length} resistance levels${range80 ? ` and an estimated next-day 80% range of ${inr(range80.low)} to ${inr(range80.high)}` : ""}.`}>
        {!ready && <Skeleton h={380} />}
      </div>
      <div className="chart-legend" style={{ padding: "8px 16px 12px" }}>
        <span style={{ color: "var(--positive)" }}><i className="sw dash" /> <span className="t2">Support (S1 nearest)</span></span>
        <span style={{ color: "var(--negative)" }}><i className="sw dash" /> <span className="t2">Resistance (R1 nearest)</span></span>
        <span style={{ color: "var(--accent)" }}><i className="sw dash" /> <span className="t2">Estimated next-day range, 80%</span></span>
      </div>
    </div>
  );
}
