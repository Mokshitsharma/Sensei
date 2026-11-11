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

// Space kept right of the last bar for the range bracket and its price
// labels: up to 150px, at most 28% of the plot on narrow screens. Converted
// to bars so it holds at every period.
const BRACKET_PX = 150;
const AXIS_PX = 90; // approximate price-scale width
// The S/R price-line titles (S1, R1...) sit just left of the price scale; the
// bracket goes left of them.
const TITLE_PX = 30;

function roomBars(n: number, width: number): number {
  const plot = Math.max(width - AXIS_PX, 120);
  const px = Math.min(BRACKET_PX, plot * 0.28);
  return Math.max(4, Math.ceil((px * n) / (plot - px)));
}

type Bracket = { top: number; height: number; right: number };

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
  const [bracket, setBracket] = useState<Bracket | null>(null);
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
        timeScale: { borderColor: c.border, rightOffset: range80 ? roomBars(shown.length, el.clientWidth) : 4, fixLeftEdge: true, lockVisibleTimeRangeOnResize: true },
        crosshair: { mode: LC.CrosshairMode.Normal },
        localization: { priceFormatter: (p: number) => inr(p) },
        handleScroll: false,
        handleScale: false,
      });
      // Keep the whole 80% range inside the price scale, even when it is wider than the bars shown.
      const autoscaleInfoProvider = (orig: () => { priceRange: { minValue: number; maxValue: number } } | null) => {
        const r = orig();
        if (!r || !range80) return r;
        return { ...r, priceRange: { minValue: Math.min(r.priceRange.minValue, range80.low), maxValue: Math.max(r.priceRange.maxValue, range80.high) } };
      };
      const data = shown.map(([t, o, h, l, cl]) => ({ time: t, open: o, high: h, low: l, close: cl }));
      const main =
        kind === "candles"
          ? chart.addSeries(LC.CandlestickSeries, {
              upColor: c.pos, downColor: c.neg, borderUpColor: c.pos, borderDownColor: c.neg, wickUpColor: c.pos, wickDownColor: c.neg,
              priceLineVisible: false, lastValueVisible: true, autoscaleInfoProvider,
            })
          : chart.addSeries(LC.LineSeries, { color: c.textMain, lineWidth: 2, priceLineVisible: false, lastValueVisible: true, autoscaleInfoProvider });
      if (kind === "candles") main.setData(data);
      else main.setData(data.map((d) => ({ time: d.time, value: d.close })));

      supports.forEach((s, i) =>
        main.createPriceLine({ price: s.price, color: c.pos, lineWidth: 1, lineStyle: LC.LineStyle.Dotted, axisLabelVisible: true, title: `S${i + 1}` }),
      );
      resistances.forEach((s, i) =>
        main.createPriceLine({ price: s.price, color: c.neg, lineWidth: 1, lineStyle: LC.LineStyle.Dotted, axisLabelVisible: true, title: `R${i + 1}` }),
      );

      // Estimated next-day 80% range: a bracket with its low and high prices
      // (HTML overlay below) in the space kept right of the last bar.
      chart.timeScale().fitContent();
      const place = () => {
        if (disposed || !range80) return;
        const yHi = main.priceToCoordinate(range80.high);
        const yLo = main.priceToCoordinate(range80.low);
        if (yHi == null || yLo == null) return setBracket(null);
        setBracket({ top: Math.min(yHi, yLo), height: Math.max(2, Math.abs(yLo - yHi)), right: chart.priceScale("right").width() + TITLE_PX });
      };
      const ro = new ResizeObserver(() => requestAnimationFrame(place));
      ro.observe(el);
      requestAnimationFrame(place);
      chart.subscribeCrosshairMove((p) => {
        if (!p.time) return setHover(null);
        const b = shown.find((x) => x[0] === p.time);
        setHover(b ?? null);
      });
      setReady(true);
      cleanup = () => {
        ro.disconnect();
        chart.remove();
      };
    });
    return () => {
      disposed = true;
      setBracket(null);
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
        {range80 && bracket && (
          <div className="range-bracket" aria-hidden="true" style={{ top: bracket.top, height: bracket.height, right: bracket.right }}>
            <span className="rb-bar" />
            <span className="rb-text">
              {/* Too short for a middle label: put it above the high price instead. */}
              <span className="rb-hi">
                {bracket.height < 52 && <span className="rb-label">Next day 80%</span>}
                <span>{inr(range80.high)}</span>
              </span>
              {bracket.height >= 52 && <span className="rb-mid"><span className="rb-label">Next day 80%</span></span>}
              <span className="rb-lo"><span>{inr(range80.low)}</span></span>
            </span>
          </div>
        )}
      </div>
      <div className="chart-legend" style={{ padding: "8px 16px 12px" }}>
        <span style={{ color: "var(--positive)" }}><i className="sw dash" /> <span className="t2">Support (S1 nearest)</span></span>
        <span style={{ color: "var(--negative)" }}><i className="sw dash" /> <span className="t2">Resistance (R1 nearest)</span></span>
        <span style={{ color: "var(--accent)" }}><i className="sw fill" /> <span className="t2">Estimated next-day range, 80% (bracket at the right edge)</span></span>
      </div>
    </div>
  );
}
