"use client";

// TradingView's advanced chart, loaded only when the user asks for it. Nothing
// from tradingview.com is requested before the button is clicked: the embed
// script is created here, on click, inside the panel.

import { useEffect, useRef, useState } from "react";

const SRC = "https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js";

export function AdvancedChart({ symbol }: { symbol: string }) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const closeBtn = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open || !box.current) return;
    const host = box.current;
    host.innerHTML = '<div class="tradingview-widget-container__widget" style="height:100%;width:100%"></div>';
    const theme = document.documentElement.dataset.theme === "light" ? "light" : "dark";
    const s = document.createElement("script");
    s.src = SRC;
    s.async = true;
    s.type = "text/javascript";
    s.innerHTML = JSON.stringify({
      symbol: `NSE:${symbol.replace("&", "_")}`, interval: "D", timezone: "Asia/Kolkata", theme, style: "1",
      locale: "en", autosize: true, allow_symbol_change: false, hide_side_toolbar: false, withdateranges: true,
    });
    host.appendChild(s);
    closeBtn.current?.focus();
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", esc);
    return () => { window.removeEventListener("keydown", esc); host.innerHTML = ""; };
  }, [open, symbol]);

  return (
    <>
      <button type="button" onClick={() => setOpen(true)}
        className="rounded-lg border border-border px-3 py-1.5 text-xs font-semibold text-muted hover:text-foreground hover:bg-surface-2">
        Advanced chart
      </button>
      {open && (
        <div role="dialog" aria-modal="true" aria-label={`Advanced chart for ${symbol}`}
          className="fixed inset-0 z-50 flex flex-col bg-background/95 p-3 sm:p-6">
          <div className="mb-3 flex items-center gap-3">
            <h2 className="text-sm font-semibold">Advanced chart: {symbol}</h2>
            <span className="text-xs text-muted">By TradingView. Their data feed may differ slightly from Sensei&apos;s end-of-day prices.</span>
            <button ref={closeBtn} type="button" onClick={() => setOpen(false)}
              className="ml-auto rounded-lg border border-border px-3 py-1.5 text-xs font-semibold hover:bg-surface-2">Close</button>
          </div>
          <div ref={box} className="tradingview-widget-container min-h-0 flex-1 overflow-hidden rounded-xl border border-border" />
        </div>
      )}
    </>
  );
}

export function HowToRead() {
  return (
    <details className="group px-4 pb-4 text-sm">
      <summary className="cursor-pointer select-none text-xs font-semibold text-muted hover:text-foreground">How to read this chart</summary>
      <ul className="mt-2 max-w-prose list-disc space-y-1 pl-5 text-xs leading-relaxed text-muted">
        <li><span className="text-green">Support</span> (green bands) is a price where buying has stopped falls before. <span className="text-red">Resistance</span> (red bands) is where selling has stopped rises.</li>
        <li>More dots and a stronger tint mean the price has turned there more often. S1 and R1 are the closest to today&apos;s price.</li>
        <li>Levels can break. A close well beyond a level often means it no longer holds.</li>
        <li>A stop is the price where you accept the idea was wrong. It limits the loss if a level breaks.</li>
        <li>Levels help read the chart. They don&apos;t guarantee price will turn.</li>
      </ul>
    </details>
  );
}
