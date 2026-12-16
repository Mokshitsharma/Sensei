"use client";

import { useEffect, useState } from "react";
import { API_BASE, inr, spct } from "@/lib/app";

type Quote = { available: true; price: number; change: number | null; change_pct: number | null; as_of: string; source: string };

const REFRESH_MS = 60_000;

/**
 * Delayed live price, for display only. The predictions on this page come from the last close;
 * this line says so. Hidden when the quote is unavailable (upstream down, unknown ticker).
 */
export function LiveQuote({ ticker }: { ticker: string }) {
  const [q, setQ] = useState<Quote | null>(null);

  useEffect(() => {
    let stop = false;
    const load = async () => {
      if (document.visibilityState !== "visible") return;
      try {
        const r = await fetch(`${API_BASE}/api/app/live/${encodeURIComponent(ticker)}`);
        const j = r.ok ? await r.json() : null;
        if (!stop) setQ(j?.available ? j : null);
      } catch {
        if (!stop) setQ(null);
      }
    };
    load();
    const id = setInterval(load, REFRESH_MS);
    return () => {
      stop = true;
      clearInterval(id);
    };
  }, [ticker]);

  if (!q) return null;
  const up = (q.change ?? 0) >= 0;
  const time = new Date(q.as_of).toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit", timeZone: "Asia/Kolkata" });
  const date = new Date(q.as_of).toLocaleDateString("en-IN", { day: "numeric", month: "short", timeZone: "Asia/Kolkata" });
  return (
    <p className="mt-1 text-sm" title={q.source}>
      <span className="text-muted">Live price, about 15 min delayed: </span>
      <span className="font-mono font-semibold">{inr(q.price)}</span>{" "}
      {q.change != null && (
        <span className={`font-mono ${up ? "text-green" : "text-red"}`}>
          {up ? "▲" : "▼"} {inr(Math.abs(q.change))} ({spct(q.change_pct)})
        </span>
      )}{" "}
      <span className="text-xs text-muted">
        at {time} IST, {date}. Predictions below use the last close.
      </span>
    </p>
  );
}
