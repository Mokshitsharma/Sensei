"use client";

import { useMemo, useState } from "react";
import { Chip } from "@/components/Chip";
import { api, inr, pct, shortTicker, type ResultsResponse } from "@/lib/api";
import { useApi } from "@/lib/useApi";

const LABELS: Record<number, string> = { 5: "1W", 10: "2W", 21: "1M", 42: "2M", 63: "3M", 126: "6M", 252: "1Y", 504: "2Y", 1260: "5Y" };
const PERIOD: Record<string, string> = {
  test: "Held-out test", validation: "Validation", pre_validation: "Before validation",
  embargo: "Gap before test", unresolved: "Not resolved yet",
};

export default function ReplayPage() {
  const sig = useApi(() => api.signals(), []);
  const res = useApi<ResultsResponse>(() => api.results(), []);
  const tickers = useMemo(() => (sig.data?.tickers ?? []).map((t) => t.ticker), [sig.data]);
  const [ticker, setTicker] = useState("RELIANCE.NS");
  const [date, setDate] = useState("2025-11-10");
  const [query, setQuery] = useState<{ ticker: string; date: string } | null>({ ticker: "RELIANCE.NS", date: "2025-11-10" });
  const rep = useApi(query ? () => api.replay(query.ticker, query.date) : null, [query?.ticker, query?.date]);
  const options = tickers.length ? tickers : [ticker];

  return (
    <>
      <h1>Replay a past date</h1>
      <p className="lede">
        Pick a stock and a date. You see what Sensei would have said that day for every horizon, using only data
        up to that date, and what the price actually did.
      </p>
      <form className="controls" onSubmit={(e) => { e.preventDefault(); setQuery({ ticker, date }); }}>
        <label className="field">
          Stock
          <select value={ticker} onChange={(e) => setTicker(e.target.value)}>
            {options.map((t) => <option key={t} value={t}>{shortTicker(t)}</option>)}
          </select>
        </label>
        <label className="field">
          Date
          <input type="date" value={date} min={res.data?.data.start} max={res.data?.data.end}
            onChange={(e) => setDate(e.target.value)} required />
        </label>
        <button type="submit">Show predictions</button>
      </form>

      {rep.error && <div className="err">Replay did not load ({rep.error}).</div>}
      {rep.data && !rep.data.date && <div className="err">No prediction on or before {rep.data.requested}. Pick a later date.</div>}

      {rep.data?.date && (
        <section className="section" aria-labelledby="rp-h">
          <h2 id="rp-h">
            {shortTicker(rep.data.ticker)} on {rep.data.date}, closing at {inr(rep.data.close)}
          </h2>
          {rep.data.date !== rep.data.requested && (
            <p className="small muted" style={{ marginTop: 4 }}>{rep.data.requested} was not a trading day. Showing the last one before it.</p>
          )}
          <div className="scroll" style={{ marginTop: 14 }}>
            <table className="mt">
              <thead>
                <tr>
                  <th scope="col">Horizon</th>
                  <th scope="col">Call</th>
                  <th scope="col">Chance</th>
                  <th scope="col">Predicted range</th>
                  <th scope="col">Target date</th>
                  <th scope="col">Actual price</th>
                  <th scope="col">Return</th>
                  <th scope="col">In range</th>
                  <th scope="col">Period</th>
                </tr>
              </thead>
              <tbody>
                {rep.data.rows.map((r) => (
                  <tr key={r.horizon}>
                    <td>{LABELS[r.horizon] ?? r.horizon}</td>
                    <td><Chip s={r.signal} /></td>
                    <td>{pct(r.p_cal, 0)}</td>
                    <td>{inr(r.price_lo)}–{inr(r.price_hi)}</td>
                    <td>{r.end ?? "Not reached"}</td>
                    <td>{r.resolved ? inr(r.actual_price) : "–"}</td>
                    <td>{r.resolved && r.fwd != null ? pct(Math.expm1(r.fwd)) : "–"}</td>
                    <td>{r.inside_band == null ? "–" : r.inside_band ? "Yes" : "No"}</td>
                    <td className="small">{PERIOD[r.period] ?? r.period}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="small muted" style={{ marginTop: 8 }}>
            Calls in the validation period used thresholds tuned on that same period. Only held-out test rows are
            fully out of sample.
          </p>
        </section>
      )}
    </>
  );
}
