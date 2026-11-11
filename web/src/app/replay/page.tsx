"use client";

import { useMemo, useState } from "react";
import { Badge, Empty, Note, PageHead, Panel } from "@/components/ui";
import { api, shortTicker, type ResultsResponse } from "@/lib/api";
import { date, inr, NA, pct, spct } from "@/lib/format";
import { useApi } from "@/lib/useApi";

const LABELS: Record<number, string> = { 5: "1W", 10: "2W", 21: "1M", 42: "2M", 63: "3M", 126: "6M", 252: "1Y", 504: "2Y", 1260: "5Y" };
const PERIOD: Record<string, string> = {
  test: "Held-out test", validation: "Validation", pre_validation: "Before validation",
  embargo: "Gap before test", unresolved: "Not resolved yet",
};

function Call({ s }: { s: string }) {
  return <Badge tone={s === "BUY" ? "pos" : s === "SELL" ? "neg" : undefined}>{s === "BUY" ? "Buy" : s === "SELL" ? "Sell" : "Hold"}</Badge>;
}

export default function ReplayPage() {
  const sig = useApi(() => api.signals(), []);
  const res = useApi<ResultsResponse>(() => api.results(), []);
  const tickers = useMemo(() => (sig.data?.tickers ?? []).map((t) => t.ticker), [sig.data]);
  const [ticker, setTicker] = useState("RELIANCE.NS");
  const [day, setDay] = useState("2025-11-10");
  const [query, setQuery] = useState<{ ticker: string; date: string } | null>({ ticker: "RELIANCE.NS", date: "2025-11-10" });
  const rep = useApi(query ? () => api.replay(query.ticker, query.date) : null, [query?.ticker, query?.date]);
  const options = tickers.length ? tickers : [ticker];

  return (
    <>
      <PageHead title="Replay a past date"
        sub="What the direction model would have said on a past day, using only data up to that day, next to what the price did." />
      <Panel>
        <form className="toolbar" style={{ borderBottom: 0 }} onSubmit={(e) => { e.preventDefault(); setQuery({ ticker, date: day }); }}>
          <label className="field">
            Stock
            <select className="select" value={ticker} onChange={(e) => setTicker(e.target.value)}>
              {options.map((t) => <option key={t} value={t}>{shortTicker(t)}</option>)}
            </select>
          </label>
          <label className="field">
            Date
            <input className="input" type="date" value={day} min={res.data?.data.start} max={res.data?.data.end}
              onChange={(e) => setDay(e.target.value)} required />
          </label>
          <button type="submit" className="btn primary">Show predictions</button>
        </form>
      </Panel>

      <div className="section" aria-live="polite">
        {rep.loading && <Note>Loading. The replay needs the API; on the free tier it can take 30–60s to wake.</Note>}
        {rep.error && <Note tone="err">Replay didn&apos;t load ({rep.error}). The API may be waking up; try again in a minute.</Note>}
        {rep.data && !rep.data.date && <Note tone="warn">No prediction on or before {rep.data.requested}. Pick a later date.</Note>}
      </div>

      {rep.data?.date && (
        <Panel title={`${shortTicker(rep.data.ticker)} on ${date(rep.data.date)}, close ${inr(rep.data.close)}`}
          sub={rep.data.date !== rep.data.requested ? `${rep.data.requested} was not a trading day; showing the one before.` : undefined}
          foot="Validation-period calls used thresholds tuned on that same period. Only held-out test rows are fully out of sample.">
          {rep.data.rows.length === 0 ? <Empty title="No rows for this date" /> : (
            <div className="table-wrap">
              <table className="t">
                <thead>
                  <tr>
                    <th scope="col">Horizon</th><th scope="col">Call</th><th scope="col" className="r">Chance</th>
                    <th scope="col" className="r">Predicted range</th><th scope="col">Target date</th><th scope="col" className="r">Actual</th>
                    <th scope="col" className="r">Return</th><th scope="col">In range</th><th scope="col">Period</th>
                  </tr>
                </thead>
                <tbody>
                  {rep.data.rows.map((r) => (
                    <tr key={r.horizon}>
                      <td>{LABELS[r.horizon] ?? r.horizon}</td>
                      <td><Call s={r.signal} /></td>
                      <td className="r">{pct(r.p_cal, 0)}</td>
                      <td className="r">{inr(r.price_lo)} – {inr(r.price_hi)}</td>
                      <td className="n">{r.end ? date(r.end) : "Not reached"}</td>
                      <td className="r">{r.resolved ? inr(r.actual_price) : NA}</td>
                      <td className="r">{r.resolved && r.fwd != null ? spct(Math.expm1(r.fwd)) : NA}</td>
                      <td>{r.inside_band == null ? NA : r.inside_band ? "Yes" : "No"}</td>
                      <td className="small t2">{PERIOD[r.period] ?? r.period}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      )}
    </>
  );
}
