"use client";

import { useEffect, useMemo, useState } from "react";
import { Chip } from "@/components/Chip";
import { SignalCard } from "@/components/SignalCard";
import { api, pct, shortTicker, type SignalsResponse } from "@/lib/api";
import { useApi } from "@/lib/useApi";

export default function SignalsPage() {
  const first = useApi(() => api.signals(), []);
  const [data, setData] = useState<SignalsResponse | null>(null);
  useEffect(() => {
    if (!first.data) return;
    setData(first.data);
    // the static copy can be a day old; take the live API's if it is newer
    api.liveSignals().then((live) => {
      if (live && live.generated_at && (!first.data!.generated_at || live.generated_at > first.data!.generated_at)) {
        setData(live);
      }
    });
  }, [first.data]);

  const tickers = data?.tickers ?? [];
  const horizons = tickers[0]?.horizons ?? [];
  const [sel, setSel] = useState<number>(21);
  const h = horizons.some((x) => x.horizon === sel) ? sel : horizons[0]?.horizon;
  const ev = useMemo(() => horizons.find((x) => x.horizon === h), [horizons, h]);

  return (
    <>
      <h1>Today&apos;s signals</h1>
      <p className="lede">
        Pick a horizon. Each card gives the call, how sure the model is (calibrated on past data), the likely price
        range, and the trade plan for a Buy or Sell. Under it is how similar past calls worked out.
      </p>
      {data?.as_of && (
        <p className="small muted" style={{ marginTop: 8 }}>
          Prices as of close on {data.as_of}. Computed {data.generated_at?.replace("T", " ").slice(0, 16)} IST.
        </p>
      )}
      {first.error && <div className="err">Signals did not load ({first.error}). The API may be waking up; reload in a minute.</div>}
      {first.loading && !data && <p className="muted" style={{ marginTop: 20 }}>Loading signals…</p>}

      {horizons.length > 0 && (
        <div className="controls">
          <div className="field">
            Horizon
            <div className="seg" role="group" aria-label="Horizon">
              {horizons.map((x) => (
                <button key={x.horizon} aria-pressed={x.horizon === h} onClick={() => setSel(x.horizon)}>{x.label}</button>
              ))}
            </div>
          </div>
        </div>
      )}
      {ev && (
        <p className="small muted" style={{ marginTop: 10 }}>
          {ev.evidence_mode === "held_out_test"
            ? `${ev.label} track record (held-out test ${ev.evidence_period}): Buy calls right ${pct(ev.evidence_buy_precision, 0)}, against ${pct(ev.evidence_base_rate, 0)} for any stock.`
            : `${ev.label}: not enough history for a held-out test, so treat these calls as unproven.`}
        </p>
      )}

      <div className="cards-grid">
        {tickers.map((t) => {
          const hs = t.horizons.find((x) => x.horizon === h);
          return hs ? <SignalCard key={t.ticker} t={t} h={hs} /> : null;
        })}
      </div>

      {tickers.length > 0 && (
        <section className="section" aria-labelledby="all-h">
          <h2 id="all-h">Every horizon at a glance</h2>
          <div className="scroll">
            <table className="grid">
              <thead>
                <tr>
                  <th scope="col">Stock</th>
                  {horizons.map((x) => <th key={x.horizon} scope="col">{x.label}</th>)}
                </tr>
              </thead>
              <tbody>
                {tickers.map((t) => (
                  <tr key={t.ticker}>
                    <th scope="row">{shortTicker(t.ticker)}</th>
                    {t.horizons.map((x) => (
                      <td key={x.horizon}>
                        <Chip s={x.signal} />
                        <div className="cell-r">{pct(x.probability, 0)}</div>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}
