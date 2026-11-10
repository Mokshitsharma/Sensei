"use client";

import { Chip } from "@/components/Chip";
import { api, inr, pct, shortTicker, type HorizonSignal } from "@/lib/api";
import { useApi } from "@/lib/useApi";

function Evidence({ h }: { h: HorizonSignal }) {
  if (h.evidence_mode !== "held_out_test") {
    return <div className="cell-r">No held-out test yet</div>;
  }
  return (
    <div className="cell-r">
      Buy right {pct(h.evidence_buy_precision, 0)} vs {pct(h.evidence_base_rate, 0)} base
    </div>
  );
}

export default function SignalsPage() {
  const { data, error, loading } = useApi(() => api.signals(), []);
  const tickers = data?.tickers ?? [];
  const horizons = tickers[0]?.horizons ?? [];

  return (
    <>
      <h1>Today&apos;s signals</h1>
      <p className="lede">
        Each cell is the calibrated chance the stock beats a 0.5% hurdle over that horizon, the call it triggers,
        and a 10–90% price range. Under each horizon is how often its Buy calls were right in the held-out test,
        next to how often any stock beat the hurdle (the base rate).
      </p>
      {data?.as_of && (
        <p className="small muted" style={{ marginTop: 8 }}>
          Prices as of close on {data.as_of}. Computed {data.generated_at?.replace("T", " ")} IST.
        </p>
      )}
      {error && <div className="err">Signals did not load ({error}). Check that the API is running, then reload.</div>}
      {loading && !data && <p className="muted" style={{ marginTop: 20 }}>Loading signals…</p>}
      {data && !tickers.length && (
        <div className="err">No signals computed yet. Run <code>python scripts/precompute_signals.py</code> on the server.</div>
      )}

      {tickers.length > 0 && (
        <>
          <div className="scroll">
            <table className="grid signals">
              <thead>
                <tr>
                  <th scope="col">Stock</th>
                  {horizons.map((h) => (
                    <th key={h.horizon} scope="col">
                      {h.label}
                      <Evidence h={h} />
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {tickers.map((t) => (
                  <tr key={t.ticker}>
                    <th scope="row">
                      {shortTicker(t.ticker)}
                      <div className="cell-r">{inr(t.close)}</div>
                    </th>
                    {t.horizons.map((h) => (
                      <td key={h.horizon} title={`Buy threshold ${pct(h.buy_threshold, 0)}`}>
                        <Chip s={h.signal} />
                        <div className="cell-p">{pct(h.probability, 0)} chance</div>
                        <div className="cell-r">
                          {inr(h.price_low)}–{inr(h.price_high)}
                        </div>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="cards">
            {tickers.map((t) => (
              <section className="card" key={t.ticker} aria-label={t.company}>
                <h3>
                  {shortTicker(t.ticker)} <span className="muted small">{inr(t.close)}</span>
                </h3>
                <ul>
                  {t.horizons.map((h) => (
                    <li key={h.horizon}>
                      <strong>{h.label}</strong>
                      <Chip s={h.signal} />
                      <span className="muted">
                        {pct(h.probability, 0)}, {inr(h.price_low)}–{inr(h.price_high)}
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            ))}
          </div>
        </>
      )}
    </>
  );
}
