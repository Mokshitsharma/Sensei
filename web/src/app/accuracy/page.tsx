"use client";

import { useMemo, useState } from "react";
import { LineChart } from "@/components/LineChart";
import { PriceTargets } from "@/components/PriceTargets";
import { api, inr, pct, pp, shortTicker, type HorizonResult, type Metrics, type ResultsResponse } from "@/lib/api";
import { useApi } from "@/lib/useApi";

const DEMO_DEFAULT = "RELIANCE.NS";

function period(r: HorizonResult) {
  return r.split.mode === "held_out_test"
    ? { m: r.test, label: `${r.split.test_start} to ${r.split.test_end}`, kind: "test" as const }
    : { m: r.validation, label: `${r.split.val_start} to ${r.split.val_end}`, kind: "validation" as const };
}

function EdgeRow({ h, r, target }: { h: string; r: HorizonResult; target: number }) {
  const { m, label, kind } = period(r);
  const prec = m.buy_precision ?? null;
  const met = prec != null && prec >= target && (m.buy_edge_lo ?? -1) > 0;
  return (
    <div className="edge">
      <div className="edge-h">
        {r.label}
        <small>{h} days</small>
      </div>
      <div className="track" role="img"
        aria-label={`${r.label}: Buy calls right ${pct(prec)}; base rate ${pct(m.base_rate)}; target ${pct(target, 0)}`}>
        {prec != null && <div className={`fill${met ? " met" : ""}`} style={{ width: `${prec * 100}%` }} />}
        {m.buy_precision_lo != null && m.buy_precision_hi != null && (
          <div className="ci" style={{ left: `${m.buy_precision_lo * 100}%`, width: `${(m.buy_precision_hi - m.buy_precision_lo) * 100}%` }} />
        )}
        <div className="target" style={{ left: `${target * 100}%` }} />
        {m.base_rate != null && <div className="tick" style={{ left: `${m.base_rate * 100}%` }} />}
      </div>
      <div className="edge-n">
        <strong>{prec == null ? "No buys" : pct(prec, 0)}</strong>
        <span>
          {pct(m.base_rate, 0)} base, {pct(m.buy_coverage, 0)} of days.{" "}
          {kind === "validation" ? <span className="badge">Not held out</span> : null}
          <span className="muted"> {label}</span>
        </span>
      </div>
    </div>
  );
}

function Table({ m }: { m: Metrics }) {
  const rows = [
    { name: "Sensei", prec: m.buy_precision, cov: m.buy_coverage, ret: m.avg_return_buy, mape: m.mape, dir: m.direction_accuracy, cls: "model" },
    { name: "Always buy", prec: m.base_rate, cov: 1, ret: m.avg_return_all, mape: null, dir: m.always_up_direction_accuracy, cls: "" },
    { name: "50/200-day average crossover", prec: m.sma_buy_precision, cov: m.sma_buy_coverage, ret: m.avg_return_sma_buy, mape: null, dir: null, cls: "" },
    { name: "Price stays flat", prec: null, cov: null, ret: null, mape: m.flat_mape, dir: null, cls: "" },
  ];
  return (
    <div className="scroll">
      <table className="mt">
        <thead>
          <tr>
            <th scope="col">Method</th>
            <th scope="col">Buy calls right</th>
            <th scope="col">Days with a buy</th>
            <th scope="col">Avg return when bought</th>
            <th scope="col">Price error (MAPE)</th>
            <th scope="col">Direction right</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <td className={r.cls}>{r.name}</td>
              <td>{pct(r.prec)}</td>
              <td>{r.cov == null ? "–" : pct(r.cov)}</td>
              <td>{pct(r.ret)}</td>
              <td>{pct(r.mape)}</td>
              <td>{pct(r.dir)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function AccuracyPage() {
  const res = useApi<ResultsResponse>(() => api.results(), []);
  const hs = useMemo(() => Object.keys(res.data?.horizons ?? {}).map(Number).sort((a, b) => a - b), [res.data]);
  const [h, setH] = useState<number | null>(null);
  const horizon = h ?? (hs.includes(21) ? 21 : hs[0] ?? null);
  const detail = useApi(horizon == null ? null : () => api.result(horizon), [horizon]);
  const stocks = useMemo(() => (detail.data?.per_stock ?? []).map((s) => s.ticker).sort(), [detail.data]);
  const [ticker, setTicker] = useState<string>(DEMO_DEFAULT);
  const tk = stocks.length && !stocks.includes(ticker) ? stocks[0] : ticker;
  const ser = useApi(horizon == null || !tk ? null : () => api.series(tk, horizon), [tk, horizon]);

  const run = res.data;
  const r = horizon != null ? run?.horizons[String(horizon)] : undefined;
  const target = run?.config.target_precision ?? 0.8;
  const p = r ? period(r) : null;

  const curve = detail.data;
  const chosen = curve && r ? (r.split.mode === "held_out_test" ? curve.curve_test : curve.curve_validation)
    .find((c) => Math.abs(c.threshold - r.rule.buy_threshold) < 0.011) : undefined;

  const seriesRows = (ser.data?.rows ?? []).filter((x) => x.end && x.actual_price != null);
  const t = (d: string) => new Date(d).getTime();
  const fmtMonth = (x: number) => new Date(x).toLocaleDateString("en-IN", { month: "short", year: "2-digit" });

  return (
    <>
      <h1>How often the calls were right</h1>
      <p className="lede">
        Every number comes from a walk-forward backtest: each prediction used only prices available on its date, and
        models were retrained every {run?.config.refit_every ?? 63} trading days. A Buy is right when the stock beat
        +{pct(run?.config.cost, 1)} over the horizon. The base rate is how often any stock did, so it is what
        &ldquo;always buy&rdquo; would score.
      </p>
      {res.error && <div className="err">Backtest results did not load ({res.error}).</div>}

      <PriceTargets />

      {run && (
        <section className="section" aria-labelledby="edge-h">
          <h2 id="edge-h">Buy precision against base rate, every horizon</h2>
          <div className="legend">
            <span><i className="k-fill" />Buy calls right (green when it clears {pct(target, 0)} and the base rate)</span>
            <span><i className="k-tick" />Base rate</span>
            <span><i className="k-target" />{pct(target, 0)} target</span>
          </div>
          <div className="edges">
            {hs.map((k) => <EdgeRow key={k} h={String(k)} r={run.horizons[String(k)]} target={target} />)}
          </div>
          <p className="small muted" style={{ marginTop: 8 }}>
            Thin line: 95% interval from a bootstrap over prediction dates. &ldquo;Not held out&rdquo;: history is too
            short for a separate test window, so the thresholds were tuned on the same period shown. Universe: {run.data.n_stocks} stocks
            (today&apos;s Nifty 50 plus {run.data.n_former} recent leavers). That leaves survivorship bias, which flatters long horizons.
          </p>
        </section>
      )}

      {run && (
        <div className="controls">
          <div className="field">
            Horizon
            <div className="seg" role="group" aria-label="Horizon">
              {hs.map((k) => (
                <button key={k} aria-pressed={k === horizon} onClick={() => setH(k)}>{run.horizons[String(k)].label}</button>
              ))}
            </div>
          </div>
          <label className="field">
            Stock
            <select value={tk} onChange={(e) => setTicker(e.target.value)}>
              {stocks.map((s) => <option key={s} value={s}>{shortTicker(s)}</option>)}
            </select>
          </label>
        </div>
      )}

      {r && p && (
        <section className="section" aria-labelledby="tbl-h">
          <h2 id="tbl-h">{r.label}: Sensei against simple rules</h2>
          <p className="small muted" style={{ marginBottom: 10 }}>
            {p.kind === "test" ? "Held-out test" : "Validation (no held-out test)"}, {p.label}, all stocks, a prediction every{" "}
            {run?.config.cutoff_every} trading days. Buy fires when the chance is at least {pct(r.rule.buy_threshold, 0)}
            {r.rule.use_regime ? " and the market is not in a falling, turbulent phase" : ""}.{" "}
            Edge over base rate: {pp(p.m.buy_edge)} (95% interval {pp(p.m.buy_edge_lo)} to {pp(p.m.buy_edge_hi)}).
          </p>
          <Table m={p.m} />
        </section>
      )}

      {r && curve && (
        <section className="section charts" aria-label="Charts">
          <div className="chart">
            <h3>Precision against coverage</h3>
            <p className="small muted" style={{ margin: "4px 0 10px" }}>
              Raising the threshold buys less often. The dot is the threshold chosen on validation.
            </p>
            <LineChart
              ariaLabel={`Buy precision against coverage for ${r.label}`}
              series={[
                { name: "Validation", color: "var(--s1)", points: [...curve.curve_validation].sort((a, b) => a.coverage - b.coverage).map((c) => ({ x: c.coverage, y: c.precision })) },
                ...(curve.curve_test.length ? [{ name: "Test", color: "var(--s2)", points: [...curve.curve_test].sort((a, b) => a.coverage - b.coverage).map((c) => ({ x: c.coverage, y: c.precision })) }] : []),
              ]}
              refLines={[
                { y: p!.m.base_rate ?? 0, label: `Base rate ${pct(p!.m.base_rate, 0)}`, color: "var(--base)" },
                { y: target, label: `${pct(target, 0)} target`, color: "var(--ink-3)" },
              ]}
              marker={chosen ? { x: chosen.coverage, y: chosen.precision, label: `P ≥ ${chosen.threshold.toFixed(2)}` } : undefined}
              xFormat={(x) => pct(x, 0)}
              yFormat={(y) => pct(y, 0)}
              yDomain={[0, 1]}
            />
            <div className="legend">
              <span><i className="k-s1" />Validation</span>
              {curve.curve_test.length > 0 && <span><i className="k-s2" />Test</span>}
            </div>
          </div>
          <div className="chart">
            <h3>{shortTicker(tk)}: predicted against actual</h3>
            <p className="small muted" style={{ margin: "4px 0 10px" }}>
              Each point is a forecast made {horizon} trading days earlier, plotted on the date it targeted.
            </p>
            <LineChart
              ariaLabel={`Predicted and actual price for ${tk}`}
              series={[
                { name: "Actual", color: "var(--ink)", points: seriesRows.map((x) => ({ x: t(x.end!), y: x.actual_price })) },
                { name: "Predicted (median)", color: "var(--s1)", points: seriesRows.map((x) => ({ x: t(x.end!), y: x.pred_price })) },
              ]}
              band={seriesRows.map((x) => ({ x: t(x.end!), lo: x.price_lo, hi: x.price_hi }))}
              xFormat={fmtMonth}
              yFormat={(y) => inr(y)}
            />
            <div className="legend">
              <span><i className="k-ink" />Actual</span>
              <span><i className="k-s1" />Predicted (median)</span>
              <span><i className="k-band" />10–90% range</span>
            </div>
          </div>
        </section>
      )}

      {r && (r.intervals || detail.data?.tradeplan) && (
        <section className="section charts" aria-label="Ranges and reliability">
          {r.intervals && (
            <div className="chart">
              <h3>Price ranges: how often the price landed inside, and how wide they were</h3>
              <p className="small muted" style={{ margin: "4px 0 10px" }}>
                Width is the range as a share of the price. A range only helps if it is narrow enough to act on.
              </p>
              <div className="scroll">
                <table className="mt">
                  <thead>
                    <tr><th scope="col">Range</th><th scope="col">Target</th><th scope="col">Hit (test)</th><th scope="col">Width (test)</th><th scope="col">Hit (validation)</th></tr>
                  </thead>
                  <tbody>
                    {([["Model 10–90%", "raw_10_90", "80%"], ["Calibrated 80%", "conformal_80", "80%"], ["Calibrated 50%", "conformal_50", "50%"]] as const).map(([name, k, target]) => (
                      <tr key={k}>
                        <td>{name}</td>
                        <td>{target}</td>
                        <td>{pct((r.intervals!.test as unknown as Record<string, number>)?.[`${k}_hit`])}</td>
                        <td>{pct((r.intervals!.test as unknown as Record<string, number>)?.[`${k}_width_pct`])}</td>
                        <td>{pct((r.intervals!.validation as unknown as Record<string, number>)?.[`${k}_hit`])}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
          {detail.data?.tradeplan && (
            <div className="chart">
              <h3>Is a 70% chance right 70% of the time?</h3>
              <p className="small muted" style={{ margin: "4px 0 10px" }}>
                Every prediction grouped by its stated chance of beating +0.5%. Points on the dashed line are well calibrated.
              </p>
              <LineChart
                ariaLabel={`Reliability of ${r.label} probabilities`}
                series={[
                  { name: "Perfect", color: "var(--ink-3)", dash: "4 4", points: [{ x: 0.5, y: 0.5 }, { x: 1, y: 1 }] },
                  ...(["validation", "test"] as const)
                    .filter((per) => detail.data!.tradeplan!.reliability[per])
                    .map((per) => ({
                      name: per === "test" ? "Test" : "Validation",
                      color: per === "test" ? "var(--s2)" : "var(--s1)",
                      points: detail.data!.tradeplan!.reliability[per]
                        .filter((b) => b.n >= 30 && b.predicted != null)
                        .map((b) => ({ x: b.predicted!, y: b.actual! })),
                    })),
                ]}
                xFormat={(x) => pct(x, 0)}
                yFormat={(y) => pct(y, 0)}
                yDomain={[0.3, 1]}
              />
              <div className="legend">
                <span><i className="k-s1" />Validation</span>
                <span><i className="k-s2" />Test</span>
                <span><i className="k-target" />Perfect calibration</span>
              </div>
              <p className="small muted">Buckets with fewer than 30 predictions are left out.</p>
            </div>
          )}
        </section>
      )}

      {detail.data?.tradeplan && (
        <section className="section" aria-labelledby="tp-h">
          <h2 id="tp-h">{r?.label}: following the trade plans, test period</h2>
          <p className="small muted" style={{ marginBottom: 10 }}>
            Every past Buy/Sell with reward : risk of at least {detail.data.tradeplan.rr_min} : 1, entered at the next open
            inside the entry zone, then day by day. When a target and the stop are both inside one day&apos;s range the stop
            counts. Returns are after 0.5% costs.
          </p>
          <div className="scroll">
            <table className="mt">
              <thead>
                <tr>
                  <th scope="col">Side</th><th scope="col">Trades</th><th scope="col">Target 1 hit</th><th scope="col">Target 2 hit</th>
                  <th scope="col">Stop hit</th><th scope="col">Ran out of time</th><th scope="col">Avg days to T1</th>
                  <th scope="col">Avg return</th><th scope="col">Win rate</th><th scope="col">Profit factor</th><th scope="col">Worst drawdown</th>
                  <th scope="col">Buy-and-hold</th>
                </tr>
              </thead>
              <tbody>
                {(["BUY", "SELL"] as const).map((side) => {
                  const per = detail.data!.tradeplan!.periods.test;
                  const m = per?.[side];
                  if (!m || !m.n_trades) return null;
                  return (
                    <tr key={side}>
                      <td className="model">{side === "BUY" ? "Buy" : "Sell"}</td>
                      <td>{m.n_trades}</td><td>{pct(m.t1_hit)}</td><td>{pct(m.t2_hit)}</td><td>{pct(m.sl_hit)}</td>
                      <td>{pct(m.expired_no_target)}</td><td>{m.avg_days_to_t1 == null ? "–" : m.avg_days_to_t1.toFixed(0)}</td>
                      <td>{pct(m.avg_return)}</td><td>{pct(m.win_rate)}</td>
                      <td>{m.profit_factor == null ? "–" : m.profit_factor.toFixed(2)}</td><td>{pct(m.max_drawdown)}</td>
                      <td>{pct(per.buy_and_hold_avg_return)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {detail.data && detail.data.per_stock.length > 0 && (
        <section className="section" aria-labelledby="ps-h">
          <h2 id="ps-h">{r?.label} by stock, test period</h2>
          <div className="scroll">
            <table className="mt">
              <thead>
                <tr>
                  <th scope="col">Stock</th>
                  <th scope="col">Buy calls right</th>
                  <th scope="col">Base rate</th>
                  <th scope="col">Days with a buy</th>
                  <th scope="col">Price error</th>
                  <th scope="col">Inside 10–90% range</th>
                </tr>
              </thead>
              <tbody>
                {detail.data.per_stock.map((s) => (
                  <tr key={s.ticker}>
                    <td>{shortTicker(s.ticker)}</td>
                    <td>{pct(s.buy_precision)}</td>
                    <td>{pct(s.base_rate)}</td>
                    <td>{pct(s.buy_coverage)}</td>
                    <td>{pct(s.mape)}</td>
                    <td>{pct(s.interval_coverage)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="small muted" style={{ marginTop: 8 }}>Per-stock samples are small; treat single-stock precision as noisy.</p>
        </section>
      )}
    </>
  );
}
