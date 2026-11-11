import type { Metadata } from "next";
import { AccuracyTargets, TIPS } from "@/components/AccuracyTargets";
import { Badge, EdgeText, Empty, EvidenceBar, EvidenceLegend, Icon, InfoTip, Panel, PageHead } from "@/components/ui";
import { loadAccuracy } from "@/lib/data";
import { date, NA, num, pct, sectorLabel, spct } from "@/lib/format";
import type { Accuracy, SegmentRow, TradeStats } from "@/lib/types";

export const metadata: Metadata = { title: "Accuracy & Backtesting" };

const isStats = (v: unknown): v is TradeStats => typeof v === "object" && v != null && "trades" in v;

function tradeRow(a: Accuracy, h: string, key: string): TradeStats | null {
  const v = a.trading?.[h]?.[key];
  return isStats(v) ? v : null;
}

/** Plain-language summary, built only from the numbers in accuracy.json. */
function summary(a: Accuracy): string[] {
  const out: string[] = [];
  const t1 = a.price_targets["1"];
  const A = t1?.test.A;
  const w = t1?.test_window;
  if (A?.n) {
    out.push(
      `On held-out data the model never saw in training${w ? ` (${date(w.start)} to ${date(w.end)}, ${w.stocks} stocks)` : ""}, next-day price targets were touched ${pct(A.win_rate)} of the time, against ${pct(A.best_baseline)} for targets at the same distance with no model (n = ${num(A.n)}).`,
    );
    if (A.edge_lo != null && A.edge_hi != null) {
      out.push(A.edge_lo > 0
        ? `That edge is statistically clear: its 95% interval runs from ${(A.edge_lo * 100).toFixed(1)} to ${(A.edge_hi * 100).toFixed(1)} percentage points, all above zero.`
        : `That edge is not statistically clear: its 95% interval includes zero.`);
    }
  }
  const cost = a.config?.cost_per_side;
  const close = tradeRow(a, "1", "base/no_stop/entry_close");
  const open = tradeRow(a, "1", "base/no_stop/entry_open");
  if (close?.expectancy != null && cost != null) {
    const e = close.expectancy;
    const word = Math.abs(e) < 0.001 ? "roughly breakeven" : e > 0 ? "profitable" : "loss-making";
    out.push(
      `As trades, the same targets are ${word} after trading costs: ${spct(e, 2)} per trade entering at the close${open?.expectancy != null ? ` and ${spct(open.expectancy, 2)} entering at the next open` : ""}, with ${(cost * 100).toFixed(1)}% cost per side.`,
    );
  }
  const d = a.direction.filter((r) => r.mode === "held_out_test" && r.buy_edge_lo != null);
  if (d.length) {
    const pos = d.filter((r) => (r.buy_edge_lo ?? 0) > 0).length;
    out.push(`The separate Buy-signal model beat the base rate at 95% confidence on ${pos} of ${d.length} tested horizons.`);
  }
  return out;
}

function Segments({ rows, keyName, label }: { rows: SegmentRow[]; keyName: string; label: (k: string) => string }) {
  if (!rows.length) return <Empty title="Not available" />;
  return (
    <div className="table-wrap">
      <table className="t">
        <thead>
          <tr>
            <th scope="col">{keyName === "vix_bucket" ? "India VIX" : keyName === "year" ? "Year" : "Sector"}</th>
            <th scope="col" className="r">n</th>
            <th scope="col" className="r">Win rate</th>
            <th scope="col" style={{ minWidth: 110 }}><span className="sr-only">Against baseline</span></th>
            <th scope="col" className="r">Edge (95% CI)</th>
            <th scope="col" className="r">Avg P&amp;L/trade</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const k = String(r[keyName]);
            return (
              <tr key={k}>
                <td>{label(k)}</td>
                <td className="r">{num(r.n)}</td>
                <td className="r">{pct(r.win_rate)}</td>
                <td><EvidenceBar label={`${label(k)} win rate`} value={r.win_rate} baseline={r.best_baseline} edgeLo={r.edge_lo} edgeHi={r.edge_hi} min={0.3} max={1} /></td>
                <td className="r"><EdgeText edge={r.edge} lo={r.edge_lo} hi={r.edge_hi} /></td>
                <td className="r"><span className={r.avg_net == null ? undefined : r.avg_net > 0 ? "up" : "down"}>{spct(r.avg_net, 2)}</span></td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const VIX_ORDER = ["<12", "12–15", "15–20", "≥20", "n/a"];

const VARIANTS: [string, string][] = [
  ["base/no_stop/entry_close", "Enter at signal close"],
  ["base/no_stop/entry_open", "Enter at next open"],
  ["stress/no_stop/entry_close", "Enter at close, stress costs"],
  ["stress/no_stop/entry_open", "Enter at open, stress costs"],
];

export default function AccuracyPage() {
  const a = loadAccuracy();
  if (!a) {
    return (
      <>
        <PageHead title="Accuracy & Backtesting" sub="How Sensei performed on historical data it was never trained on." />
        <Panel><Empty title="Results are not available">Run scripts/export_web.py to export the committed results.</Empty></Panel>
      </>
    );
  }
  const lines = summary(a);
  const t1 = a.price_targets["1"]?.test.A;
  const close1 = tradeRow(a, "1", "base/no_stop/entry_close");
  const accurate = t1?.edge_lo != null ? t1.edge_lo > 0 : null;
  const profitable = close1?.expectancy != null ? close1.expectancy > 0.001 : null;
  const cost = a.config?.cost_per_side;
  const stress = a.config?.stress_cost_per_side;
  const c = a.concentration;

  return (
    <>
      <PageHead title="Accuracy & Backtesting" sub="How Sensei performed on historical data it was never trained on."
        aside={<Badge><Icon name="clock" size={12} />Backtest, not live results</Badge>} />

      <Panel title="In plain words">
        <div className="panel-body prose" style={{ maxWidth: "none" }}>
          {lines.length ? lines.map((l) => <p key={l}>{l}</p>) : <p>Not available.</p>}
        </div>
      </Panel>

      <div className="grid-2 section" style={{ marginTop: 16 }}>
        <div className="panel kpi">
          <div className="kpi-label">Statistically accurate?</div>
          <div className="kpi-value" style={{ fontSize: "var(--fs-20)", fontFamily: "var(--font-ui)", letterSpacing: 0 }}>
            {accurate == null ? <span className="t2">Not available</span> : accurate ? <span className="up"><Icon name="check" /> Yes</span> : <span className="down"><Icon name="x" /> No</span>}
          </div>
          <div className="kpi-ctx">Next-day targets vs a same-distance baseline: <EdgeText edge={t1?.edge} lo={t1?.edge_lo} hi={t1?.edge_hi} />, n = {num(t1?.n)}.</div>
        </div>
        <div className="panel kpi">
          <div className="kpi-label">Profitable after costs?</div>
          <div className="kpi-value" style={{ fontSize: "var(--fs-20)", fontFamily: "var(--font-ui)", letterSpacing: 0 }}>
            {profitable == null ? <span className="t2">Not available</span> : profitable ? <span className="up"><Icon name="check" /> Yes</span> : <span className="warn"><Icon name="minus" /> Roughly breakeven or worse</span>}
          </div>
          <div className="kpi-ctx">
            {close1 ? `${spct(close1.expectancy, 2)} per trade at ${cost != null ? (cost * 100).toFixed(1) : NA}% per side; ${spct(tradeRow(a, "1", "stress/no_stop/entry_close")?.expectancy, 2)} at ${stress != null ? (stress * 100).toFixed(1) : NA}%.` : "Not available."}
            {" "}Being right often isn&apos;t the same as making money: wins are small and losses are larger.
          </div>
        </div>
      </div>

      <section className="section" aria-labelledby="sa-h">
        <div className="section-head">
          <h2 id="sa-h">Price-target win rate</h2>
          <p>The headline model. One target per stock-day at most, published only when its calibrated chance clears a threshold set on cross-validation.</p>
        </div>
        <Panel foot={<EvidenceLegend />}>
          <AccuracyTargets a={a} />
        </Panel>
      </section>

      <section className="section" aria-labelledby="sb-h">
        <div className="section-head">
          <h2 id="sb-h">Direction (Buy-signal) backtest</h2>
          <p>A separate model that says Buy when it expects the stock to beat the market over the horizon. Walk-forward on {num(a.direction_run?.data?.n_stocks)} stocks, {a.direction_run?.cost != null ? `${(a.direction_run.cost * 100).toFixed(1)}%` : NA} round-trip cost.</p>
        </div>
        <Panel foot={<EvidenceLegend />}>
          <div className="table-wrap">
            <table className="t">
              <thead>
                <tr>
                  <th scope="col">Horizon</th>
                  <th scope="col" className="r">Buy precision</th>
                  <th scope="col" className="r"><span style={{ display: "inline-flex", gap: 4 }}>Base rate <InfoTip below text="Share of all stock-days where buying would have been right. A model has to beat this to add anything." /></span></th>
                  <th scope="col" style={{ minWidth: 140 }}><span className="sr-only">Against base rate</span></th>
                  <th scope="col" className="r">Edge (95% CI)</th>
                  <th scope="col" className="r"><span style={{ display: "inline-flex", gap: 4 }}>Coverage <InfoTip below end text={TIPS.coverage} /></span></th>
                  <th scope="col">Test period</th>
                </tr>
              </thead>
              <tbody>
                {a.direction.map((r) => r.mode !== "held_out_test" || r.buy_precision == null ? (
                  <tr key={r.h} className="dim">
                    <td>{r.label}</td>
                    <td colSpan={6} className="t2">{r.mode !== "held_out_test" ? "No held-out test (insufficient history)" : "No Buy signals on the test"}</td>
                  </tr>
                ) : (
                  <tr key={r.h}>
                    <td>{r.label}</td>
                    <td className="r">{pct(r.buy_precision)}</td>
                    <td className="r t2">{pct(r.base_rate)}</td>
                    <td><EvidenceBar label={`${r.label} Buy precision`} value={r.buy_precision} baseline={r.base_rate} edgeLo={r.buy_edge_lo} edgeHi={r.buy_edge_hi} /></td>
                    <td className="r"><EdgeText edge={r.buy_edge} lo={r.buy_edge_lo} hi={r.buy_edge_hi} /></td>
                    <td className="r">{pct(r.buy_coverage)}</td>
                    <td className="n small t2">{date(r.test_start)} to {date(r.test_end)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </section>

      <section className="section" aria-labelledby="sc-h">
        <div className="section-head">
          <h2 id="sc-h">Trading P&amp;L</h2>
          <p>
            Each published target traded once, no stop: exit at the target, or at the close when the horizon ends.
            Costs {cost != null ? `${(cost * 100).toFixed(1)}%` : NA} per side; stress test {stress != null ? `${(stress * 100).toFixed(1)}%` : NA} per side. Held-out test period.
          </p>
        </div>
        <Panel>
          <div className="table-wrap">
            <table className="t">
              <thead>
                <tr>
                  <th scope="col">Horizon</th><th scope="col">Entry and cost</th>
                  <th scope="col" className="r">Trades</th><th scope="col" className="r">Win rate</th>
                  <th scope="col" className="r"><span style={{ display: "inline-flex", gap: 4 }}>Expectancy <InfoTip below text="Average return per trade after costs." /></span></th>
                  <th scope="col" className="r"><span style={{ display: "inline-flex", gap: 4 }}>Profit factor <InfoTip below text="Total gains divided by total losses. Below 1 loses money." /></span></th>
                  <th scope="col" className="r"><span style={{ display: "inline-flex", gap: 4 }}>Max drawdown <InfoTip below end text="Largest fall from a peak of the equity curve, with capital split equally across each day's trades." /></span></th>
                </tr>
              </thead>
              <tbody>
                {["1", "10"].flatMap((h) =>
                  VARIANTS.map(([k, label]) => {
                    const r = tradeRow(a, h, k);
                    return (
                      <tr key={`${h}${k}`}>
                        <td>{h === "1" ? "1 day" : `${h} days`}</td>
                        <td>{label} <span className="t2 small">({(((k.startsWith("stress") ? stress : cost) ?? 0) * 100).toFixed(1)}% per side)</span></td>
                        <td className="r">{num(r?.trades)}</td>
                        <td className="r">{pct(r?.win_rate)}</td>
                        <td className="r"><span className={r?.expectancy == null ? undefined : r.expectancy > 0 ? "up" : "down"}>{spct(r?.expectancy, 3)}</span></td>
                        <td className="r">{r?.profit_factor == null ? NA : r.profit_factor.toFixed(2)}</td>
                        <td className="r">{r?.max_drawdown == null ? NA : spct(r.max_drawdown, 1)}</td>
                      </tr>
                    );
                  }),
                )}
              </tbody>
            </table>
          </div>
          {c && (
            <div className="panel-foot">
              Concentration: the top 5 stocks ({c.top5_stocks.map((s) => s.replace(".NS", "")).join(", ")}) made {pct(c.top5_stocks_share_of_net, 0)} of the
              net P&amp;L. {c.stocks_positive_net} of {c.stocks_traded} stocks were net positive; {c.stocks_positive_edge} of {c.stocks_with_n_ge_10} stocks with 10+ targets had a positive hit-rate edge.
            </div>
          )}
        </Panel>
      </section>

      <section className="section" aria-labelledby="st-h">
        <div className="section-head">
          <h2 id="st-h">Stability of the next-day targets</h2>
          <p>The same held-out results split by year, India VIX level and sector. A real edge should hold up in most slices.</p>
        </div>
        <div className="stack">
          <Panel title="By year"><Segments rows={a.stability.year} keyName="year" label={(k) => k} /></Panel>
          <Panel title="By India VIX">
            <Segments rows={[...a.stability.vix_bucket].sort((p, q) => VIX_ORDER.indexOf(String(p.vix_bucket)) - VIX_ORDER.indexOf(String(q.vix_bucket)))}
              keyName="vix_bucket" label={(k) => k} />
          </Panel>
        </div>
        <div style={{ marginTop: 16 }}>
          <Panel title="By sector" foot={<EvidenceLegend />}>
            <Segments rows={a.stability.sector} keyName="sector" label={(k) => sectorLabel(k)} />
          </Panel>
        </div>
      </section>
    </>
  );
}
