import type { Metadata } from "next";
import Link from "next/link";
import { Icon, PageHead, Panel } from "@/components/ui";
import { loadAccuracy, loadTrack } from "@/lib/data";
import { date } from "@/lib/format";

export const metadata: Metadata = { title: "How Sensei Tests Itself" };

const FLOW: { label: string; note: string; live?: boolean }[] = [
  { label: "Historical data", note: "Daily prices, Yahoo Finance" },
  { label: "Training", note: "Only data before each cutoff" },
  { label: "Validation", note: "Thresholds and settings chosen here" },
  { label: "Held-out test", note: "Scored once, after everything was frozen" },
  { label: "Daily predictions", note: "Logged after the close", live: true },
  { label: "Market outcome", note: "The next session happens", live: true },
  { label: "Automatic scoring", note: "Same rules as the test", live: true },
];

export default function MethodologyPage() {
  const a = loadAccuracy();
  const t = loadTrack();
  const w = a?.price_targets["1"]?.test_window;
  const cost = a?.config?.cost_per_side;
  const nFormer = a?.direction_run?.data?.n_former;
  const t1 = a?.price_targets["1"]?.test.A;
  const exp = (a?.trading?.["1"]?.["base/no_stop/entry_close"] as { expectancy?: number } | undefined)?.expectancy;
  const costLine =
    t1?.edge_lo != null && exp != null
      ? `The next-day targets are ${t1.edge_lo > 0 ? "accurate more often than chance" : "not clearly better than chance"}, and ${Math.abs(exp) < 0.001 ? "roughly breakeven" : exp > 0 ? "slightly profitable" : "loss-making"} after costs on the held-out test.`
      : "Accuracy and profit after costs are different questions; see the Accuracy page.";
  return (
    <>
      <PageHead title="How Sensei Tests Itself" sub="Transparent methods. Measured outcomes. No hidden claims." />

      <Panel title="From data to a scored prediction" sub="The first four steps happen once per model; the last three repeat every trading day">
        <div className="panel-body">
          <ol className="flow" aria-label="Testing pipeline">
            {FLOW.map((f, i) => (
              <li key={f.label}>
                <div className={`node${f.live ? " live" : ""}`}>
                  {f.label}
                  <small>{f.note}</small>
                </div>
                {i < FLOW.length - 1 && <span className="arrow" aria-hidden><Icon name="arrow" size={14} /></span>}
              </li>
            ))}
          </ol>
        </div>
      </Panel>

      <div className="section">
        <div className="method-item">
          <h2>Walk-forward testing</h2>
          <div className="prose">
            <p>Models are trained only on data before a cutoff date and judged on what came after it. The cutoff then moves forward and the process repeats, so every prediction in a backtest was made with information that existed at the time.</p>
            <p>Features follow the same rule. Support and resistance levels, volatility and market regime are rebuilt bar by bar. Overseas data such as the S&amp;P 500 is lagged a day, because it closes after the NSE.</p>
          </div>
        </div>
        <div className="method-item">
          <h2>Held-out test, used once</h2>
          <div className="prose">
            <p>The last stretch of history{w ? ` (${date(w.start)} to ${date(w.end)}, ${w.stocks} stocks)` : ""} was set aside before any tuning. Every setting, including the confidence threshold for publishing a target, was fixed on earlier data. The test was then run once and its configuration hashes recorded. A changed model would need a new, later test period.</p>
            <p>These are the numbers on the <Link href="/accuracy/">Accuracy</Link> page. They are backtest results, not live results.</p>
          </div>
        </div>
        <div className="method-item">
          <h2>Guards against flattering numbers</h2>
          <div className="prose">
            <ul>
              <li><strong>Minimum target distance.</strong> Targets sit at least half a typical day&apos;s move from the close. A target a few paise away would be hit almost every day and mean nothing.</li>
              <li><strong>Same-distance baselines.</strong> Each hit rate is compared with how often a target at the same distance is hit with no model at all. Only the gap counts.</li>
              <li><strong>Costs included.</strong> Trade results subtract {cost != null ? `${(cost * 100).toFixed(1)}%` : "a fixed cost"} per side, and are re-run at three times that as a stress test.</li>
              <li><strong>Uncertainty shown.</strong> Every edge comes with a 95% interval from a bootstrap over dates.</li>
            </ul>
          </div>
        </div>
        <div className="method-item">
          <h2>Live forward testing</h2>
          <div className="prose">
            <p>Every evening after the close, the frozen model&apos;s targets are appended to a log that is never rewritten. A row only counts if it was logged before the next session opened. After the outcome is known, rows are scored automatically with the same rules as the held-out test.</p>
            <p>Two arms were registered{t ? ` on ${date(t.registered)}` : ""}, before the first row was logged: Arm A takes every next-day target, Arm B only those issued when India VIX is 20 or above. Results are on the <Link href="/track-record/">Track Record</Link> page{t?.start ? `, starting ${date(t.start)}` : ""}.</p>
          </div>
        </div>
        <div className="method-item">
          <h2>Limitations</h2>
          <div className="prose">
            <ul>
              <li><strong>The past isn&apos;t the future.</strong> A tested edge can shrink or vanish.</li>
              <li><strong>Regimes change.</strong> The test period covers some market conditions, not all of them.</li>
              <li><strong>Ranges are estimates.</strong> An 80% range is expected to miss about one day in five, sometimes by a lot.</li>
              <li><strong>Costs matter.</strong> {costLine}</li>
              <li><strong>Survivorship bias.</strong> {nFormer ? `The universe includes ${nFormer} recent index leavers, which reduces this bias but doesn't remove it.` : "Backtests use today's index members plus some recent leavers; this reduces the bias but doesn't remove it."}</li>
              <li><strong>Targets are experimental.</strong> They stay labelled that way until the live record is large enough to judge.</li>
            </ul>
          </div>
        </div>
      </div>
    </>
  );
}
