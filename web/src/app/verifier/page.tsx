import type { Metadata } from "next";
import { Verifier } from "@/components/Verifier";
import { Disclaimer, PageHead, Panel } from "@/components/ui";

export const metadata: Metadata = { title: "Prediction Tool Verifier" };

const COLS: [string, string, string][] = [
  ["date", "Required", "Trading day the prediction was made, after its close. YYYY-MM-DD."],
  ["ticker", "Required", "Yahoo symbol such as RELIANCE.NS. A bare NSE symbol gets .NS added."],
  ["direction", "Required", "up or down (buy/long and sell/short also work)."],
  ["target_price", "Required", "The price the tool said would be reached, in ₹."],
  ["horizon_days", "Optional", "Trading days the target had, 1 to 21. Default 1."],
];

export default function VerifierPage() {
  return (
    <>
      <PageHead title="Prediction Tool Verifier" sub="Upload any tool's past predictions and get an independent scorecard." />
      <div className="split">
        <Verifier />
        <div className="stack">
          <Panel title="File format">
            <div className="table-wrap">
              <table className="t">
                <thead><tr><th scope="col">Column</th><th scope="col">Rule</th></tr></thead>
                <tbody>
                  {COLS.map(([c, req, text]) => (
                    <tr key={c}>
                      <td className="n" style={{ verticalAlign: "top", paddingTop: 9 }}>{c}<div className="small t2" style={{ fontFamily: "var(--font-ui)" }}>{req}</div></td>
                      <td style={{ whiteSpace: "normal", padding: "8px 12px" }} className="small">{text}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="panel-body">
              <div className="small t2" style={{ marginBottom: 6 }}>Example</div>
              <pre className="code">{`date,ticker,direction,target_price,horizon_days
2026-10-01,RELIANCE.NS,up,1395.50,1
2026-10-01,TCS.NS,down,2980,5`}</pre>
            </div>
          </Panel>
          <Panel title="How it's scored">
            <div className="panel-body prose small">
              <p><strong>Hit:</strong> the price touches the target within the horizon (the day&apos;s high for up, low for down).</p>
              <p><strong>Baseline:</strong> how often a target at the same distance, same direction, was touched on that stock over the previous two years, with no tool. Near targets get a high baseline, so they earn no credit.</p>
              <p><strong>P&amp;L:</strong> enter at the prediction day&apos;s close, exit at the target or at the horizon&apos;s close, 0.1% cost per side.</p>
              <p>Rows whose horizon hasn&apos;t ended yet are counted as too recent, not as misses.</p>
            </div>
            <div className="panel-foot"><Disclaimer /></div>
          </Panel>
        </div>
      </div>
    </>
  );
}
