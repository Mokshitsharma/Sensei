import data from "@/data/price_targets.json";
import { pct, pp } from "@/lib/api";

type A = { n: number; coverage: number; win_rate?: number | null; best_baseline?: number | null; edge?: number | null;
  edge_lo?: number | null; edge_hi?: number | null; avg_distance_pct?: number | null };
type Row = { h: number; label: string; cv?: { A: A }; test?: { A: A }; test_window?: { start: string; end: string; stocks: number } };

function Cell({ a }: { a?: A }) {
  if (!a) return <td>–</td>;
  if (!a.n) return <td className="muted">Nothing published</td>;
  return (
    <td>
      <strong>{pct(a.win_rate, 0)}</strong> on {pct(a.coverage, 1)} of days
      <div className="small muted">
        vs {pct(a.best_baseline, 0)} baseline, edge {pp(a.edge)} ({pp(a.edge_lo)} to {pp(a.edge_hi)})
      </div>
    </td>
  );
}

export function PriceTargets() {
  const rows = data.horizons as Row[];
  const target = data.target_win;
  const met = rows.some((r) => (r.test?.A.win_rate ?? 0) >= target && (r.test?.A.edge_lo ?? -1) > 0);
  const w = rows.find((r) => r.test_window)?.test_window;
  const best = Math.max(...rows.map((r) => r.test?.A.win_rate ?? 0));
  return (
    <section className="section" aria-labelledby="pt-h">
      <h2 id="pt-h">Price targets: is {pct(target, 0)} reachable?</h2>
      <div className={met ? "" : "err"} style={{ marginTop: 8 }}>
        {met
          ? `At least one horizon reached ${pct(target, 0)} on the held-out test with an edge over baselines.`
          : `No. On the held-out test no horizon reached ${pct(target, 0)}. The best was ${pct(best, 1)}, at the closest target distance (half a typical move away).`}
      </div>
      <p className="small muted" style={{ margin: "10px 0" }}>
        A target is right when the price touches it within the horizon. Targets sit k × the stock&apos;s typical move
        away (k from 0.5 to 2); one is published only when the calibrated chance clears the cut-off picked on
        cross-validation. Every published target was at the smallest distance, k = 0.5. Baseline: the touch rate of
        a target at the same distance with no model.
        {w ? ` Test: ${w.start} to ${w.end}, ${w.stocks} stocks, evaluated once.` : ""}
      </p>
      <div className="scroll">
        <table className="mt">
          <thead>
            <tr>
              <th scope="col">Horizon</th>
              <th scope="col">Cross-validation (tuning data)</th>
              <th scope="col">Held-out test</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.h}>
                <td>{r.label}</td>
                <Cell a={r.cv?.A} />
                <Cell a={r.test?.A} />
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="small muted" style={{ marginTop: 8 }}>
        &ldquo;Close near the predicted price&rdquo; and &ldquo;close inside the predicted range&rdquo; showed no edge over
        simple baselines on test. Targets are now logged daily before the outcome is known, for a forward test.
      </p>
    </section>
  );
}
