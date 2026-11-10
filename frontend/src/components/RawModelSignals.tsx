import type { Decision, Signals } from "@/lib/types";
import { Card } from "./ui/Card";

const pct = (x: number | null | undefined) => (x == null ? "–" : `${(x * 100).toFixed(0)}%`);

export function RawModelSignals({ signals, decision }: { signals: Signals; decision: Decision }) {
  return (
    <Card title="Signal by horizon">
      <div className="text-center mb-4">
        <div className="text-xs text-muted">1-month chance of beating +0.5% (calibrated)</div>
        <div className="text-3xl font-mono font-bold text-green mt-1">{pct(decision.confidence)}</div>
      </div>
      {signals.horizons.map((h) => (
        <div key={h.horizon} className="flex items-center justify-between py-2 border-b border-border last:border-0">
          <span className="text-sm text-muted">{h.label}</span>
          <span
            className={`font-mono text-sm font-semibold ${
              h.signal === "BUY" ? "text-green" : h.signal === "SELL" ? "text-red" : ""
            }`}
            title={
              h.evidence_mode === "held_out_test"
                ? `Held-out test: Buy right ${pct(h.evidence_buy_precision)} vs ${pct(h.evidence_base_rate)} base rate`
                : "No held-out test for this horizon"
            }
          >
            {h.signal} {pct(h.probability)}
          </span>
        </div>
      ))}
      <p className="mt-3 text-xs text-muted">
        Market regime: {signals.regime === "CALM" ? "calm" : "turbulent"}. Model: {signals.model}. Not investment advice.
      </p>
    </Card>
  );
}
