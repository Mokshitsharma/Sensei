import type { Metadata } from "next";
import { api } from "@/lib/api";
import { AppShell } from "@/components/AppShell";
import { ScorecardView } from "@/components/ScorecardView";

export const metadata: Metadata = { title: "Scorecard | Sensei" };

export default async function ScorecardPage() {
  const [indices, stocks] = await Promise.all([api.indices(), api.stocks()]);

  return (
    <AppShell indices={indices} stocks={stocks}>
      <div className="mx-auto max-w-6xl px-4 sm:px-6 py-8">
        <h1 className="text-lg font-semibold mb-1">Scorecard</h1>
        <p className="text-sm text-muted mb-6 max-w-3xl">
          Every forecast is saved with its publish time and scored automatically when its week ends: target first, stop
          first or time-out, net of costs. Some calls were published late, after the market had opened: those are void,
          shown separately and left out of the main score. Nothing here is a backtest, and nothing is entered by hand.
        </p>
        <ScorecardView />
      </div>
    </AppShell>
  );
}
