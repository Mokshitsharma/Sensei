import type { Metadata } from "next";
import { api } from "@/lib/api";
import { AppShell } from "@/components/AppShell";
import { VerifierView } from "@/components/VerifierView";

export const metadata: Metadata = { title: "Tool Verifier | Sensei AI" };

export default async function VerifierPage() {
  const [indices, stocks] = await Promise.all([api.indices(), api.stocks()]);

  return (
    <AppShell indices={indices} stocks={stocks}>
      <div className="mx-auto max-w-6xl px-4 sm:px-6 py-8">
        <h1 className="text-lg font-semibold mb-1">Tool Verifier</h1>
        <p className="text-sm text-muted mb-6 max-w-3xl">
          Upload price targets from any tool or tipster. Each one is checked against real NSE daily
          prices: was the target touched within its horizon, how often would a target that far away
          have been touched anyway, and what a trade on it returned after costs.
        </p>
        <VerifierView />
      </div>
    </AppShell>
  );
}
