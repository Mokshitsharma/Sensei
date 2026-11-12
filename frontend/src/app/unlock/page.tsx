import type { Metadata } from "next";
import { api } from "@/lib/api";
import { AppShell } from "@/components/AppShell";
import { UnlockGrid } from "@/components/unlock/UnlockGrid";
import { serverGet, type Market } from "@/lib/app";

export const metadata: Metadata = { title: "Unlock predictions | Sensei AI" };
export const revalidate = 600;

export default async function UnlockPage() {
  const [indices, stocks, market] = await Promise.all([api.indices(), api.stocks(), serverGet<Market>("/api/app/market")]);
  return (
    <AppShell indices={indices} stocks={stocks}>
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 sm:py-8">
        <h1 className="mb-1 text-lg font-semibold">Unlock predictions</h1>
        <p className="mb-6 max-w-3xl text-sm text-muted">
          Prices, charts and levels are free for everyone. Predictions (next-session targets, swing setups and long-term
          ranges) are experimental and under live validation, so each one is unlocked on purpose. Every card shows how that
          horizon did on held-out data. Research tool. Not investment advice.
        </p>
        <UnlockGrid initial={market} />
      </div>
    </AppShell>
  );
}
