import { Suspense } from "react";
import { api } from "@/lib/api";
import { AppShell } from "@/components/AppShell";
import { RecentlyVisitedRow } from "@/components/explore/RecentlyVisitedRow";
import { ExploreView } from "@/components/explore/ExploreView";
import { serverGet, type Market } from "@/lib/app";

// Precomputed nightly; rebuilt in the background at most every 10 minutes.
export const revalidate = 600;

export default async function ExplorePage() {
  const [indices, stocks, market] = await Promise.all([api.indices(), api.stocks(), serverGet<Market>("/api/app/market")]);

  return (
    <AppShell indices={indices} stocks={stocks}>
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 sm:py-8">
        <h1 className="mb-1 text-lg font-semibold">Explore</h1>
        <p className="mb-6 text-sm text-muted">
          {market.stocks.length} NIFTY 50 stocks, end-of-day. Filter by trend, by distance to support or resistance, or by
          which stocks have a prediction for tomorrow.
        </p>
        <RecentlyVisitedRow />
        <Suspense fallback={<div className="h-96 rounded-xl border border-border bg-surface" />}>
          <ExploreView initial={market} />
        </Suspense>
      </div>
    </AppShell>
  );
}
