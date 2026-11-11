import type { Metadata } from "next";
import { api } from "@/lib/api";
import { AppShell } from "@/components/AppShell";
import { TrackRecordView } from "@/components/TrackRecordView";

export const metadata: Metadata = { title: "Track Record | Sensei AI" };

export default async function TrackRecordPage() {
  const [indices, stocks] = await Promise.all([api.indices(), api.stocks()]);

  return (
    <AppShell indices={indices} stocks={stocks}>
      <div className="mx-auto max-w-6xl px-4 sm:px-6 py-8">
        <h1 className="text-lg font-semibold mb-1">Track Record</h1>
        <p className="text-sm text-muted mb-6 max-w-3xl">
          Live forward test of the next-day price targets. Each target is logged the evening it is
          published and scored after the next close, against how often a target the same distance
          away is touched with no model. Nothing here is a backtest.
        </p>
        <TrackRecordView />
      </div>
    </AppShell>
  );
}
