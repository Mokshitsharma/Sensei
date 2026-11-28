import type { Indices, StockListItem } from "@/lib/types";
import { TopBar } from "./TopBar";
import { TickerStrip } from "./TickerStrip";

export function AppShell({
  indices,
  stocks,
  children,
}: {
  indices: Indices;
  stocks: StockListItem[];
  children: React.ReactNode;
}) {
  return (
    <div className="flex min-h-screen w-full flex-col">
      <TopBar stocks={stocks} />
      <TickerStrip indices={indices} />
      <main className="flex-1 min-w-0">{children}</main>
      <footer
        role="note"
        className="border-t px-4 py-3 text-center text-xs opacity-70"
      >
        Educational research, not investment advice. Distributing stock
        recommendations in India may require SEBI Research Analyst registration.
        Model signals have not beaten buy-and-hold out of sample.
      </footer>
    </div>
  );
}
