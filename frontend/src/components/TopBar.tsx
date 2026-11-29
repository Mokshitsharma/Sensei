import Link from "next/link";
import { AuthButtons } from "./AuthButtons";
import type { StockListItem } from "@/lib/types";
import { SearchBar } from "./SearchBar";

const NAV_ITEMS = [
  { label: "Explore", href: "/explore", enabled: true },
  { label: "Unlock predictions", href: "/unlock", enabled: true },
  { label: "Track Record", href: "/track-record", enabled: true },
  { label: "Scorecard", href: "/scorecard", enabled: true },
  { label: "Verifier", href: "/verifier", enabled: true },
  // paper trading needs sign-in, so the link exists only when NEXT_PUBLIC_AUTH=clerk
  ...(process.env.NEXT_PUBLIC_AUTH === "clerk" ? [{ label: "Portfolio", href: "/portfolio", enabled: true }] : []),
];

export function TopBar({ stocks }: { stocks: StockListItem[] }) {
  return (
    <header className="flex items-center gap-3 sm:gap-5 border-b border-border bg-surface px-3 sm:px-4 py-3">
      <Link href="/" className="font-[family-name:var(--font-display)] text-lg sm:text-xl font-extrabold tracking-tight text-foreground shrink-0">
        Sensei
      </Link>

      <nav className="hidden md:flex items-center gap-1 shrink-0">
        {NAV_ITEMS.map((item) =>
          item.enabled ? (
            <Link
              key={item.label}
              href={item.href}
              className="rounded-md px-2.5 py-1.5 text-sm font-medium text-muted hover:text-foreground hover:bg-surface-2"
            >
              {item.label}
            </Link>
          ) : (
            <span
              key={item.label}
              title="Coming soon"
              className="flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-sm font-medium text-muted/40 cursor-not-allowed"
            >
              {item.label}
              <span className="text-[10px] border border-border rounded px-1 py-0.5">
                Soon
              </span>
            </span>
          )
        )}
      </nav>

      <div className="flex-1 min-w-0">
        <SearchBar stocks={stocks} />
      </div>
      <div className="flex items-center gap-3 sm:gap-4 shrink-0 text-muted">
        <button aria-label="Notifications" className="hover:text-foreground">
          🔔
        </button>
        <Link href="/settings" aria-label="Settings" className="hover:text-foreground">
          ⚙
        </Link>
        <AuthButtons />
      </div>
    </header>
  );
}
