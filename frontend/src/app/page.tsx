import Link from "next/link";
import { SignInButton } from "@clerk/nextjs";
import { auth } from "@clerk/nextjs/server";
import { api } from "@/lib/api";
import { TickerStrip } from "@/components/TickerStrip";
import { BackgroundChart } from "@/components/BackgroundChart";
import { PhoneStory } from "@/components/PhoneStory";
import { FeaturedStockTicker } from "@/components/FeaturedStockTicker";

const FEATURED_TICKER = "SBIN.NS";
const FEATURED_NAME = "SBI";

export default async function LandingPage() {
  const [indices, { userId }, featuredQuote] = await Promise.all([
    api.indices().catch(() => ({})),
    auth(),
    api.quote(FEATURED_TICKER).catch(() => null),
  ]);
  const isSignedIn = Boolean(userId);

  return (
    <div className="min-h-screen flex flex-col bg-background">
      <TickerStrip indices={indices} />

      <header className="flex items-center justify-between px-6 sm:px-10 py-4">
        <span className="font-[family-name:var(--font-display)] text-xl font-extrabold tracking-tight text-foreground">
          Sensei
        </span>
        <nav className="flex items-center gap-1 sm:gap-3 text-sm">
          <Link href="/track-record" className="px-3 py-2 text-muted hover:text-foreground">
            Track record
          </Link>
          {isSignedIn ? (
            <Link
              href="/explore"
              className="rounded-md bg-accent px-4 py-2 font-semibold text-on-accent hover:bg-accent-hover"
            >
              Open dashboard
            </Link>
          ) : (
            <SignInButton mode="modal" forceRedirectUrl="/explore">
              <button className="px-3 py-2 font-medium text-muted hover:text-foreground">
                Sign in
              </button>
            </SignInButton>
          )}
        </nav>
      </header>

      <main className="relative flex-1 overflow-hidden px-6 sm:px-10 py-14 lg:py-20">
        <BackgroundChart />

        <div className="relative z-10 mx-auto flex max-w-6xl flex-col gap-14 lg:flex-row lg:items-center lg:justify-between lg:gap-12">
          <div className="flex max-w-xl flex-col items-start text-left">
            <h1 className="text-[2.6rem] leading-[1.05] sm:text-[3.6rem] font-extrabold text-foreground">
              Stock calls you can check before you trust them.
            </h1>

            <p className="mt-6 text-muted text-base sm:text-lg leading-relaxed">
              Sensei looks at 58 large NSE stocks every evening and publishes
              entry, target and stop for the next day, week or month. Each call is
              saved before the market opens and scored when it closes, wins and
              misses alike.
            </p>

            <FeaturedStockTicker
              initial={{ name: FEATURED_NAME, ticker: FEATURED_TICKER, quote: featuredQuote }}
            />

            <div className="mt-9 flex flex-wrap items-center gap-x-5 gap-y-3">
              <Link
                href="/explore"
                className="rounded-md bg-accent px-6 py-3 text-sm font-semibold text-on-accent hover:bg-accent-hover"
              >
                Browse stocks
              </Link>
              <Link
                href="/track-record"
                className="text-sm font-medium text-foreground underline decoration-accent decoration-2 underline-offset-[6px] hover:decoration-foreground"
              >
                See how past calls did
              </Link>
            </div>

            <p className="mt-14 max-w-md text-xs leading-relaxed text-muted">
              Free to browse, no account needed. Sensei doesn&apos;t place trades
              or connect to a broker, and nothing here is investment advice.
              Educational research only; distributing stock recommendations in India may
              require SEBI Research Analyst registration.
            </p>
          </div>

          <PhoneStory />
        </div>
      </main>
    </div>
  );
}
