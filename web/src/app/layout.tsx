import type { Metadata, Viewport } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import Link from "next/link";
import { Nav } from "@/components/Shell";
import { InfoTip, RegimeBadge, DISCLAIMER } from "@/components/ui";
import { loadMarket } from "@/lib/data";
import { date, num, spct } from "@/lib/format";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter", display: "swap" });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-mono", weight: ["400", "500"], display: "swap" });

export const metadata: Metadata = {
  title: { default: "Sensei AI", template: "%s · Sensei AI" },
  description: "End-of-day research for Nifty 50 stocks: next-day ranges, experimental price targets and their measured track record.",
  robots: { index: false, follow: false },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: dark)", color: "#0B1220" },
    { media: "(prefers-color-scheme: light)", color: "#F5F7FA" },
  ],
};

// Runs before first paint: applies the saved theme (default dark) so the page never flashes.
const THEME_SCRIPT = `(function(){try{var t=localStorage.getItem("sensei-theme");document.documentElement.dataset.theme=t==="light"?"light":"dark"}catch(e){document.documentElement.dataset.theme="dark"}})();`;

function MarketStrip() {
  const m = loadMarket();
  const na = "Not available in the latest export";
  return (
    <div className="strip" aria-label="Market summary">
      <div className="page strip-in">
        <span className="strip-item">
          Nifty 50
          {m?.nifty.value != null ? (
            <>
              <span className="num">{num(m.nifty.value, 2)}</span>
              <span className={`num ${m.nifty.change_pct == null ? "flat" : m.nifty.change_pct >= 0 ? "up" : "down"}`}>
                {m.nifty.change_pct == null ? "—" : `${m.nifty.change_pct >= 0 ? "▲" : "▼"} ${spct(m.nifty.change_pct)}`}
              </span>
            </>
          ) : (
            <span className="num" title={na}>—</span>
          )}
        </span>
        <span className="strip-item">
          India VIX
          {m?.vix.value != null ? <span className="num">{num(m.vix.value, 2)}</span> : <span className="num" title={na}>—</span>}
        </span>
        <span className="strip-item">
          Regime
          <RegimeBadge r={m?.regime} />
          {m?.regime_rule && <InfoTip below text={`Market regime from the Nifty 50: ${m.regime_rule}.`} />}
        </span>
        <span className="strip-asof">{m ? `Data as of close, ${date(m.as_of)}` : "Data not exported yet"}</span>
      </div>
    </div>
  );
}

function Footer() {
  const m = loadMarket();
  return (
    <footer className="footer">
      <div className="page footer-in">
        <div>
          <p><strong>{DISCLAIMER}</strong></p>
          <p>
            Prices: Yahoo Finance via yfinance, end-of-day, adjusted for splits and dividends. Nothing on this site is real-time.
            {m && ` Last update: ${date(m.as_of)} close, exported ${m.generated_at.replace("T", " ").slice(0, 16)} IST.`}
          </p>
        </div>
        <nav aria-label="Footer">
          <Link href="/methodology/">Methodology</Link>
          <Link href="/accuracy/">Accuracy</Link>
          <Link href="/track-record/">Track record</Link>
          <Link href="/replay/">Replay a past date</Link>
        </nav>
      </div>
    </footer>
  );
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  const m = loadMarket();
  const items = (m?.stocks ?? []).map((s) => ({ slug: s.slug, symbol: s.symbol, name: s.name, sector: s.sector }));
  return (
    <html lang="en-IN" className={`${inter.variable} ${mono.variable}`} data-theme="dark" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body>
        <Nav items={items} />
        <MarketStrip />
        <main className="page" id="main">{children}</main>
        <Footer />
      </body>
    </html>
  );
}
