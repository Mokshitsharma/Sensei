"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV = [
  { href: "/", label: "Signals" },
  { href: "/accuracy/", label: "Accuracy" },
  { href: "/replay/", label: "Replay" },
];

export function Shell({ children }: { children: React.ReactNode }) {
  const path = usePathname() || "/";
  const norm = path.endsWith("/") ? path : `${path}/`;
  return (
    <>
      <header className="top">
        <div className="wrap">
          <Link href="/" className="brand">Sensei</Link>
          <nav className="nav" aria-label="Main">
            {NAV.map((n) => (
              <Link key={n.href} href={n.href} aria-current={norm === n.href ? "page" : undefined}>
                {n.label}
              </Link>
            ))}
          </nav>
        </div>
      </header>
      <div className="caveat" role="note">
        <div className="wrap">
          Not investment advice. Past performance, including these backtests, does not guarantee future results.
        </div>
      </div>
      <main>
        <div className="wrap">{children}</div>
      </main>
    </>
  );
}
