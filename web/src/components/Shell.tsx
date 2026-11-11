"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState, useSyncExternalStore } from "react";
import { Search, type SearchItem } from "./Search";
import { Icon } from "./ui";

export const NAV = [
  { href: "/", label: "Dashboard" },
  { href: "/track-record/", label: "Track Record" },
  { href: "/accuracy/", label: "Accuracy" },
  { href: "/verifier/", label: "Verifier" },
  { href: "/methodology/", label: "Methodology" },
];

const KEY = "sensei-theme";

const subscribe = (cb: () => void) => {
  window.addEventListener("sensei-theme", cb);
  return () => window.removeEventListener("sensei-theme", cb);
};
const readTheme = () => (document.documentElement.dataset.theme === "light" ? "light" : "dark");

function ThemeToggle() {
  const theme = useSyncExternalStore(subscribe, readTheme, () => null);
  const flip = () => {
    const next = theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem(KEY, next);
    } catch {
      /* storage blocked: the choice lasts for this page view */
    }
    window.dispatchEvent(new Event("sensei-theme"));
  };
  const label = theme === "light" ? "Switch to dark theme" : "Switch to light theme";
  return (
    <button type="button" className="btn ghost icon-btn" onClick={flip} aria-label={label} title={label}>
      <Icon name={theme === "light" ? "moon" : "sun"} size={15} />
    </button>
  );
}

function Wordmark() {
  return (
    <Link href="/" className="wordmark" aria-label="Sensei AI, dashboard">
      <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden>
        <rect x="1" y="1" width="18" height="18" rx="4" fill="none" stroke="currentColor" strokeWidth="1.5" />
        <path d="M5 13.5 8.5 9l2.5 2.5L15 6" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      <span className="wm-text">Sensei AI</span>
    </Link>
  );
}

export function Nav({ items }: { items: SearchItem[] }) {
  const path = usePathname() || "/";
  const norm = path.endsWith("/") ? path : `${path}/`;
  const [open, setOpen] = useState(false);
  const [lastPath, setLastPath] = useState(path);
  if (lastPath !== path) {
    setLastPath(path);
    setOpen(false);
  }
  const current = (href: string) => (href === "/" ? norm === "/" || norm.startsWith("/stock/") : norm.startsWith(href));
  return (
    <header className="nav">
      <div className="page nav-in">
        <Wordmark />
        <nav className="nav-links" aria-label="Main">
          {NAV.map((n) => (
            <Link key={n.href} href={n.href} aria-current={current(n.href) ? "page" : undefined}>{n.label}</Link>
          ))}
        </nav>
        <div className="nav-right">
          <Search items={items} />
          <ThemeToggle />
          <button type="button" className="btn ghost icon-btn nav-menu-btn" aria-expanded={open} aria-controls="mobile-menu"
            aria-label={open ? "Close menu" : "Open menu"} onClick={() => setOpen((o) => !o)}>
            <Icon name={open ? "close" : "menu"} size={16} />
          </button>
        </div>
      </div>
      <nav id="mobile-menu" className="mobile-menu" data-open={open} aria-label="Main, mobile">
        {NAV.map((n) => (
          <Link key={n.href} href={n.href} aria-current={current(n.href) ? "page" : undefined}>{n.label}</Link>
        ))}
      </nav>
    </header>
  );
}
