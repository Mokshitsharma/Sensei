"use client";

import { useSyncExternalStore } from "react";

type Theme = "dark" | "light";
const EVENT = "sensei-theme-change";

function applyTheme(theme: Theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("sensei-theme", theme);
  window.dispatchEvent(new Event(EVENT));
}

function subscribe(cb: () => void) {
  window.addEventListener("storage", cb);
  window.addEventListener(EVENT, cb);
  return () => {
    window.removeEventListener("storage", cb);
    window.removeEventListener(EVENT, cb);
  };
}

export function ThemeToggle() {
  const stored = useSyncExternalStore(
    subscribe,
    () => localStorage.getItem("sensei-theme") ?? "dark",
    () => null,
  );
  const theme: Theme | null = stored === null ? null : stored === "light" ? "light" : "dark";

  if (theme === null) {
    return <div className="h-10 w-full max-w-xs rounded-lg bg-surface-2 animate-pulse" />;
  }

  return (
    <div className="inline-flex rounded-lg border border-border bg-surface-2 p-1">
      <button
        onClick={() => {
          applyTheme("dark");
        }}
        className={`flex items-center gap-2 rounded-md px-4 py-2 text-sm font-medium transition-colors ${
          theme === "dark"
            ? "bg-accent text-on-accent"
            : "text-muted hover:text-foreground"
        }`}
      >
        🌙 Dark
      </button>
      <button
        onClick={() => {
          applyTheme("light");
        }}
        className={`flex items-center gap-2 rounded-md px-4 py-2 text-sm font-medium transition-colors ${
          theme === "light"
            ? "bg-accent text-on-accent"
            : "text-muted hover:text-foreground"
        }`}
      >
        ☀️ Light
      </button>
    </div>
  );
}
