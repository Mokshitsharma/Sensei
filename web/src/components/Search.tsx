"use client";

import { useRouter } from "next/navigation";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Icon } from "./ui";
import { sectorLabel } from "@/lib/format";

export interface SearchItem {
  slug: string;
  symbol: string;
  name: string;
  sector: string | null;
}

function score(it: SearchItem, q: string): number {
  const s = it.symbol.toLowerCase();
  const n = it.name.toLowerCase();
  if (s === q) return 0;
  if (s.startsWith(q)) return 1;
  if (n.startsWith(q)) return 2;
  if (n.split(/\s+/).some((w) => w.startsWith(q))) return 3;
  if (s.includes(q) || n.includes(q)) return 4;
  return -1;
}

export function Search({ items }: { items: SearchItem[] }) {
  const router = useRouter();
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const listId = useId();

  const results = useMemo(() => {
    const t = q.trim().toLowerCase();
    if (!t) return items;
    return items
      .map((it) => ({ it, s: score(it, t) }))
      .filter((x) => x.s >= 0)
      .sort((a, b) => a.s - b.s || a.it.symbol.localeCompare(b.it.symbol))
      .map((x) => x.it);
  }, [q, items]);

  // "/" focuses the search from anywhere except a text field
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "/" || e.metaKey || e.ctrlKey || e.altKey) return;
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable)) return;
      e.preventDefault();
      input.current?.focus();
      setOpen(true);
    };
    const onDown = (e: MouseEvent) => {
      if (box.current && !box.current.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onDown);
    };
  }, []);

  const go = (it: SearchItem | undefined) => {
    if (!it) return;
    setOpen(false);
    setQ("");
    input.current?.blur();
    router.push(`/stock/${it.slug}/`);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setOpen(true);
      setActive((a) => Math.min(a + 1, Math.max(results.length - 1, 0)));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((a) => Math.max(a - 1, 0));
    } else if (e.key === "Enter") {
      e.preventDefault();
      go(results[active]);
    } else if (e.key === "Escape") {
      if (q) setQ("");
      else {
        setOpen(false);
        input.current?.blur();
      }
    }
  };

  useEffect(() => {
    if (!open) return;
    document.getElementById(`${listId}-${active}`)?.scrollIntoView({ block: "nearest" });
  }, [active, open, listId]);

  const show = open;
  return (
    <div className="search" ref={box}>
      <span className="s-icon"><Icon name="search" /></span>
      <input
        ref={input}
        className="input"
        type="search"
        role="combobox"
        aria-expanded={show}
        aria-controls={listId}
        aria-autocomplete="list"
        aria-activedescendant={show && results[active] ? `${listId}-${active}` : undefined}
        aria-label={`Search ${items.length} stocks by ticker or name`}
        placeholder="Search stocks"
        value={q}
        autoComplete="off"
        spellCheck={false}
        onChange={(e) => {
          setQ(e.target.value);
          setActive(0);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onKeyDown={onKeyDown}
      />
      {q ? (
        <button type="button" className="btn ghost icon-btn clear" aria-label="Clear search"
          onClick={() => { setQ(""); setActive(0); input.current?.focus(); }}>
          <Icon name="close" size={12} />
        </button>
      ) : (
        <span className="kbd" aria-hidden>/</span>
      )}
      {show && (
        <ul className="search-list" id={listId} role="listbox" aria-label="Stocks">
          {results.length === 0 ? (
            <li className="empty-row" role="option" aria-selected={false} aria-disabled>
              No stock matches &ldquo;{q}&rdquo;. Try a ticker such as TCS or a name such as Infosys.
            </li>
          ) : (
            results.map((it, i) => (
              <li key={it.slug} id={`${listId}-${i}`} role="option" aria-selected={i === active}
                onMouseEnter={() => setActive(i)} onMouseDown={(e) => { e.preventDefault(); go(it); }}>
                <span>
                  <span className="num" style={{ fontWeight: 500 }}>{it.symbol}</span>{" "}
                  <span className="t2">{it.name}</span>
                </span>
                <span className="small t2">{sectorLabel(it.sector)}</span>
              </li>
            ))
          )}
        </ul>
      )}
    </div>
  );
}
