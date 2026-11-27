"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { SignInButton, useAuth } from "@clerk/nextjs";
import clsx from "clsx";
import { authed, day, until, HORIZONS, type HorizonKey, type Market, type MyUnlocks, type StockRow } from "@/lib/app";
import { useAppData } from "@/lib/useAppData";

const SHORT: Record<HorizonKey, string> = { intraday: "Intraday", "1W": "1W", "2W": "2W", "1M": "1M", long_term: "Long-term" };

function available(s: StockRow, h: HorizonKey): boolean {
  if (h === "intraday") return s.has_intraday;
  if (h === "long_term") return s.has_long_term !== false;
  return (s.swing_horizons ?? []).includes(h);
}

export function UnlockGrid({ initial }: { initial: Market }) {
  const { data } = useAppData<Market>("/api/app/market", initial);
  const m = data ?? initial;
  const { isSignedIn, getToken } = useAuth();
  const [mine, setMine] = useState<MyUnlocks | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [onlyAvailable, setOnlyAvailable] = useState(true);

  const [version, setVersion] = useState(0);
  const load = useCallback(() => setVersion((v) => v + 1), []);
  useEffect(() => {
    if (!isSignedIn) return;
    let live = true;
    getToken()
      .then((t) => (t ? authed<MyUnlocks>("/api/unlocks", t) : null))
      .then((u) => { if (live && u) setMine(u); })
      .catch(() => {});
    return () => { live = false; };
  }, [isSignedIn, getToken, version]);

  const active = useMemo(() => new Map((mine?.unlocks ?? []).map((u) => [`${u.ticker}|${u.horizon}`, u])), [mine]);
  const rows = m.stocks.filter((s) => !onlyAvailable || s.has_intraday || s.has_swing);

  const unlock = async (ticker: string, h: HorizonKey) => {
    setBusy(`${ticker}|${h}`);
    setMsg(null);
    try {
      const t = await getToken();
      if (!t) throw new Error("Sign in again to unlock.");
      await authed("/api/unlock", t, { method: "POST", body: JSON.stringify({ ticker, horizon: h }) });
      load();
      setMsg(`Unlocked ${ticker.replace(".NS", "")} ${SHORT[h]}. Open the stock to see it.`);
    } catch (e) {
      setMsg((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-3 rounded-xl border border-border bg-surface p-4">
        {isSignedIn ? (
          <p className="text-sm">
            <span className="font-mono text-lg font-semibold">{mine ? mine.remaining_today : "…"}</span>
            <span className="text-muted"> of {mine?.free_per_day ?? 3} free unlocks left today. They reset at midnight IST.</span>
          </p>
        ) : (
          <>
            <p className="text-sm text-muted">Sign in to unlock predictions. Free: 3 a day.</p>
            <SignInButton mode="modal">
              <button type="button" className="rounded-lg bg-accent px-3 py-1.5 text-sm font-semibold text-on-accent hover:bg-accent-hover">Sign in</button>
            </SignInButton>
          </>
        )}
        <label className="ml-auto inline-flex items-center gap-2 text-sm text-muted">
          <input type="checkbox" checked={onlyAvailable} onChange={(e) => setOnlyAvailable(e.target.checked)} className="accent-[var(--accent)]" />
          Only stocks with a target or setup today
        </label>
      </div>
      {msg && <p role="status" className="text-sm">{msg}</p>}

      {isSignedIn && mine && mine.unlocks.length > 0 && (
        <section className="rounded-xl border border-border bg-surface p-4">
          <h2 className="mb-2 text-sm font-semibold">Unlocked now</h2>
          <ul className="flex flex-wrap gap-2">
            {mine.unlocks.map((u) => (
              <li key={`${u.ticker}|${u.horizon}`}>
                <Link href={`/stock/${encodeURIComponent(u.ticker)}`} className="inline-block rounded-lg border border-border px-3 py-1.5 text-sm hover:bg-surface-2">
                  <span className="font-semibold">{u.ticker.replace(".NS", "")}</span> {SHORT[u.horizon]}
                  <span className="block text-[11px] text-muted">until {until(u.expires_at)}</span>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="overflow-x-auto rounded-xl border border-border bg-surface">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-border text-left text-xs text-muted">
              <th className="px-4 py-2 font-medium">Stock</th>
              {HORIZONS.map((h) => <th key={h.key} className="px-2 py-2 text-center font-medium">{SHORT[h.key]}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => (
              <tr key={s.ticker} className="border-b border-border last:border-0">
                <td className="px-4 py-2">
                  <Link href={`/stock/${encodeURIComponent(s.ticker)}`} className="font-semibold hover:text-accent">{s.symbol}</Link>
                </td>
                {HORIZONS.map((h) => {
                  const key = `${s.ticker}|${h.key}`;
                  const u = active.get(key);
                  const ok = available(s, h.key);
                  return (
                    <td key={h.key} className="px-2 py-2 text-center">
                      {u ? (
                        <Link href={`/stock/${encodeURIComponent(s.ticker)}`} className="text-xs font-semibold text-green">Unlocked</Link>
                      ) : !ok ? (
                        <span className="text-xs text-muted" title="No target or setup today">None today</span>
                      ) : isSignedIn ? (
                        <button type="button" onClick={() => void unlock(s.ticker, h.key)} disabled={busy === key || mine?.remaining_today === 0}
                          aria-label={`Unlock ${s.symbol} ${h.label}`}
                          className={clsx("rounded-md border border-dashed border-border px-2 py-1 text-xs font-semibold hover:bg-surface-2 disabled:opacity-40")}>
                          {busy === key ? "…" : "🔒 Unlock"}
                        </button>
                      ) : (
                        <span className="text-xs" aria-label="Locked">🔒</span>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="border-t border-border px-4 py-2 text-xs text-muted">
          Predictions as of close, {day(m.data_date)}. Intraday and swing unlocks last until the next close; long-term ranges
          until the next weekly refresh (Friday close). Unlocking the same prediction again is free.
        </p>
      </section>
    </div>
  );
}
