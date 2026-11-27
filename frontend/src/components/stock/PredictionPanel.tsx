"use client";

// Intraday / Swing / Long-term predictions. Locked by default: the server sends
// a prediction only after POST /api/unlock for a signed-in user, so a locked
// card has no prediction numbers anywhere in the page or its requests. The
// stats on a locked card are the horizon's published held-out results.

import Link from "next/link";
import { useEffect, useState } from "react";
import { SignInButton, useAuth } from "@clerk/nextjs";
import clsx from "clsx";
import {
  authed, day, DISCLAIMER, edgeVerdict, inr, NA, pct, pp, spct, until,
  type Accuracy, type AccuracyRow, type HorizonKey, type Intraday, type LongRange, type StockData, type Swing,
  type Unlocked, type UserPredictions,
} from "@/lib/app";

export type Tab = "intraday" | "swing" | "long_term";
const TABS: { key: Tab; label: string }[] = [
  { key: "intraday", label: "Intraday" },
  { key: "swing", label: "Swing" },
  { key: "long_term", label: "Long-term" },
];
const SWINGS: HorizonKey[] = ["1W", "2W", "1M"];

function Experimental() {
  return <span className="rounded-md border border-amber/30 bg-amber/10 px-2 py-0.5 text-[11px] font-semibold text-amber">Experimental, under live validation</span>;
}

function Row({ k, v, tone }: { k: string; v: string; tone?: "green" | "red" }) {
  return (
    <div className="flex items-baseline justify-between gap-4 border-b border-border py-1.5 last:border-0">
      <dt className="text-xs text-muted">{k}</dt>
      <dd className={clsx("font-mono text-sm", tone === "green" && "text-green", tone === "red" && "text-red")}>{v}</dd>
    </div>
  );
}

function accuracyFor(acc: Accuracy | undefined, h: HorizonKey): AccuracyRow | undefined {
  const key = h === "intraday" ? "intraday" : h === "long_term" ? "3M" : h;
  return acc?.rows.find((r) => r.key === key);
}

function Stats({ a, h }: { a?: AccuracyRow; h: HorizonKey }) {
  if (!a || a.hit_rate == null) return <p className="text-xs text-muted">Held-out results: {NA}.</p>;
  if (h === "long_term") {
    return (
      <p className="text-xs leading-relaxed text-muted">
        3-month range held-out coverage {pct(a.range80_coverage)} (aim: 80%), test {a.period}. {a.note}
      </p>
    );
  }
  return (
    <p className="text-xs leading-relaxed text-muted">
      Held-out test{a.period && a.period !== "held-out test" ? ` (${a.period})` : ""}: hit {pct(a.hit_rate)} vs {pct(a.baseline)} baseline,
      edge {pp(a.edge)}, n = {(a.n_buy ?? a.n)?.toLocaleString("en-IN") ?? NA}. {edgeVerdict(a.edge_lo, a.edge_hi)}.
    </p>
  );
}

function LockedCard({ h, label, available, unavailableText, a, signedIn, remaining, busy, onUnlock }: {
  h: HorizonKey; label: string; available: boolean; unavailableText: string; a?: AccuracyRow; signedIn: boolean;
  remaining: number | null; busy: boolean; onUnlock: () => void;
}) {
  return (
    <div className="rounded-xl border border-dashed border-border bg-surface p-4" data-locked={h}>
      <div className="flex flex-wrap items-center gap-2">
        <svg aria-hidden width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="text-muted">
          <rect x="4" y="11" width="16" height="10" rx="2" /><path d="M8 11V7a4 4 0 0 1 8 0v4" />
        </svg>
        <h3 className="text-sm font-semibold">{available ? "Prediction locked" : unavailableText}</h3>
        <span className="text-xs text-muted">{label}</span>
      </div>
      <div className="mt-2"><Stats a={a} h={h} /></div>
      {available && (
        <div className="mt-3 flex flex-wrap items-center gap-3">
          {signedIn ? (
            <button type="button" onClick={onUnlock} disabled={busy || remaining === 0}
              className="rounded-lg bg-accent px-3 py-1.5 text-sm font-semibold text-on-accent hover:bg-accent-hover disabled:opacity-50">
              {busy ? "Unlocking…" : "Unlock"}
            </button>
          ) : (
            <SignInButton mode="modal">
              <button type="button" className="rounded-lg bg-accent px-3 py-1.5 text-sm font-semibold text-on-accent hover:bg-accent-hover">Sign in to unlock</button>
            </SignInButton>
          )}
          <span className="text-xs text-muted">
            {signedIn ? (remaining == null ? "" : remaining === 0 ? "No free unlocks left today. They reset at midnight IST." : `${remaining} free unlock${remaining === 1 ? "" : "s"} left today`) : "Free: 3 unlocks a day"}
          </span>
        </div>
      )}
    </div>
  );
}

function Foot({ u, a, h }: { u: Unlocked; a?: AccuracyRow; h: HorizonKey }) {
  return (
    <div className="mt-3 space-y-1.5 border-t border-border pt-3">
      <Stats a={a} h={h} />
      <p className="text-xs text-muted">Unlocked until {until(u.expires_at)}. {DISCLAIMER}</p>
    </div>
  );
}

function IntradayCard({ u, a }: { u: Unlocked; a?: AccuracyRow }) {
  const p = u.prediction as Intraday;
  const t = p.target;
  return (
    <div className="rounded-xl border border-border bg-surface p-4">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-sm font-semibold">For tomorrow&apos;s session</h3><Experimental />
      </div>
      <p className="mt-1 text-xs text-muted">{p.note}</p>
      <dl className="mt-3">
        {t && <Row k="Target" v={`${t.direction === "up" ? "▲" : "▼"} ${inr(t.price)} (${spct(t.distance_pct)})`} tone={t.direction === "up" ? "green" : "red"} />}
        {t && <Row k="Chance price touches it next session" v={pct(t.probability, 0)} />}
        <Row k="Next-day range, 80%" v={p.range80 ? `${inr(p.range80.low)} – ${inr(p.range80.high)}` : NA} />
        <Row k="Nearest support" v={inr(p.support?.price)} />
        <Row k="Nearest resistance" v={inr(p.resistance?.price)} />
        <Row k="Previous day high / low / close" v={`${inr(p.prev_day.high)} / ${inr(p.prev_day.low)} / ${inr(p.prev_day.close)}`} />
      </dl>
      <Foot u={u} a={a} h="intraday" />
    </div>
  );
}

function SwingCard({ u, a }: { u: Unlocked; a?: AccuracyRow }) {
  const p = u.prediction as Swing;
  const s = p.setup;
  return (
    <div className="rounded-xl border border-border bg-surface p-4">
      <div className="flex flex-wrap items-center gap-2"><h3 className="text-sm font-semibold">{u.label}</h3><Experimental /></div>
      {!s ? <p className="mt-2 text-sm">{p.reason ?? "No high-confidence setup today."}</p> : (
        <dl className="mt-3">
          <Row k="Entry zone (last close ± 0.5 ATR)" v={`${inr(s.entry_zone[0])} – ${inr(s.entry_zone[1])}`} />
          <Row k={`Target (${s.target_source})`} v={inr(s.target)} tone="green" />
          <Row k={`Stop (${s.stop_source})`} v={inr(s.stop)} tone="red" />
          <Row k="Risk : reward" v={s.risk_reward == null ? NA : `1 : ${s.risk_reward.toFixed(2)}`} />
          <Row k="Model probability of the up-move" v={pct(p.probability, 0)} />
          <Row k="Holding period" v={`up to ${p.holding_days} trading days`} />
        </dl>
      )}
      <Foot u={u} a={a} h={u.horizon} />
    </div>
  );
}

function LongCard({ u, a }: { u: Unlocked; a?: AccuracyRow }) {
  const rows = u.prediction as LongRange[];
  return (
    <div className="rounded-xl border border-border bg-surface p-4">
      <div className="flex flex-wrap items-center gap-2"><h3 className="text-sm font-semibold">Long-term price ranges</h3><Experimental /></div>
      <p className="mt-1 text-xs text-muted">Ranges, not targets: the backtest shows no edge on direction at these horizons. Refreshed weekly (Friday close).</p>
      <table className="mt-3 w-full text-sm">
        <thead><tr className="text-left text-xs text-muted"><th className="py-1 font-medium">Horizon</th><th className="py-1 font-medium text-right">80% range</th><th className="py-1 font-medium text-right">Held-out coverage</th></tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.horizon} className="border-t border-border">
              <td className="py-1.5">{r.horizon}</td>
              <td className="py-1.5 text-right font-mono">{r.range80 ? `${inr(r.range80.low, 0)} – ${inr(r.range80.high, 0)}` : NA}</td>
              <td className="py-1.5 text-right font-mono">{pct(r.coverage, 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <Foot u={u} a={a} h="long_term" />
    </div>
  );
}

export function PredictionPanel({ stock, accuracy, tab, onTab, onUnlocked }: {
  stock: StockData; accuracy?: Accuracy; tab: Tab; onTab: (t: Tab) => void;
  onUnlocked: (u: Partial<Record<HorizonKey, Unlocked>>) => void;
}) {
  const { isSignedIn, getToken } = useAuth();
  const [preds, setPreds] = useState<UserPredictions | null>(null);
  const [busy, setBusy] = useState<HorizonKey | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  // Load this user's unlocked horizons (state is set in the promise callback).
  useEffect(() => {
    if (!isSignedIn) return;
    let live = true;
    getToken()
      .then((token) => (token ? authed<UserPredictions>(`/api/predictions/${encodeURIComponent(stock.ticker)}`, token) : null))
      .then((p) => { if (live && p) { setPreds(p); onUnlocked(p.unlocked); } })
      .catch((e: Error) => { if (live) setMsg(e.message); });
    return () => { live = false; };
  }, [isSignedIn, getToken, stock.ticker, onUnlocked]);

  const unlock = async (h: HorizonKey) => {
    setBusy(h);
    setMsg(null);
    try {
      const token = await getToken();
      if (!token) throw new Error("Sign in again to unlock.");
      const u = await authed<Unlocked & { remaining_today: number }>("/api/unlock", token, {
        method: "POST", body: JSON.stringify({ ticker: stock.ticker, horizon: h }),
      });
      const next = { ...(preds?.unlocked ?? {}), [h]: u };
      setPreds((p) => ({ ...(p ?? { ticker: stock.ticker, locked: [], free_per_day: 3 }), unlocked: next, remaining_today: u.remaining_today,
        locked: (p?.locked ?? []).filter((x) => x !== h) }));
      onUnlocked(next);
    } catch (e) {
      setMsg((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const f = stock.flags;
  const swingAvail = new Set(f.swing_horizons ?? []);
  const card = (h: HorizonKey, label: string) => {
    const u = preds?.unlocked[h];
    const a = accuracyFor(accuracy, h);
    if (u) return h === "intraday" ? <IntradayCard key={h} u={u} a={a} /> : h === "long_term" ? <LongCard key={h} u={u} a={a} /> : <SwingCard key={h} u={u} a={a} />;
    const available = h === "intraday" ? f.has_intraday : h === "long_term" ? f.has_long_term !== false : swingAvail.has(h);
    const unavailableText = h === "intraday" ? "No target published for the next session" : "No high-confidence setup today";
    return <LockedCard key={h} h={h} label={label} available={available} unavailableText={unavailableText} a={a}
      signedIn={!!isSignedIn} remaining={preds?.remaining_today ?? null} busy={busy === h} onUnlock={() => void unlock(h)} />;
  };

  return (
    <section aria-label="Predictions">
      <div className="flex gap-1 border-b border-border" role="tablist" aria-label="Prediction horizon">
        {TABS.map((t) => (
          <button key={t.key} type="button" role="tab" aria-selected={tab === t.key} onClick={() => onTab(t.key)}
            className={clsx("-mb-px border-b-2 px-3 py-2 text-sm font-semibold", tab === t.key ? "border-accent text-foreground" : "border-transparent text-muted hover:text-foreground")}>
            {t.label}
          </button>
        ))}
        <Link href="/unlock" className="ml-auto self-center text-xs text-muted hover:text-foreground">All unlocks</Link>
      </div>
      <div className="space-y-3 pt-4" role="tabpanel">
        {tab === "intraday" && card("intraday", "Next session, from end-of-day data")}
        {tab === "swing" && SWINGS.map((h) => card(h, h === "1W" ? "Swing, 1 week" : h === "2W" ? "Swing, 2 weeks" : "Swing, 1 month"))}
        {tab === "long_term" && card("long_term", "3 months to 5 years")}
        {msg && <p role="alert" className="text-sm text-red">{msg}{/free unlocks/.test(msg) && <> <Link href="/unlock" className="underline">See your unlocks</Link></>}</p>}
        <p className="text-xs text-muted">Data as of close, {day(stock.data_date)}.</p>
      </div>
    </section>
  );
}
