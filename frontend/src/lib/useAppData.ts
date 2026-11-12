"use client";

// Client-side cache for public app data, matched to the API (data changes once
// a day): stale time STALE_MS (10 min), request dedupe, stale-while-revalidate.
import { useEffect, useState } from "react";
import { API_BASE, STALE_MS } from "./app";

type Entry = { at: number; data?: unknown; error?: Error; promise?: Promise<unknown> };
const cache = new Map<string, Entry>();
const listeners = new Map<string, Set<() => void>>();

async function getJson<T>(path: string): Promise<T> {
  const r = await fetch(`${API_BASE}${path}`);
  if (!r.ok) throw new Error(r.status === 503 ? "Data is being refreshed. Try again in a few minutes." : `Request failed (${r.status})`);
  return r.json() as Promise<T>;
}

function load(path: string): Promise<unknown> {
  const e = cache.get(path);
  if (e?.promise) return e.promise; // dedupe
  const promise = getJson(path)
    .then((data) => { cache.set(path, { at: Date.now(), data }); })
    .catch((error: Error) => { cache.set(path, { at: Date.now(), data: cache.get(path)?.data, error }); })
    .finally(() => listeners.get(path)?.forEach((f) => f()));
  cache.set(path, { ...(e ?? { at: 0 }), promise });
  return promise;
}

/** Start loading public data early (e.g. on hover over a link). */
export function prefetchAppData(path: string) {
  const e = cache.get(path);
  if (!e || (!e.promise && Date.now() - e.at > STALE_MS)) void load(path);
}

export function seedAppData(path: string, data: unknown) {
  if (!cache.has(path)) cache.set(path, { at: Date.now(), data });
}

export function useAppData<T>(path: string | null, initial?: T): { data: T | undefined; error: Error | undefined; loading: boolean } {
  const [, tick] = useState(0);
  if (path && initial !== undefined) seedAppData(path, initial);
  useEffect(() => {
    if (!path) return;
    const f = () => tick((n) => n + 1);
    if (!listeners.has(path)) listeners.set(path, new Set());
    listeners.get(path)!.add(f);
    prefetchAppData(path); // stale-while-revalidate: show cached data, refresh after STALE_MS
    return () => { listeners.get(path)?.delete(f); };
  }, [path]);
  const e = path ? cache.get(path) : undefined;
  return { data: e?.data as T | undefined, error: e?.data === undefined ? e?.error : undefined, loading: !!path && e?.data === undefined && !e?.error };
}

