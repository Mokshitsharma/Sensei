import type { AccuracyBreakdown, Indices, PaperTrade, Portfolio, Quote, StockListItem } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function get<T>(path: string, token?: string): Promise<T> {
  // Public data changes once a day (16:30 IST): cache it (ISR, 10 min) on the
  // server. Anything sent with a user token is never cached.
  const res = await fetch(`${API_BASE}${path}`, token
    ? { cache: "no-store", headers: { Authorization: `Bearer ${token}` } }
    : { next: { revalidate: 600 } });
  if (!res.ok) {
    throw new Error(`API ${path} failed: ${res.status}`);
  }
  return res.json() as Promise<T>;
}

async function post<T>(path: string, body: unknown, token: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    cache: "no-store",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`API ${path} failed: ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  indices: () => get<Indices>("/api/indices"),
  stocks: () => get<StockListItem[]>("/api/stocks"),
  quote: (ticker: string) => get<Quote>(`/api/stocks/${encodeURIComponent(ticker)}/quote`),
  predictionsAccuracyBreakdown: () =>
    get<AccuracyBreakdown>("/api/predictions/accuracy/breakdown"),
  portfolio: (token: string) => get<Portfolio>("/api/portfolio", token),
  portfolioHistory: (token: string) =>
    get<PaperTrade[]>("/api/portfolio/history", token),
  trade: (
    token: string,
    body: { ticker: string; side: "BUY" | "SELL"; quantity: number }
  ) => post<PaperTrade>("/api/portfolio/trade", body, token),
};
