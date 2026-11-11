// Build-time loaders (server components only). The site is a static export:
// pages are rendered once at `next build` from web/public/data/v2, which
// scripts/export_web.py writes after the daily job. A missing file renders
// the page's "Not available" state; nothing is substituted.
import { readFileSync } from "node:fs";
import path from "node:path";
import type { Accuracy, Market, StockDetail, Track } from "./types";

const DIR = path.join(process.cwd(), "public", "data", "v2");

function read<T>(rel: string): T | null {
  try {
    return JSON.parse(readFileSync(path.join(DIR, rel), "utf8")) as T;
  } catch {
    return null;
  }
}

export const loadMarket = () => read<Market>("market.json");
export const loadTrack = () => read<Track>("track.json");
export const loadAccuracy = () => read<Accuracy>("accuracy.json");
export const loadStock = (slug: string) => read<StockDetail>(`stocks/${slug}.json`);
