// Number and date formatting. Every function returns "—" for a missing value,
// never 0, so an absent metric can't be mistaken for a measured one.

export const NA = "—";

const ok = (x: number | null | undefined): x is number => x != null && Number.isFinite(x);

/** ₹ with Indian digit grouping: ₹1,23,456.70 */
export function inr(x: number | null | undefined, digits = 2): string {
  if (!ok(x)) return NA;
  return `₹${x.toLocaleString("en-IN", { minimumFractionDigits: digits, maximumFractionDigits: digits })}`;
}

/** Plain number with Indian grouping */
export function num(x: number | null | undefined, digits = 0): string {
  if (!ok(x)) return NA;
  return x.toLocaleString("en-IN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** 0.7574 -> "75.7%" */
export function pct(x: number | null | undefined, digits = 1): string {
  if (!ok(x)) return NA;
  return `${(x * 100).toFixed(digits)}%`;
}

/** Signed percent with a real minus sign: +1.24% / −0.80% */
export function spct(x: number | null | undefined, digits = 2): string {
  if (!ok(x)) return NA;
  const v = (x * 100).toFixed(digits);
  if (Number(v) === 0) return `${(0).toFixed(digits)}%`;
  return `${x > 0 ? "+" : "−"}${v.replace("-", "")}%`;
}

/** Percentage points: +18.9 pp */
export function pp(x: number | null | undefined, digits = 1): string {
  if (!ok(x)) return NA;
  const v = Math.abs(x * 100).toFixed(digits);
  return `${x >= 0 ? "+" : "−"}${v} pp`;
}

/** 95% interval in pp: "+14.5 to +22.0 pp" */
export function ppRange(lo: number | null | undefined, hi: number | null | undefined): string {
  if (!ok(lo) || !ok(hi)) return NA;
  return `${pp(lo).replace(" pp", "")} to ${pp(hi)}`;
}

export function sign(x: number | null | undefined): "up" | "down" | "flat" {
  if (!ok(x) || x === 0) return "flat";
  return x > 0 ? "up" : "down";
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "2026-11-09" -> "9 Nov 2026" (no timezone conversion: these are NSE dates) */
export function date(iso: string | null | undefined, withYear = true): string {
  if (!iso) return NA;
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  if (!y || !m || !d) return NA;
  return withYear ? `${d} ${MONTHS[m - 1]} ${y}` : `${d} ${MONTHS[m - 1]}`;
}

export function regimeLabel(r: string | null | undefined): string {
  return r === "bull" ? "Bullish" : r === "bear" ? "Bearish" : r === "mixed" ? "Neutral" : NA;
}

export const SECTOR_LABEL: Record<string, string> = {
  FIN: "Financials",
  IT: "IT",
  AUTO: "Auto",
  FMCG: "FMCG",
  HEALTH: "Healthcare",
  METALS: "Metals",
  ENERGY: "Energy",
  MATERIALS: "Materials",
  INDUSTRIALS: "Industrials",
  CONSUMER: "Consumer",
  TELECOM: "Telecom",
};

export const sectorLabel = (s: string | null | undefined) => (s ? SECTOR_LABEL[s] ?? s : NA);
