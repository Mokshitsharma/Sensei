import type { Signal } from "@/lib/api";

export function Chip({ s }: { s: Signal }) {
  return <span className={`chip ${s}`}>{s === "BUY" ? "Buy" : s === "SELL" ? "Sell" : "Hold"}</span>;
}
