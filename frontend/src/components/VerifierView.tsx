"use client";

import { useCallback, useRef, useState } from "react";
import clsx from "clsx";
import { Card } from "./ui/Card";
import { Badge } from "./ui/Badge";
import { API_BASE, DISCLAIMER, NA, day, edgeText, inr, num, pct, spct } from "@/lib/forward";

const MAX_BYTES = 1_000_000;
const REQUIRED = ["date", "ticker", "direction", "target_price"];

type Stage = "idle" | "checking" | "waking" | "scoring" | "done" | "error";
interface Issue { row: number | null; column: string | null; message: string }
interface Row {
  row: number; date: string; ticker: string; direction: string; target_price: number; h: number; status: string;
  close?: number; hit?: boolean; baseline?: number | null; net?: number;
}
interface Summary {
  n_uploaded_valid: number; n_scored: number; coverage: number; n_unresolved: number; cost_per_side: number; baseline_days: number;
  hit_rate?: number; baseline?: number; edge?: number; edge_lo?: number | null; edge_hi?: number | null; avg_distance_pct?: number;
  pnl_avg_net?: number; pnl_sum_net?: number; trade_win_rate?: number; dates?: [string, string]; n_baseline?: number;
}
interface Result { ok: boolean; errors: Issue[]; rows: (Row & Record<string, unknown>)[]; summary: Summary | null; verdict: string | null }

const STEPS: { key: Stage; label: string }[] = [
  { key: "checking", label: "Validating" },
  { key: "scoring", label: "Scoring" },
  { key: "done", label: "Results" },
];

async function ping(ms: number): Promise<boolean> {
  const c = new AbortController();
  const t = setTimeout(() => c.abort(), ms);
  try {
    return (await fetch(`${API_BASE}/api/health`, { signal: c.signal, cache: "no-store" })).ok;
  } catch {
    return false;
  } finally {
    clearTimeout(t);
  }
}

function localCheck(f: File, text: string): Issue[] {
  const out: Issue[] = [];
  if (!/\.csv$/i.test(f.name)) out.push({ row: null, column: null, message: "Choose a .csv file." });
  if (f.size > MAX_BYTES) out.push({ row: null, column: null, message: `File is ${(f.size / 1000).toFixed(0)} KB; the limit is ${MAX_BYTES / 1000} KB.` });
  const head = text.replace(/^﻿/, "").split(/\r?\n/, 1)[0]?.toLowerCase().split(",").map((s) => s.trim().replace(/^"|"$/g, "")) ?? [];
  for (const c of REQUIRED) if (!head.includes(c)) out.push({ row: null, column: c, message: `Missing required column '${c}'.` });
  if (text.split(/\r?\n/).filter((l) => l.trim()).length < 2) out.push({ row: null, column: null, message: "File has a header but no rows." });
  return out;
}

function reportCsv(res: Result, file: string): string {
  const s = res.summary;
  const q = (v: unknown) => (v == null ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  const cols = ["row", "date", "ticker", "direction", "target_price", "h", "status", "close", "distance_pct", "hit", "baseline", "gross", "net", "exit"];
  const lines = [
    `# Sensei Tool Verifier report for ${file}`,
    `# ${res.verdict ?? ""}`,
    s ? `# scored ${s.n_scored} of ${s.n_uploaded_valid} valid rows; hit rate ${pct(s.hit_rate)}; baseline ${pct(s.baseline)}; edge ${edgeText(s.edge, s.edge_lo, s.edge_hi).text}; avg net P&L per trade ${spct(s.pnl_avg_net, 3)} at ${(s.cost_per_side * 100).toFixed(1)}% per side` : "#",
    `# ${DISCLAIMER}`,
    cols.join(",").replace(",h,", ",horizon_days,"),
    ...res.rows.map((r) => cols.map((c) => q(r[c])).join(",")),
  ];
  if (res.errors.length) lines.push("", "# Issues", "row,column,message", ...res.errors.map((e) => [e.row, e.column, e.message].map(q).join(",")));
  return lines.join("\n");
}

function Stat({ label, value, ctx, tone = "default" }: { label: string; value: string; ctx: string; tone?: "green" | "red" | "default" }) {
  return (
    <div className="rounded-lg border border-border bg-surface-2 px-4 py-3">
      <div className="text-xs text-muted font-medium">{label}</div>
      <div className={clsx("mt-1 text-lg font-semibold font-mono", tone === "green" ? "text-green" : tone === "red" ? "text-red" : "text-foreground")}>{value}</div>
      <div className="mt-1 text-xs text-muted leading-relaxed">{ctx}</div>
    </div>
  );
}

export function VerifierView() {
  const [stage, setStage] = useState<Stage>("idle");
  const [over, setOver] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState("");
  const [issues, setIssues] = useState<Issue[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [res, setRes] = useState<Result | null>(null);
  const [wakeSecs, setWakeSecs] = useState(0);
  const input = useRef<HTMLInputElement>(null);

  const send = useCallback(async (body: string) => {
    setError(null);
    setStage("scoring");
    if (!(await ping(6000))) {
      setStage("waking");
      const t0 = Date.now();
      let up = false;
      while (Date.now() - t0 < 90_000) {
        setWakeSecs(Math.round((Date.now() - t0) / 1000));
        if (await ping(8000)) { up = true; break; }
        await new Promise((r) => setTimeout(r, 4000));
      }
      if (!up) {
        setStage("error");
        setError("The scoring server did not wake up within 90 seconds. Try again in a minute.");
        return;
      }
      setStage("scoring");
    }
    try {
      const r = await fetch(`${API_BASE}/api/verify`, { method: "POST", headers: { "Content-Type": "text/csv" }, body });
      if (!r.ok) {
        let msg = `The server returned ${r.status}.`;
        try { msg = (await r.json()).detail ?? msg; } catch { /* keep the status text */ }
        if (r.status === 429) msg = "Too many uploads in a minute. Wait a moment and try again.";
        setStage("error");
        setError(msg);
        return;
      }
      const j = (await r.json()) as Result;
      setRes(j);
      setIssues(j.errors);
      setStage(j.ok ? "done" : "error");
      if (!j.ok) setError("The file could not be scored. Fix the issues below and upload it again.");
    } catch {
      setStage("error");
      setError("Couldn't reach the scoring server. Check your connection and try again.");
    }
  }, []);

  const pick = useCallback(async (f: File | undefined) => {
    if (!f) return;
    setFile(f);
    setRes(null);
    setError(null);
    setIssues([]);
    setStage("checking");
    const t = f.size <= MAX_BYTES * 1.2 ? await f.text() : "";
    setText(t);
    const local = localCheck(f, t);
    if (local.length) {
      setIssues(local);
      setStage("error");
      setError("The file needs a fix before it can be scored.");
      return;
    }
    void send(t);
  }, [send]);

  const download = () => {
    if (!res || !file) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([reportCsv(res, file.name)], { type: "text/csv;charset=utf-8" }));
    a.download = `sensei-verifier-${file.name.replace(/\.csv$/i, "")}-report.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  const reset = () => {
    setStage("idle"); setFile(null); setRes(null); setIssues([]); setError(null);
    if (input.current) input.current.value = "";
  };

  const busy = stage === "checking" || stage === "scoring" || stage === "waking";
  const order: Stage[] = ["checking", "scoring", "done"];
  const cur = order.indexOf(stage === "waking" ? "scoring" : stage === "error" ? (res ? "done" : "checking") : stage);
  const s = res?.summary;
  const edge = edgeText(s?.edge, s?.edge_lo, s?.edge_hi);
  const btn = "inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-semibold disabled:opacity-50";

  return (
    <div className="space-y-6">
      <Card title="Upload predictions" badge={<span className="text-xs text-muted">One CSV, up to 1 MB and 5,000 rows</span>}>
        <div
          className={clsx("flex flex-col items-center gap-3 rounded-xl border-2 border-dashed px-4 py-10 text-center transition-colors",
            over ? "border-accent bg-accent/5" : "border-border")}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); if (!busy) void pick(e.dataTransfer.files?.[0]); }}>
          <span aria-hidden className="text-2xl text-muted">⇪</span>
          <strong className="text-sm">{file ? file.name : "Drop a CSV file here"}</strong>
          <span className="text-xs text-muted">{file ? `${(file.size / 1000).toFixed(1)} KB` : "or"}</span>
          <div className="flex flex-wrap justify-center gap-2">
            <button type="button" disabled={busy} onClick={() => input.current?.click()} className={clsx(btn, "bg-accent text-on-accent hover:bg-accent-hover")}>
              {file ? "Choose another file" : "Browse files"}
            </button>
            <a href="/samples/verifier-sample.csv" download className={clsx(btn, "border border-border hover:bg-surface-2")}>Download sample CSV</a>
          </div>
          <input ref={input} type="file" accept=".csv,text/csv" className="sr-only" aria-label="Choose a CSV file"
            onChange={(e) => void pick(e.target.files?.[0])} />
        </div>

        {stage !== "idle" && (
          <ol className="mt-4 flex flex-wrap gap-2 text-xs" aria-label="Progress">
            {STEPS.map((st, i) => {
              const state = i < cur ? "done" : i === cur ? "active" : "todo";
              return (
                <li key={st.key} aria-current={state === "active" ? "step" : undefined}
                  className={clsx("rounded-full border px-3 py-1",
                    state === "done" ? "border-green/40 text-green" : state === "active" ? "border-accent text-foreground" : "border-border text-muted")}>
                  {state === "done" ? "✓ " : ""}{st.label}
                </li>
              );
            })}
          </ol>
        )}

        <div aria-live="polite" className="mt-4 space-y-2 text-sm">
          {stage === "waking" && (
            <div className="rounded-lg border border-border bg-surface-2 px-4 py-3">
              <strong>Waking the server, about 30–60 s.</strong> The free hosting tier sleeps when idle. Waiting {wakeSecs} s so far; your file is ready to send.
            </div>
          )}
          {stage === "scoring" && <div className="rounded-lg border border-border bg-surface-2 px-4 py-3">Scoring {file?.name}…</div>}
          {stage === "error" && error && (
            <div className="rounded-lg border border-red/30 bg-red/10 px-4 py-3">
              {error}
              {file && text && !issues.some((i) => i.row == null) && (
                <button type="button" onClick={() => void send(text)} className={clsx(btn, "ml-3 border border-border hover:bg-surface-2")}>Retry</button>
              )}
            </div>
          )}
        </div>

        <p className="mt-4 text-xs text-muted">
          Required columns: date (YYYY-MM-DD), ticker (Yahoo symbol, e.g. RELIANCE.NS), direction (up or down), target_price.
          Optional: horizon_days (1–21, default 1). Files are processed for this report and not stored.
        </p>
      </Card>

      {issues.length > 0 && (
        <Card title={`${issues.length} issue${issues.length === 1 ? "" : "s"} found`} badge={<span className="text-xs text-muted">Rows with an issue are left out of the scorecard</span>}>
          <div className="max-h-80 overflow-auto -mx-5">
            <table className="w-full text-sm">
              <thead><tr className="text-left text-xs text-muted border-b border-border"><th className="px-5 py-2 font-medium">Row</th><th className="px-3 py-2 font-medium">Column</th><th className="px-5 py-2 font-medium">Message</th></tr></thead>
              <tbody>
                {issues.slice(0, 200).map((e, i) => (
                  <tr key={i} className="border-b border-border last:border-0"><td className="px-5 py-2 font-mono">{e.row ?? "File"}</td><td className="px-3 py-2 font-mono">{e.column ?? NA}</td><td className="px-5 py-2">{e.message}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          {issues.length > 200 && <p className="mt-3 text-xs text-muted">Showing the first 200 issues. The downloaded report lists all of them.</p>}
        </Card>
      )}

      {stage === "done" && s && res && (
        <>
          <Card title="Scorecard" badge={
            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={download} className={clsx(btn, "border border-border hover:bg-surface-2")}>Download report (CSV)</button>
              <button type="button" onClick={reset} className={clsx(btn, "text-muted hover:text-foreground")}>Score another file</button>
            </div>}>
            {s.dates && <p className="text-xs text-muted mb-2">Predictions from {day(s.dates[0])} to {day(s.dates[1])}</p>}
            <p className="text-base max-w-3xl">{res.verdict}</p>
            {s.n_scored > 0 && s.n_scored < 100 && <div className="mt-3"><Badge tone="amber">Small sample: n = {s.n_scored}</Badge></div>}
          </Card>

          {s.n_scored === 0 ? (
            <Card><p className="text-sm text-muted">
              Nothing could be scored. {s.n_unresolved ? `${s.n_unresolved} predictions are too recent: their horizon has not finished.` : "Every row had an issue; see the list above."}
            </p></Card>
          ) : (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                <Stat label="Hit rate" value={pct(s.hit_rate)} ctx={`n = ${num(s.n_scored)} scored predictions`} />
                <Stat label="Baseline at same distance" value={pct(s.baseline)}
                  ctx={`How often a target that far away was touched on the same stock over the previous ${s.baseline_days} trading days, with no tool. From ${num(s.n_baseline)} predictions.`} />
                <Stat label="Edge" value={edge.text.split(" (")[0]} tone={edge.tone} ctx={edge.text.includes("(") ? edge.text.slice(edge.text.indexOf("(")) : "Hit rate minus baseline"} />
                <Stat label="P&L after costs" value={spct(s.pnl_avg_net, 3)} tone={s.pnl_avg_net == null ? "default" : s.pnl_avg_net > 0 ? "green" : "red"}
                  ctx={`Average per trade at ${(s.cost_per_side * 100).toFixed(1)}% per side: enter at that day's close, exit at the target or the horizon close. Sum ${spct(s.pnl_sum_net)}, ${pct(s.trade_win_rate, 0)} of trades positive.`} />
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <Stat label="Average target distance" value={pct(s.avg_distance_pct, 2)} ctx="From the close on the prediction day. Nearer targets are easier to hit." />
                <Stat label="Coverage" value={pct(s.coverage, 0)} ctx={`${num(s.n_scored)} of ${num(s.n_uploaded_valid)} valid rows scored. ${s.n_unresolved} too recent to score.`} />
              </div>
              <Card title="Per prediction" badge={<span className="text-xs text-muted">First {Math.min(100, res.rows.length)} rows; the report has every row</span>}>
                <div className="max-h-[32rem] overflow-auto -mx-5">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="text-left text-xs text-muted border-b border-border">
                        <th className="px-5 py-2 font-medium">Row</th><th className="px-3 py-2 font-medium">Date</th><th className="px-3 py-2 font-medium">Ticker</th>
                        <th className="px-3 py-2 font-medium">Direction</th><th className="px-3 py-2 font-medium text-right">Close</th><th className="px-3 py-2 font-medium text-right">Target</th>
                        <th className="px-3 py-2 font-medium">Outcome</th><th className="px-3 py-2 font-medium text-right">Baseline</th><th className="px-5 py-2 font-medium text-right">Net P&amp;L</th>
                      </tr>
                    </thead>
                    <tbody>
                      {res.rows.slice(0, 100).map((r) => (
                        <tr key={r.row} className={clsx("border-b border-border last:border-0", r.status !== "scored" && "opacity-60")}>
                          <td className="px-5 py-2 font-mono">{r.row}</td>
                          <td className="px-3 py-2 whitespace-nowrap">{day(r.date)}</td>
                          <td className="px-3 py-2">{r.ticker.replace(".NS", "")}</td>
                          <td className="px-3 py-2">{r.direction === "up" ? "▲ Up" : "▼ Down"}</td>
                          <td className="px-3 py-2 text-right font-mono">{inr(r.close)}</td>
                          <td className="px-3 py-2 text-right font-mono">{inr(r.target_price)}</td>
                          <td className="px-3 py-2">{r.status === "scored"
                            ? (r.hit ? <Badge tone="green">Hit</Badge> : <Badge tone="red">Missed</Badge>)
                            : <span className="text-xs text-muted">{r.status === "unresolved" ? "Too recent" : r.status === "no_data" ? "No price data" : "Invalid"}</span>}</td>
                          <td className="px-3 py-2 text-right font-mono">{pct(r.baseline, 0)}</td>
                          <td className="px-5 py-2 text-right font-mono">{spct(r.net)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </>
          )}
          <p className="text-xs text-muted">{DISCLAIMER}</p>
        </>
      )}
    </div>
  );
}
