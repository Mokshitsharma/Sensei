"use client";

import { useCallback, useRef, useState } from "react";
import { API_BASE } from "@/lib/api";
import { date, inr, NA, num, pct, spct } from "@/lib/format";
import { Badge, EdgeText, Empty, EvidenceBar, EvidenceLegend, Icon, Kpi, Note, OutcomeBadge, Panel } from "./ui";

const MAX_BYTES = 1_000_000;
const REQUIRED = ["date", "ticker", "direction", "target_price"];

type Stage = "idle" | "checking" | "waking" | "uploading" | "scoring" | "done" | "error";
interface Issue { row: number | null; column: string | null; message: string }
interface Row {
  row: number; date: string; ticker: string; direction: string; target_price: number; h: number; status: string;
  close?: number; distance_pct?: number; hit?: boolean; baseline?: number | null; gross?: number; net?: number; exit?: string;
}
interface Summary {
  n_uploaded_valid: number; n_scored: number; coverage: number; n_unresolved: number; cost_per_side: number; baseline_days: number;
  hit_rate?: number; baseline?: number; edge?: number; edge_lo?: number | null; edge_hi?: number | null; avg_distance_pct?: number;
  pnl_avg_net?: number; pnl_sum_net?: number; trade_win_rate?: number; dates?: [string, string]; n_baseline?: number;
}
interface Result { ok: boolean; errors: Issue[]; rows: Row[]; summary: Summary | null; verdict: string | null }

const STEPS: { key: Stage; label: string }[] = [
  { key: "uploading", label: "Uploading" },
  { key: "checking", label: "Validating" },
  { key: "scoring", label: "Scoring" },
  { key: "done", label: "Results" },
];

async function ping(ms: number): Promise<boolean> {
  const c = new AbortController();
  const t = setTimeout(() => c.abort(), ms);
  try {
    const r = await fetch(`${API_BASE}/api/health`, { signal: c.signal, cache: "no-store" });
    return r.ok;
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
  const lines = [
    `# Sensei Tool Verifier report for ${file}`,
    `# ${res.verdict ?? ""}`,
    s ? `# scored ${s.n_scored} of ${s.n_uploaded_valid} valid rows; hit rate ${pct(s.hit_rate)}; baseline ${pct(s.baseline)}; edge ${s.edge == null ? NA : (s.edge * 100).toFixed(1)} pp (95% CI ${s.edge_lo == null ? NA : (s.edge_lo * 100).toFixed(1)} to ${s.edge_hi == null ? NA : (s.edge_hi * 100).toFixed(1)}); avg net P&L per trade ${spct(s.pnl_avg_net, 3)} at ${(s.cost_per_side * 100).toFixed(1)}% per side` : "#",
    "# Research tool. Not investment advice. Past performance doesn't guarantee future results.",
    "row,date,ticker,direction,target_price,horizon_days,status,close,distance_pct,hit,baseline,gross,net,exit",
    ...res.rows.map((r) => [r.row, r.date, r.ticker, r.direction, r.target_price, r.h, r.status, r.close, r.distance_pct, r.hit, r.baseline, r.gross, r.net, r.exit].map(q).join(",")),
  ];
  if (res.errors.length) {
    lines.push("", "# Issues", "row,column,message", ...res.errors.map((e) => [e.row, e.column, e.message].map(q).join(",")));
  }
  return lines.join("\n");
}

export function Verifier() {
  const [stage, setStage] = useState<Stage>("idle");
  const [over, setOver] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [issues, setIssues] = useState<Issue[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [res, setRes] = useState<Result | null>(null);
  const [wakeSecs, setWakeSecs] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const [text, setText] = useState("");

  const send = useCallback(async (f: File, text: string) => {
    setStage("uploading");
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
      setStage("uploading");
    }
    try {
      setStage("scoring");
      const r = await fetch(`${API_BASE}/api/verify`, { method: "POST", headers: { "Content-Type": "text/csv" }, body: text });
      if (!r.ok) {
        let msg = `The server returned ${r.status}.`;
        try { msg = (await r.json()).detail ?? msg; } catch { /* keep status text */ }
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
    const text = f.size <= MAX_BYTES * 1.2 ? await f.text() : "";
    setText(text);
    const local = localCheck(f, text);
    if (local.length) {
      setIssues(local);
      setStage("error");
      setError("The file needs a fix before it can be scored.");
      return;
    }
    void send(f, text);
  }, [send]);

  const download = () => {
    if (!res || !file) return;
    const blob = new Blob([reportCsv(res, file.name)], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `sensei-verifier-${file.name.replace(/\.csv$/i, "")}-report.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  const reset = () => {
    setStage("idle"); setFile(null); setRes(null); setIssues([]); setError(null);
    if (input.current) input.current.value = "";
  };

  const busy = stage === "checking" || stage === "uploading" || stage === "scoring" || stage === "waking";
  const order = ["uploading", "checking", "scoring", "done"];
  const cur = stage === "waking" ? "uploading" : stage === "checking" ? "checking" : stage;
  const s = res?.summary;

  return (
    <div className="stack">
      <Panel title="Upload predictions" sub="One CSV, up to 1 MB and 5,000 rows">
        <div className="panel-body stack">
          <div className="drop" data-over={over}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); if (!busy) void pick(e.dataTransfer.files?.[0]); }}>
            <Icon name="upload" size={20} />
            <strong>{file ? file.name : "Drop a CSV file here"}</strong>
            <span className="small">{file ? `${(file.size / 1000).toFixed(1)} KB` : "or"}</span>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", justifyContent: "center" }}>
              <button type="button" className="btn primary" disabled={busy} onClick={() => input.current?.click()}>
                {file ? "Choose another file" : "Browse files"}
              </button>
              <a className="btn" href="/samples/verifier-sample.csv" download><Icon name="download" />Sample CSV</a>
            </div>
            <input ref={input} type="file" accept=".csv,text/csv" className="sr-only" aria-label="Choose a CSV file"
              onChange={(e) => void pick(e.target.files?.[0])} />
          </div>

          {stage !== "idle" && (
            <ol className="steps" aria-label="Progress">
              {STEPS.map((st) => {
                const i = order.indexOf(st.key);
                const c = order.indexOf(cur);
                const state = stage === "error" ? (i < c ? "done" : i === c ? "active" : "todo") : i < c ? "done" : i === c ? "active" : "todo";
                return (
                  <li key={st.key} data-state={state} aria-current={state === "active" ? "step" : undefined}>
                    {state === "done" ? <Icon name="check" size={12} /> : null}{st.label}
                  </li>
                );
              })}
            </ol>
          )}

          <div aria-live="polite">
            {stage === "waking" && (
              <Note tone="info">
                <strong>Waking server, ~30–60s.</strong> The free hosting tier sleeps when idle. Waiting {wakeSecs}s so far; your file is ready to send.
              </Note>
            )}
            {(stage === "uploading" || stage === "scoring") && (
              <Note>Scoring {file?.name}. Prices are fetched for each ticker, so this can take a few seconds per stock.</Note>
            )}
            {stage === "error" && error && (
              <Note tone="err">
                {error}{" "}
                {file && text && !issues.some((i) => i.row == null) && (
                  <button type="button" className="btn" style={{ marginLeft: 8 }} onClick={() => void send(file, text)}>Retry</button>
                )}
              </Note>
            )}
          </div>

          <p className="small t2"><Icon name="info" size={12} /> Files are processed for this report and not stored.</p>
        </div>
      </Panel>

      {issues.length > 0 && (
        <Panel title={`${issues.length} issue${issues.length === 1 ? "" : "s"} found`} sub="Rows with an issue are left out of the scorecard">
          <div className="table-wrap tall">
            <table className="t">
              <thead><tr><th scope="col" className="r">Row</th><th scope="col">Column</th><th scope="col">Message</th></tr></thead>
              <tbody>
                {issues.slice(0, 200).map((e, i) => (
                  <tr key={i}><td className="r">{e.row ?? "File"}</td><td className="n">{e.column ?? NA}</td><td style={{ whiteSpace: "normal" }}>{e.message}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          {issues.length > 200 && <div className="panel-foot">Showing the first 200 issues. The downloaded report lists all of them.</div>}
        </Panel>
      )}

      {stage === "done" && s && (
        <>
          <Panel title="Scorecard" sub={s.dates ? `Predictions from ${date(s.dates[0])} to ${date(s.dates[1])}` : undefined}
            actions={<div style={{ display: "flex", gap: 8 }}>
              <button type="button" className="btn" onClick={download}><Icon name="download" />Download report (CSV)</button>
              <button type="button" className="btn ghost" onClick={reset}>Score another file</button>
            </div>}>
            <div className="panel-body">
              <p style={{ fontSize: "var(--fs-16)", maxWidth: "76ch" }}>{res?.verdict}</p>
              {s.n_scored > 0 && s.n_scored < 100 && <div style={{ marginTop: 12 }}><Badge tone="neu">Small sample: n = {s.n_scored}</Badge></div>}
            </div>
          </Panel>
          {s.n_scored === 0 ? (
            <Panel><Empty title="Nothing could be scored">
              {s.n_unresolved ? `${s.n_unresolved} predictions are too recent: their horizon has not finished.` : "Every row had an issue. See the list above."}
            </Empty></Panel>
          ) : (
            <>
              <div className="grid-4">
                <Kpi label="Hit rate" value={pct(s.hit_rate)} ctx={`n = ${num(s.n_scored)} scored predictions`}>
                  <EvidenceBar label="Hit rate" value={s.hit_rate} baseline={s.baseline} edgeLo={s.edge_lo} edgeHi={s.edge_hi} />
                </Kpi>
                <Kpi label="Baseline at same distance" value={pct(s.baseline)} tip={`For each prediction: how often a target that far from the close, in the same direction, was touched on the same stock over the previous ${s.baseline_days} trading days. No tool involved.`}
                  ctx={`From ${num(s.n_baseline)} predictions with enough history`} />
                <Kpi label="Edge" value={<EdgeText edge={s.edge} />} tip="Hit rate minus baseline. The 95% interval comes from a bootstrap over prediction dates."
                  ctx={s.edge_lo != null && s.edge_hi != null ? `95% CI ${(s.edge_lo * 100).toFixed(1)} to ${(s.edge_hi * 100).toFixed(1)} pp` : "Too few predictions for an interval"} />
                <Kpi label="P&L after costs" value={spct(s.pnl_avg_net, 3)} tip="Each prediction traded once: enter at that day's close, exit at the target or at the close when the horizon ends."
                  ctx={`Average per trade at ${(s.cost_per_side * 100).toFixed(1)}% per side. Sum ${spct(s.pnl_sum_net, 2)}, ${pct(s.trade_win_rate, 0)} of trades positive.`} />
              </div>
              <div className="grid-2">
                <Kpi label="Average target distance" value={pct(s.avg_distance_pct, 2)} ctx="From the close on the prediction day. Nearer targets are easier to hit." />
                <Kpi label="Coverage" value={pct(s.coverage, 0)} ctx={`${num(s.n_scored)} of ${num(s.n_uploaded_valid)} valid rows scored. ${s.n_unresolved} too recent to score.`} />
              </div>
              <EvidenceLegend />
              <Panel title="Per prediction" sub={`First ${Math.min(100, res!.rows.length)} rows. The report has every row.`}>
                <div className="table-wrap tall">
                  <table className="t">
                    <thead>
                      <tr><th scope="col" className="r">Row</th><th scope="col">Date</th><th scope="col">Ticker</th><th scope="col">Direction</th>
                        <th scope="col" className="r">Close</th><th scope="col" className="r">Target</th><th scope="col">Outcome</th>
                        <th scope="col" className="r">Baseline</th><th scope="col" className="r">Net P&amp;L</th></tr>
                    </thead>
                    <tbody>
                      {res!.rows.slice(0, 100).map((r) => (
                        <tr key={r.row} className={r.status === "scored" ? undefined : "dim"}>
                          <td className="r">{r.row}</td><td className="n">{date(r.date)}</td><td className="n">{r.ticker.replace(".NS", "")}</td>
                          <td>{r.direction === "up" ? "Up" : "Down"}</td>
                          <td className="r">{inr(r.close)}</td><td className="r">{inr(r.target_price)}</td>
                          <td>{r.status === "scored" ? <OutcomeBadge hit={r.hit ?? null} /> : <span className="t2 small">{r.status === "unresolved" ? "Too recent" : r.status === "no_data" ? "No price data" : "Invalid"}</span>}</td>
                          <td className="r">{pct(r.baseline, 0)}</td><td className="r">{spct(r.net, 2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            </>
          )}
        </>
      )}
    </div>
  );
}
