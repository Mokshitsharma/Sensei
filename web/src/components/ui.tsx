// Base components. Colour always comes with a second cue (arrow, icon or text).
import type { ReactNode } from "react";
import { pct, pp, ppRange } from "@/lib/format";

/* ------------------------------------------------------------------ icons */

type IconName =
  | "up" | "down" | "info" | "check" | "x" | "search" | "sun" | "moon" | "menu" | "close" | "alert"
  | "clock" | "arrow" | "upload" | "download" | "flask" | "minus";

const PATHS: Record<IconName, ReactNode> = {
  up: <path d="M8 3.5 13 9H9.5v3.5h-3V9H3z" fill="currentColor" stroke="none" />,
  down: <path d="M8 12.5 3 7h3.5V3.5h3V7H13z" fill="currentColor" stroke="none" />,
  info: (<><circle cx="8" cy="8" r="6.25" /><path d="M8 7.25v4M8 4.9v.1" /></>),
  check: <path d="m3.5 8.5 3 3 6-7" />,
  x: <path d="m4.5 4.5 7 7m0-7-7 7" />,
  search: (<><circle cx="7" cy="7" r="4.25" /><path d="m10.25 10.25 3.25 3.25" /></>),
  sun: (<><circle cx="8" cy="8" r="2.75" /><path d="M8 1.5v1.5M8 13v1.5M1.5 8H3M13 8h1.5M3.4 3.4l1.06 1.06M11.54 11.54l1.06 1.06M3.4 12.6l1.06-1.06M11.54 4.46l1.06-1.06" /></>),
  moon: <path d="M13 9.6A5.5 5.5 0 0 1 6.4 3a5.5 5.5 0 1 0 6.6 6.6Z" />,
  menu: <path d="M2.5 4.5h11M2.5 8h11M2.5 11.5h11" />,
  close: <path d="m4 4 8 8m0-8-8 8" />,
  alert: (<><path d="M8 2 1.75 13h12.5z" /><path d="M8 6.5v3M8 11.2v.1" /></>),
  clock: (<><circle cx="8" cy="8" r="6.25" /><path d="M8 4.5V8l2.5 1.5" /></>),
  arrow: <path d="M3 8h10m-3.5-3.5L13 8l-3.5 3.5" />,
  upload: <path d="M8 10.5V2.75M4.75 6 8 2.75 11.25 6M2.75 10.5v2.75h10.5V10.5" />,
  download: <path d="M8 2.75v7.75M4.75 7.25 8 10.5l3.25-3.25M2.75 10.5v2.75h10.5V10.5" />,
  flask: <path d="M6 2.5h4M6.75 2.5v3.75L3 12.5a.75.75 0 0 0 .65 1.1h8.7a.75.75 0 0 0 .65-1.1L9.25 6.25V2.5M4.75 10h6.5" />,
  minus: <path d="M4 8h8" />,
};

export function Icon({ name, size = 14, label }: { name: IconName; size?: number; label?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5"
      strokeLinecap="round" strokeLinejoin="round" role={label ? "img" : undefined} aria-label={label}
      aria-hidden={label ? undefined : true}>
      {PATHS[name]}
    </svg>
  );
}

/* ------------------------------------------------------------------ badges */

export function Badge({ tone, children, title }: { tone?: "pos" | "neg" | "neu" | "acc" | "exp"; children: ReactNode; title?: string }) {
  return <span className={`badge${tone ? ` ${tone}` : ""}`} title={title}>{children}</span>;
}

export function DirectionBadge({ d }: { d: "up" | "down" }) {
  return d === "up" ? (
    <Badge tone="pos"><Icon name="up" size={12} />Up</Badge>
  ) : (
    <Badge tone="neg"><Icon name="down" size={12} />Down</Badge>
  );
}

export function Experimental() {
  return (
    <Badge tone="exp" title="Published targets are being tested live, logged before each open and scored after the close.">
      <Icon name="flask" size={12} />Experimental — under live validation
    </Badge>
  );
}

export function RegimeBadge({ r }: { r: string | null | undefined }) {
  if (r === "bull") return <Badge tone="pos"><Icon name="up" size={12} />Bullish</Badge>;
  if (r === "bear") return <Badge tone="neg"><Icon name="down" size={12} />Bearish</Badge>;
  if (r === "mixed") return <Badge tone="neu"><Icon name="minus" size={12} />Neutral</Badge>;
  return <Badge>Not available</Badge>;
}

export function OutcomeBadge({ hit }: { hit: boolean | null }) {
  if (hit == null) return <Badge><Icon name="clock" size={12} />Pending</Badge>;
  return hit ? <Badge tone="pos"><Icon name="check" size={12} />Hit</Badge> : <Badge tone="neg"><Icon name="x" size={12} />Miss</Badge>;
}

/** Signed change with arrow + colour + sign */
export function Change({ x, digits = 2, fmt }: { x: number | null | undefined; digits?: number; fmt?: (x: number) => string }) {
  if (x == null || !Number.isFinite(x)) return <span className="num flat">—</span>;
  const s = x > 0 ? "up" : x < 0 ? "down" : "flat";
  const text = fmt ? fmt(x) : `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x * 100).toFixed(digits)}%`;
  return (
    <span className={`num ${s} nowrap`}>
      {s !== "flat" && <Icon name={s} size={10} />} {text}
    </span>
  );
}

/* ------------------------------------------------------------------ layout */

export function Panel({ title, sub, actions, children, foot, className, id }: {
  title?: ReactNode; sub?: ReactNode; actions?: ReactNode; children: ReactNode; foot?: ReactNode; className?: string; id?: string;
}) {
  return (
    <section className={`panel${className ? ` ${className}` : ""}`} aria-labelledby={id && title ? `${id}-h` : undefined}>
      {(title || actions) && (
        <div className="panel-head">
          <div>
            {title && <h2 id={id ? `${id}-h` : undefined}>{title}</h2>}
            {sub && <div className="sub">{sub}</div>}
          </div>
          {actions}
        </div>
      )}
      {children}
      {foot && <div className="panel-foot">{foot}</div>}
    </section>
  );
}

export function PageHead({ title, sub, aside }: { title: string; sub: string; aside?: ReactNode }) {
  return (
    <header className="page-head">
      <div>
        <h1>{title}</h1>
        <p>{sub}</p>
      </div>
      {aside}
    </header>
  );
}

export function Kpi({ label, value, ctx, tip, na, children }: {
  label: string; value: ReactNode; ctx?: ReactNode; tip?: string; na?: boolean; children?: ReactNode;
}) {
  return (
    <div className="panel kpi">
      <div className="kpi-label">{label}{tip && <InfoTip text={tip} />}</div>
      <div className={`kpi-value${na ? " na" : ""}`}>{value}</div>
      {children}
      {ctx && <div className="kpi-ctx">{ctx}</div>}
    </div>
  );
}

export function InfoTip({ text, below, end }: { text: string; below?: boolean; end?: boolean }) {
  return (
    <span className={`tip${below ? " below" : ""}${end ? " end" : ""}`}>
      <button type="button" className="tip-btn" aria-label={text}>
        <Icon name="info" size={13} />
      </button>
      <span className="tip-body" role="tooltip">{text}</span>
    </span>
  );
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty">
      <strong>{title}</strong>
      {children && <div>{children}</div>}
      {action}
    </div>
  );
}

export function Note({ tone, children }: { tone?: "warn" | "err" | "info"; children: ReactNode }) {
  return (
    <div className={`note${tone ? ` ${tone}` : ""}`} role={tone === "err" ? "alert" : "note"}>
      <Icon name={tone === "err" || tone === "warn" ? "alert" : "info"} />
      <div>{children}</div>
    </div>
  );
}

export function Skeleton({ h = 14, w = "100%" }: { h?: number; w?: number | string }) {
  return <span className="skel" style={{ height: h, width: w }} aria-hidden />;
}

export const DISCLAIMER = "Research tool. Not investment advice. Past performance doesn't guarantee future results.";

export function Disclaimer({ className }: { className?: string }) {
  return <p className={`disclaimer${className ? ` ${className}` : ""}`}>{DISCLAIMER}</p>;
}

/* ------------------------------------------------------------------ evidence */

/** A rate against its baseline on a 0–100% track, with the 95% interval of the
 *  edge drawn around the value (value ± CI is baseline + edge_lo..edge_hi). */
export function EvidenceBar({ value, baseline, edgeLo, edgeHi, min = 0, max = 1, label }: {
  value: number | null | undefined; baseline: number | null | undefined; edgeLo?: number | null; edgeHi?: number | null;
  min?: number; max?: number; label: string;
}) {
  if (value == null) return null;
  const x = (v: number) => `${Math.max(0, Math.min(100, ((v - min) / (max - min)) * 100))}%`;
  const ciL = baseline != null && edgeLo != null ? baseline + edgeLo : null;
  const ciH = baseline != null && edgeHi != null ? baseline + edgeHi : null;
  const aria = `${label}: ${pct(value)}${baseline != null ? `, baseline ${pct(baseline)}` : ""}${ciL != null && ciH != null ? `, edge ${ppRange(edgeLo, edgeHi)} (95% interval)` : ""}`;
  return (
    <div className="ev" role="img" aria-label={aria}>
      <div className="ev-track" />
      {ciL != null && ciH != null && <div className="ev-ci" style={{ left: x(ciL), width: `calc(${x(ciH)} - ${x(ciL)})` }} />}
      {baseline != null && <div className="ev-base" style={{ left: x(baseline) }} />}
      <div className="ev-val" style={{ left: x(value) }} />
    </div>
  );
}

export function EvidenceLegend() {
  return (
    <div className="ev-legend" aria-hidden>
      <span><i className="k-val" />Sensei</span>
      <span><i className="k-base" />Baseline</span>
      <span><i className="k-ci" />95% interval</span>
    </div>
  );
}

/** "75.7% vs 56.8% baseline, n = 1,595" */
export function vsText(rate: number | null | undefined, base: number | null | undefined, n?: number | null) {
  const parts = [`${pct(rate)} vs ${pct(base)} baseline`];
  if (n != null) parts.push(`n = ${n.toLocaleString("en-IN")}`);
  return parts.join(", ");
}

export function EdgeText({ edge, lo, hi }: { edge?: number | null; lo?: number | null; hi?: number | null }) {
  const sig = lo != null && lo > 0 ? "pos" : hi != null && hi < 0 ? "neg" : undefined;
  return (
    <span className="num nowrap">
      <span className={sig === "pos" ? "up" : sig === "neg" ? "down" : undefined}>{pp(edge)}</span>
      {lo != null && hi != null && <span className="t2"> ({ppRange(lo, hi)})</span>}
    </span>
  );
}
