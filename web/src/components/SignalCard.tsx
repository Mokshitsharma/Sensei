import { Chip } from "@/components/Chip";
import { inr, pct, shortTicker, type HorizonSignal, type TickerSignals } from "@/lib/api";

function Meter({ h }: { h: HorizonSignal }) {
  const tradable = h.model_signal !== "HOLD" && h.confidence != null;
  const v = tradable ? h.confidence! : h.probability;
  const label = tradable
    ? `${h.confidence_band} confidence: ${pct(v, 0)} chance this ${h.model_signal === "BUY" ? "Buy" : "Sell"} is right`
    : `No trade signal. ${pct(h.probability, 0)} chance of beating +0.5%`;
  return (
    <div className="meter-wrap">
      <div className={`meter${tradable ? ` ${h.confidence_band}` : " idle"}`} role="meter" aria-valuemin={0}
        aria-valuemax={100} aria-valuenow={Math.round(v * 100)} aria-label={label}>
        <div className="meter-fill" style={{ width: `${v * 100}%` }} />
        <div className="meter-edge" style={{ left: `${h.band_edges.medium * 100}%` }} />
        <div className="meter-edge" style={{ left: `${h.band_edges.high * 100}%` }} />
      </div>
      <div className="meter-legend">
        <span className="meter-value">{Math.round(v * 100)}</span>
        <span>{label}</span>
      </div>
    </div>
  );
}

function Plan({ h }: { h: HorizonSignal }) {
  const p = h.plan;
  if (!p || !p.valid || h.signal === "HOLD") return null;
  const buy = h.signal === "BUY";
  return (
    <dl className="plan">
      <div><dt>Entry zone</dt><dd>{inr(p.entry_lo)}–{inr(p.entry_hi)}</dd></div>
      <div><dt>Target 1</dt><dd>{inr(p.t1)}<small>Book partial profit here, then move the stop to entry</small></dd></div>
      <div><dt>Target 2</dt><dd>{inr(p.t2)}<small>Book full profit here</small></dd></div>
      <div>
        <dt>Stop-loss</dt>
        <dd>{inr(p.sl)}<small>Exit if price closes {buy ? "below" : "above"} this</small></dd>
      </div>
      <div><dt>Reward : risk</dt><dd>{p.rr.toFixed(2)} : 1</dd></div>
    </dl>
  );
}

export function SignalCard({ t, h }: { t: TickerSignals; h: HorizonSignal }) {
  const lo80 = h.band80_low ?? h.price_low;
  const hi80 = h.band80_high ?? h.price_high;
  const tr = h.track_record;
  return (
    <article className="scard" aria-labelledby={`sc-${t.ticker}`}>
      <header className="scard-head">
        <div>
          <h2 id={`sc-${t.ticker}`}>{shortTicker(t.ticker)}</h2>
          <p className="muted small">{t.company}, {inr(t.close)} at close {t.as_of}</p>
        </div>
        <div className="scard-call">
          <Chip s={h.signal} />
          <span className="muted small">{h.label} horizon</span>
        </div>
      </header>

      <Meter h={h} />
      {h.held_reason && <p className="small held">{h.held_reason}. The setup is shown for reference only.</p>}

      <div className="ranges">
        <div>
          <span className="muted small">Likely range by {h.target_date_est} (80%)</span>
          <strong>{inr(lo80)} – {inr(hi80)}</strong>
        </div>
        {h.band50_low != null && h.band50_high != null && (
          <div>
            <span className="muted small">Tighter range (50%)</span>
            <strong>{inr(h.band50_low)} – {inr(h.band50_high)}</strong>
          </div>
        )}
        <div>
          <span className="muted small">Midpoint</span>
          <strong>{inr(h.price_mid)}</strong>
        </div>
      </div>

      <Plan h={h} />
      {h.plan && h.plan.valid && h.signal === "HOLD" && h.model_signal !== "HOLD" && (
        <p className="small muted">Reward : risk {h.plan.rr.toFixed(2)} : 1, below the {h.rr_min} : 1 minimum.</p>
      )}

      <p className="track small">
        {tr && tr.n > 0
          ? `Past ${h.model_signal === "SELL" ? "Sell" : "Buy"} signals like this (${h.label}, ${h.confidence_band} confidence, held-out test): target 1 hit ${pct(tr.t1_hit, 0)}, stop hit ${pct(tr.sl_hit, 0)}, n=${tr.n}.`
          : h.model_signal === "HOLD"
            ? "No trade setup today."
            : "No comparable past signals in the held-out test."}
      </p>
      <p className="disclaimer small">Model-generated, not investment advice. Past performance doesn&apos;t guarantee future results.</p>
    </article>
  );
}
