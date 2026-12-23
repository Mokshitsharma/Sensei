"""Sensei: recruiter demo (Streamlit). Read-only; no model runs here.

Live data: the `sensei-data` branch on GitHub (written every evening by .github/workflows/sensei.yml).
Research results: the committed outputs in reports/data/forecast/ and audit/out/ (every number on this page
comes from one of those files). The full product UI is the Next.js site in frontend/.

    streamlit run demo/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
LIVE = "https://raw.githubusercontent.com/Mokshitsharma/Sensei/sensei-data/site"
REPO = "https://github.com/Mokshitsharma/Sensei"
DISCLAIMER = ("Educational research, not investment advice. Distributing stock recommendations in India may "
              "require SEBI Research Analyst registration.")
LEGEND = ("Labels are relative to the other stocks in Sensei's 58-stock universe on the same day: Bullish = likely "
          "to beat them over the next week; Bearish = likely to lag them, not necessarily to fall.")
# validated with the dataviz palette checker against the dark surface #16291f (all checks pass)
SERIES_A, SERIES_B = "#c98d1d", "#2f9a66"   # Sensei / Nifty
POS, NEG = "#4f8fd6", "#d65a4e"             # gain / loss
GRID, MUTED = "#2b443a", "#9aaba2"
LABEL_ORDER = ["Strong Bullish", "Bullish", "Neutral", "Bearish", "Strong Bearish"]
HORIZON = {1: "1 day", 5: "1 week", 21: "1 month", 63: "3 months", 126: "6 months"}

st.set_page_config(page_title="Sensei · calibrated stock forecasts", page_icon="📈", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1200px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .hero {padding: 1.4rem 1.6rem; border: 1px solid #2b443a; border-radius: 14px;
         background: linear-gradient(135deg, #16291f 0%, #1d3329 100%); margin-bottom: 1rem;}
  .hero h1 {margin: 0 0 .3rem 0; font-size: 2.1rem;}
  .hero p {color: #c9d3cd; margin: 0; font-size: 1.02rem;}
  .tile {border: 1px solid #2b443a; border-radius: 12px; background: #16291f; padding: .9rem 1rem; height: 100%;}
  .tile .k {font-size: .78rem; color: #9aaba2; text-transform: uppercase; letter-spacing: .04em;}
  .tile .v {font-size: 1.65rem; font-weight: 700; color: #e7ece5; margin: .15rem 0;}
  .tile .c {font-size: .8rem; color: #9aaba2;}
  .badge {display: inline-block; padding: .15rem .55rem; border-radius: 6px; font-weight: 600; font-size: .85rem;
          border: 1px solid; margin-right: .4rem;}
  .bull {color: #5cc28a; border-color: #2f6e4c; background: #1a3a2a;}
  .bear {color: #e5675a; border-color: #7a3a33; background: #3a1f1c;}
  .neut {color: #c9d3cd; border-color: #3b544a; background: #1d3329;}
  .note {color: #9aaba2; font-size: .85rem;}
  .src {color: #7f938a; font-size: .75rem;}
  footer {visibility: hidden;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data

@st.cache_data(ttl=900, show_spinner=False)
def live(name: str):
    try:
        r = requests.get(f"{LIVE}/{name}.json", timeout=15)
        return r.json() if r.ok else None
    except (requests.RequestException, ValueError):
        return None


@st.cache_data(show_spinner=False)
def local(rel: str):
    f = ROOT / rel
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def pct(x, d=1):
    return "–" if x is None else f"{x * 100:.{d}f}%"


def spct(x, d=2):
    return "–" if x is None else f"{x * 100:+.{d}f}%"


def inr(x):
    return "–" if x is None else f"₹{x:,.2f}"


def tile(col, k, v, c):
    col.markdown(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div><div class="c">{c}</div></div>',
                 unsafe_allow_html=True)


def badge(label):
    cls = "bull" if "Bullish" in label else "bear" if "Bearish" in label else "neut"
    return f'<span class="badge {cls}">{label}</span>'


def chart_theme(c: alt.Chart) -> alt.Chart:
    return (c.configure_view(strokeWidth=0).configure(background="transparent")
            .configure_axis(gridColor=GRID, domainColor=GRID, tickColor=GRID, labelColor=MUTED, titleColor=MUTED)
            .configure_legend(labelColor="#e7ece5", titleColor=MUTED, orient="top"))


calls = live("calls_latest")
status = live("status")
cvs = {h: local(f"reports/data/forecast/h{h}_cv.json") for h in HORIZON}
labels_cv = local("reports/data/forecast/labels_cv.json")
levers = local("reports/data/forecast/levers.json")

# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.markdown("### 📈 Sensei")
    st.caption("Calibrated price-target probabilities and stock ranking for 58 NSE stocks, with a live, "
               "automatically scored track record.")
    if status:
        ok = status.get("ok")
        st.markdown(f"**Last evening run:** {'🟢 ok' if ok else '🔴 failed'}  \n"
                    f"<span class='note'>{str(status.get('finished') or status.get('started'))[:16]} IST</span>",
                    unsafe_allow_html=True)
    if calls:
        st.markdown(f"**Calls as of:** {calls['asof']}  \n<span class='note'>model `{calls['model_id']}`</span>",
                    unsafe_allow_html=True)
    st.divider()
    st.markdown(f"[Source code on GitHub]({REPO})  \n"
                f"[Audit report]({REPO}/blob/horizon-backtest/reports/AUDIT.md)  \n"
                f"[Forecast-engine report]({REPO}/blob/horizon-backtest/reports/FORECAST_ENGINE.md)")
    try:  # optional: set SITE_URL in the app's Secrets on Streamlit Cloud to link the full web app
        site = st.secrets.get("SITE_URL", "")
    except Exception:  # no secrets file
        site = ""
    if site:
        st.markdown(f"[Full web app]({site})")
    st.divider()
    st.caption(DISCLAIMER)

# ------------------------------------------------------------------ hero

st.markdown("""<div class="hero"><h1>Sensei</h1>
<p>Every evening after the NSE close, Sensei publishes for 58 large Indian stocks: price levels from 1 day to
6 months with the <b>probability</b> of reaching each, a stop-loss, the chance of the target before the stop, and a
relative label. Every call is saved and <b>scored automatically</b>. The probabilities are <b>calibrated</b>:
when Sensei says 40%, it should happen about 40 times in 100.</p></div>""", unsafe_allow_html=True)

n_cal = sum(v["calibrated"] for cv in cvs.values() if cv for v in cv["labels"].values())
n_all = sum(len(cv["labels"]) for cv in cvs.values() if cv)
c1, c2, c3, c4 = st.columns(4)
tile(c1, "Calibrated models", f"{n_cal} / {n_all}", "ECE ≤ 0.03 and Brier skill > 0 (pre-registered bar)")
if labels_cv:
    tile(c2, "Label spread", f"{labels_cv['spread_mean'] * 100:.2f}% / wk",
         f"Strong Bullish − Strong Bearish, 95% CI {labels_cv['spread_ci'][0] * 100:.2f}–{labels_cv['spread_ci'][1] * 100:.2f}%, before costs; 0.04% in the past-only test, 2020-26")
if levers:
    passed = sum(1 for t in levers["trials"] if not t["fails"])
    tile(c3, "Trading rules passed", f"{passed} of {len(levers['trials'])}",
         "after Indian costs + Deflated Sharpe: no profit is claimed")
tile(c4, "Today's calls", str(len(calls["stocks"])) if calls else "–",
     f"published for {calls['asof']}" if calls else "live data unavailable right now")
st.markdown('<p class="src">Sources: reports/data/forecast/h*_cv.json, labels_cv.json, levers.json; live calls from '
            'the sensei-data branch.</p>', unsafe_allow_html=True)

tabs = st.tabs(["Today's calls", "Stock card", "Calibration", "Do labels work?", "Trading tests", "Audit",
                "Live scorecard", "How it works"])

# ------------------------------------------------------------------ 1. today's calls

with tabs[0]:
    if not calls:
        st.info("Live calls could not be loaded right now. They are published every weekday evening.")
    else:
        st.markdown(f"**{len(calls['stocks'])} calls for the close of {calls['asof']}.** {LEGEND}")
        df = pd.DataFrame(calls["stocks"])
        df["stock"] = df["ticker"].str.replace(".NS", "", regex=False)
        pick = st.multiselect("Labels", LABEL_ORDER, default=LABEL_ORDER, key="lab")
        view = df[df["label"].isin(pick)].sort_values("S", ascending=False)
        st.dataframe(
            view[["stock", "label", "strength", "close", "target", "p_up", "down_level", "p_dn", "stop", "p_tb",
                  "reward_risk"]],
            hide_index=True, width="stretch", height=520,
            column_config={
                "stock": "Stock", "label": "Label", "strength": st.column_config.NumberColumn("Strength", format="%d/5"),
                "close": st.column_config.NumberColumn("Close ₹", format="%.2f"),
                "target": st.column_config.NumberColumn("1-week target ₹", format="%.2f"),
                "p_up": st.column_config.ProgressColumn("P(reach target)", min_value=0, max_value=1, format="%.2f"),
                "down_level": st.column_config.NumberColumn("Down level ₹", format="%.2f"),
                "p_dn": st.column_config.ProgressColumn("P(reach down level)", min_value=0, max_value=1, format="%.2f"),
                "stop": st.column_config.NumberColumn("Stop ₹", format="%.2f"),
                "p_tb": st.column_config.ProgressColumn("P(target before stop)", min_value=0, max_value=1, format="%.2f"),
                "reward_risk": st.column_config.NumberColumn("Reward:risk", format="%.2f"),
            })
        st.caption("Reward:risk below 1 means the stop is further from today's price than the 1σ target; read it "
                   "together with the probability. " + DISCLAIMER)

# ------------------------------------------------------------------ 2. stock card

with tabs[1]:
    if not calls:
        st.info("Live calls could not be loaded right now.")
    else:
        cards = {c["ticker"].replace(".NS", ""): c for c in sorted(calls["stocks"], key=lambda c: -c["S"])}
        name = st.selectbox("Stock", list(cards), index=0, help="Sorted from most bullish to most bearish today")
        c = cards[name]
        st.markdown(f"### {name} &nbsp; {badge(c['label'])} <span class='note'>strength {c['strength']}/5 · close "
                    f"{inr(c['close'])} on {c['signal_date']}</span>", unsafe_allow_html=True)
        st.markdown(f"<span class='note'>{c.get('label_note', '')}</span>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        tile(m1, "1-week target", inr(c["target"]), f"{pct(c['p_up'], 0)} chance of touching it")
        tile(m2, "Down level", inr(c["down_level"]), f"{pct(c['p_dn'], 0)} chance of touching it")
        tile(m3, "Stop-loss", inr(c["stop"]), "close − 1 × ATR14 × √5")
        tile(m4, "Target before stop", pct(c["p_tb"], 0),
             f"reward:risk {c['reward_risk']:.2f}" if c.get("reward_risk") else "")
        if c.get("rr_note"):
            st.caption(c["rr_note"])
        st.markdown("#### Target ladder")
        lad = pd.DataFrame(c["ladder"])
        lad["level"] = lad["side"].map({"up": "+", "dn": "−"}) + lad["k"].map(lambda k: f"{k:g}σ")
        lad["cell"] = lad.apply(lambda r: f"{inr(r['price'])}  ·  " + (pct(r["p"], 0) if r["p"] is not None else "research"),
                                axis=1)
        grid = lad.pivot(index="h", columns="level", values="cell").reindex(columns=["+1σ", "+1.5σ", "+2σ", "−1σ", "−1.5σ", "−2σ"])
        grid.index = [HORIZON.get(h, h) for h in grid.index]
        st.dataframe(grid, width="stretch")
        st.caption("Each cell: the price and the calibrated chance it is touched within the period. "
                   "“research” = that model did not pass the calibration bar, so no probability is shown.")
        left, right = st.columns([3, 2])
        with left:
            st.markdown("#### Why (largest model contributions)")
            for r in c.get("reasons", []):
                st.markdown(f"- {r}")
        with right:
            tr = c.get("track_record_cv") or {}
            st.markdown("#### Track record (cross-validation)")
            if tr:
                st.markdown(f"**{int(tr['n']):,}** past {c['label']} calls on {name}  \n"
                            f"worked **{pct(tr.get('worked'), 0)}** · mean excess **{spct(tr.get('mean_excess'))}** "
                            "vs. the 58-stock average")
        st.caption(DISCLAIMER)

# ------------------------------------------------------------------ 3. calibration

with tabs[2]:
    st.markdown("**Does “x% chance” come true x% of the time?** Each dot groups past cross-validation calls by "
                "their predicted probability. On the dashed line = perfectly calibrated.")
    a, b = st.columns(2)
    h = a.selectbox("Horizon", [k for k in HORIZON if cvs.get(k)], format_func=lambda k: HORIZON[k], index=1)
    names = {"up_1.0": "price touches +1σ target", "dn_1.0": "price touches −1σ level",
             "tb_1.0": "+1σ target before stop", "up_1.5": "touches +1.5σ", "up_2.0": "touches +2σ",
             "dn_1.5": "touches −1.5σ", "dn_2.0": "touches −2σ", "tb_1.5": "+1.5σ before stop", "tb_2.0": "+2σ before stop"}
    lab = b.selectbox("Question", list(cvs[h]["labels"]), format_func=lambda y: names.get(y, y))
    v = cvs[h]["labels"][lab]
    rel = pd.DataFrame(v["reliability"])
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[5, 4], color=MUTED,
                                                                           strokeWidth=1.5).encode(x="x", y="y")
    dots = alt.Chart(rel).mark_circle(color=SERIES_A, opacity=0.95, stroke="#16291f", strokeWidth=2).encode(
        x=alt.X("mean_p:Q", title="predicted probability", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("hit_rate:Q", title="how often it happened", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        size=alt.Size("n:Q", legend=None, scale=alt.Scale(range=[60, 600])),
        tooltip=[alt.Tooltip("bin:N", title="bin"), alt.Tooltip("mean_p:Q", title="predicted", format=".1%"),
                 alt.Tooltip("hit_rate:Q", title="observed", format=".1%"), alt.Tooltip("n:Q", title="calls", format=",")])
    cc, tt = st.columns([3, 2])
    cc.altair_chart(chart_theme((diag + dots).properties(height=380)), width="stretch")
    with tt:
        st.markdown(f"**{HORIZON[h]} · {names.get(lab, lab)}**")
        st.markdown(f"- calibration error (ECE): **{v['ece']:.4f}** (before calibration {v['ece_raw']:.4f})\n"
                    f"- Brier skill vs. a no-skill base rate: **{v['bss']:.3f}**\n"
                    f"- hit rate: **{pct(v['hit_rate'])}** over **{v['n']:,}** calls\n"
                    f"- passes the pre-registered bar: **{'yes' if v['calibrated'] else 'no (shown as research)'}**")
        st.markdown('<p class="src">Source: reports/data/forecast/h%d_cv.json</p>' % h, unsafe_allow_html=True)
    tab = pd.DataFrame([{"question": names.get(y, y), "hit rate": x["hit_rate"], "ECE": x["ece"], "Brier skill": x["bss"],
                         "calibrated": "yes" if x["calibrated"] else "no"} for y, x in cvs[h]["labels"].items()])
    st.dataframe(tab, hide_index=True, width="stretch",
                 column_config={"hit rate": st.column_config.NumberColumn(format="%.3f"),
                                "ECE": st.column_config.NumberColumn(format="%.4f"),
                                "Brier skill": st.column_config.NumberColumn(format="%.3f")})

# ------------------------------------------------------------------ 4. labels

with tabs[3]:
    if labels_cv:
        st.markdown("**Do the labels sort stocks?** Mean 5-session return of each label, minus the same-day average "
                    "of all 58 stocks (cross-validation, before costs). The rule was pre-registered before it touched "
                    "any data.")
        d = pd.DataFrame(labels_cv["by_label"])
        d["sign"] = d["mean_excess"].map(lambda x: "beats the average" if x >= 0 else "lags the average")
        bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4, size=46).encode(
            x=alt.X("label:N", sort=LABEL_ORDER[::-1], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("mean_excess:Q", title="mean excess per week", axis=alt.Axis(format=".2%")),
            color=alt.Color("sign:N", scale=alt.Scale(domain=["beats the average", "lags the average"], range=[POS, NEG]),
                            title=None),
            tooltip=[alt.Tooltip("label:N"), alt.Tooltip("mean_excess:Q", title="mean excess", format="+.3%"),
                     alt.Tooltip("n:Q", title="calls", format=","), alt.Tooltip("hit_up_1:Q", title="+1σ touched", format=".1%")])
        txt = alt.Chart(d).mark_text(dy=-10, color="#e7ece5", fontSize=12).encode(
            x=alt.X("label:N", sort=LABEL_ORDER[::-1]), y="mean_excess:Q",
            text=alt.Text("mean_excess:Q", format="+.2%"))
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=MUTED).encode(y="y")
        st.altair_chart(chart_theme((bars + zero + txt).properties(height=360)), width="stretch")
        lo, hi = labels_cv["spread_ci"]
        st.markdown(f"Result: **{'PASS' if labels_cv['pass'] else 'FAIL'}**. The excess rises in step from Strong "
                    f"Bearish to Strong Bullish, and the Strong Bullish − Strong Bearish spread is "
                    f"**{labels_cv['spread_mean'] * 100:.3f}% per week** (95% CI {lo * 100:.3f}% to {hi * 100:.3f}%) "
                    f"over {labels_cv['spread_days']:,} days.")
        by_fold = local("reports/data/forecast/labels_cv_by_fold.json")
        if by_fold:
            r = by_fold["folds"][-1]
            st.warning(f"It does not hold in recent data: {r['from'][:4]} to {r['to'][:4]}, the only period tested by models "
                       f"trained purely on the past, shows {r['spread_mean'] * 100:.3f}% per week (95% CI "
                       f"{r['spread_ci'][0] * 100:.3f}% to {r['spread_ci'][1] * 100:.3f}%), no measurable difference.")
        st.caption("Strong Bearish stocks still rose on average: a bearish label means likely to lag, not likely to "
                   "fall. Source: reports/data/forecast/labels_cv.json")

# ------------------------------------------------------------------ 5. trading tests

with tabs[4]:
    st.markdown("**Can you trade it after costs?** Eight pre-registered rules on the same signal, with full Indian "
                "delivery costs (0.15% per side, 0.30% stress) and a Deflated Sharpe Ratio that corrects for testing "
                "many ideas. A rule must pass every bar; none did, so Sensei makes **no profit claim**.")
    if levers:
        t = pd.DataFrame(levers["trials"])
        t["result"] = t["fails"].map(lambda f: "passed" if not f else "failed: " + ", ".join(f))
        st.dataframe(t[["trial", "n", "mean", "t_stat", "share_positive", "stress_mean", "dsr", "result"]],
                     hide_index=True, width="stretch",
                     column_config={"trial": "Rule", "n": "Rebalances",
                                    "mean": st.column_config.NumberColumn("Net excess / rebalance", format="%.4f"),
                                    "t_stat": st.column_config.NumberColumn("t", format="%.2f"),
                                    "share_positive": st.column_config.NumberColumn("Share positive", format="%.3f"),
                                    "stress_mean": st.column_config.NumberColumn("At stress costs", format="%.4f"),
                                    "dsr": st.column_config.NumberColumn("Deflated Sharpe", format="%.3f"),
                                    "result": "Result"})
        st.caption(f"Bars: t > 2.5, ≥ 55% of rebalances positive, top 3 months < 50% of profit, IC > 0, ≥ 300 "
                   f"rebalances, Deflated Sharpe ≥ 0.95 over {t['n_trials'].iloc[0]} trials. "
                   "Source: reports/data/forecast/levers.json")
        stab = local("reports/data/forecast/score_stability.json")
        if stab:
            st.info(f"Robustness check: the earlier best weekly result fell from "
                    f"{stab['old_scores_old_data_rank_sim']['mean'] * 100:.3f}% to "
                    f"{stab['new_scores_new_data']['mean'] * 100:.3f}% per rebalance after retraining on corrected "
                    f"data (old and new top-5 picks overlapped {stab['scores']['top5_overlap'] * 100:.1f}% of the "
                    "time). Reporting this instead of the old number is the point.")

# ------------------------------------------------------------------ 6. audit

with tabs[5]:
    st.markdown("**Can the numbers be trusted?** An independent audit, rerun every week by GitHub Actions.")
    rc = local("audit/out/recompute.json")
    lk = local("audit/out/leak_tests.json")
    cal = local("audit/out/calendar.json")
    a1, a2, a3 = st.columns(3)
    if rc:
        okn = sum(r["status"] == "PASS" for r in rc["rows"])
        tile(a1, "Independent re-computation", f"{okn}/{len(rc['rows'])}",
             f"random rebalances re-derived from NSE bhavcopy files within {rc['tolerance_pp']} pp (no Sensei code)")
    if lk and "shuffled" in lk:
        s = lk["shuffled"]
        tile(a2, "Shuffled-label test", "edge collapses",
             f"IC {s['ic_mean']:.4f}, 95% CI {s['ic_ci'][0]:.4f} to {s['ic_ci'][1]:.4f}: no leak")
    if cal:
        tile(a3, "Data defect found & fixed", f"{len(cal['missing_nse_sessions'])} sessions",
             f"missing from the index series; {pct(cal['h5_dev_share_spanning'], 2)} of weekly windows were affected")
    md = (ROOT / "reports" / "AUDIT.md")
    if md.exists():
        text = md.read_text(encoding="utf-8")
        summary = text.split("## Summary", 1)[-1].split("\n## ", 1)[0]
        st.markdown("#### All checks" + summary)
    st.caption("Source: audit/out/*.json, reports/AUDIT.md")

# ------------------------------------------------------------------ 7. live scorecard

with tabs[6]:
    sc, paper, bm = live("scorecard"), live("paper"), live("benchmark")
    st.markdown("**The live record.** Every call is scored automatically when its week ends (target first, stop "
                "first or time-out, net of 0.30% round-trip costs). Nobody enters or edits results.")
    if sc and sc.get("scored"):
        st.dataframe(pd.DataFrame(sc["by_label"]), hide_index=True, width="stretch")
        if (sc.get("excluded") or {}).get("scored"):
            st.caption(f"{sc['rule']} On time: {sc['on_time_dates']} of {sc['scored_dates']} scored dates. "
                       f"The {sc['excluded']['scored']} void calls, not counted above:")
            st.dataframe(pd.DataFrame(sc["excluded"]["by_label"]), hide_index=True, width="stretch")
    else:
        st.info("The first calls were made for 27 Nov 2026; each is scored 5 sessions later, so this table fills in "
                "over the coming weeks.")
    if paper and len(paper.get("equity", [])) >= 2:
        eq = pd.DataFrame(paper["equity"]).melt(id_vars="date", value_vars=["equity", "nifty"], var_name="series")
        eq["series"] = eq["series"].map({"equity": "Sensei paper portfolio", "nifty": "Nifty 50 (same start)"})
        ln = alt.Chart(eq).mark_line(strokeWidth=2).encode(
            x=alt.X("date:T", title=None), y=alt.Y("value:Q", title="₹", scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", scale=alt.Scale(range=[SERIES_A, SERIES_B]), title=None),
            tooltip=["date:T", "series:N", alt.Tooltip("value:Q", format=",.0f")])
        st.altair_chart(chart_theme(ln.properties(height=320)), width="stretch")
    elif paper:
        st.caption("Paper portfolio: starts with the first Strong Bullish entries after the first calls.")

# ------------------------------------------------------------------ 8. how it works

with tabs[7]:
    st.graphviz_chart("""digraph G { rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#1d3329", color="#2b443a", fontcolor="#e7ece5", fontname="Helvetica"];
      edge [color="#9aaba2"];
      prices [label="Daily prices\\n(yfinance, NSE bhavcopy)"]; feats [label="79 features\\n(no look-ahead)"];
      cv [label="Purged, embargoed CV\\nLightGBM + in-fold isotonic"]; prereg [label="Pre-registered tests\\n+ sealed holdout"];
      bundle [label="Model bundle\\n(37 models)"]; gha [label="GitHub Actions\\nevening run, 5 attempts"];
      data [label="sensei-data branch\\ncalls, scores, JSON"]; site [label="Web app + this demo"]; audit [label="Weekly audit\\n(independent)"];
      prices -> feats -> cv -> prereg -> bundle -> gha -> data -> site; prices -> audit; audit -> data; }""",
                     width="stretch")
    st.markdown("""
- **Labels:** will the price touch close·exp(±k·σ·√h) within h sessions (h = 1, 5, 21, 63, 126; k = 1, 1.5, 2), and is the
  target reached before an ATR stop (triple barrier)?
- **Validation:** purged, embargoed time-series cross-validation on 2008–2026; a final period (May–Nov 2026) is **sealed in
  code** and has never been used.
- **Calibration:** isotonic regression fitted inside each fold; judged by ECE and Brier skill against a no-skill baseline.
- **Honesty:** every test rule was committed before it ran; a trial counter feeds the Deflated Sharpe Ratio; failures are
  published (no trading rule passed).
- **Automation:** a free GitHub Actions run fetches prices, makes the calls, scores the old ones and publishes the data
  every weekday evening; a weekly audit re-checks the numbers.
""")
    st.caption(DISCLAIMER)
