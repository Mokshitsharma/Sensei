# Sensei: client brief

**What it is.** Every evening after the NSE close, Sensei looks at 58 large Indian stocks and publishes, for each one:
- price levels above and below today's close for the next day, week, month, 3 months and 6 months, each with the chance that the price touches it (for example "58% chance of ₹1,442 within a week");
- a stop-loss level and the chance the target is reached before the stop;
- a label from Strong Bullish to Strong Bearish that ranks the stock against the other 57 for the coming week;
- the reasons in plain English and the stock's own track record.

Once the daily run is live, every call is saved and checked automatically when its week ends, and the public Scorecard page shows the results. Nobody enters or edits them by hand.

**What "calibrated" means.** When Sensei says "40% chance", the price should reach that level in about 40 of every 100 such calls. We tested this on about 17 years of history (September 2008 to May 2026), using models that never saw the period they were tested on. For the one-week 1σ levels, the gap between the stated chance and what actually happened averaged about 1 to 2 percentage points (ECE 0.009 to 0.017; `reports/data/forecast/h5_cv.json`). 36 of the 45 horizon and level combinations met our bar (`reports/FORECAST_ENGINE.md`). The rest are shown as "research" with no probability.

**Why "76% accurate" claims from other tools measure something else.** A target close to today's price is touched most of the time anyway, whether or not anyone predicts it. In our own earlier tests, a next-day rule that was "83% accurate" sat against a simple baseline that was right 64% of the time with no model at all, and the same signals lost 0.056% per trade after costs when bought at the next open (`results/acc/RESULTS.md`, h = 1, threshold rule `t82`: win rate 83.3%, baseline 63.8%). So an accuracy number means nothing without its baseline, and it says nothing about money. Sensei therefore reports probabilities that can be checked, compares every model with a no-skill baseline, and publishes the scorecard.

**What the labels mean.** Labels are relative. "Bearish" means the stock is likely to lag the other stocks this week, not that it will fall. In testing, Strong Bullish stocks beat Strong Bearish ones by 0.41% a week on average (95% range 0.22% to 0.59%), before costs (`reports/data/forecast/labels_cv.json`). That average comes mostly from older years: from July 2020 to April 2026, the only period tested by models trained purely on the past, the gap was 0.04% (95% range −0.26% to 0.33%), which is no measurable difference (`reports/data/forecast/labels_cv_by_fold.json`).

**What Sensei does NOT claim.**
- It does not claim profit. We tested 8 ways to trade the signal, with full Indian costs and a strict correction for testing many ideas. None passed (`reports/data/forecast/levers.json`). The signal is small, about the size of trading costs, and not visible in the most recent years.
- It does not hide survivorship bias. The test uses today's large stocks plus recent index leavers; companies that failed or shrank earlier are missing, which makes historical results look better than they were.
- It does not claim the past will repeat. All results above come from historical testing. A separate final test period is kept sealed and has not been used yet.
- It is not advice. It is an educational research tool.

**Proof going forward.** From the first live run, every call is recorded with its publish time and scored automatically. A call that was not public before the market opened is void: it is shown, but it does not count. Only 2 of the first 9 scored days were on time. The Scorecard shows hit rates by label, whether the stated chances come true, a paper portfolio against the Nifty 50, and (once enabled) a comparison with published analyst calls.

**Regulation: your responsibility.** Publishing or sending buy/sell calls on Indian stocks to the public may require registration as a SEBI Research Analyst (SEBI Research Analyst Regulations, 2014). If you distribute Sensei's output to your users, getting that registration (or presenting the output strictly as education) is your responsibility. Every Sensei page and report carries this notice: *"Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration."*

Details: `reports/AUDIT.md` (independent checks), `reports/FORECAST_ENGINE.md` (all test results), `reports/SUMMARY.md` (what runs and when).
