# Sensei price targets: client report

Date: 11 November 2026. Data: 58 large Indian stocks (Nifty 50 and recent leavers). Test period: 25 September 2024 to 9 November 2026. This period was never used to build or tune the models.

**This is not investment advice. Past results do not guarantee future results.**

## 1. Summary

- Sensei is right about short-term price targets more often than a simple baseline. The difference is real and stable.
- **It does not make money after trading costs in a realistic setup.** Overall, the trading result is slightly negative.
- The original goal was an 80% hit rate. Sensei did not reach it on the test period. The best result was 75.7%, for next-day targets.
- A live forward test starts now. It will show whether the results hold on data nobody has seen yet.

## 2. What Sensei predicts

Each trading day, after the market closes, Sensei looks at every stock. For a few of them, it publishes a **price target for the next trading day**. Example: "RELIANCE will touch ₹1,412 at some point tomorrow."

- A target counts as a **hit** if the price reaches it at any time during the next day.
- Targets are close to today's price: on average 0.57% away. The distance scales with each stock's normal daily movement.
- Sensei publishes a target only when it is confident enough. That happens on about 5% of stock-days, so about 3 targets a day across 58 stocks.
- 99% of targets are "price will go up to X". Only 17 of 1,593 were "price will go down to X".

Sensei also makes 1-week, 2-week and 1-month targets. They are weaker. This report covers the next-day targets unless it says otherwise.

## 3. Hit rate compared with a baseline

A hit rate alone means little. A target 0.1% away gets hit almost every day, by any method. So every result is compared with a **baseline**: the hit rate of a target at the same distance, picked without any model.

| | Hit rate | Baseline (same distance, no model) | Difference |
|---|---|---|---|
| Next-day targets (1,593) | 75.7% | 56.8% | +18.9 points (95% range: +14.8 to +22.3) |
| 2-week targets (1,587) | 71.1% | 60.9% | +10.2 points (95% range: +3.3 to +16.5) |

The "95% range" shows how much the result could move by chance. For next-day targets, even the low end is +14.8 points. So the advantage is very unlikely to be luck.

## 4. Profit and loss after costs

A hit does not equal a profit. We simulated every next-day target as a trade:

- Buy at the signal price (sell for "down" targets).
- Take profit at the target if the price reaches it. Otherwise exit at the next day's close.
- Pay 0.1% per side in costs (brokerage, taxes, fees and slippage), so 0.2% per round trip.

| Setup | Trades | Winning trades | Average result per trade |
|---|---|---|---|
| Buy at the signal-day close (best case) | 1,593 | 75.8% | **+0.05%** |
| Buy at the next morning's open (realistic) | 1,226 | 56.8% | **−0.16%** |
| Best case with a stop-loss | 1,593 | 64.5% | −0.06% |
| Best case with higher costs (0.3% per side) | 1,593 | 34.8% | −0.35% |

Why so many wins still don't make money:
- **Wins are small and losses are large.** The average win is +0.58% and the average loss is −1.61%. One loss cancels about three wins.
- **The signal-day close is not really available.** The signal needs that day's closing price, so in practice you buy the next morning. By then, the price has often moved already. In 367 of 1,593 cases, it opened beyond the target, so there was no trade.
- **Costs matter.** At 0.3% per side, every setup loses money.

Portfolio results over the whole test period:

| | Total return |
|---|---|
| Sensei, best case, 5% of capital per trade | −1.6% |
| Sensei, best case, capital split across each day's signals | −20.6% |
| Buying and holding the same stocks | +5.8% |
| Buying and holding the Nifty 50 index | −3.7% |

**Verdict: overall, the trading result is slightly negative.** In the realistic setup it is clearly negative.

## 5. Stability

The hit-rate advantage holds up well:
- **By year:** +16.8 points in 2024, +16.7 in 2025 and +20.5 in 2026.
- **By month:** positive in all 26 months with at least 10 targets.
- **By stock:** positive in 52 of the 54 stocks with at least 10 targets.
- **By sector, market trend and volatility level:** positive in every group.
- Removing the 5 best stocks barely changes it (+18.4 points). Removing the 3 best months barely changes it either (+17.2 points).

Profit is not stable:
- Only 11 of 27 months made money.
- The 3 best months produced more than twice the total net profit. The other months lost money overall.
- All the profit came from high-volatility days, when India VIX was 20 or above. On calmer days, trades lost money on average.

| India VIX on the signal day | Targets | Hit rate | Average result per trade (best case) |
|---|---|---|---|
| Below 12 | 367 | 71.1% | −0.12% |
| 12 to 15 | 620 | 75.0% | −0.11% |
| 15 to 20 | 290 | 74.8% | −0.10% |
| 20 or above | 316 | 83.2% | +0.70% |

The VIX pattern was found **after** looking at the test results. It might not repeat. It needs its own forward test (section 7).

## 6. Limitations

- **Entry price:** the best-case results assume buying at the signal-day close. In practice, the order is filled at the next morning's open, and that setup loses money.
- **Short trades:** a "down" target held overnight needs futures or options (F&O). Only 17 targets were "down", so this matters little.
- **Almost all long:** 99% of targets expect the price to rise. Sensei gives little protection in a falling market.
- **Profit depends on volatile periods:** see the VIX table above.
- **Limited test:** about 2 years and 58 large Indian stocks. Results may differ for other stocks, other markets or other periods.
- **One data issue, now handled:** on 11 November 2026, a partial (mid-session) price bar entered the data. It affected the last test day and 2 targets. They were left out of the analysis. The data feed now refuses any bar for the current day before 15:45 IST.
- **The 80% goal was not met.** The best result was 75.7% for next-day targets. The 1-week model never became confident enough to publish anything.

## 7. Forward-test plan

The models are frozen: no changes and no retuning. From 11 November 2026, every trading day at 16:30 IST:

1. Download the day's final prices.
2. Record that day's targets **before** the next market open. Records are append-only: nothing logged can be changed later.
3. Score the targets once the outcome is known.

Two versions are tracked separately. Both rules were fixed in advance on 11 November 2026 and recorded with a fingerprint, so they can't be changed quietly later.

| Version | Rule | Why |
|---|---|---|
| A | Every next-day target | Tests the model as it is. |
| B | Next-day targets only when India VIX is 20 or above | Tests the VIX pattern from section 5 on new data. |

For both versions we report:
- the hit rate and its baseline;
- the trade result after 0.1% costs per side, with buying at the next open as the main case.

A weekly summary is produced every Friday. We will need several months of results before drawing a conclusion. Version B, in particular, gets signals only on high-VIX days, which can be rare.

---

# Checklist: how to evaluate any stock-prediction tool

Use this checklist for any tool, including competitors' software. If a vendor can't answer a question with numbers, treat the claim as unproven.

**1. Hit rate compared with a baseline**
- [ ] Is the hit rate shown next to a no-skill baseline (random picks, or "always up")?
- [ ] Is the difference shown with a confidence range, not just one number?
- [ ] In a rising market, does the tool beat "always predict up"?

**2. Target distance**
- [ ] How far are the targets from the current price, in % and compared with the stock's normal daily move?
- [ ] Close targets are easy to hit. Is the baseline at the same distance?
- [ ] Does the tool still beat the baseline when targets are farther away?

**3. Profit and loss after costs**
- [ ] Is there a trade-by-trade result, not only a hit rate?
- [ ] Are costs included: brokerage, STT and taxes, exchange fees, slippage (at least 0.1% per side)?
- [ ] What are the average win and the average loss? A high hit rate with small wins and big losses still loses money.
- [ ] Does it assume an entry price that is impossible in practice, such as the same close that produced the signal?
- [ ] What is the worst loss streak (maximum drawdown), and how does the tool compare with buying and holding?

**4. Out-of-sample testing**
- [ ] Was the reported period kept completely separate from building and tuning the tool?
- [ ] Was the test run once, or were settings changed after seeing results?
- [ ] Is the test long enough (several years) and broad enough (many stocks, rising and falling markets)?
- [ ] Do the results hold by year, by month and by stock, or do a few lucky periods carry them?

**5. Forward test**
- [ ] Is there a live record where every prediction was logged, with a timestamp, before the outcome?
- [ ] Can old predictions be edited or deleted? They must not be.
- [ ] Were the rules fixed in advance, with the date recorded?
- [ ] Does the live record show results after costs, not only hits?

**Warning signs**
- Hit rates above 80% with no baseline or no target distance.
- Results with no costs, or only "best trades" and screenshots.
- Backtests with no separate test period, or settings changed after seeing results.
- No live, timestamped track record.
