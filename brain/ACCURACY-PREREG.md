# Pre-registered selection rule (written 2026-11-12, before any holdout use)

The final setup per horizon (h = 1, 5, 10, 21) is picked by this rule on development CV only (rows that resolve before 2026-05-11, nested folds). The holdout (2026-05-11 to 2026-11-09) is then used once.

## Candidates
Every experiment in `scripts/acc_run.py` EXPS that has CV results for the horizon, combined with one of these publish rules:
- `ev|next_open|both`: profit-first rule, long and short, entry at the next open
- `ev|next_open|long`: the same, long only

Entry at the close is not eligible: it needs a live intraday feed that Sensei does not have.
The hit-probability threshold rule (80/82%) is reported, but it is not eligible for the product, because none of those setups made money after costs at next-open entry on CV.
Short trades are allowed (the user chose long + short); they are traded through stock futures.

## Eligibility (all must hold on CV, base costs 0.15% per side)
1. At least 300 trades.
2. Expectancy after costs > 0.
3. Touch edge vs. the best baseline: the lower 95% CI bound is above 0.
4. Positive in at least 55% of the active months.
5. The top 3 months make less than 50% of the net P&L.

## Ranking
Among eligible candidates, pick the highest t-statistic of the per-trade net return: mean / std * sqrt(n).

## Holdout
Run once with the picked candidate: models are trained on all development rows, EV maps are fitted on all development OOF predictions, and the fixed margin is 0.1%.
Report the result whatever it shows: hit rate, edge with CI, expectancy at base and stress costs, trades, months positive, and the deflated Sharpe (counting every configuration tried).
If no candidate is eligible for a horizon, that horizon ships no product and its holdout is not used.

## Product rule
A horizon goes live in the app only if its holdout expectancy after base costs is > 0 and its edge CI lower bound is > 0.
Otherwise, it is shown as "research only" with its numbers.

## Amendment 2026-11-12 19:05 (stricter only, made before any real holdout use)
At h = 10 the EV rule traded almost every stock-day, and its profit equalled the market's drift, not model skill. Two checks are added, and both can only reject more:
- Eligibility 6: the per-trade excess over the same-day market buy-and-hold (buy every stock at the next open, sell at the close of day h; short trades are compared with selling it) has t > 2.0.
- Product rule: the holdout must also show a positive mean excess over that same-day buy-and-hold.

## Ranking product (registered 2026-11-12 19:20, before any ranking result exists)
Model: a LightGBM regressor on the h-day excess return (stock forward return minus the same-day cross-sectional mean). Features: v2 candidates plus Alpha158-style features (`scripts/acc_run.py rank`). Same 3 nested folds and the same development / holdout split.
Portfolios rebalance every h trading days (non-overlapping), equal weight, base costs 0.15% per side:
- `ls`: long the top 5, short the bottom 5 (both legs pay costs)
- `lx`: long the top 5 vs. the cross-sectional mean (hedged with index futures; hedge cost ignored, ~0.02%)
Eligible on CV if all hold: mean net return per rebalance > 0 with t > 2.0 (non-overlapping), at least 55% of rebalances positive, top 3 months < 50% of P&L, mean daily rank IC > 0.
Pick: the highest t across (h, portfolio). Holdout once; goes live only if the holdout mean net return > 0.

## Amendment 2026-11-15: swing ranking fixes (registered before any of these results exist)
Two corrections to the ranking simulation, applied to every variant below:
- Entry at the next open. A stock newly bought pays the gap from the signal-day close to the next open. A stock already held keeps its close-to-close return. The benchmark is the same-day equal-weight universe, close to close.
- Costs by turnover. Each replaced slot pays one sell and one buy at 0.15% per side; the first portfolio pays the buys. The old rule charged a full portfolio swap every rebalance.

Portfolio: `lx` only (long 5 names vs. the universe mean). It suits a long-only swing watchlist.

Variants (`scripts/rank_sim.py`, which re-uses the existing CV OOF scores, with no retraining):
- `V0`: full rebalance to the top 5 every h days (corrected baseline).
- `V1`: hysteresis. Keep a held stock while its rank is within the top 10; fill empty slots from the top.
- `V2`: as V1, with a top-15 buffer.
- `V3`: as V1, plus a cost gate. Replace a held stock only if the best candidate's score beats the held stock's score by more than the round-trip cost (0.30%).

Score sets: h5 `rank`, h5 `rank_ext`, h10 `rank`. That is 12 trials.

Eligibility: the rules of the ranking product above, with the t threshold raised from 2.0 to 2.5 because of the 12 trials. Pick: the highest t among eligible trials. Holdout once; it goes live only if the holdout mean net excess per rebalance is > 0.

## Amendment 2026-11-15 (b): regime filter, one trial (registered before its result exists)
The 12 swing trials above had no eligible pick. The best, h5 `rank_ext` V2, failed only on the positive share (54.0%). This is one new trial; it does not reuse the 12 as a search.
- Trial `V2R`: h5 `rank_ext`, V2 (top-15 hysteresis), plus a regime filter. On each rebalance date, if the Nifty 50 index (`^NSEI`) close is below its 200-session simple moving average (known at that close), the portfolio sits out: everything held is sold at the next open, and that period is not traded.
- Exit cost on sitting out: the sells are charged to the last traded period. Re-entry pays the buys like a new portfolio.
- Statistics are computed over the traded periods only. Eligibility needs at least 300 traded rebalances, plus every rule of the 12 trials: net mean > 0 with t > 2.5, at least 55% of traded rebalances positive, top 3 months < 50% of P&L, IC > 0.
- If eligible: holdout once on V2R. If not: h5 V2 is shown as research only, and swing tuning stops.
