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
