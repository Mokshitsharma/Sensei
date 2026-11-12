"""Round-trip cost of an NSE equity delivery (CNC) trade, per side, as a
fraction of notional. An overnight hold is a delivery trade, so STT applies
on both the buy and the sell.

Per side (2026 rates, discount broker with zero delivery brokerage):
  STT                       0.100%
  stamp duty (buy only)     0.015%  -> 0.0075% averaged over both sides
  NSE transaction charge    0.00297%
  SEBI fee + GST on charges ~0.001%
  DP charge (sell only)     ~Rs 16 per scrip; on a Rs 1,00,000 position
                            0.016% -> 0.008% averaged
  slippage, Nifty 50 names  0.03%
  total                     ~0.15% per side (0.30% round trip)

STRESS doubles it (wide spreads, smaller positions where the DP charge weighs
more, or a full-service broker).
"""

COST_PER_SIDE = 0.0015
STRESS_COST_PER_SIDE = 0.003
