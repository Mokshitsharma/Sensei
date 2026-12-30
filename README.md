---
title: Sensei AI API
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# 🧠 Sensei AI — Intelligent Stock Analysis Platform

> Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration.

<!-- headline -->
- **83.3% accuracy on next-day price targets vs a 63.8% baseline**, across 58 NSE stocks, cross-validated ([method and full results](results/acc/RESULTS.md))
- **36 of 45** forecast models meet a calibration bar that was fixed before testing
- Every daily call is published with a timestamp and scored automatically

[**Live app**](https://sensei-1.vercel.app) · [**Streamlit version**](https://sensei-ai.streamlit.app/) · [**Research notes**](docs/RESEARCH_NOTES.md)
<!-- /headline -->

![Python](https://img.shields.io/badge/Python-3.13-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.54+-red?style=flat-square&logo=streamlit)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13+-orange?style=flat-square&logo=pytorch)
![Stable-Baselines3](https://img.shields.io/badge/SB3-2.3-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 📌 Problem Statement

Retail market analysis often relies on fragmented tools or single indicators without a unified framework. Sensei AI is an educational exploration into combining technical analysis, deep learning, reinforcement learning, regime detection, and news sentiment into a single explainable interface.

---

## 💡 My Solution

Sensei AI is a stock analysis platform that unifies **five AI model families** with **financial NLP**, **multi-method Support & Resistance detection**, and a **plain-English Market Narrator** to deliver actionable, explainable BUY / SELL / HOLD decisions for all 50 Nifty stocks.

A **scored voting decision engine** (range: −5.0 to +5.0) aggregates signals from:
- Classical ML (Random Forest + SHAP)
- Deep Learning (LSTM + Temporal CNN via PyTorch)
- Reinforcement Learning (PPO Agent via Stable-Baselines3)
- Regime Detection (Hidden Markov Model)
- Financial NLP (FinBERT sentiment on live Google News RSS)

The output includes confidence score, SHAP-based feature attribution, intraday/swing trade setups, backtesting metrics, and a 6-tab AI Analyst Report — all in a Streamlit web app.

---

## 🎯 Sensei v3: calibrated forecast engine (2026-11)

For 58 large NSE stocks, every evening after the close Sensei publishes a label (Strong Bullish … Strong Bearish, strength 1-5), a target ladder with probabilities over 1 day to 6 months, downside levels, an ATR stop, P(target before stop), reward:risk, plain-English SHAP reasons and the stock's own track record. Every call is saved with its publish time and scored automatically when its week ends; calls published after the market opened are shown but do not count. Every number below comes from a saved script output; the report files are linked.

> Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration.

```mermaid
flowchart LR
  subgraph PC["Development PC (training, audit)"]
    A[yfinance prices<br/>NSE bhavcopy] --> B[fc1 frames<br/>corrected calendar]
    B --> C[Purged, embargoed CV<br/>LightGBM + in-fold isotonic]
    C --> D[Pre-registered tests<br/>brain/PREREG]
    D --> E[Model bundle<br/>models/forecast]
    A --> F[Audit: bhavcopy recompute,<br/>leak tests, DSR]
  end
  subgraph GH["GitHub Actions (daily, free)"]
    G[Evening, 5 attempts<br/>16:53 to 22:07 IST:<br/>fetch, features, predict] --> H[Save calls, score matured,<br/>paper portfolio, collectors]
    H --> I[(sensei-data branch<br/>CSV + site JSON)]
    J[Sunday: weekly report]
  end
  E --> G
  I --> K[Next.js on Vercel:<br/>stock forecast card, Scorecard]
  I --> J
```

**Method.** Labels: price touches close·exp(±k·σ·√h), k = 1, 1.5, 2, within h = 1, 5, 21, 63, 126 sessions; triple barrier with a stop at close − 1.0·ATR14·√h. Validation: 3 purged, embargoed time folds on development rows only (labels resolving before 2026-05-11); the holdout (2026-05-11 to 2026-11-09) is sealed in code (`src/acc/holdout_guard.py`) and has not been used. Every experiment rule was committed to `brain/PREREG/` before it ran. Costs: 0.15% per side (STT, stamp duty, exchange, SEBI, GST, DP charge, slippage), 0.30% stress.

**Audit** (`reports/AUDIT.md`):
- Independent re-computation from NSE bhavcopy files (no Sensei code): 7 of 8 random rebalances within 0.05 pp; the 8th exposed a real defect: 19 NSE sessions missing from yfinance's Nifty series, affecting 2.10% of 5-day training windows. Fixed for the forecast engine.
- Leak tests: shuffled labels collapse the edge (IC 0.0041, 95% CI −0.0033 to 0.0114); one extra day of lag shrinks IC to 0.83×; a random canary feature gets 0.03-0.45% of the gain (average feature 1.23%); a future-price perturbation moves none of 79 features.
- Deflated Sharpe on every ranking trial (21 swing trials before Phase 2): best swing DSR 0.923, best 6-month DSR 0.781.

**Calibration** (`reports/FORECAST_ENGINE.md`): 36 of 45 (horizon, level) models meet the pre-registered bar (ECE ≤ 0.03 and Brier skill > 0); the failures are downside levels and the 6-month horizon, which the product shows as "research".

---

## 📊 Metrics

| Model | Type | Output |
|---|---|---|
| Random Forest | Classical ML | UP probability (0–1) + SHAP attribution |
| LSTM (2-layer, PyTorch) | Deep Learning | 5-day return forecast |
| Temporal CNN (causal, dilated) | Deep Learning | 5-day return forecast |
| PPO Agent (Stable-Baselines3) | Reinforcement Learning | BUY / SELL / HOLD action |
| GaussianHMM (hmmlearn) | Regime Detection | BULL / BEAR market state |
| FinBERT (HuggingFace) | Financial NLP | Weighted sentiment score (−1 to +1) |

### Pipeline Latency Benchmark

Measured with `scripts/benchmark_pipeline.py` (cached offline run on 2026-10-27; Intel64 Family 6 Model 142 Stepping 9, GenuineIntel, 4 logical CPUs, Windows 10):

| Path | Samples (n) | Median p50 (s) | p95 (s) |
|---|---|---|---|
| Cold (model cache empty) | 5 | 0.41 s | 0.67 s |
| Warm (model cache populated) | 5 | 0.20 s | 0.21 s |

Median speed-up from caching: 2.0x. Raw data saved in `results/benchmark_pipeline.json` and latest latency run.

**Backtest Metrics:**
- Total Return (%)
- Sharpe Ratio
- Maximum Drawdown (%)

**Decision Engine:**
- Score ≥ +2.0 → BUY
- Score ≤ −2.0 → SELL
- Otherwise → HOLD
- Confidence = min(|score| / 5.0, 1.0)

---

## 🛠️ Skills & Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.13 |
| Web UI | Next.js (`frontend/`), FastAPI (`api/`), Streamlit 1.54+ (`app.py`) |
| Deep Learning | PyTorch 2.13+ (LSTM, Temporal CNN) |
| Reinforcement Learning | Stable-Baselines3 2.3, Gymnasium |
| Classical ML | Scikit-learn 1.5+ (Random Forest) |
| Explainability | SHAP ≥ 0.44 (TreeExplainer) |
| Financial NLP | HuggingFace Transformers (FinBERT by ProsusAI) |
| Regime Detection | hmmlearn 0.3 (GaussianHMM) |
| Forecast engine | LightGBM with isotonic calibration |
| Market Data | yfinance 1.6, nsepython 0.0.972 |
| News | feedparser 6.0 (Google News RSS) |
| Data | Pandas 2.1, NumPy 1.26 |
| Visualization | Matplotlib 3.8 |
| Model Serialization | joblib 1.3 |
| Dev Environment | VS Code Dev Containers |

---

## 📂 Dataset Details

| Source | Type | Coverage |
|---|---|---|
| Yahoo Finance (yfinance) | OHLCV daily + 15-min intraday | All 50 Nifty stocks |
| NSE Python (nsepython) | NSE live fundamentals (PE, ROE, 52W range, Market Cap) | All 50 Nifty stocks |
| Google News RSS | Live financial headlines (up to 10 per stock) | Real-time |

**Features engineered for ML models (9 features):**
RSI (normalized), EMA spread, MACD divergence, ATR %, 10-day volatility, 1-day return, 5-day return, 10-day return, price range position.

**LSTM/TCN input:** (batch, 30 days, 4 features) — RSI_norm, EMA_spread, MACD_diff, ATR_%

---

## 🗂️ Folder Structure

```
Sensei/
├── api/                            # FastAPI backend for the web app
├── frontend/                       # Next.js web app (forecast cards, Scorecard)
├── app.py                          # Streamlit UI + orchestration
├── requirements.txt                # All dependencies
├── runtime.txt                     # Python 3.13
├── config/
│   ├── settings.yaml               # Feature columns, model config
│   └── logging.yaml
├── models/                         # Pre-trained model weights
│   ├── lstm_HDFCBANK_NS.pt         # LSTM weights (PyTorch)
│   ├── tcn_HDFCBANK_NS.pt          # Temporal CNN weights
│   ├── ppo_hdfc.zip                # PPO agent (SB3)
│   ├── ml_return_model.joblib      # Random Forest
│   └── forecast/                   # Sensei v3 model bundle
├── reports/                        # Audit, calibration and trading-test reports
├── tests/
└── src/
    ├── forecast/                   # Sensei v3: calibrated price-target engine
    ├── data/                       # Data ingestion
    │   ├── nifty50.py              # Ticker dictionary (50 stocks)
    │   ├── prices.py               # OHLCV loader
    │   ├── news.py                 # News NLP pipeline
    │   └── providers/              # Yahoo + NSE abstraction
    ├── domain/                     # Business logic
    │   ├── indicators.py           # RSI, MACD, EMA, ATR
    │   ├── signals.py              # Rule-based signals
    │   ├── support_resistance.py   # 5-method S/R engine
    │   ├── setup_engine.py         # Intraday + Swing trade setup
    │   └── news_price_model.py     # News → price impact forecast
    ├── ml/                         # Classical ML
    │   ├── features.py             # Feature engineering (9 features)
    │   ├── model.py                # Random Forest loader
    │   └── shap_explain.py         # SHAP TreeExplainer
    ├── dl/                         # Deep Learning
    │   ├── lstm.py                 # LSTMPricePredictor (2-layer)
    │   ├── temporal_cnn.py         # TemporalCNN (causal, dilated)
    │   └── train.py                # Training script
    ├── rl/                         # Reinforcement Learning
    │   ├── env.py                  # Gymnasium TradingEnv
    │   ├── agent.py                # PPOTradingAgent
    │   └── train.py                # PPO training
    ├── regimes/
    │   └── hmm.py                  # GaussianHMM (2-state: BULL/BEAR)
    ├── pipeline/
    │   ├── signal_pipeline.py      # All model inference orchestration
    │   └── decision_engine.py      # Scoring + BUY/SELL/HOLD logic
    ├── explainability/
    │   └── narrator.py             # Signals → plain-English 6-tab report
    ├── backtest/
    │   ├── engine.py               # LEGACY toy backtest, only for app.py
    │   └── metrics.py              # Sharpe, Drawdown, Return
    ├── charts/
    │   └── lightweight.py          # Price chart renderer
    └── utils/
        ├── config.py
        ├── logger.py
        └── metrics.py
```

---

## ⚙️ System Architecture

```
Step 1 → User selects Nifty 50 stock + timeframe via Streamlit sidebar
Step 2 → Data Layer fetches OHLCV (yfinance), fundamentals (nsepython), live news (Google RSS)
Step 3 → Feature Engineering computes 9 ML features (RSI, EMA, MACD, ATR, returns, volatility)
Step 4 → Signal Pipeline runs all 5 AI models in parallel:
          → Random Forest → UP probability + SHAP attribution
          → LSTM (PyTorch) → 5-day return forecast
          → Temporal CNN (PyTorch) → 5-day return forecast
          → PPO Agent (SB3) → BUY/SELL/HOLD action
          → GaussianHMM → BULL/BEAR regime
Step 5 → News NLP Pipeline: FinBERT scores each headline → domain-weighted sentiment score
Step 6 → Decision Engine aggregates all signals into score (−5 to +5) → final BUY/SELL/HOLD + confidence
Step 7 → Market Narrator generates 6-tab plain-English AI Analyst Report
Step 8 → Support & Resistance Engine runs 5 methods → top 3 supports + top 3 resistances
Step 9 → Trade Setup Generator builds intraday (15-min) + swing (daily) setups with Entry/SL/Target/R:R
Step 10 → Backtest Engine runs strategy → Sharpe Ratio, Max Drawdown, Total Return
Step 11 → Streamlit UI renders all outputs: Decision Card, Price Chart, Metrics, News, S/R, Trade Setups
```

---

## 🔍 Why This Tech Stack?

| Choice | Reason |
|---|---|
| **Streamlit** | Fastest way to build interactive data apps in Python — no frontend dev needed |
| **PyTorch** | Flexible deep learning framework for custom LSTM + Temporal CNN architectures |
| **Stable-Baselines3** | Best production-ready RL library for Gymnasium environments |
| **FinBERT** | Domain-specific BERT model pre-trained on financial text — far superior to generic sentiment models |
| **SHAP** | Industry-standard explainability; TreeExplainer is optimized for Random Forest |
| **hmmlearn** | Lightweight, reliable HMM library; GaussianHMM is ideal for continuous return sequences |
| **yfinance + nsepython** | Free, reliable Indian stock market data sources for NSE/BSE |
| **feedparser** | Lightweight RSS parser for real-time Google News integration |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.13
- pip
- ~2GB disk space (PyTorch + model weights)

### Installation
```bash
git clone https://github.com/Mokshitsharma/Sensei.git
cd Sensei
pip install -r requirements.txt
```

### Run
```bash
streamlit run app.py
```
Open browser at **http://localhost:8501**

### Usage
1. Select a stock from the Nifty 50 dropdown
2. Choose a timeframe (1y / 2y / 5y)
3. Click **Run Analysis**
4. Explore: AI Decision → Chart → Fundamentals → Backtest → AI Report → News → S&R → Trade Setups

---

## ⚠️ Disclaimer

Sensei AI is built for **educational and research purposes only**. It is **not financial advice**. Do not make real investment decisions based solely on this tool. Always consult a SEBI-registered financial advisor.

---

## 📄 Licence

The code is under the [MIT License](LICENSE). The licence covers the code only. Market data stays with its sources: prices from Yahoo Finance (through yfinance), files from NSE India, and headlines from their publishers. Data files in this repository (`deploy/`, `results/`, `reports/`, `tests/fixtures/`, `src/data/*.json`) are included for research and reproducibility; check the source's terms before you reuse or redistribute them.

Which scripts are live and which are one-off research: [scripts/README.md](scripts/README.md).

---

## 👤 Author

**Mokshit Sharma**
B.Tech + M.Tech | AI & Data Science | DAVV, Indore
📧 sharman48520@gmail.com | 🌐 [mokshitsharma27.vercel.app](https://mokshitsharma27.vercel.app)
🔗 [LinkedIn](https://linkedin.com/in/mokshit-sharma-75b5ab305) | 
💻 [GitHub](https://github.com/Mokshitsharma)

---

⭐ Star this repo if you find it useful!
