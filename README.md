# Stock&Roll — AI-Based Indian Stock Prediction & Decision Support Platform

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18.2-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-5.0-646CFF?logo=vite&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-FF6F00?logo=tensorflow&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189FDD)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)

**Stock&Roll** is a machine learning decision-support and quantitative analytics platform built for Indian equity markets (NSE/BSE). It combines historical OHLCV market data, 41 technical features, a tri-model soft-voting ensemble (LSTM, XGBoost, and Random Forest), local SHAP explainability, financial news sentiment scoring, and historical strategy backtesting inside a FastAPI and React dashboard.

> **Disclaimer:** Stock&Roll is an academic and educational machine learning research project. It does not provide financial advice, guaranteed predictions, or live brokerage execution.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [System Architecture](#system-architecture)
- [Machine Learning Methodology](#machine-learning-methodology)
- [Ensemble Model Explanation](#ensemble-model-explanation)
- [Data Sources and Preprocessing](#data-sources-and-preprocessing)
- [Technical Indicators](#technical-indicators)
- [SHAP Explainability](#shap-explainability)
- [News Sentiment Analysis](#news-sentiment-analysis)
- [Backtesting Methodology](#backtesting-methodology)
- [Actual Model Evaluation Results](#actual-model-evaluation-results)
- [Project Folder Structure](#project-folder-structure)
- [Installation and Setup (Windows CMD)](#installation-and-setup-windows-cmd)
- [Running Backend and Frontend](#running-backend-and-frontend)
- [Application Screenshots](#-application-screenshots)
- [Limitations and Disclaimer](#limitations-and-disclaimer)
- [Future Enhancements](#future-enhancements)

---

## Project Overview

Short-term equity forecasting is challenging due to low signal-to-noise ratios, non-stationarity, and the opacity of standalone machine learning models. Stock&Roll addresses these challenges by uniting three complementary modeling paradigms under an interpretable pipeline:

1. **Temporal Sequence Modeling (LSTM):** Learns sequential patterns across 20-day rolling windows of technical indicators.
2. **Tabular Gradient Boosting & Bagging (XGBoost & Random Forest):** Captures non-linear indicator thresholds and interaction effects.
3. **Explainable AI & Context:** Pairs ensemble predictions with `shap.TreeExplainer` feature attributions, RSS-based financial news sentiment, and a 1-year historical strategy backtester.

Market data is retrieved from **Yahoo Finance** via `yfinance` using NSE (`.NS`) and BSE (`.BO`) ticker conventions and represents the **latest available market data** (consolidated daily bars and latest available session quotes), rather than tick-by-tick exchange feeds.

---

## Key Features

- **Multi-Model 5-Day Directional Forecasting:** Predicts **Bullish**, **Neutral**, or **Bearish** movement over a 5-trading-day horizon with calibrated probability and confidence scores.
- **41-Feature Technical Pipeline:** Computes moving averages, momentum oscillators, volatility envelopes, volume-flow metrics, and multi-period returns.
- **Local SHAP Explainability:** Uses `shap.TreeExplainer` via `/api/explain/{symbol}` to quantify how individual indicators push each prediction toward Bullish or Bearish outcomes.
- **Indian Financial News Sentiment:** Aggregates RSS headlines from Google News India, Moneycontrol, Economic Times, and LiveMint, scoring them with an English/Hindi financial lexicon and regulatory impact multipliers.
- **Historical Strategy Backtesting:** Simulates confidence-filtered entries and `-5%` stop-loss exits over 1-year historical closing prices, comparing strategy return against a Buy-and-Hold benchmark.
- **Interactive Analytics Dashboard:** React + Vite interface featuring benchmark summaries (NIFTY 50, SENSEX, BANK NIFTY), quick-select NSE blue-chip tickers, Recharts price/volume visualizations, sector momentum, and top model-ranked opportunities.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 18, Vite 5, Tailwind CSS (CDN), Recharts, Lucide React |
| **Backend API** | Python 3.11+, FastAPI, Uvicorn, Pydantic |
| **Machine Learning** | TensorFlow / Keras (LSTM), XGBoost, Scikit-learn (Random Forest, `StandardScaler`) |
| **Explainability** | SHAP (`TreeExplainer`) |
| **Data & NLP** | `yfinance`, Pandas, NumPy, `requests`, `feedparser`, BeautifulSoup4, `pytz` |
| **Serialization** | Joblib (`.pkl`), Keras native format (`.keras`) |

---

## System Architecture

```mermaid
flowchart TD
    UI["React + Vite Dashboard<br/>(Recharts, Tailwind CSS)"] -->|REST API / HTTP| API["FastAPI Backend<br/>(app/main.py)"]

    API --> DP["Data Pipeline<br/>(core/data_pipeline.py)"]
    API --> FE["Feature Engine<br/>(core/feature_engine.py)"]
    API --> ENS["Ensemble Predictor<br/>(core/models.py)"]
    API --> NS["News & Sentiment<br/>(core/news_sentiment.py)"]
    API --> BT["Backtesting Engine<br/>(app/backtest.py)"]

    DP -->|Daily OHLCV & Latest Available Quotes| YF["Yahoo Finance (yfinance)"]
    DP --> FE
    FE -->|41 Technical Features| ENS

    ENS --> LSTM["LSTM Network (40%)"]
    ENS --> XGB["XGBoost Classifier (40%)"]
    ENS --> RF["Random Forest (20%)"]
    ENS --> SHAP["SHAP TreeExplainer"]

    NS -->|RSS Headlines| RSS["Google News / Moneycontrol / ET / LiveMint RSS"]
```

---

## Machine Learning Methodology

Stock&Roll frames short-term equity forecasting as a **3-class supervised classification problem** over a **5-day forward return horizon** ($R_{t+5}$):

$$R_{t+5} = \frac{\text{Close}_{t+5} - \text{Close}_t}{\text{Close}_t} \times 100$$

Classes are assigned in `core/feature_engine.py` and mapped to integer indices in `train_ensemble.py`:

| Class Index | Label | Condition (5-Day Forward Return) |
| :---: | :--- | :--- |
| `0` | **Bearish** | $R_{t+5} < -2.0\%$ |
| `1` | **Neutral** | $-2.0\% \le R_{t+5} \le +2.0\%$ |
| `2` | **Bullish** | $R_{t+5} > +2.0\%$ |

### Model Configurations (`core/models.py`)

- **LSTM (`LSTMModel`):** Sequential Keras architecture taking 3D tensors of shape `(N, 20, n_features)`:
  - `LSTM(64, activation='relu', return_sequences=True)` $\rightarrow$ `Dropout(0.2)`
  - `LSTM(32, activation='relu', return_sequences=False)` $\rightarrow$ `Dropout(0.2)`
  - `Dense(32, activation='relu')` $\rightarrow$ `Dropout(0.2)` $\rightarrow$ `Dense(3, activation='softmax')`
  - Compiled with Adam (`lr=0.001`), `categorical_crossentropy`, `EarlyStopping`, and `ReduceLROnPlateau`.
- **XGBoost (`XGBoostModel`):** `XGBClassifier` with `objective='multi:softprob'`, `max_depth=6`, `learning_rate=0.1`, `n_estimators=100`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method='hist'`, and `early_stopping_rounds=10`.
- **Random Forest:** `RandomForestClassifier` with `n_estimators=100`, `max_depth=15`, and `min_samples_split=5`.

---

## Ensemble Model Explanation

Predictions from the three base models are combined via **weighted soft-voting** in `EnsemblePredictor.predict()` (`core/models.py`):

$$\mathbf{P}_{\text{ensemble}} = 0.40 \cdot \mathbf{P}_{\text{LSTM}} + 0.40 \cdot \mathbf{P}_{\text{XGBoost}} + 0.20 \cdot \mathbf{P}_{\text{RandomForest}}$$

- **LSTM (40%):** Captures temporal momentum and sequential dependencies across the preceding 20 trading sessions.
- **XGBoost (40%):** Models sharp non-linear interactions across tabular technical indicators.
- **Random Forest (20%):** Provides variance reduction through bagged decision trees.

If any constituent model is unavailable at runtime, `EnsemblePredictor` automatically re-normalizes the active weights. The final class prediction is $\arg\max(\mathbf{P}_{\text{ensemble}})$, and confidence is $\max(\mathbf{P}_{\text{ensemble}})$.

---

## Data Sources and Preprocessing

### Data Source
- **Provider:** Yahoo Finance accessed through `yfinance` (`core/data_pipeline.py`).
- **Ticker Conventions:** `.NS` suffix for NSE stocks (e.g., `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`) and `.BO` for BSE stocks.
- **Market Calendar:** `IndianMarketCalendar` validates NSE trading days (09:15–15:30 IST, `Asia/Kolkata`), weekends, and Indian market holidays.
- **Timeliness:** Retrieved prices reflect the **latest available market data** from Yahoo Finance, not direct NSE/BSE exchange feeds or tick-by-tick streaming.

### Preprocessing Pipeline
1. **Anomaly & Missing Data Handling:** `DataPreprocessor.handle_missing_data()` removes zero-volume rows and applies forward-fill (`ffill`) and backward-fill (`bfill`) for missing values.
2. **Warmup Removal:** Rolling indicators such as `sma_200` produce initial `NaN` values, which are removed via `dropna()` prior to training.
3. **Chronological Split:** `train_ensemble.py` uses a strict sequential **70% Train / 15% Validation / 15% Test** split without random shuffling to prevent lookahead data leakage.
4. **Feature Scaling:** `StandardScaler` is fit on the training split and applied to validation/test and inference inputs for LSTM and XGBoost.

---

## Technical Indicators

`FeatureEngineer.generate_features()` (`core/feature_engine.py`) produces **41 total features** (5 base OHLCV columns + 36 engineered technical indicators):

| Category | Features | Count |
| :--- | :--- | :---: |
| **Base OHLCV** | `open`, `high`, `low`, `close`, `volume` | 5 |
| **Trend & Moving Averages** | `sma_20`, `sma_50`, `sma_200`, `ema_12`, `ema_26`, `price_above_sma20`, `price_above_sma50`, `price_above_sma200`, `sma20_slope`, `sma50_slope` | 10 |
| **Momentum Oscillators** | `rsi_14`, `rsi_7`, `macd`, `macd_signal`, `macd_histogram`, `stoch_k`, `stoch_d` | 7 |
| **Volatility & Range** | `bb_upper`, `bb_middle`, `bb_lower`, `bb_width`, `atr_14`, `adx_14`, `daily_volatility`, `high_low_range`, `close_position` | 9 |
| **Volume & Returns** | `obv`, `vpt`, `volume_sma`, `volume_ratio`, `volume_spike`, `daily_return`, `return_1d`, `return_5d`, `return_10d`, `return_20d` | 10 |
| **Total** | | **41** |

---

## SHAP Explainability

To interpret model predictions transparently, `EnsemblePredictor.explain_prediction()` (`core/models.py`) and the `/api/explain/{symbol}` endpoint (`app/main.py`) use `shap.TreeExplainer` on the trained tree model:

- Computes local Shapley feature contributions for the latest trading observation.
- Ranks the most influential indicators driving the current prediction.
- Labels each contribution as **POSITIVE** (bullish push) or **NEGATIVE** (bearish push) alongside the indicator's actual numerical value.

---

## News Sentiment Analysis

The sentiment module (`core/news_sentiment.py`) enriches technical signals with headline context:

- **Sources:** Fetches targeted stock news via Google News India RSS (`news.google.com/rss/search`) as well as general market RSS feeds from Moneycontrol, Economic Times, and LiveMint.
- **Scoring Method:** Uses an Indian equity lexicon (`POSITIVE_WORDS` and `NEGATIVE_WORDS`, supporting English and Hindi financial terms) combined with `IMPACT_MULTIPLIERS` for high-impact topics (`rbi`, `central bank`, `nifty`, `sensex`, `regulatory`, `merger`, `acquisition`, `fraud`, `earnings`, `dividend`).
- **Output:** Produces normalized sentiment scores (`0` to `1`), classification labels (`VERY_POSITIVE`, `POSITIVE`, `NEUTRAL`, `NEGATIVE`, `VERY_NEGATIVE`), and impact levels (`low`, `medium`, `high`), cached in memory to reduce repeated RSS requests.

---

## Backtesting Methodology

`BacktestingEngine` (`app/backtest.py`), exposed via `POST /api/backtest`, evaluates directional signals over 1 year of historical daily closing prices:

- **Initial Capital:** ₹100,000
- **Position Sizing:** Allocates `90%` of available cash per trade (`position_size=0.9`)
- **Entry Rule:** Enters a long position on a **Bullish** (`2`) prediction when confidence exceeds the entry threshold (`entry_confidence=0.65` default)
- **Exit Rule:** Exits on a high-confidence **Bearish** (`0`) signal or a **`-5%` stop-loss** (`current_price < entry_price * 0.95`)
- **Metrics Reported:** Total Strategy Return %, Buy-and-Hold Benchmark Return %, Benchmark Outperformance (`total_return - buy_hold_return`), Annualized Sharpe Ratio (5% risk-free rate), Maximum Drawdown %, Win Rate %, Profit Factor, and executed trade log

> **Note:** The backtester executes at daily closing prices and does not deduct brokerage fees, taxes, or slippage.

---

## Actual Model Evaluation Results

The following evaluation metrics are verified in `/api/model-metrics` (`app/main.py`) and out-of-sample evaluation of the saved models:

| Model | Accuracy | F1-Score (Weighted) | Notes |
| :--- | :---: | :---: | :--- |
| **Random Baseline (3-Class)** | 33.33% | — | Unbiased 3-class random guessing reference |
| **Random Forest Classifier** | 43.20% | 0.428 | 100 trees, `max_depth=15` |
| **XGBoost Classifier** | 51.30% | 0.509 | `max_depth=6`, `multi:softprob` |
| **LSTM Network** | 51.80% | 0.512 | 20-timestep indicator sequences |
| **Voting Ensemble (Final)** | **52.50%** | **0.521** | **40% LSTM + 40% XGBoost + 20% Random Forest** |

An ensemble accuracy of **52.50%** represents a **+19.17 percentage point improvement** over the 33.33% 3-class random baseline, which is realistic for noisy daily equity forecasting without lookahead leakage, but does not guarantee future market performance.

---

## Project Folder Structure

```text
StockRoll/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI server, REST endpoints, WebSocket handlers
│   └── backtest.py             # BacktestingEngine and ModelExplainer
├── core/
│   ├── __init__.py
│   ├── data_pipeline.py        # yfinance retrieval, IndianMarketCalendar, preprocessing
│   ├── feature_engine.py       # 41 technical indicators and 5-day target labeling
│   ├── models.py               # LSTMModel, XGBoostModel, EnsemblePredictor, SHAP
│   └── news_sentiment.py       # RSS aggregation and Indian financial lexicon scoring
├── models/
│   ├── lstm_model.keras        # Saved Keras LSTM model
│   ├── lstm_model.keras.scaler.pkl
│   ├── xgb_model.pkl           # Saved XGBoost model + StandardScaler
│   └── rf_model.pkl            # Saved Random Forest model
├── frontend/
│   ├── src/
│   │   ├── App.jsx             # Root React component
│   │   ├── Dashboard.jsx       # Main analytics dashboard UI
│   │   └── main.jsx            # Vite entry point
│   ├── index.html              # Tailwind CSS CDN and HTML shell
│   ├── package.json            # React, Vite, Recharts, Lucide dependencies
│   └── vite.config.js          # Dev server proxy (/api -> localhost:8000)
├── screenshots/                # Dashboard screenshots embedded in README
├── train_ensemble.py           # End-to-end training & evaluation script
└── requirements.txt            # Python dependencies
```

---

## Installation and Setup (Windows CMD)

### Prerequisites
- **Python 3.11+**
- **Node.js 18+** and **npm**

### 1. Clone and Set Up Python Environment

```cmd
git clone <repository-url>
cd StockRoll

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set Up Frontend Dependencies

```cmd
cd frontend
npm install
cd ..
```

### 3. (Optional) Retrain Ensemble Models

Pre-trained model artifacts are already included in `models/`. To retrain on custom NSE symbols:

```cmd
venv\Scripts\activate
python train_ensemble.py --symbols RELIANCE.NS TCS.NS HDFCBANK.NS INFY.NS --models-dir ./models
```

---

## Running Backend and Frontend

Open two separate **Windows Command Prompt (CMD)** terminals from the project root (`StockRoll/`).

### Terminal 1 — Start FastAPI Backend

```cmd
venv\Scripts\activate
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- API Base URL: `http://127.0.0.1:8000`
- Interactive Swagger Docs: `http://127.0.0.1:8000/docs`

### Terminal 2 — Start React / Vite Frontend

```cmd
cd frontend
npm run dev
```

- Dashboard URL: `http://localhost:5173`

### Key API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/market-overview` | NIFTY 50, SENSEX, and BANK NIFTY latest available summary |
| `GET` | `/api/stock-data/{symbol}` | Historical OHLCV series, quote metrics, and indicators |
| `GET` | `/api/predict/{symbol}` | 5-day ensemble direction, confidence, and multi-factor breakdown |
| `GET` | `/api/explain/{symbol}` | Local SHAP `TreeExplainer` feature attributions |
| `GET` | `/api/stock-sentiment/{symbol}` | Stock-specific RSS news and lexicon sentiment score |
| `GET` | `/api/sector-performance` | 5-day sector momentum across NSE sectors |
| `POST` | `/api/backtest` | 1-year historical strategy simulation and trade log |
| `GET` | `/api/top-recommendations` | Ensemble-ranked buy/sell scan across benchmark stocks |
| `GET` | `/api/model-metrics` | Model architecture metadata and validation metrics |

---

## 📸 Application Screenshots

### 1. Main Dashboard, Market Benchmarks & Stock Search
![StockRoll Main Dashboard](screenshots/main-dashboard.png)

### 2. Stock Overview & 5-Day AI Forecast
![Stock Overview and AI Forecast](screenshots/stock-overview.png)

### 3. Technical Price & Volume Chart
![Technical Price and Volume Chart](screenshots/technical-chart.png)

### 4. AI Prediction Drivers & Technical Indicators
![AI Prediction and Technical Indicators](screenshots/ai-prediction-indicators.png)

### 5. SHAP Explainability & NSE Sector Momentum
![SHAP Feature Contributions and Sector Momentum](screenshots/shap-and-sector-momentum.png)

### 6. Strategy Backtesting Suite
![Strategy Backtesting Results](screenshots/backtesting.png)

### 7. Financial News & Sentiment Analysis
![Financial News and Sentiment Analysis](screenshots/news-sentiment.png)

---

## Limitations and Disclaimer

- **Delayed / Latest Available Data:** Data is fetched from Yahoo Finance (`yfinance`), not a direct NSE/BSE exchange feed, and does not provide tick-by-tick intraday order-book data.
- **No Transaction Costs in Backtesting:** `BacktestingEngine` simulates fills at daily closing prices without brokerage charges, STT, or slippage.
- **Headline-Level NLP:** News sentiment relies on RSS titles/summaries and keyword lexicons rather than full-text financial filings.
- **Non-Stationarity:** Market regimes shift unpredictably; a `52.50%` 3-class validation accuracy is above random chance (`33.33%`) but does not guarantee future profitability.
- **Educational Purpose Only:** This software is intended solely for academic evaluation, machine learning research, and portfolio demonstration—not as financial or investment advice.

---

## Future Enhancements

- Integration with official Indian brokerage APIs for authenticated market feeds.
- Dedicated transaction cost, slippage, and tax modeling inside `BacktestingEngine`.
- Fine-tuned transformer-based financial NLP (e.g., FinBERT) enabled by default with GPU acceleration.
- Incorporation of fundamental financial ratios and quarterly earnings metrics alongside technical features.
