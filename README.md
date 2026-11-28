# 🇮🇳 Indian Stock Prediction Platform

**Production-ready AI system for real-time stock prediction and decision support for NSE/BSE stocks.**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange) ![React](https://img.shields.io/badge/React-18-blue) ![License](https://img.shields.io/badge/License-MIT-green)

---

## 🎯 Overview

This platform combines **machine learning**, **sentiment analysis**, and **technical analysis** to predict stock movements for Indian markets (NSE/BSE). It provides:

✅ **Real-time AI predictions** with confidence scores  
✅ **Technical analysis** with 30+ indicators  
✅ **Sentiment analysis** from Indian financial news  
✅ **Backtesting engine** for strategy validation  
✅ **Interactive dashboard** with live charts  
✅ **Explainable predictions** via SHAP  
✅ **Sector rotation analysis**  
✅ **WebSocket real-time updates**

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   React Dashboard                        │
│  (Charts, Predictions, News, Sector Analysis)            │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP + WebSocket
┌────────────────────▼────────────────────────────────────┐
│                   FastAPI Backend                        │
│  (REST APIs, WebSocket Server, Model Orchestration)      │
└────────────────────┬────────────────────────────────────┘
      ┌─────────────┬──────────────┬─────────────┐
      │             │              │             │
┌─────▼──┐  ┌──────▼────┐  ┌──────▼────┐  ┌────▼─────┐
│ LSTM   │  │ XGBoost   │  │  Random   │  │  News &  │
│ Model  │  │  Model    │  │  Forest   │  │ Sentiment│
│        │  │           │  │  Model    │  │ Engine   │
└────────┘  └───────────┘  └───────────┘  └──────────┘
      │             │              │             │
      └─────────────┬──────────────┬─────────────┘
                    │
        ┌───────────┴───────────┐
        │                       │
    ┌───▼────┐          ┌───────▼───┐
    │ Feature│          │   Data    │
    │Engineer│          │ Pipeline  │
    └────────┘          └───────────┘
        │                       │
        └───────────┬───────────┘
                    │
        ┌───────────┴──────────────┐
        │                          │
    ┌───▼──────┐    ┌────────┬─────▼─────┐
    │  yfinance│    │  News  │ PostgreSQL│
    │  NSE API │    │  RSS   │ / Redis   │
    └──────────┘    └────────┴───────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Node.js 16+
- 4GB RAM

### Installation (5 minutes)

```bash
# Clone repository
git clone <repo-url>
cd stock-predictor

# Backend setup
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Start backend
uvicorn app.main:app --reload

# Frontend setup (new terminal)
cd frontend
npm install
npm run dev
```

Open dashboard: `http://localhost:5173`  
API docs: `http://localhost:8000/docs`

---

## 💡 Key Features

### 1. Real-Time Predictions
```python
# Get AI prediction for any stock
GET /api/predict/RELIANCE.NS

Response:
{
  "direction": "BULLISH",
  "confidence": 0.72,
  "expected_movement": 2.5,
  "short_term_signal": "BUY"
}
```

### 2. Technical Analysis
- 30+ indicators: RSI, MACD, Bollinger Bands, ATR, ADX, Stochastic
- Volume analysis with spike detection
- Support/Resistance levels
- Moving average crossovers

### 3. Sentiment Analysis
- Scrapes: Moneycontrol, Economic Times, LiveMint
- Multi-language support (English + Hindi)
- Impact scoring (high/medium/low)
- News summarization

### 4. ML Models (Ensemble)
- **LSTM**: Sequence-to-sequence for temporal patterns
- **XGBoost**: Fast tabular feature prediction
- **Random Forest**: Non-linear feature importance
- **Voting Ensemble**: Combines all 3 for robust predictions

### 5. Backtesting
- Walk-forward analysis
- Sharpe ratio, max drawdown, win rate
- Strategy comparison
- Risk-adjusted returns

### 6. Explainability
- SHAP feature importance
- Individual prediction explanations
- Contribution breakdown (trend, sentiment, volume)

---

## 📊 Supported Stocks

**NIFTY 50** (default):
```
Reliance, TCS, HDFC Bank, Infosys, ICICI Bank,
Hindustan Unilever, ITC, L&T, SBI, Bharti Airtel,
Maruti Suzuki, Bajaj Auto, Nestlé, Power Grid,
HCL Tech, Wipro, Tata Motors, M&M, Sunpharma,
Asian Paints, Titan, JSW Steel, Coal India,
Shriram Finance, Adani Ports, Adani Green, Adani Enterprises,
Apollo Hospitals, Axis Bank, Bajaj Finance, BANK NIFTY...
```

Add any NSE/BSE stock:
```python
pipeline.fetch_historical_data('YOURSTOCK.NS')
```

---

## 🎓 Training Models

### Option 1: Train Your Own (30 minutes)

```bash
cd backend
python ml/train_ensemble.py \
  --symbols RELIANCE.NS TCS.NS INFY.NS \
  --start-date 2022-01-01 \
  --end-date 2024-01-01
```

Models trained on:
- 2 years of historical data
- 30 technical indicators
- News sentiment integration
- 70/15/15 train/val/test split

### Option 2: Use Pre-trained Models

Pre-trained models (if available):
```bash
# Download from releases
./download_models.sh
```

---

## 📈 Expected Performance

On NIFTY 50 stocks (historical data):

| Metric | Value |
|--------|-------|
| Accuracy | 55-65% |
| Precision | 0.58-0.68 |
| Recall | 0.55-0.65 |
| F1-Score | 0.56-0.66 |
| Sharpe Ratio (backtest) | 0.8-1.5 |

*Note: Past performance ≠ Future results. Use for research only.*

---

## 📚 Project Structure

```
stock-predictor/
├── backend/
│   ├── core/
│   │   ├── data_pipeline.py       # Data fetching & preprocessing
│   │   ├── feature_engine.py      # 30+ technical indicators
│   │   ├── news_sentiment.py      # NLP & sentiment analysis
│   │   ├── models.py              # LSTM, XGBoost, Ensemble
│   │   ├── backtest.py            # Backtesting & SHAP
│   │   └── explainer.py           # Model explanations
│   ├── app/
│   │   ├── main.py                # FastAPI app
│   │   ├── schemas.py             # Pydantic models
│   │   └── routes.py              # API endpoints
│   ├── ml/
│   │   └── train_ensemble.py      # Training script
│   ├── requirements.txt
│   └── docker-compose.yml
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   └── App.jsx
│   └── package.json
├── README.md
├── SETUP.md
├── API_DOCS.md
└── PROJECT_STRUCTURE.md
```

---

## 🔌 API Examples

### Get Stock Prediction

```bash
curl "http://localhost:8000/api/predict/RELIANCE.NS"
```

### Get Stock Sentiment

```bash
curl "http://localhost:8000/api/stock-sentiment/TCS.NS?days=7"
```

### Real-Time WebSocket

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/stock/INFY.NS');
ws.onmessage = (event) => {
  const { price, change } = JSON.parse(event.data);
  console.log(`Price: ₹${price}, Change: ${change}%`);
};
```

Full API docs: See `API_DOCS.md` or visit `http://localhost:8000/docs`

---

## 📊 Dashboard Features

- **Stock Overview**: Price, change, volume, technical indicators
- **AI Prediction**: Direction (Bullish/Bearish/Neutral), confidence, expected movement
- **Technical Charts**: Candlestick charts with overlays (SMA, BB, MACD)
- **News Feed**: Latest market news with sentiment
- **Sector Heatmap**: Sector-wise performance and signals
- **Real-time Updates**: WebSocket-powered live data
- **Backtesting**: Historical strategy performance

---

## ⚙️ Configuration

### Environment Variables (`.env`)

```env
# API Keys (optional)
OPENAI_API_KEY=your_key
NEWSAPI_KEY=your_key

# Database
DATABASE_URL=postgresql://user:pass@localhost:5432/stock_predictor
REDIS_URL=redis://localhost:6379/0

# Settings
ENV=development
LOG_LEVEL=INFO
```

### Model Parameters

Edit in `backend/core/models.py`:
```python
LSTM:
  - sequence_length: 20
  - lstm_units: 64
  - dropout: 0.2

XGBoost:
  - max_depth: 6
  - learning_rate: 0.1
  - n_estimators: 100
```

---

## 🧪 Testing

```bash
# Backend tests
pytest backend/tests/ -v

# Frontend tests
npm test

# API testing (Postman/Insomnia)
# Import: API_DOCS.md or http://localhost:8000/openapi.json
```

---

## 🚀 Deployment

### Docker

```bash
docker-compose up -d
```

### Cloud (AWS/GCP/Azure)

See `SETUP.md` for:
- ECS deployment
- Lambda functions
- Cloud SQL setup
- Auto-scaling configuration

---

## 📖 Documentation

| Document | Purpose |
|----------|---------|
| [SETUP.md](SETUP.md) | Detailed setup instructions |
| [API_DOCS.md](API_DOCS.md) | Complete API reference |
| [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) | Architecture & design |
| `notebooks/` | Jupyter notebooks for exploration |

---

## ⚠️ Disclaimers

- **Not Financial Advice**: This tool is for research and educational purposes only
- **Past Performance**: Historical backtests don't guarantee future results
- **Market Risk**: All investments carry risk; use proper risk management
- **Testing**: Always backtest strategies on historical data before live trading
- **Data Quality**: Predictions depend on data quality; verify sources

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:

- [ ] Intraday prediction model
- [ ] FII/DII flow integration
- [ ] Sector rotation strategies
- [ ] Mobile app (React Native)
- [ ] Paper trading integration
- [ ] Custom alerts & notifications
- [ ] Portfolio optimization
- [ ] Options chain analysis

---

## 📝 License

MIT License - See LICENSE file for details

---

## 🙋 Support

### Getting Help

1. **Check Documentation**: SETUP.md, API_DOCS.md
2. **Review Logs**: `tail -f logs/app.log`
3. **Test API**: Visit `http://localhost:8000/docs`
4. **Run Tests**: `pytest backend/tests/ -v`

### Common Issues

| Issue | Solution |
|-------|----------|
| Data fetch fails | Check internet, verify yfinance working |
| Slow predictions | Use CPU instead of GPU, reduce sequence length |
| WebSocket timeout | Increase timeout, check firewall |
| Memory issues | Reduce batch size, use model quantization |

---

## 🗺️ Roadmap

**Version 2.0** (Planned):
- [ ] Multi-timeframe analysis (intraday, weekly, monthly)
- [ ] Advanced sector rotation
- [ ] FII/DII signals
- [ ] AI chatbot ("Should I buy this?")
- [ ] Mobile app
- [ ] Paper trading
- [ ] Email/SMS alerts

**Version 3.0**:
- [ ] Options chain analysis
- [ ] Portfolio optimization
- [ ] Risk management rules
- [ ] Integration with brokers (Zerodha, Angel, etc.)
- [ ] Social sentiment (Twitter, Reddit)

---

## 📞 Contact

- **Issues**: GitHub Issues
- **Discussions**: GitHub Discussions
- **Email**: support@stockpredictor.in

---

## 🙏 Acknowledgments

- yfinance for financial data
- NSE/BSE for market data
- HuggingFace for NLP models
- FastAPI for the excellent framework
- React community for tools

---

**Made with ❤️ for Indian stock market traders and investors**

⭐ If you find this useful, please star the repository!

---

**Latest Update**: January 2024  
**Version**: 1.0.0  
**Status**: Production Ready
