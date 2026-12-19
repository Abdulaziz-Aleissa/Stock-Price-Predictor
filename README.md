# Stock Price Predictor

Flask web application for stock price prediction and analysis. It downloads market data with yfinance, engineers features from price history, and trains a scikit-learn Gradient Boosting model to predict the next closing price.

## Features

- Stock search, price history, and prediction views (`app/run.py`, `app/templates/`)
- Gradient Boosting model training and prediction (`app/utils/predictor.py`)
- Saved model artifacts in `models/`
- Portfolio, watchlist, alerts, and paper-trading pages
- Additional analysis modules for risk (VaR), options pricing, time series, sentiment, and news
- Static assets in `app/static/` and utility modules in `app/utils/`

## Setup

```bash
pip install -r requirements.txt
python app/run.py
```

Then open the local address printed by Flask in your browser.

## Project structure

- `app/run.py` — Flask entry point and routes
- `app/utils/` — data fetching, features, prediction, portfolio, and analysis utilities
- `app/templates/` — HTML templates
- `app/static/` — CSS and JavaScript assets
- `models/` — saved model files
