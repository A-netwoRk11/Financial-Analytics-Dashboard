# Financial Analytics Dashboard

A Flask-based finance dashboard for stock analysis, Monte Carlo simulation, Value at Risk, volatility, and correlation insights.

##https://financial-analytics-dashboard-2lng.onrender.com/

## Features

- Stock data for AAPL, MSFT, TSLA, and AMZN
- KPI dashboard with charts
- Monte Carlo portfolio simulation
- VaR and volatility analysis
- Correlation heatmap
- Dynamic portfolio weights and time horizon inputs

## Run Locally

```bash
pip install -r requirements.txt
python app/app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Deploy On Render

Build command:

```text
pip install -r requirements.txt
```

Start command:

```text
gunicorn app.app:app --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 120
```

## Pages

- `/` Dashboard
- `/simulation` Monte Carlo analysis
- `/risk` VaR and volatility
- `/correlation` Asset correlation heatmap
