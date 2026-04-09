import yfinance as yf
import pandas as pd
from pathlib import Path
from datetime import date, timedelta

TICKERS = ["AAPL", "MSFT", "TSLA", "AMZN"]
END_DATE = date.today()
START_DATE = END_DATE - timedelta(days=2 * 365)

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "stock_data.csv"


def fetch_stock_data(tickers: list[str], start: date, end: date) -> pd.DataFrame:
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    close = raw["Close"].reset_index()
    long = close.melt(id_vars="Date", var_name="Ticker", value_name="Close")
    long["Date"] = long["Date"].dt.date
    long = long.dropna(subset=["Close"]).sort_values(["Ticker", "Date"]).reset_index(drop=True)
    return long


if __name__ == "__main__":
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = fetch_stock_data(TICKERS, START_DATE, END_DATE)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_PATH}")
    print(df.groupby("Ticker").size().rename("rows"))
