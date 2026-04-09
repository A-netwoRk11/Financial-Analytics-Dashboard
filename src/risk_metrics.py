import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "stock_data.csv"
HEATMAP_PATH = Path(__file__).resolve().parents[1] / "data" / "correlation_heatmap.png"


def load_close_prices(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load CSV and return a wide DataFrame: index=Date, columns=Tickers."""
    df = pd.read_csv(path, parse_dates=["Date"])
    return df.pivot(index="Date", columns="Ticker", values="Close").sort_index()


def daily_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns: ln(P_t / P_{t-1})."""
    return np.log(prices / prices.shift(1)).dropna()


def rolling_volatility(log_returns: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """Annualised rolling standard deviation of log returns."""
    return log_returns.rolling(window).std() * np.sqrt(252)


def portfolio_returns(log_returns: pd.DataFrame) -> pd.Series:
    """Equal-weight portfolio daily log returns."""
    weights = np.ones(len(log_returns.columns)) / len(log_returns.columns)
    port = log_returns.dot(weights)
    port.name = "Portfolio"
    return port


def correlation_matrix(log_returns: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise correlation matrix between assets."""
    return log_returns.corr()


def plot_correlation_heatmap(
    corr: pd.DataFrame,
    save_path: Path = HEATMAP_PATH,
) -> None:
    """Render and save a seaborn heatmap showing asset co-movement."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        cmap="RdYlBu_r",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        square=True,
        fmt=".2f",
    )
    plt.title("Asset Correlation Matrix (Log Returns)")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def compute_all(path: Path = DATA_PATH) -> dict:
    prices = load_close_prices(path)
    log_ret = daily_log_returns(prices)
    roll_vol = rolling_volatility(log_ret)
    port_ret = portfolio_returns(log_ret)
    corr = correlation_matrix(log_ret)
    return {
        "prices": prices,
        "log_returns": log_ret,
        "rolling_volatility": roll_vol,
        "portfolio_returns": port_ret,
        "correlation_matrix": corr,
    }


if __name__ == "__main__":
    metrics = compute_all()

    print("\n=== Daily Log Returns (last 5 rows) ===")
    print(metrics["log_returns"].tail())

    print("\n=== Rolling 30-day Volatility — annualised (last 5 rows) ===")
    print(metrics["rolling_volatility"].tail())

    print("\n=== Equal-Weight Portfolio Returns (last 5 rows) ===")
    print(metrics["portfolio_returns"].tail())

    print("\n=== Summary Statistics (log returns) ===")
    print(metrics["log_returns"].describe().loc[["mean", "std", "min", "max"]])

    print("\n=== Correlation Matrix (assets move together) ===")
    print(metrics["correlation_matrix"])

    plot_correlation_heatmap(metrics["correlation_matrix"])
    print(f"\nSaved heatmap to {HEATMAP_PATH}")
