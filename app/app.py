from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from flask import Flask, render_template, request

matplotlib.use("Agg")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "stock_data.csv"
STATIC_GEN_DIR = Path(__file__).resolve().parent / "static" / "generated"

INITIAL_VALUE = 10_000.0
FORECAST_DAYS = 30
N_SIMULATIONS = 10_000
RANDOM_SEED = 42

app = Flask(__name__, template_folder="templates", static_folder="static")


def load_prices() -> pd.DataFrame:
	df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
	prices = df.pivot(index="Date", columns="Ticker", values="Close").sort_index()
	return prices


def compute_returns(prices: pd.DataFrame, weights: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.Series]:
	log_returns = np.log(prices / prices.shift(1)).dropna()
	if weights is None:
		weights = np.ones(len(log_returns.columns)) / len(log_returns.columns)
	portfolio_returns = log_returns.dot(weights)
	portfolio_returns.name = "Portfolio"
	return log_returns, portfolio_returns


def simulate_portfolio(portfolio_returns: pd.Series, n_days: int = FORECAST_DAYS) -> np.ndarray:
	mu = portfolio_returns.mean()
	sigma = portfolio_returns.std()
	rng = np.random.default_rng(RANDOM_SEED)
	shocks = rng.standard_normal((n_days, N_SIMULATIONS))
	daily_factors = np.exp(mu + sigma * shocks)

	paths = np.empty((n_days + 1, N_SIMULATIONS))
	paths[0] = INITIAL_VALUE
	for day in range(1, n_days + 1):
		paths[day] = paths[day - 1] * daily_factors[day - 1]
	return paths


def _save_figure(file_name: str) -> str:
	STATIC_GEN_DIR.mkdir(parents=True, exist_ok=True)
	file_path = STATIC_GEN_DIR / file_name
	plt.tight_layout()
	plt.savefig(file_path, dpi=140, bbox_inches="tight")
	plt.close()
	return f"generated/{file_name}"


def build_dashboard_chart(prices: pd.DataFrame, portfolio_returns: pd.Series) -> str:
	norm_prices = prices / prices.iloc[0] * 100
	cumulative_portfolio = INITIAL_VALUE * np.exp(portfolio_returns.cumsum())

	fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
	for ticker in norm_prices.columns:
		axes[0].plot(norm_prices.index, norm_prices[ticker], linewidth=1.6, label=ticker)
	axes[0].set_title("Normalized Asset Performance (Base = 100)")
	axes[0].set_ylabel("Index")
	axes[0].grid(alpha=0.25)
	axes[0].legend(loc="upper left", ncol=4)

	axes[1].plot(cumulative_portfolio.index, cumulative_portfolio.values, color="#0B6E4F", linewidth=2)
	axes[1].fill_between(
		cumulative_portfolio.index,
		cumulative_portfolio.values,
		INITIAL_VALUE,
		color="#0B6E4F",
		alpha=0.18,
	)
	axes[1].set_title("Equal-Weight Portfolio Growth")
	axes[1].set_ylabel("Portfolio Value ($)")
	axes[1].set_xlabel("Date")
	axes[1].grid(alpha=0.25)

	return _save_figure("dashboard_overview.png")


def build_simulation_chart(paths: np.ndarray, n_days: int) -> str:
	days = np.arange(paths.shape[0])
	p5 = np.percentile(paths, 5, axis=1)
	p50 = np.percentile(paths, 50, axis=1)
	p95 = np.percentile(paths, 95, axis=1)

	fig, ax = plt.subplots(figsize=(11, 6))
	rng = np.random.default_rng(7)
	sample_idx = rng.choice(paths.shape[1], size=250, replace=False)
	for idx in sample_idx:
		ax.plot(days, paths[:, idx], color="#2A6F97", alpha=0.06, linewidth=0.8)

	ax.fill_between(days, p5, p95, color="#2A6F97", alpha=0.18, label="5th-95th percentile")
	ax.plot(days, p50, color="#0B6E4F", linewidth=2.2, label="Median path")
	ax.axhline(INITIAL_VALUE, linestyle="--", color="#8D99AE", linewidth=1.3, label="Initial value")
	ax.set_title(f"Monte Carlo Forecast: Portfolio Value Paths ({n_days} Days)")
	ax.set_xlabel("Day")
	ax.set_ylabel("Portfolio Value ($)")
	ax.grid(alpha=0.25)
	ax.legend(loc="upper left")

	return _save_figure("simulation_paths.png")


def build_risk_chart(portfolio_returns: pd.Series, rolling_vol: pd.Series) -> str:
	fig, axes = plt.subplots(1, 2, figsize=(12, 5))

	axes[0].plot(rolling_vol.index, rolling_vol.values, color="#B56576", linewidth=1.8)
	axes[0].set_title("30-Day Rolling Volatility (Annualized)")
	axes[0].set_xlabel("Date")
	axes[0].set_ylabel("Volatility")
	axes[0].grid(alpha=0.25)

	axes[1].hist(portfolio_returns.values, bins=50, color="#355070", edgecolor="white", alpha=0.9)
	axes[1].set_title("Daily Portfolio Log Return Distribution")
	axes[1].set_xlabel("Log Return")
	axes[1].set_ylabel("Frequency")
	axes[1].grid(alpha=0.2)

	return _save_figure("risk_profile.png")


def build_correlation_heatmap(log_returns: pd.DataFrame) -> tuple[str, pd.DataFrame]:
	corr = log_returns.corr()
	plt.figure(figsize=(8, 6))
	sns.heatmap(
		corr,
		annot=True,
		fmt=".2f",
		cmap="RdYlBu_r",
		vmin=-1,
		vmax=1,
		linewidths=0.6,
		square=True,
		cbar_kws={"label": "Correlation"},
	)
	plt.title("Asset Correlation Matrix (Log Returns)")
	chart_path = _save_figure("correlation_heatmap.png")
	return chart_path, corr


def common_analytics() -> dict:
	prices = load_prices()
	log_returns, portfolio_returns = compute_returns(prices)
	rolling_vol = portfolio_returns.rolling(30).std() * np.sqrt(252)
	latest_portfolio = float(INITIAL_VALUE * np.exp(portfolio_returns.cumsum()).iloc[-1])
	annual_return = float(portfolio_returns.mean() * 252)
	annual_vol = float(portfolio_returns.std() * np.sqrt(252))

	return {
		"prices": prices,
		"log_returns": log_returns,
		"portfolio_returns": portfolio_returns,
		"rolling_vol": rolling_vol.dropna(),
		"kpis": {
			"latest_portfolio": latest_portfolio,
			"annual_return": annual_return,
			"annual_vol": annual_vol,
			"assets": list(prices.columns),
		},
	}


def parse_simulation_inputs(asset_names: list[str]) -> tuple[np.ndarray, int, str | None]:
	default_weight = 100.0 / len(asset_names)
	raw_weights = []
	error = None

	for asset in asset_names:
		raw = request.values.get(f"w_{asset}", f"{default_weight:.2f}").strip()
		try:
			weight = float(raw)
		except ValueError:
			weight = default_weight
			error = "Some weights were invalid and reset to defaults."
		raw_weights.append(max(weight, 0.0))

	weights = np.array(raw_weights, dtype=float)
	if weights.sum() <= 0:
		weights = np.ones(len(asset_names), dtype=float)
		error = "Weights must sum to a positive value; defaults were applied."
	weights = weights / weights.sum()

	raw_horizon = request.values.get("horizon", str(FORECAST_DAYS)).strip()
	try:
		horizon = int(raw_horizon)
	except ValueError:
		horizon = FORECAST_DAYS
		error = "Time horizon must be an integer; default used."

	horizon = max(5, min(horizon, 365))
	return weights, horizon, error


@app.route("/")
def dashboard():
	analytics = common_analytics()
	chart = build_dashboard_chart(analytics["prices"], analytics["portfolio_returns"])
	return render_template("dashboard.html", kpis=analytics["kpis"], chart=chart)


@app.route("/simulation", methods=["GET", "POST"])
def simulation():
	prices = load_prices()
	asset_names = list(prices.columns)
	weights, horizon, error = parse_simulation_inputs(asset_names)
	log_returns, portfolio_returns = compute_returns(prices, weights)

	paths = simulate_portfolio(portfolio_returns, n_days=horizon)
	final = paths[-1]
	chart = build_simulation_chart(paths, n_days=horizon)

	summary = {
		"mean_final": float(final.mean()),
		"median_final": float(np.median(final)),
		"p5": float(np.percentile(final, 5)),
		"p95": float(np.percentile(final, 95)),
		"prob_gain": float((final > INITIAL_VALUE).mean()),
		"horizon": horizon,
		"weights": {
			asset: float(weight)
			for asset, weight in zip(asset_names, weights, strict=False)
		},
	}
	return render_template("simulation.html", chart=chart, summary=summary, error=error)


@app.route("/risk")
def risk():
	analytics = common_analytics()
	paths = simulate_portfolio(analytics["portfolio_returns"])
	final = paths[-1]
	p5_final = float(np.percentile(final, 5))
	var95 = INITIAL_VALUE - p5_final

	chart = build_risk_chart(analytics["portfolio_returns"], analytics["rolling_vol"])
	risk_stats = {
		"var95": var95,
		"p5_final": p5_final,
		"latest_vol": float(analytics["rolling_vol"].iloc[-1]),
		"avg_daily": float(analytics["portfolio_returns"].mean()),
	}
	return render_template("risk.html", chart=chart, risk_stats=risk_stats)


@app.route("/correlation")
def correlation():
	analytics = common_analytics()
	chart, corr = build_correlation_heatmap(analytics["log_returns"])
	matrix_rows = [
		{"asset": idx, "values": [float(v) for v in corr.loc[idx].values]}
		for idx in corr.index
	]
	return render_template(
		"correlation.html",
		chart=chart,
		columns=list(corr.columns),
		rows=matrix_rows,
	)


if __name__ == "__main__":
	app.run(debug=True)
