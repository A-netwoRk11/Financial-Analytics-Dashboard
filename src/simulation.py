import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

from risk_metrics import compute_all

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data"
PLOT_PATH = OUTPUT_DIR / "monte_carlo.png"

N_SIMULATIONS = 10_000
FORECAST_DAYS = 30
INITIAL_VALUE = 10_000.0
SEED = 42


def run_monte_carlo(
    port_returns: pd.Series,
    n_sims: int = N_SIMULATIONS,
    n_days: int = FORECAST_DAYS,
    initial_value: float = INITIAL_VALUE,
    seed: int = SEED,
) -> np.ndarray:
    """
    Simulate portfolio value paths using Geometric Brownian Motion.

    Each daily step: V_{t+1} = V_t * exp(mu + sigma * Z),  Z ~ N(0,1)

    Returns
    -------
    paths : np.ndarray, shape (n_days + 1, n_sims)
        Row 0 is the initial value; rows 1..n_days are simulated values.
    """
    mu = port_returns.mean()
    sigma = port_returns.std()

    rng = np.random.default_rng(seed)
    # Shape: (n_days, n_sims)
    shocks = rng.standard_normal((n_days, n_sims))
    daily_factors = np.exp(mu + sigma * shocks)   # log-normal daily multipliers

    paths = np.empty((n_days + 1, n_sims))
    paths[0] = initial_value
    for t in range(1, n_days + 1):
        paths[t] = paths[t - 1] * daily_factors[t - 1]

    return paths


def plot_simulations(
    paths: np.ndarray,
    initial_value: float = INITIAL_VALUE,
    save_path: Path = PLOT_PATH,
) -> None:
    """Plot simulation paths with percentile bands and save to PNG."""
    days = np.arange(paths.shape[0])
    final = paths[-1]

    p5   = np.percentile(paths, 5,  axis=1)
    p25  = np.percentile(paths, 25, axis=1)
    p50  = np.percentile(paths, 50, axis=1)
    p75  = np.percentile(paths, 75, axis=1)
    p95  = np.percentile(paths, 95, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Monte Carlo Simulation — {paths.shape[1]:,} paths, {paths.shape[0] - 1}-day horizon",
        fontsize=14, fontweight="bold",
    )

    # ── Left: simulation paths ────────────────────────────────────────────────
    ax = axes[0]
    # Plot a random sample of 200 paths for visual clarity
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(paths.shape[1], size=200, replace=False)
    for idx in sample_idx:
        ax.plot(days, paths[:, idx], alpha=0.06, linewidth=0.7, color="steelblue")

    ax.fill_between(days, p5,  p95, alpha=0.15, color="steelblue", label="5th–95th pct")
    ax.fill_between(days, p25, p75, alpha=0.25, color="steelblue", label="25th–75th pct")
    ax.plot(days, p50, color="navy",   linewidth=2,   label="Median")
    ax.plot(days, p5,  color="tomato", linewidth=1.5, linestyle="--", label="5th pct")
    ax.plot(days, p95, color="green",  linewidth=1.5, linestyle="--", label="95th pct")
    ax.axhline(initial_value, color="black", linewidth=1, linestyle=":", label="Initial value")

    ax.set_title("Simulated Portfolio Paths")
    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Portfolio Value ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Right: distribution of final values ──────────────────────────────────
    ax2 = axes[1]
    ax2.hist(final, bins=80, color="steelblue", edgecolor="white", linewidth=0.3, alpha=0.85)
    ax2.axvline(np.percentile(final, 5),  color="tomato", linewidth=1.5,
                linestyle="--", label=f"VaR 95% = ${np.percentile(final, 5):,.0f}")
    ax2.axvline(np.percentile(final, 50), color="navy",   linewidth=1.5,
                label=f"Median = ${np.percentile(final, 50):,.0f}")
    ax2.axvline(initial_value, color="black", linewidth=1.5,
                linestyle=":", label=f"Initial = ${initial_value:,.0f}")

    ax2.set_title("Distribution of Final Portfolio Value (Day 30)")
    ax2.set_xlabel("Portfolio Value ($)")
    ax2.set_ylabel("Frequency")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {save_path}")


def print_summary(paths: np.ndarray, initial_value: float = INITIAL_VALUE) -> None:
    final = paths[-1]
    print("\n=== Monte Carlo Summary (Day 30) ===")
    print(f"  Simulations      : {paths.shape[1]:,}")
    print(f"  Initial value    : ${initial_value:,.2f}")
    print(f"  Mean final value : ${final.mean():,.2f}")
    print(f"  Median           : ${np.median(final):,.2f}")
    print(f"  Std dev          : ${final.std():,.2f}")
    print(f"  5th  percentile  : ${np.percentile(final,  5):,.2f}")
    print(f"  95th percentile  : ${np.percentile(final, 95):,.2f}")
    prob_loss = (final < initial_value).mean() * 100
    print(f"  Prob of loss     : {prob_loss:.1f}%")
    print(f"  Prob of gain     : {100 - prob_loss:.1f}%")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    metrics = compute_all()
    paths = run_monte_carlo(metrics["portfolio_returns"])
    print_summary(paths)
    plot_simulations(paths)
