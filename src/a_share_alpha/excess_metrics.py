"""Excess-return metrics derived only from the canonical rebalance ledger."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .paths import LEDGERS_DIR, PROJECT_ROOT, TABLES_DIR
from .research_core import max_drawdown_from_curve


BASE_DIR = str(PROJECT_ROOT)
REBALANCE_LEDGER_PATH = str(LEDGERS_DIR / "rebalance.csv")
OUTPUT_PATH = str(TABLES_DIR / "excess_metrics.csv")
REBALANCE_PERIOD = 5
REQUIRED_PERIODS = ["validation_2022", "final_test_2023_plus"]


def compute_excess_metrics(rebalance_ledger):
    """Calculate excess metrics from one ordered canonical period ledger."""
    ledger = rebalance_ledger.sort_values("trade_date")
    if ledger.empty:
        raise ValueError("Cannot calculate excess metrics from an empty ledger")
    net = ledger["net_return"].to_numpy(dtype=float)
    benchmark = ledger["benchmark_return"].to_numpy(dtype=float)
    excess = net - benchmark
    net_curve = np.cumprod(1 + net)
    benchmark_curve = np.cumprod(1 + benchmark)
    excess_curve = net_curve / benchmark_curve
    ppy = 252 / REBALANCE_PERIOD
    tracking_error = excess.std() * np.sqrt(ppy)
    information_ratio = (
        float(excess.mean() / excess.std() * np.sqrt(ppy))
        if excess.std() > 0 else 0.0
    )
    n_periods = len(ledger)

    def annualized(curve):
        return float(curve[-1] ** (ppy / n_periods) - 1)

    return {
        "period": str(ledger["period"].iloc[0]),
        "start_date": str(ledger["trade_date"].iloc[0]),
        "end_date": str(ledger["trade_date"].iloc[-1]),
        "n_periods": n_periods,
        "ann_net": annualized(net_curve),
        "ann_bench": annualized(benchmark_curve),
        "ann_excess_net": annualized(excess_curve),
        "tracking_error": float(tracking_error),
        "IR": information_ratio,
        "mdd_net": max_drawdown_from_curve(net_curve),
        "mdd_excess_net": max_drawdown_from_curve(excess_curve),
        "excess_win_rate": float((excess > 0).mean()),
        "avg_turnover": float(ledger["stock_turnover"].mean()),
    }


def main():
    if not os.path.exists(REBALANCE_LEDGER_PATH):
        raise FileNotFoundError(
            "Canonical rebalance ledger is missing; run backtest.py first"
        )
    ledger = pd.read_csv(REBALANCE_LEDGER_PATH, dtype={"trade_date": str})
    missing_periods = set(REQUIRED_PERIODS) - set(ledger["period"])
    if missing_periods:
        raise ValueError(
            f"Canonical rebalance ledger is missing periods: {sorted(missing_periods)}"
        )
    output = pd.DataFrame([
        compute_excess_metrics(ledger[ledger["period"] == period])
        for period in REQUIRED_PERIODS
    ])
    output.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
