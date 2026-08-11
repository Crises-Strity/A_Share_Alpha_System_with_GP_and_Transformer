"""Offline fixed-exposure transaction-cost sensitivity analysis."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .paths import FIGURES_DIR, LEDGERS_DIR, PROJECT_ROOT, TABLES_DIR
from .research_core import max_drawdown_from_curve


BASE_DIR = str(PROJECT_ROOT)
REBALANCE_LEDGER_PATH = str(LEDGERS_DIR / "rebalance.csv")
OUTPUT_CSV_PATH = str(TABLES_DIR / "cost_sensitivity.csv")
OUTPUT_PNG_PATH = str(FIGURES_DIR / "cost_sensitivity.png")
REBALANCE_PERIOD = 5
DEFAULT_COST_SCENARIOS = (0, 15, 25, 35)
REQUIRED_PERIODS = ("validation_2022", "final_test_2023_plus")
REQUIRED_COLUMNS = (
    "period",
    "trade_date",
    "gross_return_raw",
    "benchmark_return",
    "stock_turnover",
    "position_scale",
    "executed_turnover_one_way",
    "net_return",
)


def validate_rebalance_ledger(frame):
    """Validate the canonical inputs needed for fixed-exposure cost scenarios."""
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise KeyError(f"Missing rebalance ledger columns: {sorted(missing)}")
    ledger = frame[list(REQUIRED_COLUMNS)].copy()
    missing_periods = set(REQUIRED_PERIODS) - set(ledger["period"])
    if missing_periods:
        raise ValueError(f"Rebalance ledger is missing periods: {sorted(missing_periods)}")
    if ledger.duplicated(["period", "trade_date"]).any():
        raise ValueError("Rebalance ledger contains duplicate period-date keys")

    numeric_columns = [
        "gross_return_raw",
        "benchmark_return",
        "stock_turnover",
        "position_scale",
        "executed_turnover_one_way",
        "net_return",
    ]
    numeric = ledger[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Rebalance ledger contains non-finite numeric values")
    if (ledger[
        ["stock_turnover", "position_scale", "executed_turnover_one_way"]
    ] < 0).any().any():
        raise ValueError("Turnover and position scale must be non-negative")

    counts = ledger.groupby("period").size()
    too_short = counts[counts < 2]
    if not too_short.empty:
        raise ValueError(
            f"Each period requires at least two observations: {too_short.to_dict()}"
        )
    ledger["trade_date"] = ledger["trade_date"].astype(str)
    return ledger.sort_values(["period", "trade_date"]).reset_index(drop=True)


def apply_cost_scenario(period_ledger, cost_bps):
    """Apply one cost assumption while keeping canonical position scale fixed."""
    if cost_bps < 0:
        raise ValueError("cost scenarios must be non-negative")
    scenario = period_ledger.sort_values("trade_date").copy()
    cost_rate = float(cost_bps) / 10_000
    scenario["scenario_transaction_cost"] = (
        scenario["executed_turnover_one_way"] * cost_rate
    )
    scenario["scenario_net_return_raw"] = (
        scenario["gross_return_raw"] - scenario["scenario_transaction_cost"]
    )
    scenario["scenario_net_return"] = (
        scenario["gross_return_raw"] * scenario["position_scale"]
        - scenario["scenario_transaction_cost"]
    )
    return scenario


def summarize_cost_scenario(scenario_ledger, cost_bps):
    """Summarize one period under one fixed transaction-cost scenario."""
    ledger = scenario_ledger.sort_values("trade_date")
    net = ledger["scenario_net_return"].to_numpy(dtype=float)
    benchmark = ledger["benchmark_return"].to_numpy(dtype=float)
    excess = net - benchmark
    net_curve = np.cumprod(1 + net)
    benchmark_curve = np.cumprod(1 + benchmark)
    excess_curve = net_curve / benchmark_curve
    periods_per_year = 252 / REBALANCE_PERIOD
    n_periods = len(ledger)

    def annualized(curve):
        return float(curve[-1] ** (periods_per_year / n_periods) - 1)

    net_std = net.std()
    excess_std = excess.std()
    return {
        "period": str(ledger["period"].iloc[0]),
        "cost_bps": int(cost_bps),
        "n_periods": n_periods,
        "start_date": str(ledger["trade_date"].iloc[0]),
        "end_date": str(ledger["trade_date"].iloc[-1]),
        "ann_net": annualized(net_curve),
        "sharpe_net": (
            float(net.mean() / net_std * np.sqrt(periods_per_year))
            if net_std > 0 else 0.0
        ),
        "IR": (
            float(excess.mean() / excess_std * np.sqrt(periods_per_year))
            if excess_std > 0 else 0.0
        ),
        "mdd_net": max_drawdown_from_curve(net_curve),
        "ann_excess_net": annualized(excess_curve),
        "avg_turnover": float(ledger["stock_turnover"].mean()),
    }


def build_cost_sensitivity(frame, cost_scenarios=DEFAULT_COST_SCENARIOS):
    """Build the ordered period-by-cost sensitivity table."""
    scenarios = tuple(cost_scenarios)
    if (
        not scenarios
        or len(set(scenarios)) != len(scenarios)
        or any(cost < 0 for cost in scenarios)
        or 0 not in scenarios
        or 15 not in scenarios
    ):
        raise ValueError("cost scenarios must be unique, non-negative, and include 0/15")
    ledger = validate_rebalance_ledger(frame)
    rows = []
    for period in REQUIRED_PERIODS:
        period_ledger = ledger[ledger["period"] == period]
        for cost_bps in scenarios:
            scenario = apply_cost_scenario(period_ledger, cost_bps)
            rows.append(summarize_cost_scenario(scenario, cost_bps))

    output = pd.DataFrame(rows)
    output["ann_cost_drag_vs_0bps"] = np.nan
    output["ann_net_delta_vs_15bps"] = np.nan
    for period in REQUIRED_PERIODS:
        mask = output["period"] == period
        period_rows = output.loc[mask]
        zero_ann = float(period_rows.loc[period_rows["cost_bps"] == 0, "ann_net"].iloc[0])
        base_ann = float(period_rows.loc[period_rows["cost_bps"] == 15, "ann_net"].iloc[0])
        output.loc[mask, "ann_cost_drag_vs_0bps"] = zero_ann - period_rows["ann_net"]
        output.loc[mask, "ann_net_delta_vs_15bps"] = period_rows["ann_net"] - base_ann
    return output.reset_index(drop=True)


def plot_cost_sensitivity(summary, output_path):
    """Plot annualized net and excess returns across cost assumptions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "validation_2022": "Validation 2022",
        "final_test_2023_plus": "Final test 2023+",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for period in REQUIRED_PERIODS:
        period_rows = summary[summary["period"] == period]
        axes[0].plot(
            period_rows["cost_bps"],
            period_rows["ann_net"],
            marker="o",
            label=labels[period],
        )
        axes[1].plot(
            period_rows["cost_bps"],
            period_rows["ann_excess_net"],
            marker="o",
            label=labels[period],
        )

    for axis, title, ylabel in zip(
        axes,
        ["Annualized net return", "Annualized excess net return"],
        ["Annualized net return", "Annualized excess return"],
    ):
        axis.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        axis.set_title(title)
        axis.set_xlabel("One-way transaction cost (bps)")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle("Transaction-cost sensitivity")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ledger = pd.read_csv(REBALANCE_LEDGER_PATH, dtype={"trade_date": str})
    summary = build_cost_sensitivity(ledger)
    summary.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8-sig")
    plot_cost_sensitivity(summary, OUTPUT_PNG_PATH)
    print(summary.to_string(index=False))
    print(f"Saved: {OUTPUT_CSV_PATH}")
    print(f"Saved: {OUTPUT_PNG_PATH}")


if __name__ == "__main__":
    main()
