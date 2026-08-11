"""Offline risk-control ablation from the canonical rebalance ledger."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .paths import FIGURES_DIR, LEDGERS_DIR, PROJECT_ROOT, TABLES_DIR
from .research_core import calculate_executed_turnover, max_drawdown_from_curve

BASE_DIR = str(PROJECT_ROOT)
INPUT_LEDGER_PATH = str(LEDGERS_DIR / "rebalance.csv")
OUTPUT_SUMMARY_PATH = str(TABLES_DIR / "risk_ablation.csv")
OUTPUT_LEDGER_PATH = str(LEDGERS_DIR / "risk_ablation.csv")
OUTPUT_PNG_PATH = str(FIGURES_DIR / "risk_ablation.png")
REBALANCE_PERIOD = 5
COST_RATE = 0.0015
TARGET_VOL = 0.15
MAX_DRAWDOWN_LIMIT = 0.15
DD_POSITION_SCALE = 0.5
VOL_LOOKBACK = 10
REQUIRED_PERIODS = ("validation_2022", "final_test_2023_plus")
CONFIGURATIONS = (
    ("Baseline", False, False),
    ("Vol-only", True, False),
    ("DD-only", False, True),
    ("Full", True, True),
)
SUMMARY_COLUMNS = [
    "period",
    "configuration",
    "start_date",
    "end_date",
    "n_periods",
    "ann_gross",
    "ann_net",
    "ann_bench",
    "ann_excess_net",
    "sharpe_net",
    "IR",
    "mdd_net",
    "mdd_excess_net",
    "avg_position_scale",
    "min_position_scale",
    "volatility_active_periods",
    "drawdown_active_periods",
    "risk_scaled_periods",
    "avg_original_stock_turnover",
    "avg_selection_turnover_one_way",
    "avg_exposure_resize_turnover",
    "avg_executed_turnover_one_way",
    "total_transaction_cost",
]
RAW_RISK_INPUT_COLUMNS = (
    "period",
    "trade_date",
    "gross_return_raw",
    "benchmark_return",
    "stock_turnover",
)
RISK_INPUT_COLUMNS = (
    *RAW_RISK_INPUT_COLUMNS,
    "position_scale",
    "selection_turnover_one_way",
    "exposure_resize_turnover",
    "executed_turnover_one_way",
    "net_return",
)


def _validate_risk_rows(frame):
    missing = set(RAW_RISK_INPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise KeyError(f"Missing risk input columns: {sorted(missing)}")
    if frame.duplicated(["period", "trade_date"]).any():
        raise ValueError("risk input contains duplicate period-date keys")
    for period, group in frame.groupby("period", sort=False):
        dates = group["trade_date"].astype(str).tolist()
        if dates != sorted(dates):
            raise ValueError(f"risk input dates are not sorted for {period}")

    numeric_columns = [
        "gross_return_raw",
        "benchmark_return",
        "stock_turnover",
    ]
    numeric = frame[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("risk input contains non-finite numeric values")
    if (frame["stock_turnover"] < 0).any():
        raise ValueError("stock turnover must be non-negative")
    return frame.copy()


def validate_risk_input(frame):
    """Validate the canonical rebalance fields consumed by risk ablation."""
    missing = set(RISK_INPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise KeyError(f"Missing risk input columns: {sorted(missing)}")
    ledger = _validate_risk_rows(frame)
    numeric_columns = [
        "position_scale",
        "selection_turnover_one_way",
        "exposure_resize_turnover",
        "executed_turnover_one_way",
        "net_return",
    ]
    if not np.isfinite(ledger[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("risk input contains non-finite numeric values")
    if not ledger["position_scale"].between(0, 1).all():
        raise ValueError("position scale must be between zero and one")
    if (ledger[[
        "selection_turnover_one_way",
        "exposure_resize_turnover",
        "executed_turnover_one_way",
    ]] < 0).any().any():
        raise ValueError("executed turnover must be non-negative")
    missing_periods = set(REQUIRED_PERIODS) - set(ledger["period"])
    if missing_periods:
        raise ValueError(f"risk input is missing periods: {sorted(missing_periods)}")
    return ledger


def reconcile_canonical_ledger(frame, atol=1e-14):
    """Reproduce the corrected canonical execution-cost formula exactly."""
    ledger = validate_risk_input(frame)
    reconstructed = (
        ledger["gross_return_raw"] * ledger["position_scale"]
        - ledger["executed_turnover_one_way"] * COST_RATE
    )
    delta = np.abs(reconstructed - ledger["net_return"])
    if not np.allclose(
        reconstructed.to_numpy(dtype=float),
        ledger["net_return"].to_numpy(dtype=float),
        rtol=0,
        atol=atol,
    ):
        raise ValueError(
            "canonical ledger reconciliation failed: "
            f"max absolute delta {float(delta.max())}"
        )


def _annualized(curve, periods_per_year, n_periods):
    return float(curve[-1] ** (periods_per_year / n_periods) - 1)


def run_risk_configuration(
    period_ledger,
    configuration,
    use_vol_target,
    use_dd_stop,
):
    """Replay one risk configuration on an immutable raw return path."""
    known = {item[0]: item[1:] for item in CONFIGURATIONS}
    if configuration not in known:
        raise ValueError(f"unknown risk configuration: {configuration}")
    if known[configuration] != (use_vol_target, use_dd_stop):
        raise ValueError(f"risk configuration flags do not match {configuration}")
    ledger = _validate_risk_rows(period_ledger).reset_index(drop=True)
    periods = ledger["period"].drop_duplicates().tolist()
    if len(periods) != 1:
        raise ValueError("risk configuration requires exactly one period")

    rows = []
    net_history = []
    equity_history = [1.0]
    previous_scale = 0.0
    periods_per_year = 252 / REBALANCE_PERIOD

    for row in ledger.itertuples(index=False):
        realized_volatility = 0.0
        vol_scale = 1.0
        if use_vol_target and len(net_history) >= VOL_LOOKBACK:
            realized_volatility = float(
                np.std(net_history[-VOL_LOOKBACK:])
                * np.sqrt(periods_per_year)
            )
            if realized_volatility > 0:
                vol_scale = min(1.0, TARGET_VOL / realized_volatility)
        volatility_active = bool(use_vol_target and vol_scale < 1.0)

        peak = max(equity_history)
        drawdown_before = float((peak - equity_history[-1]) / peak)
        drawdown_active = bool(
            use_dd_stop and drawdown_before > MAX_DRAWDOWN_LIMIT
        )
        drawdown_scale = DD_POSITION_SCALE if drawdown_active else 1.0
        current_scale = min(1.0, vol_scale, drawdown_scale)
        turnover = calculate_executed_turnover(
            float(row.stock_turnover), previous_scale, current_scale
        )
        transaction_cost = (
            turnover["executed_turnover_one_way"] * COST_RATE
        )
        gross_return = float(row.gross_return_raw) * current_scale
        net_return = gross_return - transaction_cost
        equity = equity_history[-1] * (1 + net_return)
        rows.append({
            "period": str(row.period),
            "configuration": configuration,
            "trade_date": str(row.trade_date),
            "gross_return_raw": float(row.gross_return_raw),
            "benchmark_return": float(row.benchmark_return),
            "stock_turnover": float(row.stock_turnover),
            "previous_position_scale": previous_scale,
            "current_position_scale": current_scale,
            "realized_volatility": realized_volatility,
            "drawdown_before": drawdown_before,
            "volatility_active": volatility_active,
            "drawdown_active": drawdown_active,
            **turnover,
            "transaction_cost": transaction_cost,
            "gross_return": gross_return,
            "net_return": net_return,
            "equity": equity,
        })
        net_history.append(net_return)
        equity_history.append(equity)
        previous_scale = current_scale

    scenario = pd.DataFrame(rows)
    net = scenario["net_return"].to_numpy(dtype=float)
    gross = scenario["gross_return"].to_numpy(dtype=float)
    benchmark = scenario["benchmark_return"].to_numpy(dtype=float)
    excess = net - benchmark
    net_curve = np.cumprod(1 + net)
    gross_curve = np.cumprod(1 + gross)
    benchmark_curve = np.cumprod(1 + benchmark)
    excess_curve = net_curve / benchmark_curve
    net_std = net.std()
    excess_std = excess.std()
    summary = {
        "period": periods[0],
        "configuration": configuration,
        "start_date": str(scenario["trade_date"].iloc[0]),
        "end_date": str(scenario["trade_date"].iloc[-1]),
        "n_periods": len(scenario),
        "ann_gross": _annualized(
            gross_curve, periods_per_year, len(scenario)
        ),
        "ann_net": _annualized(net_curve, periods_per_year, len(scenario)),
        "ann_bench": _annualized(
            benchmark_curve, periods_per_year, len(scenario)
        ),
        "ann_excess_net": _annualized(
            excess_curve, periods_per_year, len(scenario)
        ),
        "sharpe_net": (
            float(net.mean() / net_std * np.sqrt(periods_per_year))
            if net_std > 0 else 0.0
        ),
        "IR": (
            float(excess.mean() / excess_std * np.sqrt(periods_per_year))
            if excess_std > 0 else 0.0
        ),
        "mdd_net": max_drawdown_from_curve(net_curve),
        "mdd_excess_net": max_drawdown_from_curve(excess_curve),
        "avg_position_scale": float(
            scenario["current_position_scale"].mean()
        ),
        "min_position_scale": float(
            scenario["current_position_scale"].min()
        ),
        "volatility_active_periods": int(
            scenario["volatility_active"].sum()
        ),
        "drawdown_active_periods": int(
            scenario["drawdown_active"].sum()
        ),
        "risk_scaled_periods": int(
            scenario["current_position_scale"].lt(1.0).sum()
        ),
        "avg_original_stock_turnover": float(
            scenario["stock_turnover"].mean()
        ),
        "avg_selection_turnover_one_way": float(
            scenario["selection_turnover_one_way"].mean()
        ),
        "avg_exposure_resize_turnover": float(
            scenario["exposure_resize_turnover"].mean()
        ),
        "avg_executed_turnover_one_way": float(
            scenario["executed_turnover_one_way"].mean()
        ),
        "total_transaction_cost": float(scenario["transaction_cost"].sum()),
    }
    return summary, scenario


def run_risk_ablation(frame):
    """Run all risk configurations on both canonical evaluation periods."""
    ledger = validate_risk_input(frame)
    reconcile_canonical_ledger(ledger)
    summary_rows = []
    scenario_frames = []
    for period in REQUIRED_PERIODS:
        period_ledger = ledger[ledger["period"].eq(period)]
        expected_dates = period_ledger["trade_date"].astype(str).tolist()
        for configuration, use_vol_target, use_dd_stop in CONFIGURATIONS:
            summary, scenario = run_risk_configuration(
                period_ledger,
                configuration,
                use_vol_target,
                use_dd_stop,
            )
            if scenario["trade_date"].tolist() != expected_dates:
                raise ValueError(
                    f"risk scenario dates differ for {period}/{configuration}"
                )
            summary_rows.append(summary)
            scenario_frames.append(scenario)

    summary = pd.DataFrame(summary_rows)
    scenarios = pd.concat(scenario_frames, ignore_index=True)
    if summary.duplicated(["period", "configuration"]).any():
        raise ValueError("duplicate risk summary keys")
    if scenarios.duplicated(
        ["period", "configuration", "trade_date"]
    ).any():
        raise ValueError("duplicate risk scenario keys")
    if not np.isfinite(summary.select_dtypes(include="number")).all().all():
        raise ValueError("risk summary contains non-finite values")
    return (
        summary[SUMMARY_COLUMNS].reset_index(drop=True),
        scenarios.reset_index(drop=True),
    )


def plot_risk_ablation(summary, output_path):
    """Plot the four corrected risk configurations for both periods."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric_specs = [
        ("ann_net", "Annualized net return"),
        ("IR", "Information ratio"),
        ("mdd_net", "Maximum net drawdown"),
        ("avg_position_scale", "Average position scale"),
    ]
    period_labels = ["Validation 2022", "Final test 2023+"]
    x = np.arange(len(REQUIRED_PERIODS))
    width = 0.19
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (metric, title) in zip(axes.ravel(), metric_specs):
        for index, (configuration, _, _) in enumerate(CONFIGURATIONS):
            values = (
                summary[summary["configuration"].eq(configuration)]
                .set_index("period")
                .loc[list(REQUIRED_PERIODS), metric]
                .to_numpy(dtype=float)
            )
            offset = (index - 1.5) * width
            axis.bar(x + offset, values, width, label=configuration)
        axis.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        axis.set_title(title)
        axis.set_xticks(x, period_labels)
        axis.grid(axis="y", alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=4,
        frameon=True,
    )
    fig.suptitle("Risk-control ablation", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ledger = pd.read_csv(INPUT_LEDGER_PATH, dtype={"trade_date": str})
    summary, scenarios = run_risk_ablation(ledger)
    summary.to_csv(
        OUTPUT_SUMMARY_PATH, index=False, encoding="utf-8-sig"
    )
    scenarios.to_csv(
        OUTPUT_LEDGER_PATH, index=False, encoding="utf-8-sig"
    )
    plot_risk_ablation(summary, OUTPUT_PNG_PATH)
    print(summary.to_string(index=False))
    print(f"Saved: {OUTPUT_SUMMARY_PATH}")
    print(f"Saved: {OUTPUT_LEDGER_PATH}")
    print(f"Saved: {OUTPUT_PNG_PATH}")


if __name__ == "__main__":
    main()
