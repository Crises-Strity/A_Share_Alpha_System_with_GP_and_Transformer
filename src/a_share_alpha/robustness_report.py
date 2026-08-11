"""Offline yearly and block-bootstrap robustness report."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .paths import (
    FIGURES_DIR,
    LEDGERS_DIR,
    PREDICTION_CACHE_PATH,
    PROJECT_ROOT,
    TABLES_DIR,
)
from .research_core import max_drawdown_from_curve


BASE_DIR = str(PROJECT_ROOT)
LEDGER_PATH = str(LEDGERS_DIR / "rebalance.csv")
PREDICTION_PATH = str(PREDICTION_CACHE_PATH)
YEARLY_OUTPUT_PATH = str(TABLES_DIR / "yearly_performance.csv")
BOOTSTRAP_OUTPUT_PATH = str(TABLES_DIR / "bootstrap_uncertainty.csv")
CHART_OUTPUT_PATH = str(FIGURES_DIR / "robustness.png")

REBALANCE_PERIOD = 5
PERIODS_PER_YEAR = 252 / REBALANCE_PERIOD
REQUIRED_PERIODS = ("validation_2022", "final_test_2023_plus")
REQUIRED_YEARS = (2022, 2023, 2024, 2025)
N_BOOTSTRAP = 2_000
BOOTSTRAP_SEED = 20_260_810
RETURN_BLOCK_LENGTH = 4
IC_BLOCK_LENGTH = 20

LEDGER_COLUMNS = (
    "period",
    "trade_date",
    "net_return",
    "benchmark_return",
    "stock_turnover",
)
PREDICTION_COLUMNS = (
    "trade_date",
    "ts_code",
    "pred_score",
    "ret_5d_actual",
)


def _validate_inputs(
    ledger: pd.DataFrame, predictions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing_ledger = set(LEDGER_COLUMNS) - set(ledger.columns)
    missing_predictions = set(PREDICTION_COLUMNS) - set(predictions.columns)
    if missing_ledger or missing_predictions:
        raise KeyError(
            "Missing robustness columns: "
            f"ledger={sorted(missing_ledger)}, "
            f"predictions={sorted(missing_predictions)}"
        )
    if ledger.duplicated(["period", "trade_date"]).any():
        raise ValueError("duplicate period-date keys in canonical ledger")
    if predictions.duplicated(["trade_date", "ts_code"]).any():
        raise ValueError("duplicate stock-date keys in prediction ledger")

    clean_ledger = ledger[list(LEDGER_COLUMNS)].copy()
    clean_predictions = predictions[list(PREDICTION_COLUMNS)].copy()
    clean_ledger["trade_date"] = clean_ledger["trade_date"].astype(str)
    clean_predictions["trade_date"] = clean_predictions["trade_date"].astype(str)
    clean_predictions["ts_code"] = clean_predictions["ts_code"].astype(str)
    ledger_numeric = clean_ledger[
        ["net_return", "benchmark_return", "stock_turnover"]
    ].to_numpy(dtype=float)
    prediction_numeric = clean_predictions[
        ["pred_score", "ret_5d_actual"]
    ].to_numpy(dtype=float)
    if not np.isfinite(ledger_numeric).all():
        raise ValueError("canonical ledger contains non-finite values")
    if not np.isfinite(prediction_numeric).all():
        raise ValueError("prediction ledger contains non-finite values")
    if (clean_ledger["stock_turnover"] < 0).any():
        raise ValueError("canonical ledger turnover must be non-negative")
    if set(clean_ledger["period"]) != set(REQUIRED_PERIODS):
        raise ValueError("canonical ledger must contain both research periods")

    years = set(clean_ledger["trade_date"].str[:4].astype(int))
    if years != set(REQUIRED_YEARS):
        raise ValueError(
            f"canonical ledger years must equal {list(REQUIRED_YEARS)}"
        )
    return (
        clean_ledger.sort_values(["period", "trade_date"]).reset_index(drop=True),
        clean_predictions.sort_values(["trade_date", "ts_code"]).reset_index(
            drop=True
        ),
    )


def calculate_daily_ic(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate one cross-sectional Spearman IC per signal date."""
    rows = []
    for date, group in predictions.groupby("trade_date", sort=True):
        if len(group) <= 30 or group["pred_score"].std() <= 1e-12:
            continue
        value = group["pred_score"].corr(
            group["ret_5d_actual"], method="spearman"
        )
        if np.isfinite(value):
            rows.append({"trade_date": str(date), "daily_ic": float(value)})
    if not rows:
        raise ValueError("prediction ledger contains no valid daily IC")
    return pd.DataFrame(rows)


def _annualized(curve: np.ndarray, n_periods: int) -> float:
    return float(curve[-1] ** (PERIODS_PER_YEAR / n_periods) - 1)


def _summarize_year(
    year: int, ledger: pd.DataFrame, daily_ic: pd.DataFrame
) -> dict[str, object]:
    net = ledger["net_return"].to_numpy(dtype=float)
    benchmark = ledger["benchmark_return"].to_numpy(dtype=float)
    excess = net - benchmark
    net_curve = np.cumprod(1 + net)
    benchmark_curve = np.cumprod(1 + benchmark)
    excess_curve = net_curve / benchmark_curve
    ic = daily_ic["daily_ic"].to_numpy(dtype=float)
    excess_std = excess.std(ddof=0)
    ic_std = ic.std(ddof=0)
    return {
        "year": int(year),
        "research_period": str(ledger["period"].iloc[0]),
        "start_date": str(ledger["trade_date"].iloc[0]),
        "end_date": str(ledger["trade_date"].iloc[-1]),
        "n_periods": int(len(ledger)),
        "n_signal_dates": int(len(daily_ic)),
        "IC": float(ic.mean()),
        "ICIR": float(ic.mean() / ic_std) if ic_std > 0 else 0.0,
        "positive_ic_date_rate": float((ic > 0).mean()),
        "ann_net": _annualized(net_curve, len(ledger)),
        "ann_bench": _annualized(benchmark_curve, len(ledger)),
        "ann_excess_net": _annualized(excess_curve, len(ledger)),
        "IR": (
            float(excess.mean() / excess_std * np.sqrt(PERIODS_PER_YEAR))
            if excess_std > 0
            else 0.0
        ),
        "mdd_net": max_drawdown_from_curve(net_curve),
        "mdd_excess_net": max_drawdown_from_curve(excess_curve),
        "avg_turnover": float(ledger["stock_turnover"].mean()),
    }


def circular_block_bootstrap_indices(
    n_observations: int,
    block_length: int,
    n_draws: int,
    seed: int,
) -> np.ndarray:
    """Generate deterministic circular moving-block bootstrap indices."""
    if n_observations < 1 or block_length < 1 or n_draws < 1:
        raise ValueError("bootstrap dimensions must be positive")
    block_length = min(int(block_length), int(n_observations))
    blocks_per_draw = int(np.ceil(n_observations / block_length))
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        0, n_observations, size=(n_draws, blocks_per_draw)
    )
    offsets = np.arange(block_length)
    indices = (starts[..., None] + offsets) % n_observations
    return indices.reshape(n_draws, -1)[:, :n_observations]


def _period_bootstrap(
    period: str,
    ledger: pd.DataFrame,
    daily_ic: pd.DataFrame,
    n_bootstrap: int,
    seed: int,
) -> dict[str, object]:
    net = ledger["net_return"].to_numpy(dtype=float)
    benchmark = ledger["benchmark_return"].to_numpy(dtype=float)
    ic = daily_ic["daily_ic"].to_numpy(dtype=float)
    return_indices = circular_block_bootstrap_indices(
        len(net), RETURN_BLOCK_LENGTH, n_bootstrap, seed
    )
    ic_indices = circular_block_bootstrap_indices(
        len(ic), IC_BLOCK_LENGTH, n_bootstrap, seed + 1
    )
    sampled_net = net[return_indices]
    sampled_benchmark = benchmark[return_indices]
    sampled_excess = sampled_net - sampled_benchmark
    relative_growth = (
        np.prod(1 + sampled_net, axis=1)
        / np.prod(1 + sampled_benchmark, axis=1)
    )
    annualized_excess = relative_growth ** (PERIODS_PER_YEAR / len(net)) - 1
    excess_std = sampled_excess.std(axis=1, ddof=0)
    information_ratio = np.divide(
        sampled_excess.mean(axis=1) * np.sqrt(PERIODS_PER_YEAR),
        excess_std,
        out=np.zeros(n_bootstrap, dtype=float),
        where=excess_std > 0,
    )
    sampled_ic = ic[ic_indices].mean(axis=1)

    net_curve = np.cumprod(1 + net)
    benchmark_curve = np.cumprod(1 + benchmark)
    excess_curve = net_curve / benchmark_curve
    excess = net - benchmark
    point_ir = (
        float(excess.mean() / excess.std(ddof=0) * np.sqrt(PERIODS_PER_YEAR))
        if excess.std(ddof=0) > 0
        else 0.0
    )

    def interval(values: np.ndarray) -> tuple[float, float]:
        low, high = np.percentile(values, [2.5, 97.5])
        return float(low), float(high)

    excess_low, excess_high = interval(annualized_excess)
    ir_low, ir_high = interval(information_ratio)
    ic_low, ic_high = interval(sampled_ic)
    return {
        "period": period,
        "n_periods": int(len(net)),
        "n_signal_dates": int(len(ic)),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "return_block_length": int(min(RETURN_BLOCK_LENGTH, len(net))),
        "ic_block_length": int(min(IC_BLOCK_LENGTH, len(ic))),
        "ann_excess_net_estimate": _annualized(excess_curve, len(net)),
        "ann_excess_net_ci_low": excess_low,
        "ann_excess_net_ci_high": excess_high,
        "ann_excess_positive_probability": float((annualized_excess > 0).mean()),
        "IR_estimate": point_ir,
        "IR_ci_low": ir_low,
        "IR_ci_high": ir_high,
        "IC_estimate": float(ic.mean()),
        "IC_ci_low": ic_low,
        "IC_ci_high": ic_high,
    }


def build_robustness_reports(
    ledger: pd.DataFrame,
    predictions: pd.DataFrame,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build yearly and research-period uncertainty reports."""
    ledger, predictions = _validate_inputs(ledger, predictions)
    daily_ic = calculate_daily_ic(predictions)
    yearly_rows = []
    for year in REQUIRED_YEARS:
        year_key = str(year)
        year_ledger = ledger[ledger["trade_date"].str.startswith(year_key)]
        year_ic = daily_ic[daily_ic["trade_date"].str.startswith(year_key)]
        if year_ledger.empty or year_ic.empty:
            raise ValueError(f"missing yearly evidence for {year}")
        yearly_rows.append(_summarize_year(year, year_ledger, year_ic))

    bootstrap_rows = []
    for index, period in enumerate(REQUIRED_PERIODS):
        period_ledger = ledger[ledger["period"].eq(period)]
        if period == "validation_2022":
            period_ic = daily_ic[daily_ic["trade_date"].str[:4].eq("2022")]
        else:
            period_ic = daily_ic[daily_ic["trade_date"].str[:4].astype(int) >= 2023]
        bootstrap_rows.append(
            _period_bootstrap(
                period,
                period_ledger,
                period_ic,
                n_bootstrap,
                seed + index * 10,
            )
        )
    return pd.DataFrame(yearly_rows), pd.DataFrame(bootstrap_rows)


def plot_robustness(
    yearly: pd.DataFrame, bootstrap: pd.DataFrame, output_path
) -> None:
    """Plot yearly outcomes and period-level uncertainty intervals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    years = yearly["year"].astype(str).tolist()
    x = np.arange(len(years))
    width = 0.36
    axes[0, 0].bar(x - width / 2, yearly["ann_net"], width, label="Net")
    axes[0, 0].bar(x + width / 2, yearly["ann_bench"], width, label="Benchmark")
    axes[0, 0].set_title("Annualized return by calendar year")
    axes[0, 0].legend()
    axes[0, 1].bar(x, yearly["ann_excess_net"])
    axes[0, 1].axhline(0, color="black", linewidth=0.8)
    axes[0, 1].set_title("Annualized net excess return")
    axes[1, 0].bar(x, yearly["IR"])
    axes[1, 0].axhline(0, color="black", linewidth=0.8)
    axes[1, 0].set_title("Information ratio")
    for axis in axes.flat[:3]:
        axis.set_xticks(x, years)
        axis.grid(axis="y", alpha=0.25)

    labels = ["Validation 2022", "Final test 2023+"]
    ic = bootstrap["IC_estimate"].to_numpy(dtype=float)
    lower = ic - bootstrap["IC_ci_low"].to_numpy(dtype=float)
    upper = bootstrap["IC_ci_high"].to_numpy(dtype=float) - ic
    axes[1, 1].errorbar(
        np.arange(2), ic, yerr=np.vstack([lower, upper]), fmt="o", capsize=5
    )
    axes[1, 1].axhline(0, color="black", linewidth=0.8)
    axes[1, 1].set_xticks(np.arange(2), labels, rotation=10)
    axes[1, 1].set_title("Mean IC with 95% block-bootstrap CI")
    axes[1, 1].grid(axis="y", alpha=0.25)
    figure.suptitle("A-share Alpha Robustness", fontsize=14)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    if not os.path.exists(LEDGER_PATH):
        raise FileNotFoundError("canonical rebalance ledger is missing")
    if not os.path.exists(PREDICTION_PATH):
        raise FileNotFoundError("canonical prediction cache is missing")
    ledger = pd.read_csv(LEDGER_PATH, dtype={"trade_date": str})
    predictions = pd.read_parquet(
        PREDICTION_PATH, columns=list(PREDICTION_COLUMNS)
    )
    yearly, bootstrap = build_robustness_reports(
        ledger, predictions, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
    )
    yearly.to_csv(YEARLY_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    bootstrap.to_csv(
        BOOTSTRAP_OUTPUT_PATH, index=False, encoding="utf-8-sig"
    )
    plot_robustness(yearly, bootstrap, CHART_OUTPUT_PATH)
    print(yearly.to_string(index=False))
    print(bootstrap.to_string(index=False))


if __name__ == "__main__":
    main()
