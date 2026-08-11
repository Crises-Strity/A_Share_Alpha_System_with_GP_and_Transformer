"""Offline microcap-universe robustness analysis."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .backtest import (
    REBALANCE_PERIOD,
    TOP_K,
    build_rebalance_ledger,
    calculate_daily_ic,
    summarize_rebalance_ledger,
    validate_prediction_ledger,
)
from .paths import (
    DATA_PATH,
    FIGURES_DIR,
    LEDGERS_DIR,
    PREDICTION_CACHE_PATH,
    PROJECT_ROOT,
    TABLES_DIR,
)
from .research_core import (
    TEST_START_DATE,
    VALID_START_DATE,
    filter_evaluation_period,
)


KEY_COLUMNS = ["trade_date", "ts_code"]
BASE_DIR = str(PROJECT_ROOT)
PREDICTION_LEDGER_PATH = str(PREDICTION_CACHE_PATH)
MARKET_DATA_PATH = str(DATA_PATH)
CANONICAL_SUMMARY_PATH = str(TABLES_DIR / "backtest.csv")
OUTPUT_SUMMARY_PATH = str(TABLES_DIR / "universe_ablation.csv")
OUTPUT_LEDGER_PATH = str(LEDGERS_DIR / "universe_ablation.csv")
OUTPUT_PNG_PATH = str(FIGURES_DIR / "universe_ablation.png")
PREDICTION_KEY_COLUMNS = ["trade_date", "ts_code"]
MARKET_CAP_COLUMNS = ["trade_date", "ts_code", "circ_mv"]
CANONICAL_UNIVERSE = "canonical"
FILTERED_UNIVERSE = "exclude_bottom_10pct_circ_mv"
ST_FILTER_STATUS = "not_evaluated_historical_status_unavailable"
PERIOD_SPECS = (
    ("validation_2022", VALID_START_DATE, TEST_START_DATE),
    ("final_test_2023_plus", TEST_START_DATE, None),
)
RECONCILIATION_FIELDS = (
    "ann_net",
    "IR",
    "mdd_net",
    "ann_excess_net",
    "avg_turnover",
)
DIAGNOSTIC_COLUMNS = [
    "universe",
    "trade_date",
    "candidate_count_before_filter",
    "eligible_cap_candidate_count",
    "retained_candidate_count",
    "total_excluded_count",
    "total_excluded_rate",
    "null_cap_excluded_count",
    "null_cap_excluded_rate",
]
SUMMARY_COLUMNS = [
    "period",
    "universe",
    "start_date",
    "end_date",
    "n_periods",
    "ann_gross",
    "ann_net",
    "ann_bench",
    "sharpe_gross",
    "sharpe_net",
    "IC",
    "ICIR",
    "IR",
    "ann_excess_net",
    "mdd_gross",
    "mdd_net",
    "mdd_excess_net",
    "avg_turnover",
    "avg_candidate_count_before_filter",
    "avg_eligible_cap_candidate_count",
    "avg_retained_candidate_count",
    "avg_total_excluded_count",
    "avg_total_excluded_rate",
    "avg_null_cap_excluded_count",
    "avg_null_cap_excluded_rate",
    "st_filter_status",
]


def _require_columns(frame, required, label):
    missing = set(required) - set(frame.columns)
    if missing:
        raise KeyError(f"Missing {label} columns: {sorted(missing)}")


def attach_point_in_time_market_cap(predictions, market_caps):
    """Attach same-date circulating market cap to every prediction key."""
    _require_columns(predictions, PREDICTION_KEY_COLUMNS, "prediction")
    _require_columns(market_caps, MARKET_CAP_COLUMNS, "market-cap")
    if predictions.duplicated(KEY_COLUMNS).any():
        raise ValueError("duplicate prediction keys")
    if market_caps.duplicated(KEY_COLUMNS).any():
        raise ValueError("duplicate market-cap keys")

    market = market_caps[MARKET_CAP_COLUMNS].copy()
    non_null = market["circ_mv"].notna()
    try:
        numeric_cap = pd.to_numeric(market.loc[non_null, "circ_mv"])
    except (TypeError, ValueError) as error:
        raise ValueError("non-null circ_mv must be finite and positive") from error
    if (not np.isfinite(numeric_cap.to_numpy(dtype=float)).all()
            or (numeric_cap <= 0).any()):
        raise ValueError("non-null circ_mv must be finite and positive")
    market.loc[non_null, "circ_mv"] = numeric_cap

    attached = predictions.merge(
        market,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False,
    )
    unmatched = attached["_merge"].ne("both")
    if unmatched.any():
        raise ValueError(
            f"missing market-data matches for {int(unmatched.sum())} prediction keys"
        )
    return attached.drop(columns="_merge")


def filter_bottom_market_cap(attached, cutoff=0.10):
    """Exclude the deterministic daily bottom market-cap fraction and nulls."""
    _require_columns(attached, MARKET_CAP_COLUMNS, "attached")
    if not 0 < cutoff < 1:
        raise ValueError("cutoff must be between zero and one")

    frame = attached.copy()
    original_counts = frame.groupby("trade_date").size().rename(
        "candidate_count_before_filter"
    )
    null_counts = frame["circ_mv"].isna().groupby(frame["trade_date"]).sum().rename(
        "null_cap_excluded_count"
    )
    valid = frame[frame["circ_mv"].notna()].sort_values(
        ["trade_date", "circ_mv", "ts_code"]
    ).copy()
    valid["cap_rank"] = valid.groupby("trade_date").cumcount() + 1
    valid["eligible_cap_candidate_count"] = valid.groupby("trade_date")[
        "ts_code"
    ].transform("size")
    valid["cap_rank_fraction"] = (
        valid["cap_rank"] / valid["eligible_cap_candidate_count"]
    )
    filtered = valid[valid["cap_rank_fraction"] > cutoff].copy()
    retained_counts = filtered.groupby("trade_date").size().rename(
        "retained_candidate_count"
    )
    eligible_counts = valid.groupby("trade_date").size().rename(
        "eligible_cap_candidate_count"
    )

    diagnostics = pd.concat(
        [original_counts, eligible_counts, retained_counts, null_counts], axis=1
    ).fillna(0)
    count_columns = [
        "candidate_count_before_filter",
        "eligible_cap_candidate_count",
        "retained_candidate_count",
        "null_cap_excluded_count",
    ]
    diagnostics[count_columns] = diagnostics[count_columns].astype(int)
    diagnostics["total_excluded_count"] = (
        diagnostics["candidate_count_before_filter"]
        - diagnostics["retained_candidate_count"]
    )
    diagnostics["total_excluded_rate"] = (
        diagnostics["total_excluded_count"]
        / diagnostics["candidate_count_before_filter"]
    )
    diagnostics["null_cap_excluded_rate"] = (
        diagnostics["null_cap_excluded_count"]
        / diagnostics["candidate_count_before_filter"]
    )
    diagnostics = diagnostics.reset_index()
    filtered = filtered.sort_values(KEY_COLUMNS).reset_index(drop=True)
    return filtered, diagnostics.sort_values("trade_date").reset_index(drop=True)


def build_universe_scenarios(attached, cutoff=0.10):
    """Return ordered canonical/filtered frames and date-level diagnostics."""
    filtered, filtered_diagnostics = filter_bottom_market_cap(attached, cutoff)
    canonical = attached.sort_values(KEY_COLUMNS).reset_index(drop=True)

    original_counts = canonical.groupby("trade_date").size().rename(
        "candidate_count_before_filter"
    )
    eligible_counts = canonical[canonical["circ_mv"].notna()].groupby(
        "trade_date"
    ).size().rename("eligible_cap_candidate_count")
    canonical_diagnostics = pd.concat(
        [original_counts, eligible_counts], axis=1
    ).fillna(0).reset_index()
    canonical_diagnostics["eligible_cap_candidate_count"] = (
        canonical_diagnostics["eligible_cap_candidate_count"].astype(int)
    )
    canonical_diagnostics["retained_candidate_count"] = (
        canonical_diagnostics["candidate_count_before_filter"]
    )
    canonical_diagnostics["total_excluded_count"] = 0
    canonical_diagnostics["total_excluded_rate"] = 0.0
    canonical_diagnostics["null_cap_excluded_count"] = 0
    canonical_diagnostics["null_cap_excluded_rate"] = 0.0
    canonical_diagnostics.insert(0, "universe", CANONICAL_UNIVERSE)
    filtered_diagnostics.insert(0, "universe", FILTERED_UNIVERSE)

    diagnostics = pd.concat(
        [canonical_diagnostics, filtered_diagnostics], ignore_index=True
    )[DIAGNOSTIC_COLUMNS]
    scenarios = {
        CANONICAL_UNIVERSE: canonical,
        FILTERED_UNIVERSE: filtered,
    }
    return scenarios, diagnostics


def validate_rebalance_candidate_counts(
    frame, start_date, end_date, minimum=2 * TOP_K
):
    """Validate candidate coverage on every scheduled rebalance date."""
    if minimum < 1:
        raise ValueError("minimum candidate count must be positive")
    sample = filter_evaluation_period(frame, start_date, end_date)
    dates = sorted(sample["trade_date"].astype(str).unique())[::REBALANCE_PERIOD]
    if not dates:
        raise ValueError("no scheduled rebalance dates")
    counts = sample[sample["trade_date"].isin(dates)].groupby("trade_date").size()
    short = counts[counts < minimum]
    if not short.empty:
        raise ValueError(
            f"rebalance dates have fewer than {minimum} candidates: "
            f"{short.astype(int).to_dict()}"
        )
    return dates


def _period_diagnostic_means(diagnostics, universe, start_date, end_date):
    period = diagnostics[diagnostics["universe"].eq(universe)]
    mask = period["trade_date"].astype(str).ge(start_date)
    if end_date is not None:
        mask &= period["trade_date"].astype(str).lt(end_date)
    period = period.loc[mask]
    if period.empty:
        raise ValueError(f"missing universe diagnostics for {universe}")
    fields = [column for column in DIAGNOSTIC_COLUMNS if column not in {
        "universe", "trade_date"
    }]
    return {f"avg_{field}": float(period[field].mean()) for field in fields}


def run_universe_ablation(attached, cutoff=0.10):
    """Run canonical and filtered universes through one backtest engine."""
    validate_prediction_ledger(attached)
    scenarios, diagnostics = build_universe_scenarios(attached, cutoff)
    summary_rows = []
    ledger_frames = []

    for period_name, start_date, end_date in PERIOD_SPECS:
        period_dates = {}
        for universe, frame in scenarios.items():
            scheduled_dates = validate_rebalance_candidate_counts(
                frame, start_date, end_date
            )
            sample = filter_evaluation_period(frame, start_date, end_date)
            daily_ic = calculate_daily_ic(sample, f"{period_name}/{universe}")
            ledger = build_rebalance_ledger(
                sample, start_date, end_date, period_name
            )
            actual_dates = ledger["trade_date"].astype(str).tolist()
            if actual_dates != scheduled_dates:
                raise ValueError(
                    f"rebalance date mismatch within {period_name}/{universe}"
                )
            period_dates[universe] = actual_dates
            ledger.insert(1, "universe", universe)
            ledger_frames.append(ledger)

            metrics = summarize_rebalance_ledger(
                ledger, daily_ic, period_name
            )
            metrics = {
                key: value
                for key, value in metrics.items()
                if not key.startswith("_")
            }
            metrics["universe"] = universe
            metrics.update(
                _period_diagnostic_means(
                    diagnostics, universe, start_date, end_date
                )
            )
            metrics["st_filter_status"] = ST_FILTER_STATUS
            summary_rows.append(metrics)

        canonical_dates = period_dates[CANONICAL_UNIVERSE]
        filtered_dates = period_dates[FILTERED_UNIVERSE]
        if canonical_dates != filtered_dates:
            raise ValueError(f"universe rebalance dates differ for {period_name}")

    summary = pd.DataFrame(summary_rows)
    ledger = pd.concat(ledger_frames, ignore_index=True)
    if summary.duplicated(["period", "universe"]).any():
        raise ValueError("duplicate universe summary keys")
    if ledger.duplicated(["period", "universe", "trade_date"]).any():
        raise ValueError("duplicate universe rebalance keys")
    if not np.isfinite(summary.select_dtypes(include="number")).all().all():
        raise ValueError("universe summary contains non-finite values")
    return (
        summary[SUMMARY_COLUMNS].reset_index(drop=True),
        ledger.reset_index(drop=True),
    )


def reconcile_canonical_summary(summary, canonical, atol=1e-14):
    """Require recomputed canonical metrics to match the existing report."""
    required_summary = {"period", "universe", *RECONCILIATION_FIELDS}
    required_canonical = {"period", *RECONCILIATION_FIELDS}
    _require_columns(summary, required_summary, "universe summary")
    _require_columns(canonical, required_canonical, "canonical summary")
    recomputed = summary[summary["universe"].eq(CANONICAL_UNIVERSE)]
    required_periods = {item[0] for item in PERIOD_SPECS}
    if set(recomputed["period"]) != required_periods:
        raise ValueError("canonical reconciliation failed: period mismatch")
    try:
        merged = recomputed.merge(
            canonical,
            on="period",
            suffixes=("_recomputed", "_canonical"),
            validate="one_to_one",
        )
    except pd.errors.MergeError as error:
        raise ValueError(
            "canonical reconciliation failed: duplicate periods"
        ) from error
    if set(merged["period"]) != required_periods:
        raise ValueError("canonical reconciliation failed: period mismatch")

    for field in RECONCILIATION_FIELDS:
        recomputed_values = merged[f"{field}_recomputed"].to_numpy(dtype=float)
        canonical_values = merged[f"{field}_canonical"].to_numpy(dtype=float)
        delta = np.abs(recomputed_values - canonical_values)
        if not np.allclose(
            recomputed_values, canonical_values, rtol=0, atol=atol
        ):
            raise ValueError(
                "canonical reconciliation failed for "
                f"{field}: max absolute delta {float(delta.max())}"
            )


def load_local_inputs():
    """Read the immutable prediction cache and point-in-time market caps."""
    predictions = pd.read_parquet(PREDICTION_LEDGER_PATH)
    predictions["trade_date"] = predictions["trade_date"].astype(str)
    predictions["ts_code"] = predictions["ts_code"].astype(str)
    predictions["target_exit_date"] = predictions["target_exit_date"].astype(str)
    predictions = validate_prediction_ledger(predictions)

    market_caps = pd.read_parquet(
        MARKET_DATA_PATH,
        columns=MARKET_CAP_COLUMNS,
        filters=[("trade_date", ">=", VALID_START_DATE)],
    )
    market_caps["trade_date"] = market_caps["trade_date"].astype(str)
    market_caps["ts_code"] = market_caps["ts_code"].astype(str)
    return predictions, market_caps.sort_values(KEY_COLUMNS).reset_index(drop=True)


def plot_universe_ablation(summary, output_path):
    """Plot canonical-versus-filtered metrics for both evaluation periods."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric_specs = [
        ("ann_net", "Annualized net return"),
        ("IR", "Information ratio"),
        ("mdd_net", "Maximum net drawdown"),
        ("avg_turnover", "Average two-sided turnover"),
    ]
    period_order = [item[0] for item in PERIOD_SPECS]
    universe_order = [CANONICAL_UNIVERSE, FILTERED_UNIVERSE]
    period_labels = ["Validation 2022", "Final test 2023+"]
    universe_labels = ["Canonical", "Exclude bottom 10% circ_mv"]
    x = np.arange(len(period_order))
    width = 0.36
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (metric, title) in zip(axes.ravel(), metric_specs):
        for index, universe in enumerate(universe_order):
            values = (
                summary[summary["universe"].eq(universe)]
                .set_index("period")
                .loc[period_order, metric]
                .to_numpy(dtype=float)
            )
            offset = (index - 0.5) * width
            axis.bar(x + offset, values, width, label=universe_labels[index])
        axis.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        axis.set_title(title)
        axis.set_xticks(x, period_labels)
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    fig.suptitle("Microcap-universe robustness ablation")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    predictions, market_caps = load_local_inputs()
    attached = attach_point_in_time_market_cap(predictions, market_caps)
    summary, ledger = run_universe_ablation(attached)
    canonical = pd.read_csv(CANONICAL_SUMMARY_PATH)
    reconcile_canonical_summary(summary, canonical, atol=1e-14)
    summary.to_csv(
        OUTPUT_SUMMARY_PATH, index=False, encoding="utf-8-sig"
    )
    ledger.to_csv(
        OUTPUT_LEDGER_PATH, index=False, encoding="utf-8-sig"
    )
    plot_universe_ablation(summary, OUTPUT_PNG_PATH)
    print(summary.to_string(index=False))
    print(f"Saved: {OUTPUT_SUMMARY_PATH}")
    print(f"Saved: {OUTPUT_LEDGER_PATH}")
    print(f"Saved: {OUTPUT_PNG_PATH}")


if __name__ == "__main__":
    main()
