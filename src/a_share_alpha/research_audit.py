"""Research-integrity audit artifacts for horizon and before/after metrics."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .paths import DATA_PATH, LEGACY_SNAPSHOT_PATH, PROJECT_ROOT, TABLES_DIR
from .research_core import FORWARD_HORIZON, TEST_START_DATE, VALID_START_DATE


BASE_DIR = str(PROJECT_ROOT)
PARQUET_PATH = str(DATA_PATH)
HORIZON_OUTPUT_PATH = str(TABLES_DIR / "horizon_integrity.csv")
METRIC_COLUMNS = ["IC", "IR", "ann_net", "mdd_net"]


def compute_horizon_integrity(panel, horizon=FORWARD_HORIZON):
    """Compare stock-row shifts with the common market-session calendar."""
    if horizon < 1:
        raise ValueError("horizon must be at least one session")
    df = panel[["ts_code", "trade_date"]].copy()
    df["trade_date"] = df["trade_date"].astype(str)
    df = df.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    market_dates = pd.Index(sorted(df["trade_date"].unique()))
    step = horizon + 1
    ideal_entry_map = dict(zip(market_dates[:-1], market_dates[1:]))
    ideal_exit_map = dict(zip(market_dates[:-step], market_dates[step:]))
    grouped_dates = df.groupby("ts_code", sort=False)["trade_date"]
    actual_entry = grouped_dates.shift(-1)
    actual_exit = grouped_dates.shift(-step)
    ideal_entry = df["trade_date"].map(ideal_entry_map)
    ideal_exit = df["trade_date"].map(ideal_exit_map)
    valid = actual_exit.notna() & ideal_exit.notna()
    entry_mismatch = valid & actual_entry.ne(ideal_entry)
    exit_mismatch = valid & actual_exit.ne(ideal_exit)
    affected = entry_mismatch | exit_mismatch

    segments = {
        "overall": pd.Series(True, index=df.index),
        "train_2018_2021": df["trade_date"] < VALID_START_DATE,
        "validation_2022": (
            (df["trade_date"] >= VALID_START_DATE)
            & (df["trade_date"] < TEST_START_DATE)
        ),
        "final_test_2023_plus": df["trade_date"] >= TEST_START_DATE,
    }
    rows = []
    for name, period_mask in segments.items():
        base = valid & period_mask
        count = int(base.sum())
        affected_count = int((affected & base).sum())
        rows.append({
            "segment": name,
            "valid_samples": count,
            "affected_samples": affected_count,
            "affected_pct": affected_count / count if count else np.nan,
            "entry_mismatch_samples": int((entry_mismatch & base).sum()),
            "exit_mismatch_samples": int((exit_mismatch & base).sum()),
        })
    return pd.DataFrame(rows)


def build_repair_comparison(legacy_metrics, repaired_metrics):
    """Build a wide legacy/validation/test table without filling missing results."""
    if legacy_metrics.empty:
        raise ValueError("Legacy metrics are required")
    if repaired_metrics.empty:
        raise ValueError("Complete repaired metrics are required; run the repaired pipeline")
    missing_legacy = set(METRIC_COLUMNS + ["period"]) - set(legacy_metrics.columns)
    missing_repaired = set(METRIC_COLUMNS + ["period"]) - set(repaired_metrics.columns)
    if missing_legacy or missing_repaired:
        raise ValueError(
            f"Missing comparison columns: legacy={sorted(missing_legacy)}, "
            f"repaired={sorted(missing_repaired)}"
        )
    if len(legacy_metrics) != 1:
        raise ValueError("Legacy comparison requires exactly one labelled snapshot row")
    required_periods = {"validation_2022", "final_test_2023_plus"}
    repaired_periods = set(repaired_metrics["period"])
    if not required_periods.issubset(repaired_periods):
        raise ValueError("Complete repaired metrics must include validation and final test")

    legacy = legacy_metrics.iloc[0]
    validation = repaired_metrics.set_index("period").loc["validation_2022"]
    final_test = repaired_metrics.set_index("period").loc["final_test_2023_plus"]
    rows = []
    for metric in METRIC_COLUMNS:
        old = float(legacy[metric])
        validation_value = float(validation[metric])
        test_value = float(final_test[metric])
        rows.append({
            "metric": metric,
            "legacy_2022_2025_leakage_affected": old,
            "validation_2022": validation_value,
            "final_test_2023_plus": test_value,
            "validation_delta_vs_legacy": validation_value - old,
            "final_test_delta_vs_legacy": test_value - old,
        })
    return pd.DataFrame(rows)


def repaired_metrics_from_backtest(backtest_metrics):
    """Extract the comparison contract from the canonical backtest output."""
    required = ["period", *METRIC_COLUMNS]
    missing = set(required) - set(backtest_metrics.columns)
    if missing:
        raise ValueError(
            f"Canonical backtest is missing repaired metrics: {sorted(missing)}"
        )
    return backtest_metrics[required].copy()


def build_legacy_snapshot():
    """Read the preserved historical metric snapshot."""
    snapshot = pd.read_csv(LEGACY_SNAPSHOT_PATH)
    if len(snapshot) != 1:
        raise ValueError("Historical metric snapshot must contain exactly one row")
    return snapshot


def write_attribution(path):
    """Document what can and cannot be inferred from the aggregate deltas."""
    text = """# Repair Attribution Notes

The legacy row is retained only as a historical, leakage-affected reference. It
cannot be reproduced under the repaired factor and checkpoint contracts.

The aggregate metric changes combine four deliberate corrections: factor and
checkpoint selection no longer use the final test period, adjusted prices drive
price factors and returns, Transformer signals are aligned to the final input
date, and the reported final-test period begins in 2023. The validation row is
reported separately to retain evidence from the 2022 bear market.

The aggregate deltas do not identify the isolated causal contribution of each
correction. Such attribution would require a staged ablation that changes one
defect at a time; no isolated effect is claimed here.
"""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def main():
    panel = pd.read_parquet(PARQUET_PATH, columns=["ts_code", "trade_date"])
    horizon = compute_horizon_integrity(panel)
    horizon.to_csv(
        HORIZON_OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )
    print(horizon.to_string(index=False))


if __name__ == "__main__":
    main()
