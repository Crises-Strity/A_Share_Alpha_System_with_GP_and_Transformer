"""Shared research conventions for the A-share alpha pipeline."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd


TRAIN_START_DATE = "20180101"
VALID_START_DATE = "20220101"
TEST_START_DATE = "20230101"
FORWARD_HORIZON = 5


def calculate_executed_turnover(
    stock_turnover: float,
    previous_scale: float,
    current_scale: float,
) -> dict[str, float]:
    """Calculate one-way selection and exposure-resize turnover."""
    values = np.asarray(
        [stock_turnover, previous_scale, current_scale], dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError("turnover inputs must be finite")
    if stock_turnover < 0:
        raise ValueError("stock_turnover must be non-negative")
    if not 0 <= previous_scale <= 1:
        raise ValueError("previous_scale must be between zero and one")
    if not 0 <= current_scale <= 1:
        raise ValueError("current_scale must be between zero and one")
    selection = stock_turnover / 2.0 * min(previous_scale, current_scale)
    resize = abs(current_scale - previous_scale)
    return {
        "selection_turnover_one_way": float(selection),
        "exposure_resize_turnover": float(resize),
        "executed_turnover_one_way": float(selection + resize),
    }


def max_drawdown_from_curve(curve) -> float:
    """Calculate peak-to-trough drawdown including initial capital 1.0."""
    values = np.asarray(curve, dtype=float)
    if values.ndim != 1:
        raise ValueError("wealth curve must be one-dimensional")
    if values.size == 0:
        raise ValueError("wealth curve must be non-empty")
    if not np.isfinite(values).all():
        raise ValueError("wealth curve must contain only finite values")
    if (values <= 0).any():
        raise ValueError("wealth curve must be strictly positive")
    values = np.concatenate(([1.0], values))
    peak = np.maximum.accumulate(values)
    return float(((peak - values) / peak).max())


def resolve_price_columns(
    df: pd.DataFrame,
    required: Sequence[str] = ("open", "high", "low", "close"),
) -> dict[str, str]:
    """Return adjusted OHLC columns, falling back explicitly when absent."""
    resolved = {}
    missing_adjusted = []
    for name in required:
        adjusted = f"adj_{name}"
        if adjusted in df.columns:
            resolved[name] = adjusted
        elif name in df.columns:
            resolved[name] = name
            missing_adjusted.append(adjusted)
        else:
            raise KeyError(f"Missing both {adjusted!r} and {name!r}")
    if missing_adjusted:
        warnings.warn(
            "Adjusted price columns are unavailable; falling back to raw prices: "
            + ", ".join(missing_adjusted),
            RuntimeWarning,
            stacklevel=2,
        )
    return resolved


def add_forward_return(
    df: pd.DataFrame,
    horizon: int = FORWARD_HORIZON,
    output_col: str = "target_ret_5d",
) -> pd.DataFrame:
    """Add next-open to horizon-exit-open return and its observed exit date."""
    if horizon < 1:
        raise ValueError("horizon must be at least one session")
    out = df.sort_values(["ts_code", "trade_date"]).copy()
    open_col = resolve_price_columns(out, required=("open",))["open"]
    grouped = out.groupby("ts_code", sort=False)
    out[output_col] = (
        grouped[open_col].shift(-(horizon + 1))
        / grouped[open_col].shift(-1)
        - 1.0
    )
    out["target_exit_date"] = grouped["trade_date"].shift(-(horizon + 1))
    return out


def split_with_purge(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by signal date and purge samples whose target exits cross a boundary."""
    required = {"trade_date", "target_exit_date"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing split columns: {sorted(missing)}")

    train = df[
        (df["trade_date"] >= TRAIN_START_DATE)
        & (df["trade_date"] < VALID_START_DATE)
        & (df["target_exit_date"] < VALID_START_DATE)
    ].copy()
    validation = df[
        (df["trade_date"] >= VALID_START_DATE)
        & (df["trade_date"] < TEST_START_DATE)
        & (df["target_exit_date"] < TEST_START_DATE)
    ].copy()
    test = df[df["trade_date"] >= TEST_START_DATE].copy()
    return train, validation, test


def filter_evaluation_period(
    df: pd.DataFrame,
    start_date: str,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Filter an evaluation period without allowing targets across its boundary."""
    required = {"trade_date", "target_exit_date"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing evaluation columns: {sorted(missing)}")

    mask = (
        (df["trade_date"] >= start_date)
        & df["target_exit_date"].notna()
    )
    if end_date is not None:
        mask &= (
            (df["trade_date"] < end_date)
            & (df["target_exit_date"] < end_date)
        )
    return df.loc[mask].copy()


def build_sequences_by_stock(
    df: pd.DataFrame,
    factor_cols: Sequence[str],
    target_col: str | None,
    seq_len: int,
) -> tuple[list[np.ndarray], list[float], list[tuple[str, str]]]:
    """Build per-stock windows labelled by each window's final input row."""
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    sequences: list[np.ndarray] = []
    targets: list[float] = []
    meta: list[tuple[str, str]] = []

    for code, group in df.groupby("ts_code", sort=False):
        group = group.sort_values("trade_date")
        factors = group[list(factor_cols)].to_numpy(dtype=float)
        dates = group["trade_date"].astype(str).to_numpy()
        target_values = (
            group[target_col].to_numpy(dtype=float) if target_col is not None else None
        )
        if len(group) < seq_len:
            continue

        for start in range(len(group) - seq_len + 1):
            end = start + seq_len - 1
            sequence = factors[start : end + 1]
            target = target_values[end] if target_values is not None else np.nan
            if np.isnan(sequence).any():
                continue
            if target_values is not None and np.isnan(target):
                continue
            sequences.append(sequence)
            if target_values is not None:
                targets.append(float(target))
            meta.append((str(code), str(dates[end])))
    return sequences, targets, meta


def validation_ic_statistics(predictions: pd.DataFrame) -> dict[str, object]:
    """Calculate validation ICIR and the pre-declared quarterly stability gate."""
    required = {"trade_date", "pred", "true"}
    missing = required - set(predictions.columns)
    if missing:
        raise KeyError(f"Missing validation columns: {sorted(missing)}")

    daily_ic = predictions.groupby("trade_date")[["pred", "true"]].apply(
        lambda group: group["pred"].corr(group["true"], method="spearman")
        if len(group) > 30 and group["pred"].std() > 1e-12
        else np.nan
    ).dropna()
    if daily_ic.empty:
        raise ValueError("Validation predictions contain no valid daily IC observations")

    dated_ic = daily_ic.copy()
    dated_ic.index = pd.to_datetime(dated_ic.index.astype(str))
    quarterly_ic = dated_ic.groupby(dated_ic.index.to_period("Q")).mean()
    positive_quarters = int((quarterly_ic > 0).sum())
    ic_std = float(daily_ic.std(ddof=0))
    mean_ic = float(daily_ic.mean())
    if ic_std > 0:
        icir = mean_ic / ic_std
    elif mean_ic > 0:
        icir = float("inf")
    elif mean_ic < 0:
        icir = float("-inf")
    else:
        icir = 0.0
    return {
        "mean_ic": mean_ic,
        "icir": float(icir),
        "positive_quarters": positive_quarters,
        "quarterly_ic": {str(key): float(value) for key, value in quarterly_ic.items()},
        "eligible": bool(len(quarterly_ic) == 4 and positive_quarters >= 3),
    }


def select_portfolio_with_buffer(
    ranked: pd.DataFrame,
    previous: set[str] | None,
    top_k: int,
    buffer_k: int,
    min_replacement_rate: float = 0.10,
) -> set[str]:
    """Select Top-K with a retention band and a fixed minimum replacement rate."""
    if top_k < 1 or buffer_k < top_k:
        raise ValueError("Require buffer_k >= top_k >= 1")
    if not 0 <= min_replacement_rate <= 1:
        raise ValueError("min_replacement_rate must be between zero and one")

    ordered = (
        ranked.sort_values("pred_score", ascending=False)
        .drop_duplicates("ts_code")
        .reset_index(drop=True)
    )
    if len(ordered) < top_k:
        raise ValueError(f"Need at least {top_k} candidates, got {len(ordered)}")
    previous = set() if previous is None else set(previous)
    if not previous:
        return set(ordered.head(top_k)["ts_code"])

    minimum_new = min(top_k, math.ceil(top_k * min_replacement_rate))
    max_retained = top_k - minimum_new
    retention_band = ordered.head(buffer_k)
    survivors = retention_band[retention_band["ts_code"].isin(previous)]
    retained = survivors.head(max_retained)["ts_code"].tolist()

    new_ranked = ordered[~ordered["ts_code"].isin(previous)]["ts_code"].tolist()
    new_needed = top_k - len(retained)
    selected = retained + new_ranked[:new_needed]
    if len(selected) < top_k:
        fallback = ordered[~ordered["ts_code"].isin(selected)]["ts_code"].tolist()
        selected.extend(fallback[: top_k - len(selected)])
    return set(selected)


def common_evaluation_keys(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Return the sorted stock-date intersection shared by every prediction frame."""
    if not frames:
        raise ValueError("At least one prediction frame is required")
    keys = frames[0][["trade_date", "ts_code"]].drop_duplicates()
    for frame in frames[1:]:
        keys = keys.merge(
            frame[["trade_date", "ts_code"]].drop_duplicates(),
            on=["trade_date", "ts_code"],
            how="inner",
        )
    return keys.sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
