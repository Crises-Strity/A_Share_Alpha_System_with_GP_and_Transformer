"""Offline, leakage-safe comparison of four A-share alpha signal models."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .paths import (
    DATA_PATH,
    FACTOR_CONFIG_PATH,
    FIGURES_DIR,
    LEDGERS_DIR,
    PREDICTION_CACHE_PATH,
    PREDICTION_METADATA_PATH,
    PROJECT_ROOT,
    TABLES_DIR,
)
from .research_core import (
    TEST_START_DATE,
    VALID_START_DATE,
    add_forward_return,
    filter_evaluation_period,
    max_drawdown_from_curve,
    resolve_price_columns,
    select_portfolio_with_buffer,
    split_with_purge,
)


BASE_DIR = PROJECT_ROOT
PARQUET_PATH = DATA_PATH
CACHE_PATH = PREDICTION_CACHE_PATH
CACHE_METADATA_PATH = PREDICTION_METADATA_PATH
RISK_SUMMARY_PATH = TABLES_DIR / "risk_ablation.csv"
SUMMARY_OUTPUT_PATH = TABLES_DIR / "baseline_comparison.csv"
LEDGER_OUTPUT_PATH = LEDGERS_DIR / "baseline_comparison.csv"
PLOT_OUTPUT_PATH = FIGURES_DIR / "baseline_comparison.png"

REBALANCE_PERIOD = 5
TOP_K = 50
BUFFER_K = 100
MIN_REPLACEMENT_RATE = 0.10
COST_RATE = 0.0015
RIDGE_ALPHA = 1.0
LAG_OFFSETS = [0, 4, 9, 19]
MODEL_NAMES = [
    "Equal-weight factor score",
    "Ridge (cross-sectional)",
    "Ridge (lagged)",
    "Transformer",
]

CACHE_REQUIRED_COLUMNS = {
    "trade_date",
    "ts_code",
    "pred_score",
    "ret_5d_actual",
    "target_exit_date",
}
FACTOR_METADATA_REQUIRED = {
    "selected_factors",
    "direction_map",
    "selection_start",
    "selection_end_exclusive",
    "price_convention",
    "target_convention",
}
RAW_COLUMNS = [
    "ts_code",
    "trade_date",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "turnover_rate",
    "vol",
    "circ_mv",
]


def validate_factor_metadata(config: dict) -> dict:
    """Validate the pre-2022 factor-selection and price/target contract."""
    missing = FACTOR_METADATA_REQUIRED - set(config)
    if missing:
        raise KeyError(f"Missing factor metadata: {sorted(missing)}")
    factors = list(config["selected_factors"])
    if not factors or len(factors) != len(set(factors)):
        raise ValueError("selected_factors must be non-empty and unique")
    if str(config["selection_start"]) != "20180101":
        raise ValueError("selection_start must equal 20180101")
    if str(config["selection_end_exclusive"]) != VALID_START_DATE:
        raise ValueError("selection_end_exclusive must equal 20220101")
    if config["price_convention"] != "adjusted_ohlc":
        raise ValueError("price_convention must equal adjusted_ohlc")
    expected_target = "next_adjusted_open_to_sixth_adjusted_open"
    if config["target_convention"] != expected_target:
        raise ValueError(f"target_convention must equal {expected_target}")
    missing_directions = set(factors) - set(config["direction_map"])
    if missing_directions:
        raise KeyError(f"Missing factor directions: {sorted(missing_directions)}")
    return config


def _require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Missing {label} columns: {sorted(missing)}")


def _validate_ordered_unique_keys(frame: pd.DataFrame, label: str) -> None:
    keys = ["trade_date", "ts_code"]
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate {label} stock-date keys")
    ordered = frame.sort_values(keys, kind="stable").reset_index(drop=True)
    if not frame.reset_index(drop=True)[keys].equals(ordered[keys]):
        raise ValueError(f"{label} stock-date keys must be sorted")


def validate_transformer_cache(
    predictions: pd.DataFrame,
    metadata: dict,
    factor_config: dict,
) -> pd.DataFrame:
    """Validate cached Transformer rows without loading model weights."""
    validate_factor_metadata(factor_config)
    _require_columns(predictions, CACHE_REQUIRED_COLUMNS, "Transformer cache")
    frame = predictions.copy()
    frame["trade_date"] = frame["trade_date"].astype(str)
    frame["ts_code"] = frame["ts_code"].astype(str)
    frame["target_exit_date"] = frame["target_exit_date"].astype(str)
    _validate_ordered_unique_keys(frame, "Transformer cache")
    numeric = frame[["pred_score", "ret_5d_actual"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Transformer cache scores and returns must be finite")

    required_metadata = {
        "schema_version",
        "row_count",
        "first_signal_date",
        "last_signal_date",
        "selected_factors",
        "sequence_length",
        "training_start",
        "validation_start",
        "test_start",
        "price_convention",
        "target_convention",
    }
    missing_metadata = required_metadata - set(metadata)
    if missing_metadata:
        raise KeyError(f"Missing cache metadata: {sorted(missing_metadata)}")
    expected = {
        "schema_version": 1,
        "row_count": len(frame),
        "first_signal_date": frame["trade_date"].iloc[0],
        "last_signal_date": frame["trade_date"].iloc[-1],
        "selected_factors": list(factor_config["selected_factors"]),
        "sequence_length": 20,
        "training_start": "20180101",
        "validation_start": VALID_START_DATE,
        "test_start": TEST_START_DATE,
        "price_convention": factor_config["price_convention"],
        "target_convention": factor_config["target_convention"],
    }
    mismatches = [key for key, value in expected.items() if metadata[key] != value]
    if mismatches:
        raise ValueError(f"Incompatible Transformer cache metadata: {mismatches}")

    validation = frame[
        (frame["trade_date"] >= VALID_START_DATE)
        & (frame["trade_date"] < TEST_START_DATE)
    ]
    if (validation["target_exit_date"] >= TEST_START_DATE).any():
        raise ValueError("Transformer cache contains validation targets crossing 2023")
    return frame


def validate_cache_provenance(
    metadata: dict,
    factor_config_path,
    market_source_path,
) -> None:
    """Reject a prediction cache detached from its local factor/data inputs."""
    required = {"factor_config_sha256", "source_size", "source_mtime_ns"}
    missing = required - set(metadata)
    if missing:
        raise KeyError(f"Missing cache provenance metadata: {sorted(missing)}")
    factor_path = Path(factor_config_path)
    source_path = Path(market_source_path)
    factor_digest = hashlib.sha256(factor_path.read_bytes()).hexdigest()
    if factor_digest != metadata["factor_config_sha256"]:
        raise ValueError("Cache factor_config_sha256 does not match local config")
    source_stat = source_path.stat()
    if source_stat.st_size != metadata["source_size"]:
        raise ValueError("Cache source_size does not match local market data")
    if source_stat.st_mtime_ns != metadata["source_mtime_ns"]:
        raise ValueError("Cache source_mtime_ns does not match local market data")


def align_panel_to_transformer_cache(
    panel: pd.DataFrame,
    transformer_cache: pd.DataFrame,
    factor_cols: list[str],
) -> pd.DataFrame:
    """Align rebuilt features to authoritative cache keys and audit outcomes."""
    panel_required = {
        "trade_date",
        "ts_code",
        "ret_5d_actual",
        "target_exit_date",
        *factor_cols,
    }
    _require_columns(panel, panel_required, "panel")
    _require_columns(transformer_cache, CACHE_REQUIRED_COLUMNS, "Transformer cache")
    panel_copy = panel.copy()
    cache = transformer_cache.copy()
    for frame in (panel_copy, cache):
        frame["trade_date"] = frame["trade_date"].astype(str)
        frame["ts_code"] = frame["ts_code"].astype(str)
        frame["target_exit_date"] = frame["target_exit_date"].astype(str)
    if panel_copy.duplicated(["trade_date", "ts_code"]).any():
        raise ValueError("Duplicate panel stock-date keys")

    aligned = cache[["trade_date", "ts_code"]].merge(
        panel_copy,
        on=["trade_date", "ts_code"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if (aligned["_merge"] != "both").any():
        raise ValueError("Missing panel keys required by Transformer cache")
    aligned = aligned.drop(columns="_merge")
    cached_outcomes = cache[[
        "trade_date",
        "ts_code",
        "ret_5d_actual",
        "target_exit_date",
    ]].rename(columns={
        "ret_5d_actual": "_cache_return",
        "target_exit_date": "_cache_exit_date",
    })
    audited = aligned.merge(
        cached_outcomes,
        on=["trade_date", "ts_code"],
        how="left",
        validate="one_to_one",
    )
    if not np.isclose(
        audited["ret_5d_actual"].to_numpy(dtype=float),
        audited["_cache_return"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-14,
    ).all():
        raise ValueError("Panel/cache return mismatch")
    if not audited["target_exit_date"].equals(audited["_cache_exit_date"]):
        raise ValueError("Panel/cache exit-date mismatch")
    return audited.drop(columns=["_cache_return", "_cache_exit_date"])


def validate_common_prediction_keys(
    prediction_frames: dict[str, pd.DataFrame],
) -> None:
    """Require every model to preserve the same complete ordered OOS keys."""
    if not prediction_frames:
        raise ValueError("No model prediction frames were supplied")
    reference = None
    for model_name, frame in prediction_frames.items():
        _require_columns(frame, {"trade_date", "ts_code", "pred"}, model_name)
        if frame.duplicated(["trade_date", "ts_code"]).any():
            raise ValueError(f"Duplicate prediction keys for {model_name}")
        if not np.isfinite(frame["pred"].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite predictions for {model_name}")
        keys = frame[["trade_date", "ts_code"]].astype(str).reset_index(drop=True)
        if reference is None:
            reference = keys
        elif not keys.equals(reference):
            raise ValueError("All models must use identical ordered keys")


def _fit_ridge_predictions(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    _require_columns(training, {*feature_cols, "target_ret_5d"}, "Ridge training")
    if training.empty:
        raise ValueError("Ridge training sample is empty after purging")
    train_values = training[feature_cols].to_numpy(dtype=np.float32)
    train_target = training["target_ret_5d"].to_numpy(dtype=np.float32)
    evaluation_values = evaluation[feature_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(train_values).all() or not np.isfinite(train_target).all():
        raise ValueError("Ridge training data must be finite")
    if not np.isfinite(evaluation_values).all():
        raise ValueError("Ridge evaluation features must be finite")
    model = Ridge(alpha=RIDGE_ALPHA)
    model.fit(train_values, train_target)
    return model.predict(evaluation_values)


def _prediction_output(evaluation: pd.DataFrame, scores) -> pd.DataFrame:
    output = evaluation[[
        "trade_date",
        "ts_code",
        "ret_5d_actual",
        "target_exit_date",
    ]].copy()
    output["pred"] = np.asarray(scores, dtype=float)
    return output[[
        "trade_date",
        "ts_code",
        "pred",
        "ret_5d_actual",
        "target_exit_date",
    ]]


def _build_lagged_feature_panel(
    panel: pd.DataFrame,
    factor_cols: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    ordered = panel.sort_values(["ts_code", "trade_date"]).copy()
    lag_cols = []
    for lag in LAG_OFFSETS:
        shifted = ordered.groupby("ts_code", sort=False)[factor_cols].shift(lag)
        names = [f"{factor}_lag{lag}" for factor in factor_cols]
        shifted.columns = names
        ordered[names] = shifted.astype(np.float32)
        lag_cols.extend(names)
    return ordered.dropna(subset=lag_cols), lag_cols


def build_baseline_predictions(
    panel: pd.DataFrame,
    factor_cols: list[str],
    transformer_cache: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Fit fixed baselines on purged training rows and score cache OOS keys."""
    _require_columns(panel, {
        "trade_date",
        "ts_code",
        "target_ret_5d",
        "ret_5d_actual",
        "target_exit_date",
        *factor_cols,
    }, "baseline panel")
    ordered = panel.copy()
    ordered["trade_date"] = ordered["trade_date"].astype(str)
    ordered["ts_code"] = ordered["ts_code"].astype(str)
    ordered["target_exit_date"] = ordered["target_exit_date"].astype(str)
    train, _, _ = split_with_purge(ordered)
    if (train["trade_date"] >= VALID_START_DATE).any():
        raise ValueError("Ridge training rows must be before 2022")
    if (train["target_exit_date"] >= VALID_START_DATE).any():
        raise ValueError("Ridge training targets must exit before 2022")

    evaluation = align_panel_to_transformer_cache(
        ordered, transformer_cache, factor_cols
    )
    equal_weight = evaluation[factor_cols].mean(axis=1).to_numpy(dtype=float)
    cross_sectional = _fit_ridge_predictions(train, evaluation, factor_cols)

    lagged, lag_cols = _build_lagged_feature_panel(ordered, factor_cols)
    lag_train, _, _ = split_with_purge(lagged)
    lag_evaluation = align_panel_to_transformer_cache(
        lagged, transformer_cache, lag_cols
    )
    lagged_scores = _fit_ridge_predictions(lag_train, lag_evaluation, lag_cols)

    cache_frame = transformer_cache.copy()
    cache_frame["trade_date"] = cache_frame["trade_date"].astype(str)
    cache_frame["ts_code"] = cache_frame["ts_code"].astype(str)
    cache_frame["target_exit_date"] = cache_frame["target_exit_date"].astype(str)
    predictions = {
        "Equal-weight factor score": _prediction_output(evaluation, equal_weight),
        "Ridge (cross-sectional)": _prediction_output(evaluation, cross_sectional),
        "Ridge (lagged)": _prediction_output(lag_evaluation, lagged_scores),
        "Transformer": cache_frame[[
            "trade_date",
            "ts_code",
            "pred_score",
            "ret_5d_actual",
            "target_exit_date",
        ]].rename(columns={"pred_score": "pred"}),
    }
    validate_common_prediction_keys(predictions)
    return predictions


def build_model_rebalance_ledger(
    frame: pd.DataFrame,
    model_name: str,
    period_name: str,
) -> pd.DataFrame:
    """Build a no-risk ledger with the shared Buffer and cost conventions."""
    _require_columns(frame, {
        "trade_date", "ts_code", "pred", "ret_5d_actual", "target_exit_date"
    }, "model evaluation")
    if frame.duplicated(["trade_date", "ts_code"]).any():
        raise ValueError(f"Duplicate evaluation keys for {model_name}")
    dates = sorted(frame["trade_date"].astype(str).unique())[::REBALANCE_PERIOD]
    rows = []
    previous = None
    for date in dates:
        current = frame[frame["trade_date"].astype(str) == date].copy()
        if len(current) < 2 * TOP_K:
            raise ValueError(
                f"Need at least {2 * TOP_K} candidates for {model_name} on {date}"
            )
        holdings = select_portfolio_with_buffer(
            current.rename(columns={"pred": "pred_score"}),
            previous,
            top_k=TOP_K,
            buffer_k=BUFFER_K,
            min_replacement_rate=MIN_REPLACEMENT_RATE,
        )
        if previous is None:
            turnover = 2.0
        else:
            changed = len(holdings - previous) + len(previous - holdings)
            turnover = changed / len(previous)
        previous = holdings
        held = current[current["ts_code"].isin(holdings)]
        gross_raw = float(held["ret_5d_actual"].mean())
        benchmark = float(current["ret_5d_actual"].mean())
        transaction_cost = turnover / 2.0 * COST_RATE
        rows.append({
            "period": period_name,
            "model": model_name,
            "trade_date": date,
            "gross_return_raw": gross_raw,
            "benchmark_return": benchmark,
            "stock_turnover": float(turnover),
            "transaction_cost": float(transaction_cost),
            "gross_return": gross_raw,
            "net_return": gross_raw - transaction_cost,
            "position_scale": 1.0,
            "holdings_count": len(holdings),
            "candidate_count": len(current),
        })
    if not rows:
        raise ValueError(f"No valid rebalance periods for {model_name} {period_name}")
    return pd.DataFrame(rows)


def summarize_model_result(
    prediction_frame: pd.DataFrame,
    rebalance_ledger: pd.DataFrame,
    model_name: str,
    period_name: str,
) -> dict:
    """Summarize signal quality, absolute returns, and excess returns."""
    daily_ic = prediction_frame.groupby("trade_date")[["pred", "ret_5d_actual"]].apply(
        lambda group: group["pred"].corr(group["ret_5d_actual"], method="spearman")
        if len(group) > 30 and group["pred"].std() > 1e-12
        else np.nan
    ).dropna()
    if daily_ic.empty:
        raise ValueError(f"No valid daily IC for {model_name} {period_name}")
    if rebalance_ledger.empty:
        raise ValueError(f"No rebalance rows for {model_name} {period_name}")

    periods_per_year = 252 / REBALANCE_PERIOD
    gross = rebalance_ledger["gross_return"].to_numpy(dtype=float)
    net = rebalance_ledger["net_return"].to_numpy(dtype=float)
    benchmark = rebalance_ledger["benchmark_return"].to_numpy(dtype=float)
    gross_curve = np.cumprod(1 + gross)
    net_curve = np.cumprod(1 + net)
    benchmark_curve = np.cumprod(1 + benchmark)
    excess = net - benchmark
    excess_curve = net_curve / benchmark_curve
    n_periods = len(rebalance_ledger)

    def annualized(curve: np.ndarray) -> float:
        return float(curve[-1] ** (periods_per_year / n_periods) - 1)

    def risk_adjusted(values: np.ndarray) -> float:
        standard_deviation = values.std(ddof=0)
        if standard_deviation == 0:
            return 0.0
        return float(
            values.mean() / standard_deviation * np.sqrt(periods_per_year)
        )

    ic_values = daily_ic.to_numpy(dtype=float)
    ic_std = ic_values.std(ddof=0)
    result = {
        "period": period_name,
        "model": model_name,
        "start_date": str(rebalance_ledger["trade_date"].iloc[0]),
        "end_date": str(rebalance_ledger["trade_date"].iloc[-1]),
        "n_observations": len(prediction_frame),
        "n_signal_dates": prediction_frame["trade_date"].nunique(),
        "n_periods": n_periods,
        "IC": float(ic_values.mean()),
        "ICIR": float(ic_values.mean() / ic_std) if ic_std > 0 else 0.0,
        "positive_ic_date_rate": float((ic_values > 0).mean()),
        "ann_gross": annualized(gross_curve),
        "ann_net": annualized(net_curve),
        "ann_bench": annualized(benchmark_curve),
        "ann_excess_net": annualized(excess_curve),
        "sharpe_net": risk_adjusted(net),
        "IR": risk_adjusted(excess),
        "mdd_net": max_drawdown_from_curve(net_curve),
        "mdd_excess_net": max_drawdown_from_curve(excess_curve),
        "avg_stock_turnover": float(rebalance_ledger["stock_turnover"].mean()),
        "total_transaction_cost": float(
            rebalance_ledger["transaction_cost"].sum()
        ),
    }
    numeric = [value for key, value in result.items() if key not in {
        "period", "model", "start_date", "end_date"
    }]
    if not np.isfinite(np.asarray(numeric, dtype=float)).all():
        raise ValueError(f"Non-finite summary metrics for {model_name} {period_name}")
    return result


def run_baseline_comparison(
    prediction_frames: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the fixed four-model set on common validation and test rows."""
    if list(prediction_frames) != MODEL_NAMES:
        raise ValueError(f"Model set must be exactly {MODEL_NAMES}")
    validate_common_prediction_keys(prediction_frames)
    reference = prediction_frames[MODEL_NAMES[0]]
    for model_name in MODEL_NAMES[1:]:
        frame = prediction_frames[model_name]
        if not np.allclose(
            frame["ret_5d_actual"].to_numpy(dtype=float),
            reference["ret_5d_actual"].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-14,
        ):
            raise ValueError(f"Return outcomes differ for {model_name}")
        if not frame["target_exit_date"].astype(str).reset_index(drop=True).equals(
            reference["target_exit_date"].astype(str).reset_index(drop=True)
        ):
            raise ValueError(f"Target exit dates differ for {model_name}")

    summaries = []
    ledgers = []
    periods = [
        ("validation_2022", VALID_START_DATE, TEST_START_DATE),
        ("final_test_2023_plus", TEST_START_DATE, None),
    ]
    for period_name, start_date, end_date in periods:
        expected_dates = None
        expected_counts = None
        for model_name in MODEL_NAMES:
            period_frame = filter_evaluation_period(
                prediction_frames[model_name], start_date, end_date
            )
            ledger = build_model_rebalance_ledger(
                period_frame, model_name, period_name
            )
            dates = ledger["trade_date"].tolist()
            counts = ledger["candidate_count"].tolist()
            if expected_dates is None:
                expected_dates = dates
                expected_counts = counts
            elif dates != expected_dates or counts != expected_counts:
                raise ValueError(
                    f"Rebalance universe differs for {model_name} {period_name}"
                )
            summaries.append(summarize_model_result(
                period_frame, ledger, model_name, period_name
            ))
            ledgers.append(ledger)
    summary = pd.DataFrame(summaries)
    ledger = pd.concat(ledgers, ignore_index=True)
    if summary.duplicated(["period", "model"]).any():
        raise ValueError("Duplicate baseline summary keys")
    if ledger.duplicated(["period", "model", "trade_date"]).any():
        raise ValueError("Duplicate baseline ledger keys")
    return summary, ledger


def reconcile_transformer_baseline(
    summary: pd.DataFrame,
    risk_summary: pd.DataFrame,
    atol: float = 1e-14,
) -> None:
    """Require the Transformer no-risk path to match Risk Baseline exactly."""
    metric_mapping = {
        "ann_gross": "ann_gross",
        "ann_net": "ann_net",
        "ann_bench": "ann_bench",
        "ann_excess_net": "ann_excess_net",
        "sharpe_net": "sharpe_net",
        "IR": "IR",
        "mdd_net": "mdd_net",
        "mdd_excess_net": "mdd_excess_net",
        "avg_stock_turnover": "avg_original_stock_turnover",
        "total_transaction_cost": "total_transaction_cost",
    }
    transformer = summary[summary["model"] == "Transformer"][
        ["period", *metric_mapping]
    ].copy()
    baseline = risk_summary[risk_summary["configuration"] == "Baseline"][
        ["period", *metric_mapping.values()]
    ].copy()
    transformer = transformer.rename(
        columns={metric: f"model_{metric}" for metric in metric_mapping}
    )
    baseline = baseline.rename(
        columns={metric: f"risk_{metric}" for metric in metric_mapping.values()}
    )
    if transformer["period"].duplicated().any() or baseline["period"].duplicated().any():
        raise ValueError("Duplicate Transformer or Risk Baseline period")
    merged = transformer.merge(baseline, on="period", how="outer", indicator=True)
    if (merged["_merge"] != "both").any():
        raise ValueError("Transformer and Risk Baseline periods differ")
    for model_metric, risk_metric in metric_mapping.items():
        left = merged[f"model_{model_metric}"].to_numpy(dtype=float)
        right = merged[f"risk_{risk_metric}"].to_numpy(dtype=float)
        if not np.allclose(left, right, rtol=0.0, atol=atol):
            difference = float(np.max(np.abs(left - right)))
            raise ValueError(
                f"Transformer/Risk Baseline mismatch for {model_metric}: {difference}"
            )


def _build_selected_ts_features(
    frame: pd.DataFrame,
    factor_cols: list[str],
) -> pd.DataFrame:
    """Build only selected canonical factors to reduce the full-panel footprint."""
    output = frame.sort_values(["ts_code", "trade_date"]).copy()
    prices = resolve_price_columns(output)
    open_col = prices["open"]
    high_col = prices["high"]
    low_col = prices["low"]
    close_col = prices["close"]
    grouped = output.groupby("ts_code")
    output["ret_1d"] = grouped[close_col].pct_change(1)
    output["reversal_5d"] = grouped[close_col].pct_change(5)
    output["reversal_20d"] = grouped[close_col].pct_change(20)
    output["intraday_ret"] = (
        output[close_col] / output[open_col].replace(0, np.nan) - 1
    )
    output["mom_60d"] = grouped[close_col].pct_change(60)
    output["vol_5d"] = grouped["ret_1d"].transform(
        lambda values: values.rolling(5, min_periods=3).std()
    )
    output["vol_20d"] = grouped["ret_1d"].transform(
        lambda values: values.rolling(20, min_periods=10).std()
    )
    output["vol_60d"] = grouped["ret_1d"].transform(
        lambda values: values.rolling(60, min_periods=30).std()
    )
    output["amplitude"] = (
        (output[high_col] - output[low_col])
        / output[close_col].replace(0, np.nan)
    )
    output["amplitude_ma5"] = grouped["amplitude"].transform(
        lambda values: values.rolling(5).mean()
    )
    output["amplitude_ma20"] = grouped["amplitude"].transform(
        lambda values: values.rolling(20).mean()
    )
    output["turnover_ma5"] = grouped["turnover_rate"].transform(
        lambda values: values.rolling(5).mean()
    )
    output["turnover_ma20"] = grouped["turnover_rate"].transform(
        lambda values: values.rolling(20).mean()
    )
    output["turnover_diverge"] = (
        output["turnover_ma5"] / output["turnover_ma20"].replace(0, np.nan)
    )
    output["turnover_abnormal"] = (
        output["turnover_rate"] / output["turnover_ma20"].replace(0, np.nan)
    )
    output["vol_price_corr_20d"] = output.groupby(
        "ts_code", group_keys=False
    )[["ret_1d", "vol"]].apply(
        lambda group: group["ret_1d"].rolling(20, min_periods=10).corr(group["vol"])
    )
    output["close_position_20d"] = output.groupby(
        "ts_code", group_keys=False
    )[[close_col, low_col, high_col]].apply(
        lambda group: (
            group[close_col] - group[low_col].rolling(20).min()
        ) / (
            group[high_col].rolling(20).max()
            - group[low_col].rolling(20).min()
        ).replace(0, np.nan)
    )
    output["ma5"] = grouped[close_col].transform(
        lambda values: values.rolling(5).mean()
    )
    output["ma20"] = grouped[close_col].transform(
        lambda values: values.rolling(20).mean()
    )
    output["ma60"] = grouped[close_col].transform(
        lambda values: values.rolling(60, min_periods=30).mean()
    )
    output["ma_bias_5"] = output[close_col] / output["ma5"].replace(0, np.nan) - 1
    output["ma_bias_20"] = output[close_col] / output["ma20"].replace(0, np.nan) - 1
    output["ma_bias_60"] = output[close_col] / output["ma60"].replace(0, np.nan) - 1
    missing = set(factor_cols) - set(output.columns)
    if missing:
        raise ValueError(f"Unsupported selected factors: {sorted(missing)}")
    return output


def prepare_baseline_panel() -> tuple[pd.DataFrame, list[str], dict]:
    """Build the local factor panel using the original research conventions."""
    factor_config = validate_factor_metadata(joblib.load(FACTOR_CONFIG_PATH))
    factor_cols = list(factor_config["selected_factors"])
    if not Path(PARQUET_PATH).exists():
        raise FileNotFoundError(f"Local market Parquet is missing: {PARQUET_PATH}")
    raw = pd.read_parquet(PARQUET_PATH, columns=RAW_COLUMNS)
    raw["trade_date"] = raw["trade_date"].astype(str)
    raw["ts_code"] = raw["ts_code"].astype(str)
    panel = _build_selected_ts_features(raw, factor_cols)
    price_columns = resolve_price_columns(panel, required=("open",))
    keep = [
        "trade_date", "ts_code", "circ_mv", price_columns["open"], *factor_cols
    ]
    panel = panel[keep].copy()

    from .factor_mining import (
        apply_factor_direction,
        cross_sectional_zscore,
        neutralize_factors,
    )

    panel = neutralize_factors(panel, factor_cols, "circ_mv")
    panel = cross_sectional_zscore(panel, factor_cols)
    panel = apply_factor_direction(panel, factor_config["direction_map"])
    panel = add_forward_return(panel, output_col="ret_5d_actual")
    panel["target_ret_5d"] = panel.groupby("trade_date")[
        "ret_5d_actual"
    ].transform(
        lambda values: (
            (values - values.mean()) / values.std()
            if values.std() > 0 else np.nan
        )
    )
    panel = panel.dropna(
        subset=factor_cols + ["target_ret_5d", "ret_5d_actual", "target_exit_date"]
    )
    panel[factor_cols] = panel[factor_cols].astype(np.float32)
    return panel, factor_cols, factor_config


def plot_baseline_comparison(summary: pd.DataFrame, output_path) -> None:
    """Write a non-interactive 2-by-2 validation/test comparison chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    specifications = [
        ("IC", "Mean daily IC"),
        ("ann_net", "Annualized net return"),
        ("IR", "Information ratio"),
        ("mdd_net", "Maximum net drawdown"),
    ]
    periods = ["validation_2022", "final_test_2023_plus"]
    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    x = np.arange(len(MODEL_NAMES))
    width = 0.36
    for axis, (metric, title) in zip(axes.flat, specifications):
        for offset, period in enumerate(periods):
            values = (
                summary[summary["period"] == period]
                .set_index("model")
                .loc[MODEL_NAMES, metric]
                .to_numpy(dtype=float)
            )
            axis.bar(
                x + (offset - 0.5) * width,
                values,
                width,
                label=period,
            )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_title(title)
        axis.set_xticks(x, MODEL_NAMES, rotation=18, ha="right")
        axis.grid(axis="y", alpha=0.25)
    axes[0, 0].legend()
    figure.suptitle("Baseline comparison (no risk scaling)")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    """Run the complete comparison from local files only."""
    factor_config = validate_factor_metadata(joblib.load(FACTOR_CONFIG_PATH))
    transformer_cache = pd.read_parquet(CACHE_PATH)
    with open(CACHE_METADATA_PATH, "r", encoding="utf-8") as file:
        cache_metadata = json.load(file)
    validate_cache_provenance(
        cache_metadata, FACTOR_CONFIG_PATH, PARQUET_PATH
    )
    transformer_cache = validate_transformer_cache(
        transformer_cache, cache_metadata, factor_config
    )
    panel, factor_cols, rebuilt_config = prepare_baseline_panel()
    if list(rebuilt_config["selected_factors"]) != list(factor_cols):
        raise ValueError("Prepared panel factors differ from factor metadata")
    predictions = build_baseline_predictions(
        panel, factor_cols, transformer_cache
    )
    summary, ledger = run_baseline_comparison(predictions)
    risk_summary = pd.read_csv(RISK_SUMMARY_PATH, encoding="utf-8-sig")
    reconcile_transformer_baseline(summary, risk_summary)
    summary.to_csv(SUMMARY_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    ledger.to_csv(LEDGER_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    plot_baseline_comparison(summary, PLOT_OUTPUT_PATH)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
