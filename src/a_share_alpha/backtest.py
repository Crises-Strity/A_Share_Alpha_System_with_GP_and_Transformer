"""Canonical validation and final-test backtest for the A-share alpha model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import torch

from .model_run import (
    SEQ_LEN,
    TimeSeriesTransformer,
    load_checkpoint,
    validate_factor_config,
)
from .paths import (
    DATA_PATH,
    FACTOR_CONFIG_PATH as SHARED_FACTOR_CONFIG_PATH,
    FIGURES_DIR,
    LEDGERS_DIR,
    MODEL_PATH,
    PREDICTION_CACHE_PATH as SHARED_PREDICTION_CACHE_PATH,
    PREDICTION_METADATA_PATH,
    PROJECT_ROOT,
    TABLES_DIR,
)
from .research_core import (
    TEST_START_DATE,
    VALID_START_DATE,
    add_forward_return,
    build_sequences_by_stock,
    calculate_executed_turnover,
    filter_evaluation_period,
    max_drawdown_from_curve,
    resolve_price_columns,
    select_portfolio_with_buffer as _select_portfolio_with_buffer,
)


BASE_DIR = str(PROJECT_ROOT)
FACTOR_CONFIG_PATH = str(SHARED_FACTOR_CONFIG_PATH)
TRANSFORMER_MODEL_PATH = str(MODEL_PATH)
PARQUET_PATH = str(DATA_PATH)
CACHE_DIR = os.path.join(BASE_DIR, "artifacts", "cache")
PREDICTION_CACHE_PATH = str(SHARED_PREDICTION_CACHE_PATH)
PREDICTION_CACHE_METADATA_PATH = str(PREDICTION_METADATA_PATH)
SUMMARY_OUTPUT_PATH = str(TABLES_DIR / "backtest.csv")
LEDGER_OUTPUT_PATH = str(LEDGERS_DIR / "rebalance.csv")
FIGURE_OUTPUT_PATH = str(FIGURES_DIR / "backtest.png")

MARKET_INPUT_COLUMNS = [
    "ts_code",
    "trade_date",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "turnover_rate",
    "circ_mv",
    "vol",
]

REBALANCE_PERIOD = 5
TOP_K = 50
BUFFER_K = 100
MIN_REPLACEMENT_RATE = 0.10
COST_RATE = 0.0015
TARGET_VOL = 0.15
MAX_DRAWDOWN_LIMIT = 0.15

PREDICTION_CACHE_SCHEMA_VERSION = 1
PREDICTION_LEDGER_COLUMNS = [
    "trade_date",
    "ts_code",
    "pred_score",
    "ret_5d_actual",
    "target_exit_date",
]

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


def sha256_file(path):
    """Return a stable SHA-256 fingerprint for a local file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_prediction_cache_contract(factor_config, checkpoint_metadata):
    """Build the immutable provenance contract for a prediction cache."""
    source_stat = os.stat(PARQUET_PATH)
    return {
        "schema_version": PREDICTION_CACHE_SCHEMA_VERSION,
        "factor_config_sha256": sha256_file(FACTOR_CONFIG_PATH),
        "checkpoint_sha256": sha256_file(TRANSFORMER_MODEL_PATH),
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "selected_factors": list(factor_config["selected_factors"]),
        "sequence_length": int(checkpoint_metadata["sequence_length"]),
        "training_start": checkpoint_metadata.get(
            "training_start", "20180101"
        ),
        "validation_start": checkpoint_metadata.get(
            "validation_start", VALID_START_DATE
        ),
        "test_start": checkpoint_metadata.get("test_start", TEST_START_DATE),
        "price_convention": checkpoint_metadata["price_convention"],
        "target_convention": checkpoint_metadata["target_convention"],
    }


def validate_prediction_cache_contract(actual, expected):
    """Reject a cache whose immutable provenance differs from local inputs."""
    mismatches = {
        key: {"actual": actual.get(key), "expected": value}
        for key, value in expected.items()
        if actual.get(key) != value
    }
    if mismatches:
        raise ValueError(f"stale prediction cache: {mismatches}")


def validate_prediction_ledger(frame):
    """Validate and sort the canonical stock-date prediction ledger."""
    missing = set(PREDICTION_LEDGER_COLUMNS) - set(frame.columns)
    if missing:
        raise KeyError(f"Missing prediction ledger columns: {sorted(missing)}")

    ledger = frame[PREDICTION_LEDGER_COLUMNS].copy()
    if ledger[PREDICTION_LEDGER_COLUMNS].isna().any().any():
        null_columns = ledger.columns[ledger.isna().any()].tolist()
        raise ValueError(f"Prediction ledger contains null values: {null_columns}")
    if ledger.duplicated(["trade_date", "ts_code"]).any():
        raise ValueError("duplicate prediction keys in prediction ledger")
    numeric = ledger[["pred_score", "ret_5d_actual"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Prediction ledger contains non-finite numeric values")

    ledger["trade_date"] = ledger["trade_date"].astype(str)
    ledger["target_exit_date"] = ledger["target_exit_date"].astype(str)
    if (ledger["trade_date"] < VALID_START_DATE).any():
        raise ValueError("Prediction ledger contains pre-validation rows")
    validation = ledger[ledger["trade_date"] < TEST_START_DATE]
    if (validation["target_exit_date"] >= TEST_START_DATE).any():
        raise ValueError("Prediction ledger crosses the validation target boundary")
    return ledger.sort_values(["trade_date", "ts_code"]).reset_index(drop=True)


def write_prediction_cache(frame, contract, cache_path, metadata_path):
    """Validate and atomically replace a local prediction-cache pair."""
    ledger = validate_prediction_ledger(frame)
    cache_dir = os.path.dirname(cache_path) or "."
    metadata_dir = os.path.dirname(metadata_path) or "."
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(metadata_dir, exist_ok=True)
    metadata = {
        **contract,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_count": int(len(ledger)),
        "first_signal_date": str(ledger["trade_date"].min()),
        "last_signal_date": str(ledger["trade_date"].max()),
    }

    cache_temp = tempfile.NamedTemporaryFile(
        dir=cache_dir, prefix=".prediction-", suffix=".parquet", delete=False
    )
    metadata_temp = tempfile.NamedTemporaryFile(
        dir=metadata_dir, prefix=".prediction-", suffix=".json", delete=False
    )
    cache_temp.close()
    metadata_temp.close()
    try:
        ledger.to_parquet(cache_temp.name, index=False)
        with open(metadata_temp.name, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, sort_keys=True, indent=2)

        temporary_ledger = validate_prediction_ledger(
            pd.read_parquet(cache_temp.name)
        )
        with open(metadata_temp.name, encoding="utf-8") as handle:
            temporary_metadata = json.load(handle)
        validate_prediction_cache_contract(temporary_metadata, contract)
        if temporary_metadata.get("row_count") != len(temporary_ledger):
            raise ValueError("Prediction cache metadata row count mismatch")

        os.replace(cache_temp.name, cache_path)
        os.replace(metadata_temp.name, metadata_path)
    finally:
        for temp_path in (cache_temp.name, metadata_temp.name):
            if os.path.exists(temp_path):
                os.unlink(temp_path)


def read_prediction_cache(cache_path, metadata_path, expected_contract):
    """Read a complete local cache pair after provenance and schema checks."""
    cache_exists = os.path.exists(cache_path)
    metadata_exists = os.path.exists(metadata_path)
    if cache_exists != metadata_exists:
        raise ValueError("Prediction cache pair is incomplete")
    if not cache_exists:
        raise FileNotFoundError("Prediction cache pair does not exist")

    with open(metadata_path, encoding="utf-8") as handle:
        metadata = json.load(handle)
    validate_prediction_cache_contract(metadata, expected_contract)
    ledger = validate_prediction_ledger(pd.read_parquet(cache_path))
    if metadata.get("row_count") != len(ledger):
        raise ValueError("Prediction cache metadata row count mismatch")
    if metadata.get("first_signal_date") != str(ledger["trade_date"].min()):
        raise ValueError("Prediction cache first signal date mismatch")
    if metadata.get("last_signal_date") != str(ledger["trade_date"].max()):
        raise ValueError("Prediction cache last signal date mismatch")
    return ledger


def _build_prediction_ledger_offline(factor_config, model, selected_factors):
    """Generate predictions strictly from the existing local research inputs."""
    full_df, factors = prepare_backtest_data(factor_config)
    if list(factors) != list(selected_factors):
        raise ValueError("Prepared factors do not match the cache contract")
    predictions = predict_scores(full_df, model, factors)
    merged = predictions.merge(
        full_df[
            ["trade_date", "ts_code", "ret_5d_actual", "target_exit_date"]
        ],
        on=["trade_date", "ts_code"],
        how="inner",
    ).dropna(subset=["ret_5d_actual", "target_exit_date"])
    validation = filter_evaluation_period(
        merged, VALID_START_DATE, TEST_START_DATE
    )
    final_test = filter_evaluation_period(merged, TEST_START_DATE, None)
    return validate_prediction_ledger(
        pd.concat([validation, final_test], ignore_index=True)
    )


def load_or_build_prediction_ledger(rebuild_cache=False):
    """Reuse a valid local cache or explicitly build it from local inputs."""
    factor_config, model, checkpoint_metadata = load_models()
    contract = build_prediction_cache_contract(
        factor_config, checkpoint_metadata
    )
    cache_path = PREDICTION_CACHE_PATH
    metadata_path = PREDICTION_CACHE_METADATA_PATH

    if not rebuild_cache and (
        os.path.exists(cache_path) or os.path.exists(metadata_path)
    ):
        ledger = read_prediction_cache(cache_path, metadata_path, contract)
        with open(metadata_path, encoding="utf-8") as handle:
            return ledger, json.load(handle)

    ledger = _build_prediction_ledger_offline(
        factor_config, model, factor_config["selected_factors"]
    )
    write_prediction_cache(ledger, contract, cache_path, metadata_path)
    ledger = read_prediction_cache(cache_path, metadata_path, contract)
    with open(metadata_path, encoding="utf-8") as handle:
        return ledger, json.load(handle)


def load_models():
    """Load leakage-safe factor metadata and a compatible Transformer checkpoint."""
    factor_config = validate_factor_config(joblib.load(FACTOR_CONFIG_PATH))
    selected_factors = factor_config["selected_factors"]
    model = TimeSeriesTransformer(input_dim=len(selected_factors)).to(DEVICE)
    checkpoint_metadata = load_checkpoint(
        TRANSFORMER_MODEL_PATH,
        model,
        selected_factors,
        sequence_length=SEQ_LEN,
        map_location=DEVICE,
    )
    model.eval()
    return factor_config, model, checkpoint_metadata


def _load_market_data():
    if not os.path.exists(PARQUET_PATH):
        raise FileNotFoundError(f"Local market Parquet is missing: {PARQUET_PATH}")
    df = pd.read_parquet(PARQUET_PATH, columns=MARKET_INPUT_COLUMNS)
    df = df[df["trade_date"] >= "20200101"].copy()
    df["ts_code"] = df["ts_code"].astype("string[pyarrow]")
    df["trade_date"] = df["trade_date"].astype("string[pyarrow]")
    return df


def compact_backtest_frame(df, selected_factors):
    """Drop feature-construction intermediates before neutralization/inference."""
    prices = resolve_price_columns(df, required=("open", "close"))
    keep = [
        "ts_code",
        "trade_date",
        "circ_mv",
        prices["open"],
        prices["close"],
        *selected_factors,
    ]
    compact = df.loc[:, list(dict.fromkeys(keep))].copy()
    compact["ts_code"] = compact["ts_code"].astype("string[pyarrow]")
    compact["trade_date"] = compact["trade_date"].astype("string[pyarrow]")
    return compact


def prepare_backtest_data(factor_config):
    """Apply exactly the same factor preprocessing used during training."""
    selected_factors = factor_config["selected_factors"]
    direction_map = factor_config["direction_map"]
    df = _load_market_data().sort_values(["ts_code", "trade_date"])

    from .factor_mining import (
        apply_factor_direction,
        build_ts_features,
        cross_sectional_zscore,
        neutralize_factors,
    )

    df = build_ts_features(df)
    missing = [name for name in selected_factors if name not in df.columns]
    if missing:
        raise ValueError(f"Selected factors are missing from market data: {missing}")
    if "circ_mv" not in df.columns:
        raise ValueError("circ_mv is required for training-consistent neutralization")

    df = compact_backtest_frame(df, selected_factors)
    df = neutralize_factors(df, selected_factors, mcap_col="circ_mv")
    df = cross_sectional_zscore(df, selected_factors)
    df = apply_factor_direction(df, direction_map)
    df = add_forward_return(df, output_col="ret_5d_actual")
    close_col = resolve_price_columns(df, required=("close",))["close"]
    df["ret_1d"] = df.groupby("ts_code")[close_col].pct_change(fill_method=None)
    return df, selected_factors


def build_inference_sequences(group, factor_cols, seq_len=SEQ_LEN):
    """Build inference windows whose signal date is the final input date."""
    sequences, _, meta = build_sequences_by_stock(
        group, factor_cols, target_col=None, seq_len=seq_len
    )
    return sequences, meta


def predict_scores(df, model, alpha_cols, seq_len=SEQ_LEN):
    """Generate date-aligned predictions independently for each stock."""
    model.eval()
    results = []
    with torch.no_grad():
        for _, group in df.groupby("ts_code", sort=False):
            sequences, meta = build_inference_sequences(group, alpha_cols, seq_len)
            if not sequences:
                continue
            inputs = torch.as_tensor(
                np.asarray(sequences), dtype=torch.float32, device=DEVICE
            )
            predictions = []
            for start in range(0, len(inputs), 512):
                output = model(inputs[start : start + 512]).squeeze(-1)
                predictions.extend(output.detach().cpu().tolist())
            results.append(pd.DataFrame({
                "trade_date": [item[1] for item in meta],
                "ts_code": [item[0] for item in meta],
                "pred_score": predictions,
            }))
    if not results:
        raise ValueError("No valid Transformer prediction sequences were generated")
    return pd.concat(results, ignore_index=True)


def select_portfolio_with_buffer(
    slice_df,
    prev_holdings,
    top_k=TOP_K,
    buffer_k=BUFFER_K,
):
    return _select_portfolio_with_buffer(
        slice_df,
        prev_holdings,
        top_k,
        buffer_k,
        min_replacement_rate=MIN_REPLACEMENT_RATE,
    )


def calculate_daily_ic(prediction_ledger, label):
    """Calculate daily cross-sectional IC from a filtered prediction ledger."""
    daily_ic = prediction_ledger.groupby("trade_date")[
        ["pred_score", "ret_5d_actual"]
    ].apply(
        lambda group: group["pred_score"].corr(
            group["ret_5d_actual"], method="spearman"
        )
        if len(group) > 30 and group["pred_score"].std() > 1e-12
        else np.nan
    ).dropna()
    if daily_ic.empty:
        raise ValueError(f"No valid daily IC observations for {label}")
    return daily_ic


def build_rebalance_ledger(
    prediction_ledger,
    start_date=TEST_START_DATE,
    end_date=None,
    period_name="final_test",
):
    """Build one canonical row per rebalance date without changing formulas."""
    sample = filter_evaluation_period(prediction_ledger, start_date, end_date)
    dates = sorted(sample["trade_date"].unique())[::REBALANCE_PERIOD]
    rows = []
    prev_holdings = None
    equity = [1.0]
    scaled_net_history = []
    previous_scale = 0.0

    for date in dates:
        current = sample[sample["trade_date"] == date].copy()
        if len(current) < TOP_K * 2:
            continue
        holdings = select_portfolio_with_buffer(current, prev_holdings)
        if prev_holdings is None:
            turnover = 2.0
        else:
            changed = len(holdings - prev_holdings) + len(prev_holdings - holdings)
            turnover = changed / max(len(prev_holdings), 1)
        prev_holdings = holdings

        held = current[current["ts_code"].isin(holdings)]
        gross_raw = float(held["ret_5d_actual"].mean())
        net_raw = gross_raw - (turnover / 2.0) * COST_RATE
        benchmark = float(current["ret_5d_actual"].mean())

        scale = 1.0
        if len(scaled_net_history) >= 10:
            realized_vol = np.std(scaled_net_history[-10:]) * np.sqrt(
                252 / REBALANCE_PERIOD
            )
            if realized_vol > 0:
                scale = min(scale, TARGET_VOL / realized_vol)
        drawdown = (max(equity) - equity[-1]) / max(equity)
        if drawdown > MAX_DRAWDOWN_LIMIT:
            scale = min(scale, 0.5)

        turnover_components = calculate_executed_turnover(
            turnover, previous_scale, scale
        )
        transaction_cost = (
            turnover_components["executed_turnover_one_way"] * COST_RATE
        )
        gross = gross_raw * scale
        net = gross - transaction_cost
        scaled_net_history.append(net)
        equity.append(equity[-1] * (1 + net))
        rows.append({
            "period": period_name,
            "trade_date": str(date),
            "gross_return_raw": gross_raw,
            "benchmark_return": benchmark,
            "stock_turnover": turnover,
            "base_transaction_cost": transaction_cost,
            "net_return_raw": net_raw,
            "position_scale": scale,
            **turnover_components,
            "gross_return": gross,
            "net_return": net,
            "holdings_count": len(holdings),
        })
        previous_scale = scale

    if not rows:
        raise ValueError(f"No valid rebalance periods for {period_name}")
    return pd.DataFrame(rows)


def summarize_rebalance_ledger(ledger, daily_ic, period_name):
    """Summarize canonical rebalance rows using the existing report contract."""
    if ledger.empty:
        raise ValueError(f"No valid rebalance periods for {period_name}")
    periods_per_year = 252 / REBALANCE_PERIOD
    gross = ledger["gross_return"].to_numpy(dtype=float)
    net = ledger["net_return"].to_numpy(dtype=float)
    bench = ledger["benchmark_return"].to_numpy(dtype=float)
    dates = ledger["trade_date"].astype(str).tolist()
    gross_curve = np.cumprod(1 + gross)
    net_curve = np.cumprod(1 + net)
    bench_curve = np.cumprod(1 + bench)
    excess = net - bench
    excess_curve = net_curve / bench_curve
    n_periods = len(net)

    def annualized(curve):
        return float(curve[-1] ** (periods_per_year / n_periods) - 1)

    def sharpe(values):
        std = values.std()
        return float(values.mean() / std * np.sqrt(periods_per_year)) if std > 0 else 0.0

    ic_values = np.asarray(daily_ic, dtype=float)
    ic_std = ic_values.std()
    excess_std = excess.std()

    return {
        "period": period_name,
        "start_date": str(dates[0]),
        "end_date": str(dates[-1]),
        "n_periods": n_periods,
        "ann_gross": annualized(gross_curve),
        "ann_net": annualized(net_curve),
        "ann_bench": annualized(bench_curve),
        "sharpe_gross": sharpe(gross),
        "sharpe_net": sharpe(net),
        "IC": float(ic_values.mean()),
        "ICIR": float(ic_values.mean() / ic_std) if ic_std > 0 else 0.0,
        "IR": (
            float(excess.mean() / excess_std * np.sqrt(periods_per_year))
            if excess_std > 0 else 0.0
        ),
        "ann_excess_net": annualized(excess_curve),
        "mdd_gross": max_drawdown_from_curve(gross_curve),
        "mdd_net": max_drawdown_from_curve(net_curve),
        "mdd_excess_net": max_drawdown_from_curve(excess_curve),
        "avg_turnover": float(ledger["stock_turnover"].mean()),
        "_dates": list(dates),
        "_gross_curve": gross_curve,
        "_net_curve": net_curve,
        "_bench_curve": bench_curve,
    }


def run_backtest(
    pred_df,
    full_df,
    start_date=TEST_START_DATE,
    end_date=None,
    label="final_test",
):
    """Run one explicitly labelled validation or final-test segment."""
    merged = pred_df.merge(
        full_df[
            ["trade_date", "ts_code", "ret_5d_actual", "target_exit_date"]
        ],
        on=["trade_date", "ts_code"],
        how="inner",
    ).dropna(subset=["ret_5d_actual"])
    merged = filter_evaluation_period(merged, start_date, end_date)
    daily_ic = calculate_daily_ic(merged, label)
    ledger = build_rebalance_ledger(merged, start_date, end_date, label)
    return summarize_rebalance_ledger(
        ledger,
        daily_ic,
        label,
    )


def _print_period_report(metrics):
    print("\n" + "=" * 64)
    print(f"{metrics['period']} | {metrics['start_date']} ~ {metrics['end_date']}")
    print("=" * 64)
    print(f"Periods: {metrics['n_periods']}")
    print(f"Annualized return (gross/net): {metrics['ann_gross']:.2%} / {metrics['ann_net']:.2%}")
    print(f"Sharpe (gross/net): {metrics['sharpe_gross']:.3f} / {metrics['sharpe_net']:.3f}")
    print(f"Maximum drawdown (gross/net): {metrics['mdd_gross']:.2%} / {metrics['mdd_net']:.2%}")
    print(f"Benchmark annualized return: {metrics['ann_bench']:.2%}")
    print(f"Average two-sided turnover: {metrics['avg_turnover']:.2%}")


def _plot_periods(results):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(results), 1, figsize=(14, 5 * len(results)))
    axes = np.atleast_1d(axes)
    for axis, metrics in zip(axes, results):
        dates = pd.to_datetime(metrics["_dates"])
        axis.plot(dates, metrics["_net_curve"], label="Strategy (Net)")
        axis.plot(dates, metrics["_bench_curve"], label="Benchmark", linestyle="--")
        axis.set_title(metrics["period"])
        axis.grid(True, alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_OUTPUT_PATH, dpi=150)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Rebuild predictions from existing local inputs instead of reusing cache",
    )
    args = parser.parse_args(argv)
    prediction_ledger, _ = load_or_build_prediction_ledger(
        rebuild_cache=args.rebuild_cache
    )
    period_specs = [
        ("validation_2022", VALID_START_DATE, TEST_START_DATE),
        ("final_test_2023_plus", TEST_START_DATE, None),
    ]
    ledgers = []
    results = []
    for period_name, start_date, end_date in period_specs:
        period_predictions = filter_evaluation_period(
            prediction_ledger, start_date, end_date
        )
        daily_ic = calculate_daily_ic(period_predictions, period_name)
        ledger = build_rebalance_ledger(
            period_predictions, start_date, end_date, period_name
        )
        ledgers.append(ledger)
        results.append(
            summarize_rebalance_ledger(ledger, daily_ic, period_name)
        )

    pd.concat(ledgers, ignore_index=True).to_csv(
        LEDGER_OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )
    for result in results:
        _print_period_report(result)
    export = [{key: value for key, value in row.items() if not key.startswith("_")}
              for row in results]
    pd.DataFrame(export).to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )
    _plot_periods(results)


if __name__ == "__main__":
    main()
