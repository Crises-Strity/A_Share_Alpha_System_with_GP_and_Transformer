import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from a_share_alpha import baseline_comparison


FACTORS = ["f1", "f2"]
REAL_SELECTED_FACTORS = [
    "turnover_ma5", "amplitude_ma5", "vol_20d", "amplitude_ma20",
    "turnover_ma20", "vol_5d", "vol_60d", "ma_bias_60", "reversal_20d",
    "ma_bias_20", "mom_60d", "reversal_5d", "turnover_diverge",
    "ma_bias_5", "turnover_abnormal", "intraday_ret",
    "close_position_20d", "vol_price_corr_20d",
]


def _factor_config():
    return {
        "selected_factors": FACTORS,
        "direction_map": {"f1": 1, "f2": -1},
        "selection_start": "20180101",
        "selection_end_exclusive": "20220101",
        "price_convention": "adjusted_ohlc",
        "target_convention": "next_adjusted_open_to_sixth_adjusted_open",
    }


def _cache():
    return pd.DataFrame({
        "trade_date": ["20221220", "20221220", "20230103"],
        "ts_code": ["A", "B", "A"],
        "pred_score": [0.2, -0.1, 0.4],
        "ret_5d_actual": [0.01, -0.02, 0.03],
        "target_exit_date": ["20221228", "20221228", "20230111"],
    })


def _metadata():
    return {
        "schema_version": 1,
        "row_count": 3,
        "first_signal_date": "20221220",
        "last_signal_date": "20230103",
        "selected_factors": FACTORS,
        "sequence_length": 20,
        "training_start": "20180101",
        "validation_start": "20220101",
        "test_start": "20230101",
        "price_convention": "adjusted_ohlc",
        "target_convention": "next_adjusted_open_to_sixth_adjusted_open",
    }


def test_factor_metadata_rejects_selection_using_validation_rows():
    config = _factor_config()
    config["selection_end_exclusive"] = "20230101"

    with pytest.raises(ValueError, match="selection_end_exclusive"):
        baseline_comparison.validate_factor_metadata(config)


def test_transformer_cache_validates_metadata_and_preserves_ordered_keys():
    validated = baseline_comparison.validate_transformer_cache(
        _cache(), _metadata(), _factor_config()
    )

    assert validated[["trade_date", "ts_code"]].to_dict("records") == [
        {"trade_date": "20221220", "ts_code": "A"},
        {"trade_date": "20221220", "ts_code": "B"},
        {"trade_date": "20230103", "ts_code": "A"},
    ]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda frame: pd.concat([frame, frame.iloc[[0]]], ignore_index=True), "Duplicate"),
        (lambda frame: frame.iloc[[1, 0, 2]].reset_index(drop=True), "sorted"),
        (lambda frame: frame.assign(pred_score=[0.2, float("nan"), 0.4]), "finite"),
    ],
)
def test_transformer_cache_rejects_invalid_rows(mutate, message):
    with pytest.raises(ValueError, match=message):
        baseline_comparison.validate_transformer_cache(
            mutate(_cache()), _metadata(), _factor_config()
        )


def test_transformer_cache_rejects_validation_target_crossing_test_boundary():
    cache = _cache()
    cache.loc[0, "target_exit_date"] = "20230103"

    with pytest.raises(ValueError, match="crossing"):
        baseline_comparison.validate_transformer_cache(
            cache, _metadata(), _factor_config()
        )


def test_panel_alignment_requires_exact_cache_keys_returns_and_exit_dates():
    panel = _cache().drop(columns="pred_score").copy()
    panel["f1"] = [1.0, 2.0, 3.0]
    panel["f2"] = [-1.0, -2.0, -3.0]

    aligned = baseline_comparison.align_panel_to_transformer_cache(
        panel, _cache(), FACTORS
    )

    assert aligned[["trade_date", "ts_code"]].equals(
        _cache()[["trade_date", "ts_code"]]
    )
    assert aligned[FACTORS].to_dict("list") == {
        "f1": [1.0, 2.0, 3.0],
        "f2": [-1.0, -2.0, -3.0],
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda panel: panel.iloc[1:].copy(), "Missing panel keys"),
        (
            lambda panel: panel.assign(ret_5d_actual=[0.01, -0.02, 0.031]),
            "return mismatch",
        ),
        (
            lambda panel: panel.assign(
                target_exit_date=["20221228", "20221228", "20230112"]
            ),
            "exit-date mismatch",
        ),
    ],
)
def test_panel_alignment_rejects_incompatible_panel(change, message):
    panel = _cache().drop(columns="pred_score").copy()
    panel["f1"] = [1.0, 2.0, 3.0]
    panel["f2"] = [-1.0, -2.0, -3.0]

    with pytest.raises(ValueError, match=message):
        baseline_comparison.align_panel_to_transformer_cache(
            change(panel), _cache(), FACTORS
        )


def test_common_prediction_keys_rejects_missing_or_reordered_observation():
    base = _cache().rename(columns={"pred_score": "pred"})
    frames = {
        "one": base,
        "two": base.iloc[[0, 2, 1]].reset_index(drop=True),
    }

    with pytest.raises(ValueError, match="identical ordered keys"):
        baseline_comparison.validate_common_prediction_keys(frames)


def _prediction_panel():
    train_dates = pd.bdate_range("2021-09-01", periods=25).strftime("%Y%m%d")
    crossing_date = ["20211230"]
    validation_dates = pd.bdate_range("2022-02-01", periods=5).strftime("%Y%m%d")
    test_dates = pd.bdate_range("2023-02-01", periods=5).strftime("%Y%m%d")
    dates = list(train_dates) + crossing_date + list(validation_dates) + list(test_dates)
    rows = []
    for stock_index, code in enumerate(["A", "B", "C"]):
        for date_index, date in enumerate(dates):
            if date == "20211230":
                exit_date = "20220107"
            elif date < "20220101":
                exit_date = "20211220"
            elif date < "20230101":
                exit_date = "20221220"
            else:
                exit_date = "20231220"
            rows.append({
                "trade_date": date,
                "ts_code": code,
                "f1": float(date_index + stock_index),
                "f2": float(2 * stock_index - date_index / 10),
                "target_ret_5d": float((date_index + 1) * (stock_index - 1)),
                "ret_5d_actual": float((stock_index - 1) / 100 + date_index / 10000),
                "target_exit_date": exit_date,
            })
    return pd.DataFrame(rows).sort_values(["ts_code", "trade_date"]).reset_index(drop=True)


def _prediction_cache(panel):
    cache = panel[panel["trade_date"] >= "20220101"][
        ["trade_date", "ts_code", "ret_5d_actual", "target_exit_date"]
    ].copy()
    cache["pred_score"] = np.linspace(-1.0, 1.0, len(cache))
    return cache.sort_values(["trade_date", "ts_code"]).reset_index(drop=True)


def test_baseline_predictions_are_exactly_four_models_on_cache_keys():
    panel = _prediction_panel()
    cache = _prediction_cache(panel)

    predictions = baseline_comparison.build_baseline_predictions(
        panel, FACTORS, cache
    )

    assert list(predictions) == [
        "Equal-weight factor score",
        "Ridge (cross-sectional)",
        "Ridge (lagged)",
        "Transformer",
    ]
    expected_keys = cache[["trade_date", "ts_code"]].to_dict("records")
    for frame in predictions.values():
        assert frame[["trade_date", "ts_code"]].to_dict("records") == expected_keys
        assert frame["pred"].notna().all()
    expected_equal_weight = (
        panel.merge(cache[["trade_date", "ts_code"]], on=["trade_date", "ts_code"])
        .sort_values(["trade_date", "ts_code"])[FACTORS]
        .mean(axis=1)
        .tolist()
    )
    assert predictions["Equal-weight factor score"]["pred"].tolist() == pytest.approx(
        expected_equal_weight
    )
    assert predictions["Transformer"]["pred"].tolist() == pytest.approx(
        cache["pred_score"].tolist()
    )


def test_ridge_predictions_ignore_validation_test_and_purged_targets():
    panel = _prediction_panel()
    cache = _prediction_cache(panel)
    original = baseline_comparison.build_baseline_predictions(panel, FACTORS, cache)
    changed = panel.copy()
    outside_purged_train = (
        (changed["trade_date"] >= "20220101")
        | (changed["target_exit_date"] >= "20220101")
    )
    changed.loc[outside_purged_train, "target_ret_5d"] += 1_000_000

    repeated = baseline_comparison.build_baseline_predictions(changed, FACTORS, cache)

    for model in ["Ridge (cross-sectional)", "Ridge (lagged)"]:
        assert repeated[model]["pred"].tolist() == pytest.approx(
            original[model]["pred"].tolist(), abs=1e-12
        )


def _portfolio_frame():
    dates = ["20230103", "20230104", "20230105", "20230106", "20230109", "20230110"]
    rows = []
    for date_index, date in enumerate(dates):
        for stock_index in range(100):
            code = f"A{stock_index:02d}"
            if date_index == 5:
                rank = stock_index - 50 if stock_index >= 50 else stock_index + 5
                score = float(100 - rank)
                selected = stock_index < 45 or 50 <= stock_index < 55
                realized_return = 0.02 if selected else 0.0
            else:
                score = float(100 - stock_index)
                realized_return = 0.01 if stock_index < 50 else 0.0
            rows.append({
                "trade_date": date,
                "ts_code": code,
                "pred": score,
                "ret_5d_actual": realized_return,
                "target_exit_date": "20230118",
            })
    return pd.DataFrame(rows)


def test_model_ledger_applies_buffer_minimum_replacement_and_15bps_cost():
    ledger = baseline_comparison.build_model_rebalance_ledger(
        _portfolio_frame(), "model", "final_test_2023_plus"
    )

    assert ledger["trade_date"].tolist() == ["20230103", "20230110"]
    assert ledger["stock_turnover"].tolist() == pytest.approx([2.0, 0.2])
    assert ledger["transaction_cost"].tolist() == pytest.approx([0.0015, 0.00015])
    assert ledger["gross_return"].tolist() == pytest.approx([0.01, 0.02])
    assert ledger["net_return"].tolist() == pytest.approx([0.0085, 0.01985])
    assert ledger["benchmark_return"].tolist() == pytest.approx([0.005, 0.01])
    assert ledger["position_scale"].tolist() == [1.0, 1.0]
    assert ledger["holdings_count"].tolist() == [50, 50]


def test_model_summary_uses_literal_ic_return_and_excess_metrics():
    prediction_rows = []
    for date, sign in [("20230103", 1), ("20230104", -1)]:
        for index in range(40):
            prediction_rows.append({
                "trade_date": date,
                "ts_code": f"A{index:02d}",
                "pred": float(index),
                "ret_5d_actual": float(sign * index),
                "target_exit_date": "20230112",
            })
    predictions = pd.DataFrame(prediction_rows)
    ledger = pd.DataFrame({
        "period": ["final_test_2023_plus"] * 2,
        "model": ["model"] * 2,
        "trade_date": ["20230103", "20230110"],
        "gross_return_raw": [0.01, -0.02],
        "benchmark_return": [0.005, -0.01],
        "stock_turnover": [2.0, 0.2],
        "transaction_cost": [0.0015, 0.00015],
        "gross_return": [0.01, -0.02],
        "net_return": [0.0085, -0.02015],
        "position_scale": [1.0, 1.0],
        "holdings_count": [50, 50],
        "candidate_count": [100, 100],
    })

    result = baseline_comparison.summarize_model_result(
        predictions, ledger, "model", "final_test_2023_plus"
    )

    assert result["n_observations"] == 80
    assert result["n_signal_dates"] == 2
    assert result["n_periods"] == 2
    assert result["IC"] == pytest.approx(0.0, abs=1e-14)
    assert result["ICIR"] == pytest.approx(0.0, abs=1e-14)
    assert result["positive_ic_date_rate"] == pytest.approx(0.5)
    assert result["ann_gross"] == pytest.approx(-0.22768276477066962)
    assert result["ann_net"] == pytest.approx(-0.2589379259098057)
    assert result["ann_bench"] == pytest.approx(-0.11977913269713292)
    assert result["ann_excess_net"] == pytest.approx(-0.1580953126447412)
    assert result["sharpe_net"] == pytest.approx(-2.886799140234996)
    assert result["IR"] == pytest.approx(-3.458631257812083)
    assert result["mdd_net"] == pytest.approx(0.02015)
    assert result["mdd_excess_net"] == pytest.approx(0.010252525252525195)
    assert result["avg_stock_turnover"] == pytest.approx(1.1)
    assert result["total_transaction_cost"] == pytest.approx(0.00165)


def test_baseline_summary_drawdown_includes_initial_capital():
    predictions = pd.DataFrame([
        {
            "trade_date": date,
            "ts_code": f"A{index:02d}",
            "pred": float(index),
            "ret_5d_actual": float(index),
            "target_exit_date": "20230112",
        }
        for date in ["20230103", "20230104"]
        for index in range(40)
    ])
    ledger = pd.DataFrame({
        "period": ["final_test_2023_plus"] * 2,
        "model": ["model"] * 2,
        "trade_date": ["20230103", "20230110"],
        "gross_return": [-0.10, 0.05],
        "net_return": [-0.10, 0.05],
        "benchmark_return": [0.0, 0.0],
        "stock_turnover": [2.0, 0.0],
        "transaction_cost": [0.0, 0.0],
    })

    summary = baseline_comparison.summarize_model_result(
        predictions, ledger, "model", "final_test_2023_plus"
    )

    assert summary["mdd_net"] == pytest.approx(0.10)
    assert summary["mdd_excess_net"] == pytest.approx(0.10)


def test_transformer_reconciliation_rejects_any_metric_difference():
    columns = {
        "period": ["validation_2022", "final_test_2023_plus"],
        "ann_gross": [0.1, 0.2],
        "ann_net": [0.08, 0.18],
        "ann_bench": [0.0, 0.05],
        "ann_excess_net": [0.08, 0.12],
        "sharpe_net": [0.5, 1.0],
        "IR": [0.4, 0.8],
        "mdd_net": [0.2, 0.1],
        "mdd_excess_net": [0.1, 0.05],
        "total_transaction_cost": [0.01, 0.02],
    }
    summary = pd.DataFrame(columns).assign(model="Transformer")
    risk = pd.DataFrame(columns).assign(configuration="Baseline")
    risk["avg_original_stock_turnover"] = [1.0, 0.8]
    summary["avg_stock_turnover"] = [1.0, 0.8]

    baseline_comparison.reconcile_transformer_baseline(summary, risk)
    changed = risk.copy()
    changed.loc[1, "ann_net"] += 1e-10
    with pytest.raises(ValueError, match="ann_net"):
        baseline_comparison.reconcile_transformer_baseline(summary, changed)


def test_run_comparison_produces_two_periods_with_common_rebalance_universe():
    dates = list(pd.bdate_range("2022-02-01", periods=6).strftime("%Y%m%d"))
    dates += list(pd.bdate_range("2023-02-01", periods=6).strftime("%Y%m%d"))
    rows = []
    for date in dates:
        for index in range(100):
            rows.append({
                "trade_date": date,
                "ts_code": f"A{index:03d}",
                "pred": float(index),
                "ret_5d_actual": float(index / 10000),
                "target_exit_date": "20221220" if date < "20230101" else "20231220",
            })
    base = pd.DataFrame(rows).sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
    frames = {
        name: base.assign(pred=base["pred"] + offset)
        for offset, name in enumerate([
            "Equal-weight factor score",
            "Ridge (cross-sectional)",
            "Ridge (lagged)",
            "Transformer",
        ])
    }

    summary, ledger = baseline_comparison.run_baseline_comparison(frames)

    assert len(summary) == 8
    assert set(summary["period"]) == {"validation_2022", "final_test_2023_plus"}
    assert len(ledger) == 16
    assert not ledger.duplicated(["period", "model", "trade_date"]).any()
    for _, period in ledger.groupby("period"):
        expected_dates = period[period["model"] == "Transformer"]["trade_date"].tolist()
        expected_counts = period[period["model"] == "Transformer"]["candidate_count"].tolist()
        for _, model in period.groupby("model"):
            assert model["trade_date"].tolist() == expected_dates
            assert model["candidate_count"].tolist() == expected_counts == [100, 100]


def _offline_main_fixture():
    train_dates = list(pd.bdate_range("2021-09-01", periods=25).strftime("%Y%m%d"))
    validation_dates = list(pd.bdate_range("2022-02-01", periods=6).strftime("%Y%m%d"))
    test_dates = list(pd.bdate_range("2023-02-01", periods=6).strftime("%Y%m%d"))
    rows = []
    for stock_index in range(100):
        for date_index, date in enumerate(train_dates + validation_dates + test_dates):
            rows.append({
                "trade_date": date,
                "ts_code": f"A{stock_index:03d}",
                "f1": float(stock_index + date_index / 100),
                "f2": float(-stock_index / 2 + date_index / 50),
                "target_ret_5d": float(stock_index / 1000 - date_index / 10000),
                "ret_5d_actual": float(stock_index / 10000),
                "target_exit_date": (
                    "20211220" if date < "20220101"
                    else "20221220" if date < "20230101"
                    else "20231220"
                ),
            })
    panel = pd.DataFrame(rows).sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    cache = panel[panel["trade_date"] >= "20220101"][
        ["trade_date", "ts_code", "ret_5d_actual", "target_exit_date"]
    ].copy()
    cache["pred_score"] = cache["ts_code"].str[1:].astype(float)
    cache = cache.sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
    config = _factor_config()
    metadata = _metadata()
    metadata.update({
        "row_count": len(cache),
        "first_signal_date": cache["trade_date"].iloc[0],
        "last_signal_date": cache["trade_date"].iloc[-1],
    })
    return panel, cache, config, metadata


def test_offline_main_uses_cache_and_writes_all_outputs(tmp_path, monkeypatch):
    panel, cache, config, metadata = _offline_main_fixture()
    predictions = baseline_comparison.build_baseline_predictions(panel, FACTORS, cache)
    expected_summary, _ = baseline_comparison.run_baseline_comparison(predictions)
    risk = expected_summary[expected_summary["model"] == "Transformer"].copy()
    risk["configuration"] = "Baseline"
    risk["avg_original_stock_turnover"] = risk["avg_stock_turnover"]

    factor_path = tmp_path / "factor_config.pkl"
    cache_path = tmp_path / "prediction_cache.parquet"
    metadata_path = tmp_path / "prediction_cache.metadata.json"
    risk_path = tmp_path / "risk.csv"
    summary_path = tmp_path / "summary.csv"
    ledger_path = tmp_path / "ledger.csv"
    plot_path = tmp_path / "comparison.png"
    source_path = tmp_path / "market.parquet"
    joblib.dump(config, factor_path)
    cache.to_parquet(cache_path, index=False)
    source_path.write_bytes(b"local market source")
    metadata.update({
        "factor_config_sha256": hashlib.sha256(factor_path.read_bytes()).hexdigest(),
        "source_size": source_path.stat().st_size,
        "source_mtime_ns": source_path.stat().st_mtime_ns,
    })
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    risk.to_csv(risk_path, index=False, encoding="utf-8-sig")

    monkeypatch.setattr(baseline_comparison, "FACTOR_CONFIG_PATH", str(factor_path))
    monkeypatch.setattr(baseline_comparison, "PARQUET_PATH", str(source_path))
    monkeypatch.setattr(baseline_comparison, "CACHE_PATH", str(cache_path), raising=False)
    monkeypatch.setattr(
        baseline_comparison, "CACHE_METADATA_PATH", str(metadata_path), raising=False
    )
    monkeypatch.setattr(baseline_comparison, "RISK_SUMMARY_PATH", str(risk_path), raising=False)
    monkeypatch.setattr(baseline_comparison, "SUMMARY_OUTPUT_PATH", str(summary_path), raising=False)
    monkeypatch.setattr(baseline_comparison, "LEDGER_OUTPUT_PATH", str(ledger_path), raising=False)
    monkeypatch.setattr(baseline_comparison, "PLOT_OUTPUT_PATH", str(plot_path), raising=False)
    monkeypatch.setattr(
        baseline_comparison,
        "prepare_baseline_panel",
        lambda: (panel, FACTORS, config),
        raising=False,
    )
    forbidden = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("checkpoint/model loading is forbidden")
    )
    monkeypatch.setattr(
        baseline_comparison, "load_or_build_prediction_ledger", forbidden, raising=False
    )
    monkeypatch.setattr(baseline_comparison, "load_checkpoint", forbidden, raising=False)
    monkeypatch.setattr(baseline_comparison, "_transformer_predictions", forbidden, raising=False)

    baseline_comparison.main()

    assert summary_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert ledger_path.read_bytes().startswith(b"\xef\xbb\xbf")
    written_summary = pd.read_csv(summary_path, encoding="utf-8-sig")
    written_ledger = pd.read_csv(ledger_path, encoding="utf-8-sig")
    assert len(written_summary) == 8
    assert len(written_ledger) == 16
    assert plot_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_cache_provenance_rejects_changed_local_source(tmp_path):
    factor_path = tmp_path / "factor.pkl"
    source_path = tmp_path / "market.parquet"
    factor_path.write_bytes(b"factor config")
    source_path.write_bytes(b"market source")
    metadata = {
        "factor_config_sha256": hashlib.sha256(factor_path.read_bytes()).hexdigest(),
        "source_size": source_path.stat().st_size,
        "source_mtime_ns": source_path.stat().st_mtime_ns,
    }

    baseline_comparison.validate_cache_provenance(
        metadata, factor_path, source_path
    )
    source_path.write_bytes(b"changed market source")
    with pytest.raises(ValueError, match="source_size"):
        baseline_comparison.validate_cache_provenance(
            metadata, factor_path, source_path
        )


def test_memory_reduced_feature_builder_matches_canonical_selected_factors():
    from a_share_alpha.factor_mining import build_ts_features

    rows = []
    dates = pd.bdate_range("2021-01-01", periods=80).strftime("%Y%m%d")
    for stock_index, code in enumerate(["A", "B"]):
        for date_index, date in enumerate(dates):
            close = 10.0 + stock_index + date_index / 20
            rows.append({
                "trade_date": date,
                "ts_code": code,
                "adj_open": close * (0.99 + date_index / 100000),
                "adj_high": close * 1.02,
                "adj_low": close * 0.98,
                "adj_close": close,
                "turnover_rate": 1.0 + stock_index / 10 + date_index / 100,
                "vol": 1000.0 + stock_index * 10 + date_index,
                "circ_mv": 10000.0 + stock_index * 100,
            })
    raw = pd.DataFrame(rows)

    canonical = build_ts_features(raw.copy())
    reduced = baseline_comparison._build_selected_ts_features(
        raw.copy(), REAL_SELECTED_FACTORS
    )

    for factor in REAL_SELECTED_FACTORS:
        assert reduced[factor].to_numpy() == pytest.approx(
            canonical[factor].to_numpy(), nan_ok=True, abs=1e-14
        )
