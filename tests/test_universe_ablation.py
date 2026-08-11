import numpy as np
import pandas as pd
import pytest

from a_share_alpha import backtest, universe_ablation
from a_share_alpha.universe_ablation import (
    attach_point_in_time_market_cap,
    build_universe_scenarios,
    filter_bottom_market_cap,
    load_local_inputs,
    reconcile_canonical_summary,
    run_universe_ablation,
    validate_rebalance_candidate_counts,
)


def _small_attached_inputs():
    prediction_rows = []
    market_rows = []
    for date, offset in [("20220104", 0), ("20220105", 100)]:
        for index in range(10):
            code = f"S{index:02d}"
            prediction_rows.append({
                "trade_date": date,
                "ts_code": code,
                "pred_score": float(index),
                "ret_5d_actual": index / 1000,
                "target_exit_date": "20221230",
            })
            market_rows.append({
                "trade_date": date,
                "ts_code": code,
                "circ_mv": float(offset + index + 1),
            })
    return pd.DataFrame(prediction_rows), pd.DataFrame(market_rows)


def _large_attached_fixture(stock_count=120):
    prediction_rows = []
    market_rows = []
    period_specs = [
        ("2022-01-03", "20221230"),
        ("2023-01-03", "20231229"),
    ]
    for start, exit_date in period_specs:
        dates = pd.bdate_range(start, periods=11).strftime("%Y%m%d")
        for date_index, date in enumerate(dates):
            for stock_index in range(stock_count):
                code = f"S{stock_index:03d}"
                prediction_rows.append({
                    "trade_date": date,
                    "ts_code": code,
                    "pred_score": float(stock_index),
                    "ret_5d_actual": (
                        (stock_index - 60) / 10_000
                        + date_index / 1_000_000
                    ),
                    "target_exit_date": exit_date,
                })
                market_rows.append({
                    "trade_date": date,
                    "ts_code": code,
                    "circ_mv": float(stock_index + 1),
                })
    return attach_point_in_time_market_cap(
        pd.DataFrame(prediction_rows), pd.DataFrame(market_rows)
    )


def test_attach_market_cap_is_one_row_per_prediction_key():
    predictions, market = _small_attached_inputs()

    attached = attach_point_in_time_market_cap(predictions, market)

    assert len(attached) == len(predictions)
    assert attached[["trade_date", "ts_code"]].equals(
        predictions[["trade_date", "ts_code"]]
    )
    assert attached["circ_mv"].notna().all()


def test_attach_market_cap_rejects_duplicate_market_keys():
    predictions, market = _small_attached_inputs()
    market = pd.concat([market, market.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate market-cap keys"):
        attach_point_in_time_market_cap(predictions, market)


def test_attach_market_cap_rejects_duplicate_prediction_keys():
    predictions, market = _small_attached_inputs()
    predictions = pd.concat(
        [predictions, predictions.iloc[[0]]], ignore_index=True
    )

    with pytest.raises(ValueError, match="duplicate prediction keys"):
        attach_point_in_time_market_cap(predictions, market)


def test_attach_market_cap_rejects_unmatched_prediction_keys():
    predictions, market = _small_attached_inputs()

    with pytest.raises(ValueError, match="missing market-data matches"):
        attach_point_in_time_market_cap(predictions, market.iloc[1:])


@pytest.mark.parametrize(
    ("frame_name", "column"),
    [
        ("predictions", "trade_date"),
        ("predictions", "ts_code"),
        ("market", "trade_date"),
        ("market", "ts_code"),
        ("market", "circ_mv"),
    ],
)
def test_attach_market_cap_requires_key_and_value_columns(frame_name, column):
    predictions, market = _small_attached_inputs()
    if frame_name == "predictions":
        predictions = predictions.drop(columns=column)
    else:
        market = market.drop(columns=column)

    with pytest.raises(KeyError, match=column):
        attach_point_in_time_market_cap(predictions, market)


@pytest.mark.parametrize("circ_mv", [0.0, -1.0, np.inf])
def test_attach_market_cap_rejects_illegal_non_null_cap(circ_mv):
    predictions, market = _small_attached_inputs()
    market.loc[0, "circ_mv"] = circ_mv

    with pytest.raises(ValueError, match="finite and positive"):
        attach_point_in_time_market_cap(predictions, market)


def test_filter_removes_exact_daily_bottom_decile():
    predictions, market = _small_attached_inputs()
    attached = attach_point_in_time_market_cap(predictions, market)

    filtered, diagnostics = filter_bottom_market_cap(attached)

    assert filtered.groupby("trade_date").size().tolist() == [9, 9]
    for date in ["20220104", "20220105"]:
        retained = filtered[filtered["trade_date"].eq(date)]
        assert "S00" not in set(retained["ts_code"])
    assert diagnostics["total_excluded_count"].tolist() == [1, 1]
    assert diagnostics["total_excluded_rate"].tolist() == pytest.approx(
        [0.1, 0.1]
    )


def test_filter_uses_ts_code_to_break_market_cap_ties():
    predictions, market = _small_attached_inputs()
    market.loc[market["trade_date"].eq("20220104"), "circ_mv"] = 1.0
    attached = attach_point_in_time_market_cap(predictions, market)

    filtered, _ = filter_bottom_market_cap(attached)

    first_date = filtered[filtered["trade_date"].eq("20220104")]
    assert "S00" not in set(first_date["ts_code"])
    assert set(first_date["ts_code"]) == {f"S{i:02d}" for i in range(1, 10)}


def test_filter_is_independent_across_dates():
    predictions, market = _small_attached_inputs()
    attached = attach_point_in_time_market_cap(predictions, market)
    expected, _ = filter_bottom_market_cap(attached)
    changed = attached.copy()
    changed.loc[changed["trade_date"].eq("20220105"), "circ_mv"] *= 1000

    actual, _ = filter_bottom_market_cap(changed)

    expected_first = expected[expected["trade_date"].eq("20220104")]
    actual_first = actual[actual["trade_date"].eq("20220104")]
    pd.testing.assert_frame_equal(expected_first, actual_first)


def test_filter_excludes_null_cap_and_valid_bottom_decile():
    predictions, market = _small_attached_inputs()
    predictions = pd.concat([
        predictions,
        pd.DataFrame([{
            "trade_date": "20220104",
            "ts_code": "S10",
            "pred_score": 10.0,
            "ret_5d_actual": 0.01,
            "target_exit_date": "20221230",
        }]),
    ], ignore_index=True)
    market = pd.concat([
        market,
        pd.DataFrame([{
            "trade_date": "20220104",
            "ts_code": "S10",
            "circ_mv": np.nan,
        }]),
    ], ignore_index=True)
    attached = attach_point_in_time_market_cap(predictions, market)

    filtered, diagnostics = filter_bottom_market_cap(attached)

    first_date = filtered[filtered["trade_date"].eq("20220104")]
    first_diagnostics = diagnostics[diagnostics["trade_date"].eq("20220104")]
    assert set(first_date["ts_code"]).isdisjoint({"S00", "S10"})
    assert len(first_date) == 9
    assert first_diagnostics["null_cap_excluded_count"].iloc[0] == 1
    assert first_diagnostics["total_excluded_count"].iloc[0] == 2


def test_build_universe_scenarios_returns_ordered_diagnostics():
    predictions, market = _small_attached_inputs()
    attached = attach_point_in_time_market_cap(predictions, market)

    scenarios, diagnostics = build_universe_scenarios(attached)

    assert list(scenarios) == [
        "canonical",
        "exclude_bottom_10pct_circ_mv",
    ]
    assert len(scenarios["canonical"]) == 20
    assert len(scenarios["exclude_bottom_10pct_circ_mv"]) == 18
    canonical = diagnostics[diagnostics["universe"].eq("canonical")]
    filtered = diagnostics[
        diagnostics["universe"].eq("exclude_bottom_10pct_circ_mv")
    ]
    assert canonical["retained_candidate_count"].tolist() == [10, 10]
    assert canonical["total_excluded_count"].tolist() == [0, 0]
    assert canonical["null_cap_excluded_count"].tolist() == [0, 0]
    assert filtered["retained_candidate_count"].tolist() == [9, 9]
    assert filtered["total_excluded_count"].tolist() == [1, 1]


@pytest.mark.parametrize("cutoff", [0, -0.1, 1, 1.1])
def test_build_universe_scenarios_rejects_invalid_cutoff(cutoff):
    predictions, market = _small_attached_inputs()
    attached = attach_point_in_time_market_cap(predictions, market)

    with pytest.raises(ValueError, match="cutoff must be between zero and one"):
        build_universe_scenarios(attached, cutoff=cutoff)


def test_validate_rebalance_candidate_counts_rejects_filtered_shortfall():
    attached = _large_attached_fixture(stock_count=110)
    scenarios, _ = build_universe_scenarios(attached)
    filtered = scenarios["exclude_bottom_10pct_circ_mv"]

    with pytest.raises(ValueError, match="fewer than 100 candidates"):
        validate_rebalance_candidate_counts(
            filtered, "20220101", "20230101", minimum=100
        )


def test_validate_rebalance_candidate_counts_returns_scheduled_dates():
    attached = _large_attached_fixture()
    scenarios, _ = build_universe_scenarios(attached)
    filtered = scenarios["exclude_bottom_10pct_circ_mv"]
    expected = sorted(
        filtered.loc[
            filtered["trade_date"].lt("20230101"), "trade_date"
        ].unique()
    )[::5]

    actual = validate_rebalance_candidate_counts(
        filtered, "20220101", "20230101", minimum=100
    )

    assert actual == expected


def test_run_universe_ablation_builds_four_finite_rows():
    attached = _large_attached_fixture()

    summary, ledger = run_universe_ablation(attached)

    assert summary[["period", "universe"]].to_dict("records") == [
        {"period": "validation_2022", "universe": "canonical"},
        {
            "period": "validation_2022",
            "universe": "exclude_bottom_10pct_circ_mv",
        },
        {"period": "final_test_2023_plus", "universe": "canonical"},
        {
            "period": "final_test_2023_plus",
            "universe": "exclude_bottom_10pct_circ_mv",
        },
    ]
    assert np.isfinite(summary.select_dtypes(include="number")).all().all()
    assert not ledger.duplicated(
        ["period", "universe", "trade_date"]
    ).any()


def test_run_universe_ablation_keeps_dates_and_reports_diagnostics():
    attached = _large_attached_fixture()

    summary, ledger = run_universe_ablation(attached)

    for period in summary["period"].drop_duplicates():
        period_ledger = ledger[ledger["period"].eq(period)]
        canonical_dates = period_ledger.loc[
            period_ledger["universe"].eq("canonical"), "trade_date"
        ].tolist()
        filtered_dates = period_ledger.loc[
            period_ledger["universe"].eq(
                "exclude_bottom_10pct_circ_mv"
            ),
            "trade_date",
        ].tolist()
        assert canonical_dates == filtered_dates

    canonical = summary[summary["universe"].eq("canonical")]
    filtered = summary[
        summary["universe"].eq("exclude_bottom_10pct_circ_mv")
    ]
    assert canonical["avg_candidate_count_before_filter"].tolist() == [
        120.0,
        120.0,
    ]
    assert canonical["avg_retained_candidate_count"].tolist() == [120.0, 120.0]
    assert canonical["avg_total_excluded_count"].tolist() == [0.0, 0.0]
    assert filtered["avg_candidate_count_before_filter"].tolist() == [
        120.0,
        120.0,
    ]
    assert filtered["avg_eligible_cap_candidate_count"].tolist() == [
        120.0,
        120.0,
    ]
    assert filtered["avg_retained_candidate_count"].tolist() == [108.0, 108.0]
    assert filtered["avg_total_excluded_count"].tolist() == [12.0, 12.0]
    assert filtered["avg_total_excluded_rate"].tolist() == pytest.approx(
        [0.1, 0.1]
    )
    assert filtered["avg_null_cap_excluded_count"].tolist() == [0.0, 0.0]
    assert set(summary["st_filter_status"]) == {
        "not_evaluated_historical_status_unavailable"
    }


def _canonical_summary_fixture():
    return pd.DataFrame({
        "period": ["validation_2022", "final_test_2023_plus"],
        "ann_net": [0.1, 0.2],
        "IR": [0.3, 0.4],
        "mdd_net": [0.5, 0.6],
        "ann_excess_net": [0.7, 0.8],
        "avg_turnover": [0.9, 1.0],
    })


def test_reconcile_canonical_summary_accepts_exact_metrics():
    canonical = _canonical_summary_fixture()
    summary = canonical.copy()
    summary["universe"] = "canonical"

    reconcile_canonical_summary(summary, canonical)


@pytest.mark.parametrize(
    "metric",
    ["ann_net", "IR", "mdd_net", "ann_excess_net", "avg_turnover"],
)
def test_reconcile_canonical_summary_rejects_delta_above_tolerance(metric):
    canonical = _canonical_summary_fixture()
    summary = canonical.copy()
    summary["universe"] = "canonical"
    summary.loc[0, metric] += 2e-14

    with pytest.raises(ValueError, match="canonical reconciliation failed"):
        reconcile_canonical_summary(summary, canonical)


def _write_local_fixture_inputs(tmp_path):
    attached = _large_attached_fixture()
    predictions = attached[[
        "trade_date",
        "ts_code",
        "pred_score",
        "ret_5d_actual",
        "target_exit_date",
    ]]
    market = attached[["trade_date", "ts_code", "circ_mv"]]
    prediction_path = tmp_path / "prediction_ledger.parquet"
    market_path = tmp_path / "a_share_daily_full.parquet"
    predictions.to_parquet(prediction_path, index=False)
    market.to_parquet(market_path, index=False)
    return attached, prediction_path, market_path


def test_load_local_inputs_reads_only_local_parquet(tmp_path, monkeypatch):
    attached, prediction_path, market_path = _write_local_fixture_inputs(
        tmp_path
    )
    monkeypatch.setattr(
        universe_ablation, "PREDICTION_LEDGER_PATH", prediction_path
    )
    monkeypatch.setattr(universe_ablation, "MARKET_DATA_PATH", market_path)

    predictions, market = load_local_inputs()

    expected_prediction_keys = attached[["trade_date", "ts_code"]]
    expected_market_keys = attached[["trade_date", "ts_code"]]
    pd.testing.assert_frame_equal(
        predictions[["trade_date", "ts_code"]].reset_index(drop=True),
        expected_prediction_keys.reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        market[["trade_date", "ts_code"]].reset_index(drop=True),
        expected_market_keys.reset_index(drop=True),
    )


def test_main_writes_offline_universe_ablation_outputs(tmp_path, monkeypatch):
    attached, prediction_path, market_path = _write_local_fixture_inputs(
        tmp_path
    )
    expected_summary, _ = run_universe_ablation(attached)
    canonical_path = tmp_path / "backtest_repaired.csv"
    expected_summary[
        expected_summary["universe"].eq("canonical")
    ].to_csv(canonical_path, index=False)
    output_summary = tmp_path / "universe_ablation_repaired.csv"
    output_ledger = tmp_path / "universe_ablation_rebalance_ledger.csv"
    output_png = tmp_path / "universe_ablation_repaired.png"
    monkeypatch.setattr(
        universe_ablation, "PREDICTION_LEDGER_PATH", prediction_path
    )
    monkeypatch.setattr(universe_ablation, "MARKET_DATA_PATH", market_path)
    monkeypatch.setattr(
        universe_ablation, "CANONICAL_SUMMARY_PATH", canonical_path
    )
    monkeypatch.setattr(
        universe_ablation, "OUTPUT_SUMMARY_PATH", output_summary
    )
    monkeypatch.setattr(
        universe_ablation, "OUTPUT_LEDGER_PATH", output_ledger
    )
    monkeypatch.setattr(universe_ablation, "OUTPUT_PNG_PATH", output_png)
    monkeypatch.setattr(
        backtest,
        "load_models",
        lambda: (_ for _ in ()).throw(
            AssertionError("universe ablation must not load a model")
        ),
    )
    prediction_bytes = prediction_path.read_bytes()
    market_bytes = market_path.read_bytes()
    canonical_bytes = canonical_path.read_bytes()

    universe_ablation.main()

    summary = pd.read_csv(output_summary)
    ledger = pd.read_csv(output_ledger)
    assert summary.columns.tolist() == [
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
    assert len(summary) == 4
    assert set(ledger["universe"]) == {
        "canonical",
        "exclude_bottom_10pct_circ_mv",
    }
    assert output_png.exists()
    assert output_png.stat().st_size > 0
    assert prediction_path.read_bytes() == prediction_bytes
    assert market_path.read_bytes() == market_bytes
    assert canonical_path.read_bytes() == canonical_bytes
