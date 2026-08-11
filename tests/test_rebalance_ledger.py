import numpy as np
import pandas as pd
import pytest

from a_share_alpha import backtest
from a_share_alpha.backtest import (
    build_rebalance_ledger,
    calculate_daily_ic,
    run_backtest,
    summarize_rebalance_ledger,
)


def _prediction_panel(start="2023-01-02", periods=11):
    codes = [f"stock{i:03d}" for i in range(100)]
    dates = pd.bdate_range(start, periods=periods).strftime("%Y%m%d").tolist()
    rows = []
    for date_index, date in enumerate(dates):
        for rank, code in enumerate(codes):
            rows.append({
                "trade_date": date,
                "ts_code": code,
                "pred_score": float(rank),
                "ret_5d_actual": rank / 10_000 + date_index / 100_000,
                "target_exit_date": "20230215",
            })
    return pd.DataFrame(rows), dates


def test_rebalance_ledger_records_hand_calculated_first_period():
    predictions, _ = _prediction_panel()

    ledger = build_rebalance_ledger(
        predictions, "20230101", None, "final_test_2023_plus"
    )

    first = ledger.iloc[0]
    expected_gross = np.mean(np.arange(50, 100) / 10_000)
    assert first["holdings_count"] == 50
    assert first["stock_turnover"] == pytest.approx(2.0)
    assert first["base_transaction_cost"] == pytest.approx(0.0015)
    assert first["gross_return_raw"] == pytest.approx(expected_gross)
    assert first["net_return_raw"] == pytest.approx(expected_gross - 0.0015)
    assert first["position_scale"] == pytest.approx(1.0)
    assert first["selection_turnover_one_way"] == pytest.approx(0.0)
    assert first["exposure_resize_turnover"] == pytest.approx(1.0)
    assert first["executed_turnover_one_way"] == pytest.approx(1.0)
    assert first["gross_return"] == pytest.approx(expected_gross)
    assert first["net_return"] == pytest.approx(expected_gross - 0.0015)


def test_rebalance_ledger_charges_scale_down_and_scale_up_turnover():
    predictions, dates = _prediction_panel()
    realized = {dates[0]: -0.20, dates[5]: 0.30, dates[10]: 0.01}
    predictions["ret_5d_actual"] = predictions["trade_date"].map(realized)

    ledger = build_rebalance_ledger(
        predictions, "20230101", None, "final_test_2023_plus"
    )

    assert ledger["position_scale"].tolist() == pytest.approx([1.0, 0.5, 1.0])
    assert ledger["selection_turnover_one_way"].tolist() == pytest.approx(
        [0.0, 0.05, 0.05]
    )
    assert ledger["exposure_resize_turnover"].tolist() == pytest.approx(
        [1.0, 0.5, 0.5]
    )
    assert ledger["executed_turnover_one_way"].tolist() == pytest.approx(
        [1.0, 0.55, 0.55]
    )
    assert ledger["base_transaction_cost"].tolist() == pytest.approx(
        [0.0015, 0.000825, 0.000825]
    )
    assert ledger["net_return"].tolist() == pytest.approx(
        [-0.2015, 0.149175, 0.009175]
    )


def test_rebalance_summary_drawdowns_include_initial_capital():
    ledger = pd.DataFrame({
        "period": ["final_test_2023_plus"] * 2,
        "trade_date": ["20230103", "20230110"],
        "gross_return": [-0.10, 0.05],
        "net_return": [-0.10, 0.05],
        "benchmark_return": [0.0, 0.0],
        "stock_turnover": [2.0, 0.0],
    })

    metrics = summarize_rebalance_ledger(
        ledger, np.array([0.1, 0.2]), "final_test_2023_plus"
    )

    assert metrics["mdd_gross"] == pytest.approx(0.10)
    assert metrics["mdd_net"] == pytest.approx(0.10)
    assert metrics["mdd_excess_net"] == pytest.approx(0.10)


def test_rebalance_ledger_purges_validation_crossing_dates():
    predictions, dates = _prediction_panel("2022-12-15", periods=11)
    predictions.loc[
        predictions["trade_date"].isin(dates[:5]), "target_exit_date"
    ] = "20221230"
    predictions.loc[
        predictions["trade_date"].isin(dates[5:]), "target_exit_date"
    ] = "20230110"

    ledger = build_rebalance_ledger(
        predictions, "20220101", "20230101", "validation_2022"
    )

    assert ledger["trade_date"].tolist() == [dates[0]]


def test_rebalance_ledger_summary_matches_compatibility_backtest():
    predictions, dates = _prediction_panel()
    pred_df = predictions[["trade_date", "ts_code", "pred_score"]]
    full_df = predictions[
        ["trade_date", "ts_code", "ret_5d_actual", "target_exit_date"]
    ]
    legacy = run_backtest(
        pred_df, full_df, "20230101", None, "final_test_2023_plus"
    )
    ledger = build_rebalance_ledger(
        predictions, "20230101", None, "final_test_2023_plus"
    )
    daily_ic = calculate_daily_ic(predictions, "final_test_2023_plus")

    summarized = summarize_rebalance_ledger(
        ledger, daily_ic, "final_test_2023_plus"
    )

    for key, expected in legacy.items():
        if key == "_dates":
            assert summarized[key] == expected
        elif key.startswith("_"):
            np.testing.assert_allclose(summarized[key], expected, rtol=0, atol=0)
        elif isinstance(expected, float):
            assert summarized[key] == pytest.approx(expected, rel=0, abs=0)
        else:
            assert summarized[key] == expected


def test_main_writes_combined_rebalance_ledger(tmp_path, monkeypatch):
    validation, _ = _prediction_panel("2022-01-03", periods=11)
    validation["target_exit_date"] = "20221230"
    final_test, _ = _prediction_panel("2023-01-03", periods=11)
    predictions = pd.concat([validation, final_test], ignore_index=True)
    summary_path = tmp_path / "backtest.csv"
    ledger_path = tmp_path / "rebalance.csv"
    monkeypatch.setattr(backtest, "SUMMARY_OUTPUT_PATH", str(summary_path))
    monkeypatch.setattr(backtest, "LEDGER_OUTPUT_PATH", str(ledger_path))
    monkeypatch.setattr(
        backtest,
        "load_or_build_prediction_ledger",
        lambda rebuild_cache=False: (predictions, {}),
    )
    monkeypatch.setattr(backtest, "_plot_periods", lambda results: None)

    backtest.main([])

    output = pd.read_csv(ledger_path)
    assert output["period"].drop_duplicates().tolist() == [
        "validation_2022",
        "final_test_2023_plus",
    ]
    assert len(output) == 6
