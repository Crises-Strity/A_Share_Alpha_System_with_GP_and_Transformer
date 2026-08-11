import numpy as np
import pandas as pd
import pytest

from a_share_alpha import risk_ablation
from a_share_alpha.risk_ablation import (
    calculate_executed_turnover,
    reconcile_canonical_ledger,
    run_risk_ablation,
    run_risk_configuration,
    validate_risk_input,
)


COST_RATE = 0.0015


def test_risk_summary_drawdown_includes_initial_capital():
    ledger = pd.DataFrame({
        "period": ["validation_2022"] * 2,
        "trade_date": ["20220103", "20220110"],
        "gross_return_raw": [-0.0985, 0.05],
        "benchmark_return": [0.0, 0.0],
        "stock_turnover": [2.0, 0.0],
        "position_scale": [1.0, 1.0],
        "net_return": [-0.10, 0.05],
    })

    summary, _ = run_risk_configuration(
        ledger, "Baseline", use_vol_target=False, use_dd_stop=False
    )

    assert summary["mdd_net"] == pytest.approx(0.10)
    assert summary["mdd_excess_net"] == pytest.approx(0.10)


def _valid_input():
    rows = []
    for period, dates in [
        ("validation_2022", ["20220104", "20220111"]),
        ("final_test_2023_plus", ["20230103", "20230110"]),
    ]:
        for index, date in enumerate(dates):
            gross = 0.02 if index == 0 else -0.01
            turnover = 2.0 if index == 0 else 0.4
            scale = 1.0 if index == 0 else 0.5
            rows.append({
                "period": period,
                "trade_date": date,
                "gross_return_raw": gross,
                "benchmark_return": 0.005,
                "stock_turnover": turnover,
                "position_scale": scale,
                "selection_turnover_one_way": (
                    0.0 if index == 0 else turnover / 2 * 0.5
                ),
                "exposure_resize_turnover": 1.0 if index == 0 else 0.5,
                "executed_turnover_one_way": 1.0 if index == 0 else 0.6,
                "net_return": (
                    gross * scale
                    - (1.0 if index == 0 else 0.6) * COST_RATE
                ),
            })
    return pd.DataFrame(rows)


def _risk_path_input():
    returns = [
        -0.20,
        -0.02,
        0.12,
        -0.12,
        0.10,
        -0.10,
        0.08,
        -0.08,
        0.06,
        -0.06,
        0.04,
        -0.04,
        0.03,
        -0.03,
    ]
    rows = []
    for period, start in [
        ("validation_2022", "2022-01-03"),
        ("final_test_2023_plus", "2023-01-03"),
    ]:
        dates = pd.bdate_range(start, periods=len(returns)).strftime("%Y%m%d")
        for index, (date, gross) in enumerate(zip(dates, returns)):
            turnover = 2.0 if index == 0 else 0.4
            position_scale = 1.0
            rows.append({
                "period": period,
                "trade_date": date,
                "gross_return_raw": gross,
                "benchmark_return": gross / 4,
                "stock_turnover": turnover,
                "position_scale": position_scale,
                "selection_turnover_one_way": (
                    0.0 if index == 0 else turnover / 2
                ),
                "exposure_resize_turnover": 1.0 if index == 0 else 0.0,
                "executed_turnover_one_way": (
                    1.0 if index == 0 else turnover / 2
                ),
                "net_return": (
                    gross - turnover / 2 * COST_RATE
                ) * position_scale,
            })
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    (
        "stock_turnover",
        "previous_scale",
        "current_scale",
        "expected_selection",
        "expected_resize",
        "expected_executed",
    ),
    [
        (2.0, 0.0, 0.5, 0.0, 0.5, 0.5),
        (0.4, 1.0, 1.0, 0.2, 0.0, 0.2),
        (0.4, 1.0, 0.5, 0.1, 0.5, 0.6),
        (0.4, 0.5, 1.0, 0.1, 0.5, 0.6),
        (0.0, 0.5, 0.5, 0.0, 0.0, 0.0),
    ],
)
def test_calculate_executed_turnover_literal_cases(
    stock_turnover,
    previous_scale,
    current_scale,
    expected_selection,
    expected_resize,
    expected_executed,
):
    result = calculate_executed_turnover(
        stock_turnover, previous_scale, current_scale
    )

    assert result["selection_turnover_one_way"] == pytest.approx(
        expected_selection
    )
    assert result["exposure_resize_turnover"] == pytest.approx(expected_resize)
    assert result["executed_turnover_one_way"] == pytest.approx(
        expected_executed
    )


@pytest.mark.parametrize(
    ("stock_turnover", "previous_scale", "current_scale", "message"),
    [
        (-0.1, 1.0, 1.0, "stock_turnover"),
        (0.1, -0.1, 1.0, "previous_scale"),
        (0.1, 1.0, 1.1, "current_scale"),
        (np.inf, 1.0, 1.0, "finite"),
    ],
)
def test_calculate_executed_turnover_rejects_invalid_inputs(
    stock_turnover, previous_scale, current_scale, message
):
    with pytest.raises(ValueError, match=message):
        calculate_executed_turnover(
            stock_turnover, previous_scale, current_scale
        )


def test_validate_risk_input_accepts_and_preserves_sorted_rows():
    frame = _valid_input()

    result = validate_risk_input(frame)

    pd.testing.assert_frame_equal(result, frame)


@pytest.mark.parametrize(
    "column",
    [
        "period",
        "trade_date",
        "gross_return_raw",
        "benchmark_return",
        "stock_turnover",
        "position_scale",
        "net_return",
    ],
)
def test_validate_risk_input_requires_every_column(column):
    with pytest.raises(KeyError, match=column):
        validate_risk_input(_valid_input().drop(columns=column))


def test_validate_risk_input_requires_both_periods():
    frame = _valid_input().query("period == 'validation_2022'")

    with pytest.raises(ValueError, match="missing periods"):
        validate_risk_input(frame)


def test_validate_risk_input_rejects_duplicate_keys():
    frame = pd.concat([_valid_input(), _valid_input().iloc[[0]]])

    with pytest.raises(ValueError, match="duplicate"):
        validate_risk_input(frame)


def test_validate_risk_input_rejects_unsorted_dates():
    frame = _valid_input()
    frame.iloc[[0, 1]] = frame.iloc[[1, 0]].to_numpy()

    with pytest.raises(ValueError, match="sorted"):
        validate_risk_input(frame)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("gross_return_raw", np.nan, "non-finite"),
        ("stock_turnover", -0.1, "non-negative"),
        ("position_scale", 1.1, "between zero and one"),
    ],
)
def test_validate_risk_input_rejects_invalid_numbers(column, value, message):
    frame = _valid_input()
    frame.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        validate_risk_input(frame)


def test_reconcile_canonical_ledger_accepts_corrected_execution_formula():
    reconcile_canonical_ledger(_valid_input())


def test_reconcile_canonical_ledger_rejects_delta_above_tolerance():
    frame = _valid_input()
    frame.loc[0, "net_return"] += 2e-14

    with pytest.raises(ValueError, match="canonical ledger reconciliation"):
        reconcile_canonical_ledger(frame)


def test_baseline_uses_full_scale_and_legacy_cost_formula():
    period = _risk_path_input().query("period == 'validation_2022'")

    summary, ledger = run_risk_configuration(
        period, "Baseline", use_vol_target=False, use_dd_stop=False
    )

    assert ledger["current_position_scale"].tolist() == pytest.approx(
        [1.0] * len(period)
    )
    expected_cost = period["stock_turnover"].to_numpy() / 2 * COST_RATE
    assert ledger["transaction_cost"].tolist() == pytest.approx(expected_cost)
    assert ledger["net_return"].tolist() == pytest.approx(
        period["gross_return_raw"].to_numpy() - expected_cost
    )
    assert ledger["exposure_resize_turnover"].tolist() == pytest.approx(
        [1.0] + [0.0] * (len(period) - 1)
    )
    assert summary["volatility_active_periods"] == 0
    assert summary["drawdown_active_periods"] == 0
    assert summary["risk_scaled_periods"] == 0


def test_drawdown_rule_uses_equity_before_current_return():
    period = _risk_path_input().query("period == 'validation_2022'")

    _, ledger = run_risk_configuration(
        period, "DD-only", use_vol_target=False, use_dd_stop=True
    )

    assert ledger.iloc[0]["current_position_scale"] == pytest.approx(1.0)
    assert not bool(ledger.iloc[0]["drawdown_active"])
    assert ledger.iloc[1]["drawdown_before"] > 0.15
    assert bool(ledger.iloc[1]["drawdown_active"])
    assert ledger.iloc[1]["current_position_scale"] == pytest.approx(0.5)
    assert ledger.iloc[1]["exposure_resize_turnover"] == pytest.approx(0.5)


def test_volatility_rule_waits_for_ten_prior_returns():
    period = _risk_path_input().query("period == 'validation_2022'")

    _, ledger = run_risk_configuration(
        period, "Vol-only", use_vol_target=True, use_dd_stop=False
    )

    assert ledger.iloc[:10]["current_position_scale"].tolist() == pytest.approx(
        [1.0] * 10
    )
    assert ledger.iloc[10]["realized_volatility"] > 0.15
    assert bool(ledger.iloc[10]["volatility_active"])
    assert ledger.iloc[10]["current_position_scale"] < 1.0


def test_current_return_cannot_change_current_volatility_scale():
    period = _risk_path_input().query(
        "period == 'validation_2022'"
    ).reset_index(drop=True)
    changed = period.copy()
    changed.loc[10, "gross_return_raw"] = 0.90
    changed.loc[10, "net_return"] = (
        changed.loc[10, "gross_return_raw"]
        - changed.loc[10, "stock_turnover"] / 2 * COST_RATE
    )

    _, original_ledger = run_risk_configuration(
        period, "Vol-only", use_vol_target=True, use_dd_stop=False
    )
    _, changed_ledger = run_risk_configuration(
        changed, "Vol-only", use_vol_target=True, use_dd_stop=False
    )

    assert changed_ledger.iloc[10]["current_position_scale"] == pytest.approx(
        original_ledger.iloc[10]["current_position_scale"]
    )


def test_run_risk_ablation_builds_eight_finite_rows_on_common_dates():
    summary, ledger = run_risk_ablation(_risk_path_input())

    assert summary[["period", "configuration"]].to_dict("records") == [
        {"period": period, "configuration": configuration}
        for period in ["validation_2022", "final_test_2023_plus"]
        for configuration in ["Baseline", "Vol-only", "DD-only", "Full"]
    ]
    assert np.isfinite(summary.select_dtypes(include="number")).all().all()
    assert not ledger.duplicated(
        ["period", "configuration", "trade_date"]
    ).any()
    for period in summary["period"].drop_duplicates():
        period_ledger = ledger[ledger["period"].eq(period)]
        date_lists = [
            group["trade_date"].tolist()
            for _, group in period_ledger.groupby("configuration", sort=False)
        ]
        assert all(dates == date_lists[0] for dates in date_lists[1:])
    assert (ledger.loc[
        ledger["current_position_scale"].ne(
            ledger["previous_position_scale"]
        ),
        "exposure_resize_turnover",
    ] > 0).all()


def test_run_risk_configuration_rejects_unknown_name():
    period = _risk_path_input().query("period == 'validation_2022'")

    with pytest.raises(ValueError, match="unknown risk configuration"):
        run_risk_configuration(
            period, "Unknown", use_vol_target=False, use_dd_stop=False
        )


def test_main_writes_offline_risk_ablation_outputs(tmp_path, monkeypatch):
    input_path = tmp_path / "rebalance_ledger_repaired.csv"
    output_summary = tmp_path / "risk_ablation_repaired.csv"
    output_ledger = tmp_path / "risk_ablation_ledger_repaired.csv"
    output_png = tmp_path / "risk_ablation_repaired.png"
    _risk_path_input().to_csv(input_path, index=False)
    monkeypatch.setattr(risk_ablation, "INPUT_LEDGER_PATH", input_path)
    monkeypatch.setattr(risk_ablation, "OUTPUT_SUMMARY_PATH", output_summary)
    monkeypatch.setattr(risk_ablation, "OUTPUT_LEDGER_PATH", output_ledger)
    monkeypatch.setattr(risk_ablation, "OUTPUT_PNG_PATH", output_png)
    monkeypatch.setattr(
        risk_ablation,
        "load_models",
        lambda: (_ for _ in ()).throw(
            AssertionError("risk ablation must not load a model")
        ),
        raising=False,
    )
    input_bytes = input_path.read_bytes()

    risk_ablation.main()

    summary = pd.read_csv(output_summary)
    ledger = pd.read_csv(output_ledger)
    assert summary.columns.tolist() == [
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
    assert len(summary) == 8
    assert len(ledger) == len(_risk_path_input()) * 4
    assert set(ledger["configuration"]) == {
        "Baseline",
        "Vol-only",
        "DD-only",
        "Full",
    }
    assert output_png.exists()
    assert output_png.stat().st_size > 0
    assert input_path.read_bytes() == input_bytes
