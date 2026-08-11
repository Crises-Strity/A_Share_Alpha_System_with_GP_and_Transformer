import numpy as np
import pandas as pd
import pytest

from a_share_alpha import cost_sensitivity
from a_share_alpha.cost_sensitivity import (
    apply_cost_scenario,
    build_cost_sensitivity,
    summarize_cost_scenario,
    validate_rebalance_ledger,
)


REQUIRED_COLUMNS = [
    "period",
    "trade_date",
    "gross_return_raw",
    "benchmark_return",
    "stock_turnover",
    "position_scale",
    "executed_turnover_one_way",
    "net_return",
]


def _period_rows(period, dates):
    return [
        {
            "period": period,
            "trade_date": dates[0],
            "gross_return_raw": 0.02,
            "benchmark_return": 0.01,
            "stock_turnover": 2.0,
            "position_scale": 1.0,
            "executed_turnover_one_way": 1.0,
            "net_return": 0.0185,
        },
        {
            "period": period,
            "trade_date": dates[1],
            "gross_return_raw": -0.01,
            "benchmark_return": 0.0,
            "stock_turnover": 1.0,
            "position_scale": 0.5,
            "executed_turnover_one_way": 0.75,
            "net_return": -0.006125,
        },
    ]


def _valid_ledger():
    rows = _period_rows("validation_2022", ["20220103", "20220110"])
    rows += _period_rows(
        "final_test_2023_plus", ["20230103", "20230110"]
    )
    return pd.DataFrame(rows)


def test_apply_cost_scenario_uses_executed_turnover_on_fixed_scale_path():
    period = _valid_ledger().query("period == 'validation_2022'")

    scenario = apply_cost_scenario(period, 25)

    assert scenario["scenario_transaction_cost"].tolist() == pytest.approx(
        [0.0025, 0.001875]
    )
    assert scenario["scenario_net_return_raw"].tolist() == pytest.approx(
        [0.0175, -0.011875]
    )
    assert scenario["scenario_net_return"].tolist() == pytest.approx(
        [0.0175, -0.006875]
    )


def test_summarize_cost_scenario_matches_literal_fixture():
    period = _valid_ledger().query("period == 'validation_2022'")
    scenario = apply_cost_scenario(period, 25)

    metrics = summarize_cost_scenario(scenario, 25)

    assert metrics["period"] == "validation_2022"
    assert metrics["cost_bps"] == 25
    assert metrics["n_periods"] == 2
    assert metrics["start_date"] == "20220103"
    assert metrics["end_date"] == "20220110"
    assert metrics["avg_turnover"] == pytest.approx(1.5)
    assert metrics["ann_net"] == pytest.approx(0.30126568597110825)
    assert metrics["sharpe_net"] == pytest.approx(3.094564809621338)
    assert metrics["IR"] == pytest.approx(0.30866503216171975)
    assert metrics["mdd_net"] == pytest.approx(0.006874999999999962)
    assert metrics["ann_excess_net"] == pytest.approx(0.012668633682230812)


def test_cost_scenario_drawdown_includes_initial_capital():
    scenario = pd.DataFrame({
        "period": ["validation_2022"] * 2,
        "trade_date": ["20220103", "20220110"],
        "scenario_net_return": [-0.10, 0.05],
        "benchmark_return": [0.0, 0.0],
        "stock_turnover": [2.0, 0.0],
    })

    metrics = summarize_cost_scenario(scenario, 15)

    assert metrics["mdd_net"] == pytest.approx(0.10)


@pytest.mark.parametrize("column", REQUIRED_COLUMNS)
def test_validate_rebalance_ledger_requires_every_column(column):
    frame = _valid_ledger().drop(columns=column)

    with pytest.raises(KeyError, match=column):
        validate_rebalance_ledger(frame)


def test_validate_rebalance_ledger_requires_both_periods():
    frame = _valid_ledger().query("period == 'validation_2022'")

    with pytest.raises(ValueError, match="missing periods"):
        validate_rebalance_ledger(frame)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_validate_rebalance_ledger_rejects_invalid_numbers(value):
    frame = _valid_ledger()
    frame.loc[0, "gross_return_raw"] = value

    with pytest.raises(ValueError, match="non-finite"):
        validate_rebalance_ledger(frame)


@pytest.mark.parametrize("column", ["stock_turnover", "position_scale"])
def test_validate_rebalance_ledger_rejects_negative_inputs(column):
    frame = _valid_ledger()
    frame.loc[0, column] = -0.1

    with pytest.raises(ValueError, match="non-negative"):
        validate_rebalance_ledger(frame)


def test_validate_rebalance_ledger_rejects_duplicate_period_dates():
    frame = pd.concat([_valid_ledger(), _valid_ledger().iloc[[0]]])

    with pytest.raises(ValueError, match="duplicate"):
        validate_rebalance_ledger(frame)


def test_validate_rebalance_ledger_requires_two_rows_per_period():
    frame = _valid_ledger().drop(index=0)

    with pytest.raises(ValueError, match="at least two"):
        validate_rebalance_ledger(frame)


@pytest.mark.parametrize("scenarios", [(-1, 15), (0, 15, 15)])
def test_build_cost_sensitivity_rejects_invalid_scenarios(scenarios):
    with pytest.raises(ValueError, match="cost scenarios"):
        build_cost_sensitivity(_valid_ledger(), scenarios)


def test_build_cost_sensitivity_adds_monotonic_relative_metrics():
    output = build_cost_sensitivity(_valid_ledger())

    assert output[["period", "cost_bps"]].to_dict("records") == [
        {"period": "validation_2022", "cost_bps": cost}
        for cost in [0, 15, 25, 35]
    ] + [
        {"period": "final_test_2023_plus", "cost_bps": cost}
        for cost in [0, 15, 25, 35]
    ]
    for _, period in output.groupby("period", sort=False):
        assert period.iloc[0]["ann_cost_drag_vs_0bps"] == pytest.approx(0.0)
        assert period.loc[
            period["cost_bps"] == 15, "ann_net_delta_vs_15bps"
        ].iloc[0] == pytest.approx(0.0)
        assert period["ann_cost_drag_vs_0bps"].is_monotonic_increasing
        assert period["ann_net"].is_monotonic_decreasing


def test_main_writes_summary_csv_and_nonempty_chart(tmp_path, monkeypatch):
    ledger_path = tmp_path / "rebalance_ledger_repaired.csv"
    output_csv = tmp_path / "cost_sensitivity_repaired.csv"
    output_png = tmp_path / "cost_sensitivity_repaired.png"
    _valid_ledger().to_csv(ledger_path, index=False)
    monkeypatch.setattr(cost_sensitivity, "REBALANCE_LEDGER_PATH", ledger_path)
    monkeypatch.setattr(cost_sensitivity, "OUTPUT_CSV_PATH", output_csv)
    monkeypatch.setattr(cost_sensitivity, "OUTPUT_PNG_PATH", output_png)

    cost_sensitivity.main()

    result = pd.read_csv(output_csv)
    assert result.columns.tolist() == [
        "period",
        "cost_bps",
        "n_periods",
        "start_date",
        "end_date",
        "ann_net",
        "sharpe_net",
        "IR",
        "mdd_net",
        "ann_excess_net",
        "avg_turnover",
        "ann_cost_drag_vs_0bps",
        "ann_net_delta_vs_15bps",
    ]
    assert len(result) == 8
    assert output_png.exists()
    assert output_png.stat().st_size > 0
