import numpy as np
import pandas as pd
import pytest

from a_share_alpha import research_core
from a_share_alpha.research_core import (
    TEST_START_DATE,
    VALID_START_DATE,
    add_forward_return,
    build_sequences_by_stock,
    common_evaluation_keys,
    filter_evaluation_period,
    select_portfolio_with_buffer,
    split_with_purge,
    validation_ic_statistics,
)


@pytest.mark.parametrize(
    ("stock_turnover", "previous_scale", "current_scale", "expected"),
    [
        (2.0, 0.0, 0.5, (0.0, 0.5, 0.5)),
        (0.4, 1.0, 1.0, (0.2, 0.0, 0.2)),
        (0.4, 1.0, 0.5, (0.1, 0.5, 0.6)),
        (0.4, 0.5, 1.0, (0.1, 0.5, 0.6)),
    ],
)
def test_executed_turnover_includes_selection_and_exposure_resize(
    stock_turnover, previous_scale, current_scale, expected
):
    result = research_core.calculate_executed_turnover(
        stock_turnover, previous_scale, current_scale
    )

    assert tuple(result.values()) == pytest.approx(expected)


def test_max_drawdown_includes_initial_capital():
    result = research_core.max_drawdown_from_curve(np.array([0.90, 0.945]))

    assert result == pytest.approx(0.10)


def test_max_drawdown_uses_later_peak():
    result = research_core.max_drawdown_from_curve(
        np.array([1.10, 0.99, 1.20, 0.96])
    )

    assert result == pytest.approx(0.20)


def test_max_drawdown_is_zero_for_monotonic_wealth():
    result = research_core.max_drawdown_from_curve(np.array([1.05, 1.10, 1.20]))

    assert result == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("curve", "message"),
    [
        (np.array([]), "non-empty"),
        (np.array([[1.0, 0.9]]), "one-dimensional"),
        (np.array([1.0, np.nan]), "finite"),
        (np.array([1.0, 0.0]), "strictly positive"),
    ],
)
def test_max_drawdown_rejects_invalid_wealth_curve(curve, message):
    with pytest.raises(ValueError, match=message):
        research_core.max_drawdown_from_curve(curve)


def test_evaluation_period_purges_targets_crossing_end_boundary():
    panel = pd.DataFrame({
        "trade_date": ["20221220", "20221229", "20221230"],
        "target_exit_date": ["20221228", "20230106", None],
        "value": [1, 2, 3],
    })

    result = filter_evaluation_period(panel, "20220101", "20230101")

    assert result["value"].tolist() == [1]


def test_open_ended_evaluation_requires_observed_exit_date():
    panel = pd.DataFrame({
        "trade_date": ["20221230", "20230103", "20230104"],
        "target_exit_date": ["20230109", "20230110", None],
        "value": [1, 2, 3],
    })

    result = filter_evaluation_period(panel, "20230101")

    assert result["value"].tolist() == [2]


def test_evaluation_period_requires_target_exit_date():
    panel = pd.DataFrame({"trade_date": ["20220103"]})

    with pytest.raises(KeyError, match="target_exit_date"):
        filter_evaluation_period(panel, "20220101", "20230101")


def test_forward_return_uses_adjusted_open_and_records_exit_date():
    dates = pd.bdate_range("2023-01-02", periods=7).strftime("%Y%m%d")
    panel = pd.DataFrame({
        "ts_code": "000001.SZ",
        "trade_date": dates,
        "open": np.arange(10.0, 17.0),
        "adj_open": np.arange(100.0, 107.0),
    })

    out = add_forward_return(panel)

    assert out.loc[0, "target_ret_5d"] == pytest.approx(106.0 / 101.0 - 1.0)
    assert out.loc[0, "target_exit_date"] == dates[6]


def test_split_purges_targets_that_exit_across_boundaries():
    panel = pd.DataFrame({
        "trade_date": ["20211230", "20211231", "20220103", "20221230", "20230103"],
        "target_exit_date": ["20211231", "20220105", "20220110", "20230106", "20230110"],
    })

    train, validation, test = split_with_purge(panel)

    assert train["trade_date"].tolist() == ["20211230"]
    assert (train["target_exit_date"] < VALID_START_DATE).all()
    assert validation["trade_date"].tolist() == ["20220103"]
    assert (validation["target_exit_date"] < TEST_START_DATE).all()
    assert test["trade_date"].tolist() == ["20230103"]


def test_sequence_is_labelled_by_last_input_row():
    panel = pd.DataFrame({
        "ts_code": ["000001.SZ"] * 4,
        "trade_date": ["20230102", "20230103", "20230104", "20230105"],
        "factor": [1.0, 2.0, 3.0, 4.0],
        "target": [0.1, 0.2, 0.3, 0.4],
    })

    sequences, targets, meta = build_sequences_by_stock(
        panel, ["factor"], "target", seq_len=3
    )

    assert len(sequences) == 2
    assert sequences[0].ravel().tolist() == [1.0, 2.0, 3.0]
    assert targets[0] == pytest.approx(0.3)
    assert meta[0] == ("000001.SZ", "20230104")


def _validation_predictions(negative_quarters):
    rows = []
    quarter_dates = ["20220201", "20220503", "20220801", "20221101"]
    for quarter, date in enumerate(quarter_dates, start=1):
        true = np.arange(40, dtype=float)
        pred = -true if quarter in negative_quarters else true
        for i in range(40):
            rows.append({
                "trade_date": date,
                "ts_code": f"{i:06d}.SZ",
                "pred": pred[i],
                "true": true[i],
            })
    return pd.DataFrame(rows)


def test_checkpoint_is_eligible_with_three_positive_quarters():
    stats = validation_ic_statistics(_validation_predictions({4}))

    assert stats["positive_quarters"] == 3
    assert stats["eligible"] is True
    assert np.isfinite(stats["icir"])


def test_checkpoint_is_rejected_with_only_two_positive_quarters():
    stats = validation_ic_statistics(_validation_predictions({3, 4}))

    assert stats["positive_quarters"] == 2
    assert stats["eligible"] is False


def test_buffer_reserves_minimum_slots_for_new_names():
    previous = {f"old{i}" for i in range(10)}
    ranked = pd.DataFrame({
        "ts_code": [f"old{i}" for i in range(10)] + ["new0", "new1"],
        "pred_score": list(range(100, 90, -1)) + [89, 88],
    })

    selected = select_portfolio_with_buffer(
        ranked, previous, top_k=10, buffer_k=12, min_replacement_rate=0.10
    )

    assert len(selected) == 10
    assert len(selected - previous) >= 1
    assert "new0" in selected


def test_common_evaluation_keys_returns_only_shared_stock_dates():
    first = pd.DataFrame({
        "trade_date": ["20230103", "20230103"],
        "ts_code": ["A", "B"],
    })
    second = pd.DataFrame({
        "trade_date": ["20230103", "20230104"],
        "ts_code": ["B", "C"],
    })

    keys = common_evaluation_keys([first, second])

    assert keys.to_dict("records") == [{"trade_date": "20230103", "ts_code": "B"}]
