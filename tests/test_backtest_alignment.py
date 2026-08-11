import pandas as pd

from a_share_alpha.backtest import (
    build_inference_sequences,
    compact_backtest_frame,
    run_backtest,
    select_portfolio_with_buffer,
)


def test_inference_sequence_signal_date_is_last_input_date():
    group = pd.DataFrame({
        "ts_code": ["A"] * 4,
        "trade_date": ["20230102", "20230103", "20230104", "20230105"],
        "f1": [1.0, 2.0, 3.0, 4.0],
    })

    sequences, meta = build_inference_sequences(group, ["f1"], seq_len=3)

    assert len(sequences) == 2
    assert meta[0] == ("A", "20230104")


def test_main_backtest_buffer_forces_minimum_replacement():
    previous = {f"old{i}" for i in range(50)}
    ranked = pd.DataFrame({
        "ts_code": [f"old{i}" for i in range(50)] + [f"new{i}" for i in range(10)],
        "pred_score": list(range(200, 150, -1)) + list(range(149, 139, -1)),
    })

    selected = select_portfolio_with_buffer(
        ranked, previous, top_k=50, buffer_k=60
    )

    assert len(selected) == 50
    assert len(selected - previous) >= 5


def test_compact_backtest_frame_keeps_only_inference_inputs():
    frame = pd.DataFrame({
        "ts_code": ["000001.SZ"],
        "trade_date": ["20230103"],
        "circ_mv": [100.0],
        "adj_open": [10.0],
        "adj_close": [10.2],
        "f1": [0.5],
        "unused_factor": [9.9],
        "raw_amount": [1_000.0],
    })

    compact = compact_backtest_frame(frame, ["f1"])

    assert compact.columns.tolist() == [
        "ts_code",
        "trade_date",
        "circ_mv",
        "adj_open",
        "adj_close",
        "f1",
    ]
    assert str(compact["ts_code"].dtype) == "string"
    assert str(compact["trade_date"].dtype) == "string"


def test_run_backtest_exports_ic_and_excess_metrics():
    codes = [f"stock{i:03d}" for i in range(100)]
    dates = [f"202301{day:02d}" for day in range(2, 12)]
    predictions = []
    actuals = []
    for date_index, date in enumerate(dates):
        for rank, code in enumerate(codes):
            score = float(rank)
            predictions.append((date, code, score))
            actuals.append((date, code, score / 10_000 + date_index / 100_000))
    pred_df = pd.DataFrame(
        predictions, columns=["trade_date", "ts_code", "pred_score"]
    )
    full_df = pd.DataFrame(
        actuals, columns=["trade_date", "ts_code", "ret_5d_actual"]
    )
    full_df["target_exit_date"] = "20230201"

    metrics = run_backtest(pred_df, full_df, start_date="20230101", label="test")

    assert metrics["IC"] > 0.99
    assert "ICIR" in metrics
    assert "IR" in metrics
    assert "ann_excess_net" in metrics
    assert "mdd_excess_net" in metrics


def test_run_backtest_excludes_validation_targets_exiting_in_test_period():
    codes = [f"stock{i:03d}" for i in range(100)]
    dates = pd.bdate_range("2022-12-15", periods=11).strftime("%Y%m%d").tolist()
    predictions = []
    actuals = []
    for date_index, date in enumerate(dates):
        exit_date = "20221230" if date_index < 5 else "20230110"
        for rank, code in enumerate(codes):
            predictions.append((date, code, float(rank)))
            actuals.append((date, code, rank / 10_000, exit_date))
    pred_df = pd.DataFrame(
        predictions, columns=["trade_date", "ts_code", "pred_score"]
    )
    full_df = pd.DataFrame(
        actuals,
        columns=[
            "trade_date",
            "ts_code",
            "ret_5d_actual",
            "target_exit_date",
        ],
    )

    metrics = run_backtest(
        pred_df,
        full_df,
        start_date="20220101",
        end_date="20230101",
        label="validation_2022",
    )

    assert metrics["n_periods"] == 1
    assert metrics["end_date"] == dates[0]
