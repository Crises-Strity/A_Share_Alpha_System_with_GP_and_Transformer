import pandas as pd
import pytest

from a_share_alpha import excess_metrics


def test_excess_drawdowns_include_initial_capital():
    ledger = pd.DataFrame({
        "period": ["validation_2022"] * 2,
        "trade_date": ["20220103", "20220110"],
        "net_return": [-0.10, 0.05],
        "benchmark_return": [0.0, 0.0],
        "stock_turnover": [2.0, 0.0],
    })

    metrics = excess_metrics.compute_excess_metrics(ledger)

    assert metrics["mdd_net"] == pytest.approx(0.10)
    assert metrics["mdd_excess_net"] == pytest.approx(0.10)


def _rebalance_rows(period, dates):
    net = [0.02, -0.01]
    benchmark = [0.01, 0.0]
    return [
        {
            "period": period,
            "trade_date": date,
            "gross_return_raw": net[index],
            "benchmark_return": benchmark[index],
            "stock_turnover": 1.0,
            "base_transaction_cost": 0.0,
            "net_return_raw": net[index],
            "position_scale": 1.0,
            "gross_return": net[index],
            "net_return": net[index],
            "holdings_count": 50,
        }
        for index, date in enumerate(dates)
    ]


def test_excess_report_reads_only_canonical_rebalance_ledger(monkeypatch, tmp_path):
    rows = _rebalance_rows("validation_2022", ["20220103", "20220110"])
    rows += _rebalance_rows(
        "final_test_2023_plus", ["20230103", "20230110"]
    )
    ledger_path = tmp_path / "rebalance_ledger_repaired.csv"
    pd.DataFrame(rows).to_csv(ledger_path, index=False)
    monkeypatch.setattr(
        excess_metrics, "REBALANCE_LEDGER_PATH", str(ledger_path)
    )
    output_path = tmp_path / "excess_metrics.csv"
    monkeypatch.setattr(excess_metrics, "OUTPUT_PATH", str(output_path))

    excess_metrics.main()

    output = pd.read_csv(output_path)
    assert output["period"].tolist() == [
        "validation_2022",
        "final_test_2023_plus",
    ]
    for _, row in output.iterrows():
        assert row["n_periods"] == 2
        assert row["tracking_error"] == pytest.approx(0.0709929573971954)
        assert row["IR"] == pytest.approx(0.0)
        assert row["ann_excess_net"] == pytest.approx(-0.004978160824525291)
        assert row["mdd_excess_net"] == pytest.approx(0.01)
        assert row["excess_win_rate"] == pytest.approx(0.5)
