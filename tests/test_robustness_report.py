import numpy as np
import pandas as pd
import pytest

try:
    from a_share_alpha import robustness_report
except ModuleNotFoundError:
    robustness_report = None


def _ledger():
    rows = []
    for year in range(2022, 2026):
        period = (
            "validation_2022" if year == 2022 else "final_test_2023_plus"
        )
        for suffix, net, benchmark in [
            ("0103", 0.02, 0.01),
            ("0110", -0.005, 0.00),
        ]:
            rows.append({
                "period": period,
                "trade_date": f"{year}{suffix}",
                "net_return": net,
                "benchmark_return": benchmark,
                "stock_turnover": 0.4,
            })
    return pd.DataFrame(rows)


def _predictions():
    rows = []
    for year in range(2022, 2026):
        for suffix in ["0103", "0110"]:
            for rank in range(40):
                rows.append({
                    "trade_date": f"{year}{suffix}",
                    "ts_code": f"stock{rank:03d}",
                    "pred_score": float(rank),
                    "ret_5d_actual": float(rank),
                })
    return pd.DataFrame(rows)


def test_robustness_report_module_is_available():
    assert robustness_report is not None


def test_yearly_summary_uses_calendar_year_and_geometric_excess():
    yearly, _ = robustness_report.build_robustness_reports(
        _ledger(), _predictions(), n_bootstrap=20, seed=7
    )

    row = yearly.query("year == 2022").iloc[0]
    periods_per_year = 252 / 5
    expected_net = ((1.02 * 0.995) ** (periods_per_year / 2)) - 1
    expected_benchmark = ((1.01 * 1.00) ** (periods_per_year / 2)) - 1
    expected_excess = (
        ((1.02 * 0.995) / (1.01 * 1.00)) ** (periods_per_year / 2)
    ) - 1
    assert yearly["year"].tolist() == [2022, 2023, 2024, 2025]
    assert row["research_period"] == "validation_2022"
    assert row["n_periods"] == 2
    assert row["n_signal_dates"] == 2
    assert row["IC"] == pytest.approx(1.0)
    assert row["ann_net"] == pytest.approx(expected_net)
    assert row["ann_bench"] == pytest.approx(expected_benchmark)
    assert row["ann_excess_net"] == pytest.approx(expected_excess)
    assert row["avg_turnover"] == pytest.approx(0.4)


def test_circular_block_indices_are_deterministic_and_contiguous():
    first = robustness_report.circular_block_bootstrap_indices(
        n_observations=5, block_length=2, n_draws=3, seed=7
    )
    second = robustness_report.circular_block_bootstrap_indices(
        n_observations=5, block_length=2, n_draws=3, seed=7
    )

    np.testing.assert_array_equal(first, second)
    assert first.shape == (3, 5)
    for draw in first:
        assert all(
            (draw[index + 1] - draw[index]) % 5 == 1
            for index in [0, 2]
        )


def test_bootstrap_report_is_deterministic_and_preserves_positive_signal():
    _, first = robustness_report.build_robustness_reports(
        _ledger(), _predictions(), n_bootstrap=50, seed=11
    )
    _, second = robustness_report.build_robustness_reports(
        _ledger(), _predictions(), n_bootstrap=50, seed=11
    )

    pd.testing.assert_frame_equal(first, second)
    assert first["period"].tolist() == [
        "validation_2022",
        "final_test_2023_plus",
    ]
    assert (first["ann_excess_positive_probability"] == 1.0).all()
    assert (first["IC_ci_low"] == 1.0).all()
    assert (first["IC_ci_high"] == 1.0).all()
    for prefix in ["ann_excess_net", "IR", "IC"]:
        assert (first[f"{prefix}_ci_low"] <= first[f"{prefix}_ci_high"]).all()
        assert np.isfinite(first[f"{prefix}_estimate"]).all()


def test_robustness_report_rejects_duplicate_keys():
    ledger = pd.concat([_ledger(), _ledger().iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate"):
        robustness_report.build_robustness_reports(
            ledger, _predictions(), n_bootstrap=10
        )


def test_main_writes_offline_csvs_and_chart(tmp_path, monkeypatch):
    ledger_path = tmp_path / "rebalance.csv"
    prediction_path = tmp_path / "predictions.parquet"
    yearly_path = tmp_path / "yearly.csv"
    bootstrap_path = tmp_path / "bootstrap.csv"
    chart_path = tmp_path / "robustness.png"
    _ledger().to_csv(ledger_path, index=False)
    _predictions().to_parquet(prediction_path, index=False)
    monkeypatch.setattr(robustness_report, "LEDGER_PATH", ledger_path)
    monkeypatch.setattr(robustness_report, "PREDICTION_PATH", prediction_path)
    monkeypatch.setattr(robustness_report, "YEARLY_OUTPUT_PATH", yearly_path)
    monkeypatch.setattr(
        robustness_report, "BOOTSTRAP_OUTPUT_PATH", bootstrap_path
    )
    monkeypatch.setattr(robustness_report, "CHART_OUTPUT_PATH", chart_path)
    monkeypatch.setattr(robustness_report, "N_BOOTSTRAP", 20)

    robustness_report.main()

    yearly = pd.read_csv(yearly_path)
    bootstrap = pd.read_csv(bootstrap_path)
    assert len(yearly) == 4
    assert len(bootstrap) == 2
    assert yearly_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert bootstrap_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert chart_path.stat().st_size > 0
