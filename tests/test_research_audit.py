import pandas as pd
import pytest

from a_share_alpha.research_audit import (
    build_repair_comparison,
    compute_horizon_integrity,
    repaired_metrics_from_backtest,
)


def test_horizon_integrity_counts_missing_market_sessions():
    panel = pd.DataFrame({
        "ts_code": ["A"] * 5 + ["B"] * 4,
        "trade_date": [
            "20230102", "20230103", "20230104", "20230105", "20230106",
            "20230102", "20230103", "20230105", "20230106",
        ],
    })

    report = compute_horizon_integrity(panel, horizon=1)
    overall = report.set_index("segment").loc["overall"]

    assert overall["valid_samples"] == 5
    assert overall["affected_samples"] == 2
    assert overall["affected_pct"] == pytest.approx(0.4)


def test_comparison_refuses_to_invent_missing_repaired_metrics():
    legacy = pd.DataFrame([{
        "period": "legacy_2022_2025",
        "IC": 0.08,
        "IR": 0.76,
        "ann_net": 0.16,
        "mdd_net": 0.42,
    }])

    with pytest.raises(ValueError, match="repaired metrics"):
        build_repair_comparison(legacy, pd.DataFrame())


def test_repaired_metrics_can_be_read_from_canonical_backtest():
    backtest = pd.DataFrame({
        "period": ["validation_2022", "final_test_2023_plus"],
        "IC": [0.01, 0.02],
        "IR": [0.3, 0.4],
        "ann_net": [0.05, 0.06],
        "mdd_net": [0.2, 0.1],
        "unrelated": [1, 2],
    })

    repaired = repaired_metrics_from_backtest(backtest)

    assert repaired.columns.tolist() == ["period", "IC", "IR", "ann_net", "mdd_net"]
