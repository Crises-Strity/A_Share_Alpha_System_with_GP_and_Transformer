import warnings

import numpy as np
import pandas as pd

from a_share_alpha import factor_mining


def _selection_panel():
    rows = []
    rng = np.random.default_rng(42)
    for date in ["20211001", "20211101", "20220201", "20220503"]:
        future = np.arange(40, dtype=float)
        is_training = date < "20220101"
        train_factor = future if is_training else rng.permutation(future)
        validation_only = rng.permutation(future) if is_training else future
        for i in range(40):
            rows.append({
                "trade_date": date,
                "target_exit_date": date,
                "ts_code": f"{i:06d}.SZ",
                "target_ret_5d": future[i],
                "train_factor": train_factor[i],
                "validation_only_factor": validation_only[i],
            })
    return pd.DataFrame(rows)


def test_factor_selection_uses_training_period_only(monkeypatch):
    monkeypatch.setattr(
        factor_mining,
        "ALL_ALPHA_COLS",
        ["train_factor", "validation_only_factor"],
    )
    monkeypatch.setattr(factor_mining, "IC_THRESHOLD", 0.20)
    builder = factor_mining.AlphaFactorBuilder("unused")
    builder.raw_data = _selection_panel()

    builder.evaluate_and_select(save=False)

    assert builder.selected_factors == ["train_factor"]
    assert builder.direction_map["train_factor"] == 1


def test_feature_build_emits_no_groupby_apply_future_warning(monkeypatch):
    dates = pd.bdate_range("2023-01-02", periods=25).strftime("%Y%m%d")
    panel = pd.DataFrame({
        "ts_code": ["A"] * 25 + ["B"] * 25,
        "trade_date": list(dates) * 2,
        "open": np.tile(np.arange(10.0, 35.0), 2),
        "high": np.tile(np.arange(11.0, 36.0), 2),
        "low": np.tile(np.arange(9.0, 34.0), 2),
        "close": np.tile(np.arange(10.5, 35.5), 2),
        "adj_open": np.tile(np.arange(100.0, 125.0), 2),
        "adj_high": np.tile(np.arange(101.0, 126.0), 2),
        "adj_low": np.tile(np.arange(99.0, 124.0), 2),
        "adj_close": np.tile(np.arange(100.5, 125.5), 2),
        "vol": np.tile(np.arange(1000.0, 1025.0), 2),
        "turnover_rate": 1.0,
    })

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        factor_mining.build_ts_features(panel)

    assert not [item for item in caught if issubclass(item.category, FutureWarning)]
