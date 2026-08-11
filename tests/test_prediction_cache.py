import hashlib

import numpy as np
import pandas as pd
import pytest

from a_share_alpha import backtest
from a_share_alpha.backtest import (
    build_prediction_cache_contract,
    load_or_build_prediction_ledger,
    read_prediction_cache,
    validate_prediction_cache_contract,
    validate_prediction_ledger,
    write_prediction_cache,
)


def _contract_inputs(tmp_path, monkeypatch):
    factor_path = tmp_path / "factor_config.pkl"
    checkpoint_path = tmp_path / "transformer_alpha.pth"
    source_path = tmp_path / "market.parquet"
    factor_path.write_bytes(b"factor-config")
    checkpoint_path.write_bytes(b"checkpoint")
    source_path.write_bytes(b"local-market-data")
    monkeypatch.setattr(backtest, "FACTOR_CONFIG_PATH", str(factor_path))
    monkeypatch.setattr(backtest, "TRANSFORMER_MODEL_PATH", str(checkpoint_path))
    monkeypatch.setattr(backtest, "PARQUET_PATH", str(source_path))
    factor_config = {"selected_factors": ["f1", "f2"]}
    checkpoint_metadata = {
        "sequence_length": 20,
        "price_convention": "adjusted_ohlc",
        "target_convention": "next_adjusted_open_to_sixth_adjusted_open",
    }
    return factor_config, checkpoint_metadata, source_path


def test_prediction_cache_contract_fingerprints_local_inputs(tmp_path, monkeypatch):
    factor_config, checkpoint_metadata, source_path = _contract_inputs(
        tmp_path, monkeypatch
    )

    contract = build_prediction_cache_contract(factor_config, checkpoint_metadata)

    assert contract == {
        "schema_version": 1,
        "factor_config_sha256": hashlib.sha256(b"factor-config").hexdigest(),
        "checkpoint_sha256": hashlib.sha256(b"checkpoint").hexdigest(),
        "source_size": len(b"local-market-data"),
        "source_mtime_ns": source_path.stat().st_mtime_ns,
        "selected_factors": ["f1", "f2"],
        "sequence_length": 20,
        "training_start": "20180101",
        "validation_start": "20220101",
        "test_start": "20230101",
        "price_convention": "adjusted_ohlc",
        "target_convention": "next_adjusted_open_to_sixth_adjusted_open",
    }


@pytest.mark.parametrize(
    "field",
    [
        "factor_config_sha256",
        "checkpoint_sha256",
        "source_size",
        "source_mtime_ns",
        "selected_factors",
        "sequence_length",
        "validation_start",
        "test_start",
        "price_convention",
        "target_convention",
    ],
)
def test_prediction_cache_contract_rejects_stale_fields(field):
    expected = {
        "schema_version": 1,
        "factor_config_sha256": "factor",
        "checkpoint_sha256": "checkpoint",
        "source_size": 10,
        "source_mtime_ns": 20,
        "selected_factors": ["f1"],
        "sequence_length": 20,
        "training_start": "20180101",
        "validation_start": "20220101",
        "test_start": "20230101",
        "price_convention": "adjusted_ohlc",
        "target_convention": "target-v1",
    }
    actual = dict(expected)
    actual[field] = "changed"

    with pytest.raises(ValueError, match="stale prediction cache"):
        validate_prediction_cache_contract(actual, expected)


def _valid_prediction_ledger():
    return pd.DataFrame({
        "trade_date": ["20230104", "20221220", "20230103"],
        "ts_code": ["C", "A", "B"],
        "pred_score": [0.3, 0.1, 0.2],
        "ret_5d_actual": [0.03, 0.01, 0.02],
        "target_exit_date": ["20230112", "20221228", "20230111"],
    })


def test_prediction_ledger_is_validated_and_sorted():
    result = validate_prediction_ledger(_valid_prediction_ledger())

    assert result[["trade_date", "ts_code"]].to_dict("records") == [
        {"trade_date": "20221220", "ts_code": "A"},
        {"trade_date": "20230103", "ts_code": "B"},
        {"trade_date": "20230104", "ts_code": "C"},
    ]


def test_prediction_ledger_rejects_duplicate_keys():
    frame = pd.concat([_valid_prediction_ledger()] * 2, ignore_index=True)

    with pytest.raises(ValueError, match="duplicate prediction keys"):
        validate_prediction_ledger(frame)


@pytest.mark.parametrize("column", ["pred_score", "ret_5d_actual"])
def test_prediction_ledger_rejects_non_finite_values(column):
    frame = _valid_prediction_ledger()
    frame.loc[0, column] = np.inf

    with pytest.raises(ValueError, match="non-finite"):
        validate_prediction_ledger(frame)


def test_prediction_ledger_rejects_null_exit_dates():
    frame = _valid_prediction_ledger()
    frame.loc[0, "target_exit_date"] = None

    with pytest.raises(ValueError, match="target_exit_date"):
        validate_prediction_ledger(frame)


def test_prediction_ledger_rejects_missing_columns():
    frame = _valid_prediction_ledger().drop(columns="pred_score")

    with pytest.raises(KeyError, match="pred_score"):
        validate_prediction_ledger(frame)


def test_prediction_ledger_rejects_validation_exit_crossing_test_boundary():
    frame = _valid_prediction_ledger()
    frame.loc[frame["trade_date"] == "20221220", "target_exit_date"] = "20230103"

    with pytest.raises(ValueError, match="validation target boundary"):
        validate_prediction_ledger(frame)


def _cache_contract():
    return {
        "schema_version": 1,
        "factor_config_sha256": "factor",
        "checkpoint_sha256": "checkpoint",
        "source_size": 10,
        "source_mtime_ns": 20,
        "selected_factors": ["f1"],
        "sequence_length": 20,
        "training_start": "20180101",
        "validation_start": "20220101",
        "test_start": "20230101",
        "price_convention": "adjusted_ohlc",
        "target_convention": "target-v1",
    }


def test_prediction_cache_round_trip(tmp_path):
    cache_path = tmp_path / "prediction.parquet"
    metadata_path = tmp_path / "prediction.metadata.json"

    write_prediction_cache(
        _valid_prediction_ledger(),
        _cache_contract(),
        str(cache_path),
        str(metadata_path),
    )
    result = read_prediction_cache(
        str(cache_path), str(metadata_path), _cache_contract()
    )

    pd.testing.assert_frame_equal(result, validate_prediction_ledger(
        _valid_prediction_ledger()
    ))


@pytest.mark.parametrize("missing", ["parquet", "metadata"])
def test_prediction_cache_rejects_partial_pair(tmp_path, missing):
    cache_path = tmp_path / "prediction.parquet"
    metadata_path = tmp_path / "prediction.metadata.json"
    if missing == "parquet":
        metadata_path.write_text("{}", encoding="utf-8")
    else:
        cache_path.write_bytes(b"incomplete")

    with pytest.raises(ValueError, match="cache pair"):
        read_prediction_cache(
            str(cache_path), str(metadata_path), _cache_contract()
        )


def test_failed_cache_write_preserves_existing_pair(tmp_path, monkeypatch):
    cache_path = tmp_path / "prediction.parquet"
    metadata_path = tmp_path / "prediction.metadata.json"
    write_prediction_cache(
        _valid_prediction_ledger(),
        _cache_contract(),
        str(cache_path),
        str(metadata_path),
    )
    old_cache = cache_path.read_bytes()
    old_metadata = metadata_path.read_bytes()

    def fail_to_parquet(self, path, *args, **kwargs):
        raise RuntimeError("synthetic write failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_to_parquet)

    with pytest.raises(RuntimeError, match="synthetic write failure"):
        write_prediction_cache(
            _valid_prediction_ledger(),
            _cache_contract(),
            str(cache_path),
            str(metadata_path),
        )

    assert cache_path.read_bytes() == old_cache
    assert metadata_path.read_bytes() == old_metadata


def _configure_cache_orchestrator(monkeypatch, tmp_path, expected_contract):
    cache_path = tmp_path / "prediction.parquet"
    metadata_path = tmp_path / "prediction.metadata.json"
    monkeypatch.setattr(backtest, "PREDICTION_CACHE_PATH", str(cache_path))
    monkeypatch.setattr(backtest, "PREDICTION_CACHE_METADATA_PATH", str(metadata_path))
    monkeypatch.setattr(
        backtest,
        "load_models",
        lambda: ({"selected_factors": ["f1"]}, object(), {}),
    )
    monkeypatch.setattr(
        backtest,
        "build_prediction_cache_contract",
        lambda factor_config, checkpoint_metadata: expected_contract,
    )
    return cache_path, metadata_path


def test_valid_prediction_cache_is_reused(tmp_path, monkeypatch):
    contract = _cache_contract()
    cache_path, metadata_path = _configure_cache_orchestrator(
        monkeypatch, tmp_path, contract
    )
    write_prediction_cache(
        _valid_prediction_ledger(), contract, str(cache_path), str(metadata_path)
    )
    monkeypatch.setattr(
        backtest,
        "_build_prediction_ledger_offline",
        lambda *args: pytest.fail("valid cache must not rebuild"),
    )

    ledger, metadata = load_or_build_prediction_ledger()

    assert len(ledger) == 3
    assert metadata["row_count"] == 3


def test_missing_prediction_cache_is_built_once(tmp_path, monkeypatch):
    contract = _cache_contract()
    cache_path, metadata_path = _configure_cache_orchestrator(
        monkeypatch, tmp_path, contract
    )
    calls = []

    def build(*args):
        calls.append(True)
        return _valid_prediction_ledger()

    monkeypatch.setattr(backtest, "_build_prediction_ledger_offline", build)

    ledger, _ = load_or_build_prediction_ledger()

    assert len(calls) == 1
    assert len(ledger) == 3
    assert cache_path.exists() and metadata_path.exists()


def test_stale_prediction_cache_fails_without_rebuild(tmp_path, monkeypatch):
    old_contract = _cache_contract()
    expected_contract = {**old_contract, "checkpoint_sha256": "new-checkpoint"}
    cache_path, metadata_path = _configure_cache_orchestrator(
        monkeypatch, tmp_path, expected_contract
    )
    write_prediction_cache(
        _valid_prediction_ledger(), old_contract, str(cache_path), str(metadata_path)
    )
    monkeypatch.setattr(
        backtest,
        "_build_prediction_ledger_offline",
        lambda *args: pytest.fail("stale cache must require explicit rebuild"),
    )

    with pytest.raises(ValueError, match="stale prediction cache"):
        load_or_build_prediction_ledger()


def test_stale_prediction_cache_can_be_explicitly_rebuilt(tmp_path, monkeypatch):
    old_contract = _cache_contract()
    expected_contract = {**old_contract, "checkpoint_sha256": "new-checkpoint"}
    cache_path, metadata_path = _configure_cache_orchestrator(
        monkeypatch, tmp_path, expected_contract
    )
    write_prediction_cache(
        _valid_prediction_ledger(), old_contract, str(cache_path), str(metadata_path)
    )
    calls = []

    def build(*args):
        calls.append(True)
        return _valid_prediction_ledger()

    monkeypatch.setattr(backtest, "_build_prediction_ledger_offline", build)

    _, metadata = load_or_build_prediction_ledger(rebuild_cache=True)

    assert len(calls) == 1
    assert metadata["checkpoint_sha256"] == "new-checkpoint"
