from pathlib import Path

import pytest
import torch

from a_share_alpha.model_run import (
    TimeSeriesTransformer,
    load_checkpoint,
    save_checkpoint,
    validate_factor_config,
)


def _model():
    return TimeSeriesTransformer(
        input_dim=2,
        d_model=8,
        nhead=2,
        num_layers=1,
        dropout=0.0,
    )


def test_legacy_state_dict_requires_retraining(tmp_path: Path):
    path = tmp_path / "legacy.pth"
    torch.save(_model().state_dict(), path)

    with pytest.raises(ValueError, match="retrain"):
        load_checkpoint(path, _model(), ["f1", "f2"])


def test_checkpoint_round_trip_preserves_research_metadata(tmp_path: Path):
    path = tmp_path / "model.pth"
    validation_stats = {
        "mean_ic": 0.03,
        "icir": 0.7,
        "positive_quarters": 3,
        "eligible": True,
    }
    save_checkpoint(
        path,
        _model(),
        selected_factors=["f1", "f2"],
        validation_stats=validation_stats,
        sequence_length=20,
    )

    metadata = load_checkpoint(path, _model(), ["f1", "f2"])

    assert metadata["selected_factors"] == ["f1", "f2"]
    assert metadata["sequence_length"] == 20
    assert metadata["validation_stats"]["positive_quarters"] == 3
    assert metadata["validation_end_exclusive"] == "20230101"


def test_checkpoint_rejects_factor_order_mismatch(tmp_path: Path):
    path = tmp_path / "model.pth"
    save_checkpoint(
        path,
        _model(),
        selected_factors=["f1", "f2"],
        validation_stats={"eligible": True},
        sequence_length=20,
    )

    with pytest.raises(ValueError, match="factor configuration"):
        load_checkpoint(path, _model(), ["f2", "f1"])


def test_legacy_factor_config_requires_rebuilding():
    legacy = {
        "selected_factors": ["f1", "f2"],
        "direction_map": {"f1": 1, "f2": 1},
    }

    with pytest.raises(ValueError, match="rebuild factor_config"):
        validate_factor_config(legacy)
