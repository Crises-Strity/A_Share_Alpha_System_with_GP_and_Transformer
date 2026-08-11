from pathlib import Path
import importlib

import pytest


def test_shared_paths_follow_project_layout():
    from a_share_alpha import paths

    root = Path(__file__).resolve().parents[1]
    assert paths.PROJECT_ROOT == root
    assert paths.DATA_PATH == root / "data" / "raw" / "a_share_daily_full.parquet"
    assert paths.FACTOR_CONFIG_PATH == root / "models" / "factor_config.pkl"
    assert paths.MODEL_PATH == root / "models" / "transformer_alpha.pth"
    assert paths.PREDICTION_CACHE_PATH == (
        root / "artifacts" / "cache" / "prediction_ledger.parquet"
    )
    assert paths.PREDICTION_METADATA_PATH == (
        root / "artifacts" / "cache" / "prediction_ledger.metadata.json"
    )
    assert paths.TABLES_DIR == root / "reports" / "tables"
    assert paths.LEDGERS_DIR == root / "reports" / "ledgers"
    assert paths.FIGURES_DIR == root / "reports" / "figures"
    assert paths.LEGACY_SNAPSHOT_PATH == (
        root / "artifacts" / "legacy" / "legacy_metrics_snapshot.csv"
    )


def test_all_research_modules_are_importable_from_package():
    modules = [
        "backtest",
        "baseline_comparison",
        "cost_sensitivity",
        "excess_metrics",
        "factor_mining",
        "model_run",
        "research_audit",
        "research_core",
        "risk_ablation",
        "robustness_report",
        "universe_ablation",
    ]

    for module in modules:
        imported = importlib.import_module(f"a_share_alpha.{module}")
        assert imported.__package__ == "a_share_alpha"


def test_report_modules_use_classified_input_and_output_paths():
    from a_share_alpha import (
        backtest,
        baseline_comparison,
        cost_sensitivity,
        excess_metrics,
        paths,
        research_audit,
        risk_ablation,
        robustness_report,
        universe_ablation,
    )

    assert Path(backtest.PARQUET_PATH) == paths.DATA_PATH
    assert Path(backtest.PREDICTION_CACHE_PATH) == paths.PREDICTION_CACHE_PATH
    assert Path(backtest.SUMMARY_OUTPUT_PATH) == paths.TABLES_DIR / "backtest.csv"
    assert Path(backtest.LEDGER_OUTPUT_PATH) == paths.LEDGERS_DIR / "rebalance.csv"
    assert Path(backtest.FIGURE_OUTPUT_PATH) == paths.FIGURES_DIR / "backtest.png"
    assert baseline_comparison.SUMMARY_OUTPUT_PATH == (
        paths.TABLES_DIR / "baseline_comparison.csv"
    )
    assert baseline_comparison.LEDGER_OUTPUT_PATH == (
        paths.LEDGERS_DIR / "baseline_comparison.csv"
    )
    assert Path(cost_sensitivity.REBALANCE_LEDGER_PATH) == (
        paths.LEDGERS_DIR / "rebalance.csv"
    )
    assert Path(cost_sensitivity.OUTPUT_CSV_PATH) == (
        paths.TABLES_DIR / "cost_sensitivity.csv"
    )
    assert Path(excess_metrics.OUTPUT_PATH) == paths.TABLES_DIR / "excess_metrics.csv"
    assert Path(risk_ablation.OUTPUT_SUMMARY_PATH) == (
        paths.TABLES_DIR / "risk_ablation.csv"
    )
    assert Path(risk_ablation.OUTPUT_LEDGER_PATH) == (
        paths.LEDGERS_DIR / "risk_ablation.csv"
    )
    assert Path(universe_ablation.OUTPUT_SUMMARY_PATH) == (
        paths.TABLES_DIR / "universe_ablation.csv"
    )
    assert Path(universe_ablation.OUTPUT_LEDGER_PATH) == (
        paths.LEDGERS_DIR / "universe_ablation.csv"
    )
    assert Path(robustness_report.YEARLY_OUTPUT_PATH) == (
        paths.TABLES_DIR / "yearly_performance.csv"
    )
    assert Path(robustness_report.BOOTSTRAP_OUTPUT_PATH) == (
        paths.TABLES_DIR / "bootstrap_uncertainty.csv"
    )
    assert Path(research_audit.HORIZON_OUTPUT_PATH) == (
        paths.TABLES_DIR / "horizon_integrity.csv"
    )


def test_market_loaders_fail_clearly_when_local_parquet_is_missing(
    tmp_path, monkeypatch
):
    from a_share_alpha import backtest, factor_mining, model_run

    missing_path = tmp_path / "missing.parquet"
    monkeypatch.setattr(backtest, "PARQUET_PATH", str(missing_path))
    monkeypatch.setattr(model_run, "PARQUET_PATH", str(missing_path))

    with pytest.raises(FileNotFoundError, match="Local market Parquet is missing"):
        backtest._load_market_data()
    with pytest.raises(FileNotFoundError, match="Local market Parquet is missing"):
        model_run.prepare_data()
    with pytest.raises(FileNotFoundError, match="Local market Parquet is missing"):
        factor_mining.AlphaFactorBuilder(str(missing_path)).load_and_process_data()
