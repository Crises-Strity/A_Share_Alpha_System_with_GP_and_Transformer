"""Canonical filesystem locations for local research inputs and outputs."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "a_share_daily_full.parquet"
FACTOR_CONFIG_PATH = PROJECT_ROOT / "models" / "factor_config.pkl"
MODEL_PATH = PROJECT_ROOT / "models" / "transformer_alpha.pth"
PREDICTION_CACHE_PATH = (
    PROJECT_ROOT / "artifacts" / "cache" / "prediction_ledger.parquet"
)
PREDICTION_METADATA_PATH = (
    PROJECT_ROOT / "artifacts" / "cache" / "prediction_ledger.metadata.json"
)
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
LEDGERS_DIR = PROJECT_ROOT / "reports" / "ledgers"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
LEGACY_SNAPSHOT_PATH = (
    PROJECT_ROOT / "artifacts" / "legacy" / "legacy_metrics_snapshot.csv"
)
