# src/model_run.py
#
# 修复清单:
# [P0] AlphaDataset 按股票分组构建序列，杜绝跨股票拼接
# [P0] 训练数据范围对齐 GP 阶段 (从 2018 开始)
# [P1] IC 改为截面 IC
# [P2] Transformer 加 Positional Encoding / Dropout / LR Scheduler
# [P2] 损失函数改为 IC-aware loss (可选)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import joblib
import math
import os

from .paths import (
    DATA_PATH,
    FACTOR_CONFIG_PATH as SHARED_FACTOR_CONFIG_PATH,
    MODEL_PATH,
    PROJECT_ROOT,
)
from .research_core import (
    TEST_START_DATE,
    TRAIN_START_DATE,
    VALID_START_DATE,
    add_forward_return,
    build_sequences_by_stock,
    split_with_purge,
    validation_ic_statistics,
)

# ================= 配置区域 =================
# ================= 配置区域 =================
BASE_DIR = str(PROJECT_ROOT)
FACTOR_CONFIG_PATH = str(SHARED_FACTOR_CONFIG_PATH)
MODEL_SAVE_PATH = str(MODEL_PATH)
PARQUET_PATH = str(DATA_PATH)

TRAIN_END_DATE = VALID_START_DATE
VALID_END_DATE = TEST_START_DATE
SEQ_LEN = 20
BATCH_SIZE = 256
EPOCHS = 30
LR = 1e-3
DROPOUT = 0.1

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("MPS 加速已开启")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print("CUDA 加速已开启")
else:
    DEVICE = torch.device("cpu")
    print("使用 CPU")
# =============================================


# ==========================================
# 1. Dataset: 按股票分组构建序列 (核心修复)
# ==========================================
class AlphaSequenceDataset(Dataset):
    """
    修复原版 AlphaDataset 的跨股票序列污染问题。
    构建方式: 对每只股票独立做 rolling window，确保一个序列内
    所有时间步都来自同一只股票。
    """
    def __init__(self, sequences, targets):
        """
        sequences: list of np.array, each shape (seq_len, n_factors)
        targets: list of float
        """
        self.sequences = sequences
        self.targets = np.asarray(targets, dtype=np.float32)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = torch.as_tensor(
            np.asarray(self.sequences[idx], dtype=np.float32)
        )
        target = torch.tensor(self.targets[idx], dtype=torch.float32)
        return sequence, target


# ==========================================
# 2. Transformer 模型 (增强版)
# ==========================================
class PositionalEncoding(nn.Module):
    """标准 sinusoidal positional encoding"""
    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.model_config = {
            'input_dim': input_dim,
            'd_model': d_model,
            'nhead': nhead,
            'num_layers': num_layers,
            'dropout': dropout,
        }
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=200)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        x = self.embedding(x)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        out = self.transformer_encoder(x)
        # 取最后一个时间步
        return self.fc(out[:, -1, :])


def save_checkpoint(path, model, selected_factors, validation_stats,
                    sequence_length=SEQ_LEN):
    """Save model weights together with the research contract that produced them."""
    payload = {
        'checkpoint_version': 2,
        'state_dict': model.state_dict(),
        'selected_factors': list(selected_factors),
        'sequence_length': int(sequence_length),
        'model_config': dict(model.model_config),
        'training_start': TRAIN_START_DATE,
        'training_end_exclusive': VALID_START_DATE,
        'validation_start': VALID_START_DATE,
        'validation_end_exclusive': TEST_START_DATE,
        'validation_stats': dict(validation_stats),
        'price_convention': 'adjusted_ohlc',
        'target_convention': 'next_adjusted_open_to_sixth_adjusted_open',
    }
    torch.save(payload, path)


def load_checkpoint(path, model, expected_factors, sequence_length=SEQ_LEN,
                    map_location='cpu'):
    """Load a versioned checkpoint after validating factors and architecture."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or 'state_dict' not in payload:
        raise ValueError(
            'Legacy Transformer checkpoint detected; retrain with model_run.py '
            'to create a metadata-compatible checkpoint.'
        )
    if payload.get('checkpoint_version') != 2:
        raise ValueError('Unsupported checkpoint version; retrain the Transformer')
    if payload.get('selected_factors') != list(expected_factors):
        raise ValueError(
            'Checkpoint factor configuration does not match factor_config.pkl; retrain'
        )
    if payload.get('sequence_length') != int(sequence_length):
        raise ValueError('Checkpoint sequence length does not match the current pipeline')
    if payload.get('model_config') != model.model_config:
        raise ValueError('Checkpoint model architecture does not match the current code')
    model.load_state_dict(payload['state_dict'])
    return {key: value for key, value in payload.items() if key != 'state_dict'}


def validate_factor_config(factor_config):
    """Reject factor configurations created by the former test-leaking pipeline."""
    required_metadata = {
        'selection_start': TRAIN_START_DATE,
        'selection_end_exclusive': VALID_START_DATE,
        'price_convention': 'adjusted_ohlc',
        'target_convention': 'next_adjusted_open_to_sixth_adjusted_open',
    }
    mismatches = {
        key: factor_config.get(key)
        for key, expected in required_metadata.items()
        if factor_config.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            'Legacy or incompatible factor metadata detected; rebuild factor_config '
            'with factor_mining.py before training.'
        )
    selected = factor_config.get('selected_factors', [])
    if not selected:
        raise ValueError('factor_config contains no selected factors')
    return factor_config


# ==========================================
# 3. 数据准备
# ==========================================
def prepare_data():
    print("1. 加载数据...")

    if not os.path.exists(PARQUET_PATH):
        raise FileNotFoundError(f"Local market Parquet is missing: {PARQUET_PATH}")
    print(f"   从 Parquet 加载: {PARQUET_PATH}")
    df = pd.read_parquet(PARQUET_PATH)
    df = df[df['trade_date'] >= '20170601'].copy()

    df.sort_values(['ts_code', 'trade_date'], inplace=True)
    print(f"   数据量: {len(df)} 行, {df['ts_code'].nunique()} 只股票")

    # 加载因子配置
    print("2. 加载因子配置...")
    factor_config = validate_factor_config(joblib.load(FACTOR_CONFIG_PATH))
    selected_factors = factor_config['selected_factors']
    direction_map = factor_config['direction_map']
    print(f"   使用 {len(selected_factors)} 个因子: {selected_factors}")

    # 构建因子
    from .factor_mining import build_ts_features, cross_sectional_zscore, apply_factor_direction, neutralize_factors

    print("3. 构建因子...")
    df = build_ts_features(df)

    # 截面标准化
    valid_cols = [c for c in selected_factors if c in df.columns]

    if 'circ_mv' in df.columns:
        df = neutralize_factors(df, valid_cols, mcap_col='circ_mv')

    df = cross_sectional_zscore(df, valid_cols)

    # 预测目标: 未来5日收益 + 截面标准化
    df = add_forward_return(df, output_col='target_ret_5d')
    df['target_ret_5d'] = df.groupby('trade_date')['target_ret_5d'].transform(
        lambda x: (x - x.mean()) / (x.std() if x.std() > 0 else np.nan)
    )

    # 因子方向修正 (IC<0 的因子翻转)
    df = apply_factor_direction(df, direction_map)

    # 清洗
    df.dropna(subset=valid_cols + ['target_ret_5d'], inplace=True)

    # 按股票分组构建序列
    print("4. 按股票分组构建时序序列...")
    train_df, validation_df, _ = split_with_purge(df)
    if train_df.empty or validation_df.empty:
        raise ValueError('Purged training or validation split is empty')

    train_seqs, train_tgts, _ = build_sequences_by_stock(
        train_df, valid_cols, 'target_ret_5d', SEQ_LEN
    )
    validation_seqs, validation_tgts, validation_meta = build_sequences_by_stock(
        validation_df, valid_cols, 'target_ret_5d', SEQ_LEN
    )

    n_factors = len(valid_cols)
    print(f"   训练序列数: {len(train_seqs)}")
    print(f"   验证序列数: {len(validation_seqs)}")
    print(f"   因子维度: {n_factors}")

    return (train_seqs, train_tgts, validation_seqs, validation_tgts,
            validation_meta, n_factors, valid_cols)


# ==========================================
# 4. 训练
# ==========================================
def train():
    (train_seqs, train_tgts, validation_seqs, validation_tgts,
     validation_meta, n_factors, selected_factors) = prepare_data()

    train_dataset = AlphaSequenceDataset(train_seqs, train_tgts)
    validation_dataset = AlphaSequenceDataset(validation_seqs, validation_tgts)

    # 训练集: shuffle batch 顺序 (不是 shuffle 时序，序列内部顺序不变)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = TimeSeriesTransformer(
        input_dim=n_factors, d_model=64, nhead=4,
        num_layers=2, dropout=DROPOUT
    ).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    print(f"\n5. 开始训练 Transformer (epochs={EPOCHS})...")
    best_icir = float('-inf')
    saved_eligible_checkpoint = False

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(batch_X).squeeze(-1)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)

        # 每 5 个 epoch 评估一次截面 IC
        if (epoch + 1) % 5 == 0:
            stats = evaluate_cross_sectional_ic(
                model, validation_loader, validation_meta
            )
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.6f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.6f} | "
                  f"Validation IC: {stats['mean_ic']:.4f} | "
                  f"ICIR: {stats['icir']:.4f} | "
                  f"Positive quarters: {stats['positive_quarters']}/4")

            if stats['eligible'] and stats['icir'] > best_icir:
                best_icir = stats['icir']
                save_checkpoint(
                    MODEL_SAVE_PATH, model, selected_factors, stats, SEQ_LEN
                )
                saved_eligible_checkpoint = True
                print(f"  -> Best eligible model saved (ICIR={best_icir:.4f})")
        else:
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.6f}")

    if not saved_eligible_checkpoint:
        raise RuntimeError(
            'No checkpoint passed the validation stability gate '
            '(at least three positive quarters).'
        )
    print(f"\n训练完成。最佳验证 ICIR: {best_icir:.4f}")


# ==========================================
# 5. 截面 IC 评估 (核心修复)
# ==========================================
def evaluate_cross_sectional_ic(model, loader, meta):
    """
    [P1 修复] IC 必须按日期截面计算，然后取均值。
    原版把所有股票所有日期堆在一起算一个 Spearman，这是错的。
    """
    model.eval()
    predictions = []
    actuals = []

    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X = batch_X.to(DEVICE)
            preds = model(batch_X).squeeze(-1).cpu().numpy()
            if preds.ndim == 0:
                preds = np.array([preds.item()])
            predictions.extend(preds.tolist())
            actuals.extend(batch_y.numpy().tolist())

    # 构建 DataFrame，按日期计算截面 IC
    df_res = pd.DataFrame({
        'pred': predictions,
        'true': actuals,
        'ts_code': [m[0] for m in meta[:len(predictions)]],
        'trade_date': [m[1] for m in meta[:len(predictions)]],
    })

    stats = validation_ic_statistics(df_res)
    print(f"  截面IC: mean={stats['mean_ic']:.4f}, ICIR={stats['icir']:.4f}, "
          f"正IC季度={stats['positive_quarters']}/4")
    return stats


if __name__ == "__main__":
    train()
