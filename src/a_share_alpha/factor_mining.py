# src/factor_mining.py
#
# 架构: 手工因子库 (主体) + IC 自动筛选
#
# 为什么放弃 GP-only:
#   gplearn 的 SymbolicTransformer 在 360万样本上反复坍缩到单一表达式，
#   正交化机制无法维持种群多样性。工业界做法: 手工构建因子库 + ML 做组合。
#
# 因子分类 (面试口径):
#   1. 反转类 (Reversal)     — A股最强alpha来源
#   2. 动量类 (Momentum)     — 中长期趋势
#   3. 波动率类 (Volatility) — 低波溢价
#   4. 流动性类 (Liquidity)  — 换手率异常
#   5. 量价背离 (Vol-Price)  — 资金流向
#   6. 技术形态 (Technical)  — 均线/位置

import pandas as pd
import numpy as np
import os
import joblib

from .paths import DATA_PATH as SHARED_DATA_PATH, PROJECT_ROOT
from .research_core import (
    TEST_START_DATE,
    TRAIN_START_DATE,
    VALID_START_DATE,
    add_forward_return,
    resolve_price_columns,
    split_with_purge,
)

# ==========================================
# 1. 配置区域
# ==========================================
BASE_DIR = str(PROJECT_ROOT)
DATA_PATH = str(SHARED_DATA_PATH)
MODEL_PATH = os.path.join(BASE_DIR, 'models')
TRAIN_START = TRAIN_START_DATE
TRAIN_END = '20211231'
VALID_START = VALID_START_DATE
TEST_START = TEST_START_DATE

IC_THRESHOLD = 0.02  # 只保留 |IC| > 0.02 的因子

if not os.path.exists(MODEL_PATH):
    os.makedirs(MODEL_PATH)


# ==========================================
# 2. 因子构建
# ==========================================
def build_ts_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    按股票分组构建完整因子库。
    所有时序操作通过 groupby('ts_code') 完成，保证不跨股票。
    """
    df = df.sort_values(['ts_code', 'trade_date']).copy()
    g = df.groupby('ts_code')
    prices = resolve_price_columns(df)
    open_col = prices['open']
    high_col = prices['high']
    low_col = prices['low']
    close_col = prices['close']

    # --- 基础收益率 (构建素材) ---
    df['ret_1d'] = g[close_col].pct_change(1)

    # === A. 反转因子 ===
    df['reversal_5d'] = g[close_col].pct_change(5)
    df['reversal_20d'] = g[close_col].pct_change(20)
    df['overnight_ret'] = df[open_col] / g[close_col].shift(1) - 1
    df['intraday_ret'] = df[close_col] / df[open_col].replace(0, np.nan) - 1

    # === B. 动量因子 ===
    df['mom_12_1'] = g[close_col].transform(
        lambda x: x.shift(20) / x.shift(240) - 1
    )
    df['mom_60d'] = g[close_col].pct_change(60)

    # === C. 波动率因子 ===
    df['vol_5d'] = g['ret_1d'].transform(lambda x: x.rolling(5, min_periods=3).std())
    df['vol_20d'] = g['ret_1d'].transform(lambda x: x.rolling(20, min_periods=10).std())
    df['vol_60d'] = g['ret_1d'].transform(lambda x: x.rolling(60, min_periods=30).std())
    df['vol_ratio'] = df['vol_5d'] / df['vol_20d'].replace(0, np.nan)

    df['amplitude'] = (df[high_col] - df[low_col]) / df[close_col].replace(0, np.nan)
    df['amplitude_ma5'] = g['amplitude'].transform(lambda x: x.rolling(5).mean())
    df['amplitude_ma20'] = g['amplitude'].transform(lambda x: x.rolling(20).mean())

    # === D. 流动性因子 ===
    df['turnover_ma5'] = g['turnover_rate'].transform(lambda x: x.rolling(5).mean())
    df['turnover_ma20'] = g['turnover_rate'].transform(lambda x: x.rolling(20).mean())
    df['turnover_ma60'] = g['turnover_rate'].transform(lambda x: x.rolling(60, min_periods=30).mean())
    df['turnover_diverge'] = df['turnover_ma5'] / df['turnover_ma20'].replace(0, np.nan)
    df['turnover_abnormal'] = df['turnover_rate'] / df['turnover_ma20'].replace(0, np.nan)

    df['amihud'] = g['ret_1d'].transform(lambda x: x.abs()) / df['vol'].replace(0, np.nan)
    df['amihud_20d'] = g['amihud'].transform(lambda x: x.rolling(20, min_periods=10).mean())

    # === E. 量价背离因子 ===
    df['vol_price_corr_20d'] = df.groupby('ts_code', group_keys=False)[
        ['ret_1d', 'vol']
    ].apply(
        lambda sub: sub['ret_1d'].rolling(20, min_periods=10).corr(sub['vol'])
    )

    df['vwap_proxy'] = (df[high_col] + df[low_col] + df[close_col]) / 3
    df['vwap_dev'] = df[close_col] / df['vwap_proxy'].replace(0, np.nan) - 1

    # === F. 技术形态因子 ===
    df['close_position_20d'] = df.groupby('ts_code', group_keys=False)[
        [close_col, low_col, high_col]
    ].apply(
        lambda sub: (sub[close_col] - sub[low_col].rolling(20).min()) /
                    (sub[high_col].rolling(20).max() - sub[low_col].rolling(20).min()).replace(0, np.nan)
    )

    df['ma5'] = g[close_col].transform(lambda x: x.rolling(5).mean())
    df['ma20'] = g[close_col].transform(lambda x: x.rolling(20).mean())
    df['ma60'] = g[close_col].transform(lambda x: x.rolling(60, min_periods=30).mean())
    df['ma_bias_5'] = df[close_col] / df['ma5'].replace(0, np.nan) - 1
    df['ma_bias_20'] = df[close_col] / df['ma20'].replace(0, np.nan) - 1
    df['ma_bias_60'] = df[close_col] / df['ma60'].replace(0, np.nan) - 1
    df['close_to_high'] = df[close_col] / df[high_col].replace(0, np.nan)

    # === G. 对数价量 (备用) ===
    for name, col in [('open', open_col), ('high', high_col), ('low', low_col),
                      ('close', close_col), ('vol', 'vol'),
                      ('turnover_rate', 'turnover_rate')]:
        df[f'log_{name}'] = np.log1p(df[col])

    return df


# ==========================================
# 3. 因子列定义
# ==========================================
ALL_ALPHA_COLS = [
    # 反转 (4)
    'reversal_5d', 'reversal_20d', 'overnight_ret', 'intraday_ret',
    # 动量 (2)
    'mom_12_1', 'mom_60d',
    # 波动率 (6)
    'vol_5d', 'vol_20d', 'vol_60d', 'vol_ratio', 'amplitude_ma5', 'amplitude_ma20',
    # 流动性 (5)
    'turnover_diverge', 'turnover_abnormal', 'amihud_20d',
    'turnover_ma5', 'turnover_ma20',
    # 量价背离 (2)
    'vol_price_corr_20d', 'vwap_dev',
    # 技术形态 (5)
    'close_position_20d', 'ma_bias_5', 'ma_bias_20', 'ma_bias_60', 'close_to_high',
]

# 下游模块导入这个 — IC筛选后会被更新
FINAL_FACTOR_COLS = ALL_ALPHA_COLS.copy()
GP_FEATURE_COLS = ALL_ALPHA_COLS  # 兼容旧接口

def neutralize_factors(df: pd.DataFrame, factor_cols: list, mcap_col: str = 'circ_mv') -> pd.DataFrame:
    """因子层市值中性化: 每日截面回归 log(市值), 取残差"""
    df = df.copy().reset_index(drop=True)
    df['log_mcap'] = np.log(df[mcap_col].clip(lower=1))

    print(f"正在做市值中性化 ({len(factor_cols)} 个因子)...")

    for col in factor_cols:
        def _regress_residual(group):
            y = group[col].values
            x = group['log_mcap'].values
            valid = ~(np.isnan(y) | np.isnan(x))
            if valid.sum() < 50:
                return pd.Series(np.nan, index=group.index)
            X = np.column_stack([np.ones(valid.sum()), x[valid]])
            beta = np.linalg.lstsq(X, y[valid], rcond=None)[0]
            res = np.full(len(y), np.nan)
            res[valid] = y[valid] - X @ beta
            return pd.Series(res, index=group.index)

        df[col] = df.groupby('trade_date', group_keys=False)[
            [col, 'log_mcap']
        ].apply(_regress_residual)

    return df

def cross_sectional_zscore(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """截面标准化: 每个交易日内对每个因子做 z-score"""
    for col in feature_cols:
        df[col] = df.groupby('trade_date')[col].transform(
            lambda x: (x - x.mean()) / (x.std() if x.std() > 0 else np.nan)
        )
    return df


# ==========================================
# 4. IC 评估与筛选
# ==========================================
def evaluate_factor_ic(df, factor_cols, target_col, start_date=None):
    """计算每个因子的截面 IC / ICIR / IC>0 占比"""
    if start_date:
        df = df[df['trade_date'] >= start_date]

    results = []
    for col in factor_cols:
        try:
            ic_series = df.groupby('trade_date')[[col, target_col]].apply(
                lambda g: g[col].corr(g[target_col], method='spearman')
                if len(g) > 30 and g[col].std() > 1e-8 else np.nan
            ).dropna()
        except Exception:
            # fallback: 不用 include_groups (兼容旧版 pandas)
            ic_series = df.groupby('trade_date').apply(
                lambda g: g[col].corr(g[target_col], method='spearman')
                if len(g) > 30 and g[col].std() > 1e-8 else np.nan
            ).dropna()

        if len(ic_series) == 0:
            continue

        results.append({
            'factor': col,
            'IC_mean': ic_series.mean(),
            'IC_std': ic_series.std(),
            'ICIR': ic_series.mean() / ic_series.std() if ic_series.std() > 0 else 0,
            'IC_pos_ratio': (ic_series > 0).mean(),
            'IC_abs': abs(ic_series.mean()),
        })

    return pd.DataFrame(results).sort_values('IC_abs', ascending=False)


# ==========================================
# 5. 因子方向修正
# ==========================================
def build_factor_direction_map(ic_df):
    """返回 {factor: +1 or -1}"""
    return {row['factor']: (1 if row['IC_mean'] >= 0 else -1)
            for _, row in ic_df.iterrows()}


def apply_factor_direction(df, direction_map):
    """IC<0 的因子乘以 -1"""
    for col, sign in direction_map.items():
        if sign == -1 and col in df.columns:
            df[col] = -df[col]
    return df


# ==========================================
# 6. 主流程
# ==========================================
class AlphaFactorBuilder:
    def __init__(self, data_path):
        self.data_path = data_path
        self.raw_data = None
        self.ic_report = None
        self.selected_factors = None
        self.direction_map = None

    def load_and_process_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(
                f"Local market Parquet is missing: {self.data_path}"
            )
        print(f"正在从 Parquet 加载数据: {self.data_path}")
        df = pd.read_parquet(self.data_path)

        df.sort_values(['ts_code', 'trade_date'], inplace=True)
        print(f"数据加载完成: {len(df)} 行, {df['ts_code'].nunique()} 只股票")

        print("正在构建因子库...")
        df = build_ts_features(df)

        print("正在构建预测目标 (5D Forward Return)...")
        # T+1 开盘买入, T+6 开盘卖出 (A股 T+1 制度, 信号日收盘后才能下单)
        df = add_forward_return(df, output_col='target_ret_5d')

        print("正在做截面标准化...")
        valid_cols = [c for c in ALL_ALPHA_COLS if c in df.columns]

        # 市值中性化 → 再标准化
        if 'circ_mv' in df.columns:
            df = neutralize_factors(df, valid_cols, mcap_col='circ_mv')
        else:
            print("  [WARNING] circ_mv 列不存在，跳过市值中性化")

        df = cross_sectional_zscore(df, valid_cols)
        df.dropna(subset=valid_cols + ['target_ret_5d'], inplace=True)
        self.raw_data = df
        print(f"数据预处理完成。有效样本量: {len(df)}")

    def evaluate_and_select(self, save=True):
        """Select factors using the purged training period only."""
        print("\n" + "=" * 65)
        print("  因子 IC 评估报告 (训练集: 2018-2021, 已 purge)")
        print("=" * 65)

        valid_cols = [c for c in ALL_ALPHA_COLS if c in self.raw_data.columns]
        train_df, _, _ = split_with_purge(self.raw_data)
        if train_df.empty:
            raise ValueError("Purged training split is empty; factor selection cannot run")
        self.ic_report = evaluate_factor_ic(train_df, valid_cols, 'target_ret_5d')

        print(f"\n{'因子':<25} {'IC':>8} {'ICIR':>8} {'|IC|':>8} {'IC>0%':>8} {'方向':>6}")
        print("-" * 65)
        for _, row in self.ic_report.iterrows():
            d = "+" if row['IC_mean'] >= 0 else "-"
            marker = " ✓" if row['IC_abs'] >= IC_THRESHOLD else ""
            print(f"{row['factor']:<25} {row['IC_mean']:>8.4f} {row['ICIR']:>8.4f} "
                  f"{row['IC_abs']:>8.4f} {row['IC_pos_ratio']:>7.1%} {d:>6}{marker}")

        # 筛选
        self.selected_factors = [
            row['factor'] for _, row in self.ic_report.iterrows()
            if row['IC_abs'] >= IC_THRESHOLD
        ]
        self.direction_map = build_factor_direction_map(self.ic_report)

        print(f"\n筛选结果: {len(valid_cols)} → {len(self.selected_factors)} 个因子 (|IC| >= {IC_THRESHOLD})")
        print(f"入选: {self.selected_factors}")

        # 保存配置 (下游 model_run / backtest 加载)
        config = {
            'selected_factors': self.selected_factors,
            'direction_map': self.direction_map,
            'ic_report': self.ic_report,
            'selection_start': TRAIN_START_DATE,
            'selection_end_exclusive': VALID_START_DATE,
            'price_convention': 'adjusted_ohlc',
            'target_convention': 'next_adjusted_open_to_sixth_adjusted_open',
        }
        config_path = f'{MODEL_PATH}/factor_config.pkl'
        if save:
            joblib.dump(config, config_path)
            print(f"\n因子配置已保存至: {config_path}")

        # 更新全局变量
        global FINAL_FACTOR_COLS, GP_FEATURE_COLS
        FINAL_FACTOR_COLS = self.selected_factors
        GP_FEATURE_COLS = self.selected_factors

    def validate_on_train(self):
        """训练集 IC 一致性检查"""
        print("\n--- 训练集 IC 一致性检查 ---")
        train_df = self.raw_data[
            (self.raw_data['trade_date'] >= TRAIN_START) &
            (self.raw_data['trade_date'] <= TRAIN_END)
        ]
        valid_cols = [c for c in ALL_ALPHA_COLS if c in self.raw_data.columns]
        train_ic = evaluate_factor_ic(train_df, valid_cols, 'target_ret_5d')

        print(f"\n{'因子':<25} {'训练IC':>10} {'测试IC':>10} {'差异':>10}")
        print("-" * 58)
        for _, row in train_ic.iterrows():
            test_row = self.ic_report[self.ic_report['factor'] == row['factor']]
            if len(test_row) > 0:
                test_ic = test_row.iloc[0]['IC_mean']
                diff = abs(row['IC_mean'] - test_ic)
                flag = " !!!" if diff > 0.03 else ""
                print(f"{row['factor']:<25} {row['IC_mean']:>10.4f} {test_ic:>10.4f} {diff:>10.4f}{flag}")


if __name__ == "__main__":
    builder = AlphaFactorBuilder(DATA_PATH)
    builder.load_and_process_data()
    builder.evaluate_and_select()
    builder.validate_on_train()
