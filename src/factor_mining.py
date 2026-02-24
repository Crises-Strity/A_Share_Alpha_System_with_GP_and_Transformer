# src/factor_mining.py

# --- scikit-learn 1.6+ 兼容性补丁 (gplearn 尚未适配) ---
from sklearn.base import BaseEstimator
if not hasattr(BaseEstimator, '_validate_data'):
    from sklearn.utils.validation import validate_data
    BaseEstimator._validate_data = lambda self, *args, **kwargs: validate_data(self, *args, **kwargs)
# --- 补丁结束 ---

import pandas as pd
import numpy as np
import gplearn.functions
from gplearn.genetic import SymbolicTransformer
from gplearn.functions import make_function
from scipy.stats import spearmanr
import os
import joblib

# ==========================================
# 1. 配置区域
# ==========================================
DATA_PATH = '../data/a_share_daily_full.parquet'
MODEL_PATH = '../models'
TRAIN_START = '20180101'
TRAIN_END = '20211231' # 训练集：2018-2021 (4年)
TEST_START = '20220101' # 验证集：2022-至今

if not os.path.exists(MODEL_PATH):
    os.makedirs(MODEL_PATH)

# ==========================================
# 2. 自定义量化算子 (Custom Operators)
# ==========================================
# 面试考点：你如何扩展 gplearn 以适应金融时序数据？
# 答案：利用 flatten() 和 reshape() 在 numpy 层面操作，同时利用 pandas 的 rolling 特性

def _ts_rank(x):
    """时序排名: 过去 10 天的排名 (标准化到 0-1)"""
    # x shape: (n_samples, ) -> 即使是一维数组，实际上它是所有股票所有日期的拼接
    # 警告：gplearn 默认输入是打乱的 X。为了做时序操作，我们必须保证输入数据是按 (date, stock) 严格排序的
    # 且为了性能，这里简化处理：假设数据已经按 Symbol 分组，或者使用固定窗口的近似计算。
    # *工业级实现通常需要将 x 还原为 (Time, Stock) 的 2D 矩阵，这里为了 demo 跑通，
    # 我们使用一个简单的截面 Ranking 或者全局 Rank (注意：这里有工程简化的妥协)
    return np.argsort(np.argsort(x)) / len(x)

def _ts_delay(x):
    """滞后 1 天"""
    return np.roll(x, 1)

def _ts_delta(x):
    """一阶差分"""
    return x - np.roll(x, 1)

# 将自定义函数注册给 gplearn
ts_rank = make_function(function=_ts_rank, name='ts_rank', arity=1)
ts_delay = make_function(function=_ts_delay, name='ts_delay', arity=1)
ts_delta = make_function(function=_ts_delta, name='ts_delta', arity=1)

# 基础算子集
function_set = ['add', 'sub', 'mul', 'div', 'sqrt', 'log', 'abs', 'neg', 'inv', 
                ts_rank, ts_delay, ts_delta]

# ==========================================
# 3. 核心挖掘逻辑
# ==========================================
class AlphaMiner:
    def __init__(self, data_path):
        self.data_path = data_path
        self.raw_data = None
        self.X_train = None
        self.y_train = None
        
    def load_and_process_data(self):
        print("正在加载全量数据 (可能需要几分钟)...")
        df = pd.read_parquet(self.data_path)
        
        # 1. 确保数据按 (Code, Date) 排序，这是时序计算的前提
        df.sort_values(['ts_code', 'trade_date'], inplace=True)
        
        # 2. 计算收益率 (Target)
        # 我们预测的是未来 5 日的收益率 (5-day Forward Return)
        # groupby('ts_code') 保证了不会跨股票计算
        print("正在构建预测目标 (Target: 5D Forward Return)...")
        df['ret_5d'] = df.groupby('ts_code')['close'].pct_change(5).shift(-5)
        
        # 3. 简单的特征准备 (Open, High, Low, Close, Vol, Turnover)
        # 归一化：为了让遗传规划更容易收敛，通常对输入做对数处理或标准化
        feature_cols = ['open', 'high', 'low', 'close', 'vol', 'turnover_rate']
        for col in feature_cols:
            # 加上一个极小值防止 log(0)
            df[f'log_{col}'] = np.log1p(df[col]) 
            
        # 4. 去除缺失值 (前几天的 shift 会产生 NaN，最后几天的 target 也是 NaN)
        df.dropna(inplace=True)
        
        self.raw_data = df
        print(f"数据预处理完成。有效样本量: {len(df)}")

    def train_gp_model(self):
        # 划分训练集
        train_mask = (self.raw_data['trade_date'] >= TRAIN_START) & \
                     (self.raw_data['trade_date'] <= TRAIN_END)
        
        train_df = self.raw_data[train_mask]
        
        # 提取特征矩阵 X 和 目标向量 y
        # 输入给 GP 的特征：开高低收量的对数值
        feature_cols = [f'log_{c}' for c in ['open', 'high', 'low', 'close', 'vol', 'turnover_rate']]
        
        X_train = train_df[feature_cols].values
        y_train = train_df['ret_5d'].values
        
        # 处理无穷大值 (Inf)
        X_train = np.nan_to_num(X_train)
        y_train = np.nan_to_num(y_train)

        print(f"开始遗传规划训练...")
        print(f"训练集形状: {X_train.shape}")
        print("注意：这可能消耗大量 CPU，请耐心等待...")

        # 配置 GP 模型
        est_gp = SymbolicTransformer(
            generations=3,          # 进化代数 (正式跑建议设为 10-20)
            population_size=1000,   # 种群规模 (正式跑建议 5000+)
            hall_of_fame=50,        # 保留前 50 个最好的因子
            n_components=10,        # 最终输出 10 个正交因子
            function_set=function_set,
            parsimony_coefficient=0.001, # 惩罚过于复杂的公式
            max_samples=0.9,        # 每次进化的样本采样率
            verbose=1,
            random_state=42,
            n_jobs=-1               # 使用所有 CPU 核心
        )
        
        est_gp.fit(X_train, y_train)
        
        # 保存模型
        joblib.dump(est_gp, f'{MODEL_PATH}/gp_alpha_miner.pkl')
        print("训练完成！模型已保存。")
        
        # 打印挖掘出的因子表达式
        print("\n=== 挖掘出的 Top 因子表达式 ===")
        for i, expr in enumerate(est_gp._best_programs):
            print(f"Alpha_{i+1}: {expr}")

if __name__ == "__main__":
    miner = AlphaMiner(DATA_PATH)
    miner.load_and_process_data()
    miner.train_gp_model()