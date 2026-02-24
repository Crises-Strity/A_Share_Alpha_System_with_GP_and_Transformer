import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from model_run import TimeSeriesTransformer

# ================= 配置区域 =================
DATA_PATH = '../data/a_share_daily_full.parquet'
GP_MODEL_PATH = '../models/gp_alpha_miner.pkl'
TRANSFORMER_MODEL_PATH = '../models/transformer_alpha.pth'
TEST_START_DATE = '20220101'
TOP_K = 50
COST = 0.0015                 # 双边交易成本
RESULTS_DIR = '../results'    # 图片保存路径

if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
# ===========================================

def load_models():
    gp_model = joblib.load(GP_MODEL_PATH)
    model = TimeSeriesTransformer(input_dim=10).to(DEVICE)
    model.load_state_dict(torch.load(TRANSFORMER_MODEL_PATH, map_location=DEVICE))
    model.eval()
    return gp_model, model

def prepare_test_data(gp_model):
    print("1. 正在准备全量回测特征...")
    df = pd.read_parquet(DATA_PATH)
    df.sort_values(['ts_code', 'trade_date'], inplace=True)
    df = df[df['trade_date'] >= '20211001'].copy()
    
    feature_cols = ['open', 'high', 'low', 'close', 'vol', 'turnover_rate']
    for col in feature_cols:
        df[f'log_{col}'] = np.log1p(df[col])
    
    X_raw = df[[f'log_{c}' for c in feature_cols]].values
    X_raw = np.nan_to_num(X_raw)
    
    X_factors = gp_model.transform(X_raw)
    for i in range(10):
        df[f'alpha_{i}'] = X_factors[:, i]
        
    return df

def predict_scores(df, model):
    print("2. 正在进行 Transformer 滚动预测...")
    model.eval()
    codes = df['ts_code'].unique()
    results = []
    
    with torch.no_grad():
        for code in codes:
            sub_df = df[df['ts_code'] == code].copy()
            if len(sub_df) < 25: continue
            
            factor_data = sub_df[[f'alpha_{i}' for i in range(10)]].values
            seq_len = 20
            num_samples = len(factor_data) - seq_len
            if num_samples <= 0: continue
            
            input_tensor = []
            for i in range(num_samples):
                input_tensor.append(factor_data[i : i+seq_len])
            
            input_tensor = torch.tensor(np.array(input_tensor), dtype=torch.float32).to(DEVICE)
            
            batch_size = 256
            preds = []
            for i in range(0, len(input_tensor), batch_size):
                batch = input_tensor[i : i+batch_size]
                out = model(batch).squeeze().cpu().numpy()
                if out.ndim == 0: out = [out.item()]
                preds.extend(out)
            
            valid_dates = sub_df['trade_date'].values[seq_len:]
            res_df = pd.DataFrame({
                'trade_date': valid_dates,
                'ts_code': code,
                'pred_score': preds,
                'ret_next': sub_df['close'].pct_change().shift(-1).values[seq_len:]
            })
            results.append(res_df)
            
    return pd.concat(results)

def evaluate_alpha_diagnostic(pred_df):
    """生成诊断级 Alpha 测试图 (零成本, 多空对冲对比)"""
    print("\n3. 执行诊断回测 (Zero-Cost Alpha Test)...")
    df = pred_df.dropna(subset=['ret_next']).copy()
    df = df[df['trade_date'] >= TEST_START_DATE]
    
    dates = sorted(df['trade_date'].unique())
    long_rets, short_rets, bench_rets, valid_dates = [], [], [], []
    
    for date in dates:
        slice_df = df[df['trade_date'] == date]
        if len(slice_df) < TOP_K * 2: continue
        
        bench_rets.append(slice_df['ret_next'].mean())
        long_rets.append(slice_df.nlargest(TOP_K, 'pred_score')['ret_next'].mean())
        short_rets.append(slice_df.nsmallest(TOP_K, 'pred_score')['ret_next'].mean())
        valid_dates.append(date)

    long_curve = (1 + pd.Series(long_rets)).cumprod()
    short_curve = (1 + pd.Series(short_rets)).cumprod()
    bench_curve = (1 + pd.Series(bench_rets)).cumprod()
    excess_curve = long_curve / bench_curve
    
    plt.figure(figsize=(15, 8))
    plt.subplot(2, 1, 1)
    plt.plot(pd.to_datetime(valid_dates), long_curve, label='Top 50 (Original)', color='red')
    plt.plot(pd.to_datetime(valid_dates), short_curve, label='Bottom 50 (Reverse)', color='green')
    plt.plot(pd.to_datetime(valid_dates), bench_curve, label='Benchmark (Market Avg)', color='grey', linestyle='--')
    plt.title('Diagnostic Backtest (Zero Cost)')
    plt.grid(True)
    plt.legend()
    
    plt.subplot(2, 1, 2)
    plt.plot(pd.to_datetime(valid_dates), excess_curve, label='Excess Return (Strategy / Benchmark)', color='blue')
    plt.title('Excess Return (Alpha)')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/backtest_diag.png')
    print(f"✅ 诊断图表已保存: {RESULTS_DIR}/backtest_diag.png")

def evaluate_realistic_strategy(pred_df):
    """生成带实际交易摩擦的净值测试图"""
    print("4. 执行实盘模拟回测 (Realistic Cost Simulation)...")
    df = pred_df.dropna(subset=['ret_next']).copy()
    df = df[df['trade_date'] >= TEST_START_DATE]
    
    dates = sorted(df['trade_date'].unique())
    daily_rets, valid_dates = [], []
    
    for date in dates:
        slice_df = df[df['trade_date'] == date]
        if len(slice_df) < TOP_K: continue
        
        long_ret = slice_df.nlargest(TOP_K, 'pred_score')['ret_next'].mean()
        if np.isnan(long_ret): continue
            
        net_ret = long_ret - COST
        daily_rets.append(net_ret)
        valid_dates.append(date)

    equity_curve = (1 + pd.Series(daily_rets)).cumprod()
    sharpe = np.mean(daily_rets) / np.std(daily_rets) * np.sqrt(252) if len(daily_rets)>0 else 0
    
    plt.figure(figsize=(12, 6))
    plt.plot(pd.to_datetime(valid_dates), equity_curve, label='Strategy (Top 50, Post-fee)')
    plt.title(f'Realistic Strategy Equity Curve (Sharpe: {sharpe:.2f})')
    plt.xlabel('Date')
    plt.ylabel('Net Value')
    plt.grid(True)
    plt.legend()
    plt.savefig(f'{RESULTS_DIR}/backtest_result.png')
    print(f"✅ 实盘净值图已保存: {RESULTS_DIR}/backtest_result.png")

if __name__ == "__main__":
    gp_model, transformer_model = load_models()
    full_df = prepare_test_data(gp_model)
    pred_results = predict_scores(full_df, transformer_model)
    
    # 一次性输出两套评估体系
    evaluate_alpha_diagnostic(pred_results)
    evaluate_realistic_strategy(pred_results)
