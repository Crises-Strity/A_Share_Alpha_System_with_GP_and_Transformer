import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import joblib
import os
import gplearn.genetic

# =================配置区域=================
DATA_PATH = '../data/a_share_daily_full.parquet'
GP_MODEL_PATH = '../models/gp_alpha_miner.pkl'
MODEL_SAVE_PATH = '../models/transformer_alpha.pth'
TRAIN_END_DATE = '20220101' # 2022年以前训练
SEQ_LEN = 20  # 过去20天的因子序列 -> 预测未来
BATCH_SIZE = 64
EPOCHS = 10
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("✅ 已开启 Mac MPS 加速模式 (GPU)")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print("✅ 已开启 Nvidia CUDA 加速模式")
else:
    DEVICE = torch.device("cpu")
    print("⚠️ 未检测到 GPU，正在使用 CPU (会比较慢)")
# ==========================================

class AlphaDataset(Dataset):
    def __init__(self, X, y, seq_len=20):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):
        # 取过去 seq_len 天的因子数据作为输入
        return self.X[idx : idx + self.seq_len], self.y[idx + self.seq_len]

class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2):
        super(TimeSeriesTransformer, self).__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 最后的预测层
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        # x shape: [batch, seq_len, input_dim]
        x = self.embedding(x)
        # x shape: [batch, seq_len, d_model]
        out = self.transformer_encoder(x)
        # 取最后一个时间步的输出用于预测
        # out shape: [batch, seq_len, d_model] -> 取 [:, -1, :]
        return self.fc(out[:, -1, :])

def prepare_data():
    print("1. 加载数据与GP模型...")
    df = pd.read_parquet(DATA_PATH)
    # 必须保证排序，否则时序错乱
    df.sort_values(['ts_code', 'trade_date'], inplace=True)
    
    # 加载挖掘好的GP模型
    gp_model = joblib.load(GP_MODEL_PATH)
    
    # 准备原始特征 (必须与 mining 阶段一致)
    feature_cols = ['open', 'high', 'low', 'close', 'vol', 'turnover_rate']
    for col in feature_cols:
        df[f'log_{col}'] = np.log1p(df[col])
    
    X_raw = df[[f'log_{c}' for c in feature_cols]].values
    X_raw = np.nan_to_num(X_raw)
    
    print("2. 使用GP模型生成 10 个 Alpha 因子...")
    # 这里我们利用上一阶段挖掘出的公式，将原始 6 维数据 映射为 10 维 Alpha 空间
    X_factors = gp_model.transform(X_raw)
    print(f"因子矩阵形状: {X_factors.shape}") # 应该是 (N, 10)
    
    # 准备 Label (预测未来 5 日收益)
    # 注意：这里的 Label 必须和 mining 阶段对齐，或者重新计算
    y = df.groupby('ts_code')['close'].pct_change(5).shift(-5).values
    
    # 清洗 NaN (Transformer 不接受 NaN)
    valid_mask = ~np.isnan(y) & ~np.isnan(X_factors).any(axis=1)
    
    # 划分训练/验证集 (按时间切分，严禁 Shuffle!)
    dates = df['trade_date'].values
    train_mask = (dates < TRAIN_END_DATE) & valid_mask
    test_mask = (dates >= TRAIN_END_DATE) & valid_mask
    
    X_train, y_train = X_factors[train_mask], y[train_mask]
    X_test, y_test = X_factors[test_mask], y[test_mask]
    
    return X_train, y_train, X_test, y_test

def train():
    X_train, y_train, X_test, y_test = prepare_data()
    
    # 创建 Dataset 和 DataLoader
    train_dataset = AlphaDataset(X_train, y_train, SEQ_LEN)
    test_dataset = AlphaDataset(X_test, y_test, SEQ_LEN)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True) # 训练集内部可以 Shuffle batch
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 初始化模型
    model = TimeSeriesTransformer(input_dim=10).to(DEVICE) # 输入维度是 10 (因为有 10 个 Alpha)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("\n3. 开始训练 Transformer...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(batch_X).squeeze()
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(train_loader):.6f}")
        
        # 简单验证
        if (epoch+1) % 5 == 0:
            evaluate(model, test_loader)

    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"模型已保存至 {MODEL_SAVE_PATH}")

def evaluate(model, loader):
    model.eval()
    predictions = []
    actuals = []
    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X = batch_X.to(DEVICE)
            # 修改了这一行：增加了 .detach()
            preds = model(batch_X).squeeze().detach().cpu().tolist()

            # 如果 preds 是标量(只有一个数)，tolist() 会返回 float 而非 list
            if not isinstance(preds, list):
                preds = [preds]

            predictions.extend(preds)
            actuals.extend(batch_y.tolist())
    
    # 计算 IC (Information Coefficient)
    df_res = pd.DataFrame({'pred': predictions, 'true': actuals})
    ic = df_res.corr(method='spearman').iloc[0, 1]
    print(f"--> Validation RankIC: {ic:.4f}")

if __name__ == "__main__":
    train()