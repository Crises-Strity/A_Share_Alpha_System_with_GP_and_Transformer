# src/data_loader.py
import tushare as ts
import pandas as pd
import time
import os
from datetime import datetime, timedelta

# ==========================================
# 配置区域
# ==========================================
TUSHARE_TOKEN = '6e8c44bf9a9abe4be45c37a5a11f73b6ba6dc1db80778ff165d82c6c'  # 替换为你的 Token
START_DATE = '20180101'
END_DATE = '20251231'  # 或者 '20250101'
DATA_PATH = '../data'  # 本地数据存储路径

# 初始化 Tushare
ts.set_token(TUSHARE_TOKEN)
pro = ts.pro_api()

class AShareDataLoader:
    def __init__(self, start_date, end_date, save_path):
        self.start_date = start_date
        self.end_date = end_date
        self.save_path = save_path
        
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

    def get_trade_cal(self):
        """获取交易日历"""
        print("正在获取交易日历...")
        cal = pro.trade_cal(exchange='', start_date=self.start_date, end_date=self.end_date)
        return cal[cal['is_open'] == 1]['cal_date'].tolist()

    def fetch_daily_data(self, date):
        """
        带重试机制的数据获取函数
        """
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # 1. 获取基础行情
                df_daily = pro.daily(trade_date=date)
                
                # 2. 获取复权因子
                df_adj = pro.adj_factor(trade_date=date)
                
                # 3. 获取每日指标
                df_basic = pro.daily_basic(trade_date=date, fields='ts_code,turnover_rate,circ_mv,pe,pb')

                # --- 数据合并 ---
                if df_daily.empty:
                    return None
                    
                df_merge = pd.merge(df_daily, df_adj[['ts_code', 'adj_factor']], on='ts_code', how='left')
                df_merge = pd.merge(df_merge, df_basic, on='ts_code', how='left')
                
                return df_merge
            
            except Exception as e:
                print(f"\n[Warning] 获取 {date} 失败 (Attempt {attempt+1}/{max_retries})")
                print(f"错误信息: {e}")
                if attempt < max_retries - 1:
                    print("触发流控，暂停 60 秒后重试...")
                    time.sleep(60) # 休息一分钟，通常能解除限制
                else:
                    print(f"[Error] {date} 数据获取彻底失败，跳过。")
                    return None

    def run_pipeline(self):
        """执行全量下载任务"""
        trade_dates = self.get_trade_cal()
        print(f"共检测到 {len(trade_dates)} 个交易日...")
        
        # --- 自动检测断点逻辑 ---
        # 如果你想手动改 START_DATE 也可以，但这里加个自动跳过已下载日期的逻辑更聪明
        # 假设你已经跑了一部分，我们不希望重复请求
        # (这里简化处理：请手动修改文件顶部的 START_DATE 为你刚才报错断掉日期的后一天)
        
        all_data = []
        
        for i, date in enumerate(trade_dates):
            print(f"[{i+1}/{len(trade_dates)}] Downloading {date} ...", end='\r')
            
            df_day = self.fetch_daily_data(date)
            
            if df_day is not None and not df_day.empty:
                all_data.append(df_day)
            
            # --- 关键修改：调慢速度 ---
            time.sleep(0.6)  # 改成 0.6 秒，安全第一
            
            # 每 50 个交易日存一次（改小一点，防止损失）
            if (i + 1) % 50 == 0:
                self._save_checkpoint(all_data, i)
                all_data = [] 

        if all_data:
            self._save_checkpoint(all_data, 'final')
        
        print("\n\n下载完成！开始合并与最终清洗...")
        self.finalize_dataset()

    def _save_checkpoint(self, data_list, suffix):
        """保存临时文件"""
        if not data_list:
            return
        df = pd.concat(data_list)
        # 存储为 parquet，极快
        df.to_parquet(f'{self.save_path}/raw_part_{suffix}.parquet')
        print(f"\nCheckpoint {suffix} saved.")

    def finalize_dataset(self):
        """最终的合并与清洗逻辑"""
        # 读取所有分片
        files = [f for f in os.listdir(self.save_path) if f.startswith('raw_part') and f.endswith('.parquet')]
        df_list = [pd.read_parquet(os.path.join(self.save_path, f)) for f in files]
        full_df = pd.concat(df_list)
        
        # --- 数据工程核心：计算后复权价格 (Post-Adj Price) ---
        # 很多新手只存了 adj_factor 但没算价格，导致后面很难用
        # 公式：复权价 = 原始价 * 复权因子
        print("正在计算复权价格...")
        full_df['adj_close'] = full_df['close'] * full_df['adj_factor']
        full_df['adj_open'] = full_df['open'] * full_df['adj_factor']
        full_df['adj_high'] = full_df['high'] * full_df['adj_factor']
        full_df['adj_low'] = full_df['low'] * full_df['adj_factor']
        
        # --- 过滤逻辑 ---
        # 1. 排序
        full_df.sort_values(['ts_code', 'trade_date'], inplace=True)
        
        # 2. 简单清洗 (示例：你可以根据需要保留ST股，但在Alpha策略中通常剔除)
        # 这里我们先保留所有数据，在 factor_mining 阶段再做过滤，保证数据完整性
        
        # 3. 最终保存
        output_file = os.path.join(self.save_path, 'a_share_daily_full.parquet')
        full_df.to_parquet(output_file)
        
        # 清理临时文件
        for f in files:
            os.remove(os.path.join(self.save_path, f))
            
        print(f"数据清洗完毕！完整文件已保存至: {output_file}")
        print(f"总行数: {len(full_df)}")
        print("Columns:", full_df.columns.tolist())

if __name__ == "__main__":
    loader = AShareDataLoader(START_DATE, END_DATE, DATA_PATH)
    loader.run_pipeline()