# End-to-End A-Share Alpha Research System

An industrial-grade quantitative research pipeline for the Chinese A-Share market. This project integrates automated data engineering, non-linear factor mining via Genetic Programming, and time-series return forecasting using a Transformer Encoder.

## 🎯 Key Achievements (Out-of-Sample: 2022-2025)
* **Validation RankIC**: `0.056` (Demonstrating highly significant predictive power).
* **Zero-Cost Decile Spread**: The Top 50 portfolio achieved a cumulative return of **~130%**, outperforming the market benchmark by **>90%** during a prolonged bear market, while the Bottom 50 portfolio effectively decayed to near-zero.
* **Architecture**: Fully automated pipeline from raw data extraction to deep learning inference.

## 🏗️ Project Architecture

1. **Data Engineering (`data_loader.py`)**: 
   * Fetches daily OHLCV and fundamental data (PE, PB, Turnover) for all A-share stocks using the `baostock` API.
   * Handles post-adjustment pricing (后复权) to prevent survivorship and look-ahead bias. Data is efficiently stored in `.parquet` format.
2. **Factor Mining (`factor_mining.py`)**: 
   * Utilizes **Genetic Programming (`gplearn`)** to automate the discovery of non-linear alpha factors.
   * Incorporates custom financial operators (e.g., `ts_rank`, `ts_delay`) and uses parsimony coefficients to prevent expression bloat and overfitting.
3. **Deep Learning Model (`model_run.py`)**: 
   * Implements a **Transformer Encoder** in `PyTorch` to capture complex cross-sectional and temporal dependencies among the 10 mined genetic factors.
   * Target: 5-day forward log returns. Hardware-accelerated via Apple MPS.
4. **Backtesting & Evaluation (`backtest.py`)**: 
   * Performs rigorous out-of-sample backtesting.
   * Generates diagnostic plots (Long vs. Short vs. Benchmark) to evaluate pure alpha generation capability before transaction costs.

## 📈 Performance Visualization

![Diagnostic Backtest](results/backtest_diag.png)

*The chart demonstrates the strategy's robust monotonic sorting capability. The Top-decile (Red) significantly outperforms the Market Benchmark (Grey), while the Bottom-decile (Green) acts as a highly effective short-leg indicator.*

## 🚀 How to Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt

2. **Execute Pipeline**:

   * Step 1: Download and clean data (Takes ~1 hour)
   ```bash
   python src/data_loader.py
   ```

   * Step 2: Mine genetic factors (Outputs Top 10 formulas)
   ```bash
   python src/factor_mining.py
   ```

   * Step 3: Train Transformer model
   ```bash
   python src/model_run.py
   ```

   * Step 4: Run backtest and generate plots
   ```bash
   python src/backtest.py
   ```

## 🛠️ Future Work
   Introduce covariance matrix estimation and turnover constraints to optimize the portfolio under realistic transaction costs (e.g., 0.15% bi-lateral).

   Extend the feature space to include Level-2 high-frequency order book data.
