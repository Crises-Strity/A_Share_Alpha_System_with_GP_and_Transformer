# Methodology

## Objective

The project studies whether medium/low-frequency cross-sectional signals can
rank A-share returns after portfolio turnover, transaction costs and explicit
risk scaling. It separates model evaluation from portfolio construction so
that signal quality, implementation cost and risk-control effects can be
examined independently.

## Data and temporal split

The local adjusted-OHLC panel contains 8,813,885 daily rows for 5,696 securities
from 2018-01-02 through 2025-12-31. All report generation is offline.

- Training and factor selection: 2018-01-01 to 2021-12-31.
- Validation: 2022.
- Final test: 2023-01-01 onward.

Samples whose forward target exits after a split boundary are purged from the
earlier segment. The final test is not used for factor selection, checkpoint
selection or hyperparameter tuning.

## Signal construction

The feature library covers reversal, momentum, realized volatility, turnover,
price-volume interaction and technical position. Factor selection retained 18
features using the training segment only:

```text
turnover_ma5, amplitude_ma5, vol_20d, amplitude_ma20, turnover_ma20,
vol_5d, vol_60d, ma_bias_60, reversal_20d, ma_bias_20, mom_60d,
reversal_5d, turnover_diverge, ma_bias_5, turnover_abnormal,
intraday_ret, close_position_20d, vol_price_corr_20d
```

Time-series operations are grouped by security. Cross-sectional preprocessing
is performed by date, including direction alignment, clipping/standardization
and market-cap neutralization. Model sequences never concatenate observations
from different securities.

The saved Transformer consumes 20-session sequences and produces a scalar
cross-sectional ranking score. Checkpoint metadata records the selected factor
list, sequence length and hashes of the factor configuration and checkpoint.

## Target and execution convention

The prediction target is the adjusted-open return from the next observed row to
the sixth observed row after the signal. Operationally:

1. Features and the score are available after date-T close.
2. The portfolio enters at the next adjusted open.
3. It exits at the sixth adjusted open.
4. Portfolios are rebalanced every five market sessions.

The row-based horizon may span more calendar sessions when an individual stock
has missing observations. The measured mismatch rate is reported separately in
`reports/tables/horizon_integrity.csv`.

## Portfolio construction

At each rebalance, securities are ranked by predicted score. The portfolio
holds 50 equal-weight names. Existing holdings remain eligible while ranked in
the Top 100, subject to a minimum replacement rate of 10% of the portfolio at
each rebalance. This prevents the retention buffer from freezing the portfolio.

One-way executed turnover includes:

- changes in selected stock weights; and
- changes in aggregate portfolio exposure.

The default transaction cost is 15 bps multiplied by one-way executed turnover.
Sensitivity is evaluated at 0, 15, 25 and 35 bps.

## Risk overlay

The primary portfolio combines:

- a 15% annualized volatility target estimated from the preceding ten
  rebalance returns; and
- a 50% maximum exposure rule when prior portfolio drawdown exceeds 15%.

Only information available before the current rebalance is used. The ablation
report evaluates no overlay, volatility-only, drawdown-only and the full rule.

## Metrics

- IC: mean daily Spearman cross-sectional correlation between model score and
  realized five-session return.
- ICIR: mean daily IC divided by its standard deviation.
- Annualized return: compounded rebalance return annualized with 252/5 periods.
- Information ratio: mean active rebalance return divided by its standard
  deviation, annualized with the same frequency.
- Maximum drawdown: largest peak-to-trough decline from a wealth curve including
  initial capital of 1.0.
- Benchmark: equal-weight return across eligible securities with valid forward
  returns on the same signal date.

Baseline comparisons use the identical observations and no-risk portfolio
engine for equal-weight factor score, cross-sectional Ridge, lagged Ridge and
Transformer signals.
