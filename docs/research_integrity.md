# Research Integrity and Reproducibility

## Evaluation contract

The research evidence is divided into a 2022 validation segment and a 2023-2025
final test. Both are reported in every primary output. The 2022 segment provides
a full bear-market observation, while the final test remains independent of
model selection.

Forward targets are purged at training/validation and validation/test
boundaries. Feature windows and Transformer sequences are formed within each
security, and prediction rows retain explicit signal and target-exit dates.

## Evidence layers

The project stores three levels of evidence:

1. `reports/tables/`: compact headline, baseline, uncertainty and ablation
   metrics.
2. `reports/ledgers/`: rebalance-level returns, turnover, costs, exposure and
   configuration labels.
3. `artifacts/cache/`: stock-date predictions plus metadata tying them to the
   data, factors and checkpoint.

This separation allows headline metrics to be recalculated without rerunning
model inference.

## Uncertainty and robustness

Portfolio returns use a circular moving-block bootstrap with four-rebalance
blocks. Daily IC uses twenty-session blocks. Each segment uses 2,000 draws with
fixed seeds, so the reported intervals are deterministic and reproducible.

Robustness reports cover:

- 0/15/25/35 bps transaction costs;
- four risk-overlay configurations;
- full-universe versus bottom-decile market-cap exclusion;
- calendar-year performance; and
- row-based versus common-calendar target dates.

## Cache validation

The prediction-cache metadata records schema version, row count, date range,
factor names, sequence length, price/target conventions and SHA-256 hashes for
the factor configuration and model checkpoint. Cache loading validates these
contracts before the ledger is used.

## Known data constraints

Historical ST status, daily tradability, limit-up/limit-down state and explicit
suspension fields are not available in the local dataset. The project does not
substitute current security names for historical ST membership. Consequently,
the universe-ablation output labels ST filtering as not evaluated.

Because forward dates advance through each security's observed rows, missing
observations can extend the calendar holding period. The affected share is
0.61% overall, 0.55% in validation and 0.18% in the final test.

The final test spans three calendar years and one trained Transformer
checkpoint. The bootstrap evidence supports stable IC more strongly than a
statistically conclusive excess-return claim, and no multi-seed training claim
is made.

## Reproduction checks

Before treating outputs as current evidence:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m a_share_alpha.backtest
```

The remaining report modules consume the regenerated rebalance ledger and local
prediction cache. No external data service is required.
