# Cross-Sectional Momentum Strategy

## Overview

Classic cross-sectional momentum strategy on US equities. Rank stocks by their
past 12-month return (skipping the most recent month to avoid short-term reversal),
go long the top decile and short the bottom decile.

## Universe

All US stocks with available daily price data. Filter to stocks with at least
$1M average daily dollar volume over the past 60 trading days to ensure liquidity.
Exclude penny stocks (price < $1).

## Signal

For each stock on each rebalance date:
1. Calculate the cumulative return over the past 252 trading days (12 months)
2. Skip the most recent 21 trading days (1 month) to avoid short-term reversal
3. The signal = return from day t-252 to day t-21

## Positions

- **Long**: Top 10% of stocks by signal (equal weight)
- **Short**: Bottom 10% of stocks by signal (equal weight)
- Rebalance monthly (end of month)

## Data Needed

- Daily adjusted close prices for US equities
- Daily volume for liquidity filtering

## Expected Behavior

This is one of the most well-documented anomalies in finance (Jegadeesh & Titman, 1993).
Expected Sharpe ratio around 0.3-0.6 depending on the time period and universe.
The strategy has historically had sharp drawdowns during momentum crashes
(e.g., 2009 reversal).
