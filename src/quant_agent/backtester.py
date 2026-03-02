"""Fast vectorized backtester using pandas/numpy.

Design principles:
- Signal → positions → returns, fully vectorized
- No event-driven loop — pure array operations
- Transaction costs are optional (configurable)
- Works for both cross-sectional (multi-asset) and time-series (single-asset) strategies
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_agent.metrics import compute_all_metrics


class BacktestResult:
    """Container for backtest results."""

    def __init__(
        self,
        returns: pd.Series,
        positions: pd.DataFrame | pd.Series,
        equity_curve: pd.Series,
        metrics: dict[str, float],
        config: dict,
    ):
        self.returns = returns
        self.positions = positions
        self.equity_curve = equity_curve
        self.metrics = metrics
        self.config = config

    def summary(self) -> str:
        lines = ["=== Backtest Results ==="]
        for k, v in self.metrics.items():
            if isinstance(v, float):
                lines.append(f"  {k:25s}: {v:>12.4f}")
            else:
                lines.append(f"  {k:25s}: {v!s:>12}")
        lines.append(f"  {'period':25s}: {self.returns.index[0].date()} → {self.returns.index[-1].date()}")
        return "\n".join(lines)


def backtest_from_positions(
    prices: pd.DataFrame,
    positions: pd.DataFrame,
    *,
    transaction_cost_bps: float = 0.0,
    slippage_bps: float = 0.0,
    initial_capital: float = 1.0,
) -> BacktestResult:
    """Run a backtest given a prices DataFrame and a positions (weights) DataFrame.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily prices, index=dates, columns=tickers.
    positions : pd.DataFrame
        Target portfolio weights, same shape as prices.
        Weights should sum to <=1 (remainder is cash).
    transaction_cost_bps : float
        One-way transaction cost in basis points.
    slippage_bps : float
        One-way slippage in basis points.
    initial_capital : float
        Starting equity (default 1.0 for percentage returns).

    Returns
    -------
    BacktestResult
    """
    # Align
    common_dates = prices.index.intersection(positions.index)
    common_cols = prices.columns.intersection(positions.columns)
    prices = prices.loc[common_dates, common_cols]
    positions = positions.loc[common_dates, common_cols]

    # Forward-fill prices, fill remaining NaN with 0 for positions
    prices = prices.ffill()
    positions = positions.fillna(0.0)

    # Daily asset returns — clip extreme values to handle data errors
    # (delistings, corporate actions, stale prices can produce 1000%+ daily moves)
    asset_returns = prices.pct_change().fillna(0.0)
    asset_returns = asset_returns.clip(lower=-0.5, upper=1.0)  # cap at -50% / +100% per day

    # Shift positions by 1 day: trade at close, get next-day return
    shifted_pos = positions.shift(1).fillna(0.0)

    # Portfolio return before costs
    port_returns = (shifted_pos * asset_returns).sum(axis=1)
    port_returns = port_returns.clip(lower=-0.2, upper=0.2)  # cap portfolio at ±20%/day

    # Transaction costs
    if transaction_cost_bps > 0 or slippage_bps > 0:
        turnover = shifted_pos.diff().abs().sum(axis=1).fillna(0.0)
        total_cost_bps = transaction_cost_bps + slippage_bps
        port_returns -= turnover * total_cost_bps / 10_000

    # Equity curve
    equity_curve = initial_capital * (1 + port_returns).cumprod()

    config = {
        "transaction_cost_bps": transaction_cost_bps,
        "slippage_bps": slippage_bps,
        "initial_capital": initial_capital,
        "n_assets": len(common_cols),
        "n_days": len(common_dates),
    }

    metrics = compute_all_metrics(port_returns, equity_curve)

    return BacktestResult(
        returns=port_returns,
        positions=shifted_pos,
        equity_curve=equity_curve,
        metrics=metrics,
        config=config,
    )


def backtest_long_short(
    prices: pd.DataFrame,
    signal: pd.DataFrame,
    *,
    top_n: int | None = None,
    top_pct: float | None = None,
    bottom_n: int | None = None,
    bottom_pct: float | None = None,
    weighting: str = "equal",
    rebalance_freq: str = "M",
    transaction_cost_bps: float = 5.0,
) -> BacktestResult:
    """Convenience: build positions from a cross-sectional signal and run backtest.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily prices.
    signal : pd.DataFrame
        Signal values, same shape as prices. Higher = more bullish.
    top_n / top_pct : int or float
        Number or fraction of assets in the long leg.
    bottom_n / bottom_pct : int or float
        Number or fraction of assets in the short leg (if None, long-only).
    weighting : str
        "equal" for equal weight within each leg.
    rebalance_freq : str
        Pandas offset alias: "D", "W", "M", "Q" etc.

    Returns
    -------
    BacktestResult
    """
    # Resample signal to rebalance dates
    rebal_dates = signal.resample(rebalance_freq).last().index
    positions = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)

    for date in rebal_dates:
        if date not in signal.index:
            continue
        row = signal.loc[date].dropna()
        if len(row) == 0:
            continue
        ranked = row.rank(ascending=True)
        n_assets = len(ranked)

        # Determine top/bottom counts
        if top_n is not None:
            n_long = min(top_n, n_assets)
        elif top_pct is not None:
            n_long = max(1, int(n_assets * top_pct))
        else:
            n_long = max(1, n_assets // 10)  # default top decile

        # Long positions
        long_tickers = ranked.nlargest(n_long).index
        if weighting == "equal":
            w_long = 1.0 / n_long
        else:
            w_long = 1.0 / n_long

        positions.loc[date, long_tickers] = w_long

        # Short positions (optional)
        if bottom_n is not None or bottom_pct is not None:
            if bottom_n is not None:
                n_short = min(bottom_n, n_assets)
            else:
                n_short = max(1, int(n_assets * bottom_pct))
            short_tickers = ranked.nsmallest(n_short).index
            w_short = -1.0 / n_short
            positions.loc[date, short_tickers] = w_short

    # Forward-fill positions between rebalance dates
    positions = positions.replace(0.0, np.nan)
    # Only forward-fill on rebalance dates rows that were set
    positions = positions.ffill()
    positions = positions.fillna(0.0)

    return backtest_from_positions(
        prices, positions, transaction_cost_bps=transaction_cost_bps
    )
