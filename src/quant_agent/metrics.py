"""Performance metrics for strategy evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cagr(equity_curve: pd.Series) -> float:
    """Compound annual growth rate from an equity curve (indexed by date)."""
    if len(equity_curve) < 2:
        return 0.0
    total_return = equity_curve.iloc[-1] / equity_curve.iloc[0]
    days = (equity_curve.index[-1] - equity_curve.index[0]).days
    if days <= 0:
        return 0.0
    return float(total_return ** (365.25 / days) - 1)


def max_drawdown(equity_curve: pd.Series) -> float:
    """Maximum drawdown (as a negative fraction, e.g. -0.25 = -25%)."""
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return float(drawdown.min())


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Annualized Sharpe ratio from daily returns."""
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    excess = returns - risk_free_rate / 252
    return float(excess.mean() / excess.std() * np.sqrt(252))


def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Annualized Sortino ratio from daily returns."""
    if len(returns) < 2:
        return 0.0
    excess = returns - risk_free_rate / 252
    downside = excess[excess < 0]
    if len(downside) == 0 or downside.std() == 0:
        return float("inf") if excess.mean() > 0 else 0.0
    return float(excess.mean() / downside.std() * np.sqrt(252))


def calmar_ratio(equity_curve: pd.Series) -> float:
    """Calmar ratio = CAGR / |MaxDrawdown|."""
    mdd = max_drawdown(equity_curve)
    if mdd == 0:
        return 0.0
    return cagr(equity_curve) / abs(mdd)


def annual_volatility(returns: pd.Series) -> float:
    """Annualized volatility from daily returns."""
    if len(returns) < 2:
        return 0.0
    return float(returns.std() * np.sqrt(252))


def win_rate(returns: pd.Series) -> float:
    """Fraction of positive-return days."""
    if len(returns) == 0:
        return 0.0
    return float((returns > 0).sum() / len(returns))


def profit_factor(returns: pd.Series) -> float:
    """Sum of gains / sum of losses."""
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def compute_all_metrics(
    returns: pd.Series,
    equity_curve: pd.Series | None = None,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """Compute all metrics and return as a flat dict."""
    if equity_curve is None:
        equity_curve = (1 + returns).cumprod()

    return {
        "cagr": cagr(equity_curve),
        "max_drawdown": max_drawdown(equity_curve),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate),
        "sortino_ratio": sortino_ratio(returns, risk_free_rate),
        "calmar_ratio": calmar_ratio(equity_curve),
        "annual_volatility": annual_volatility(returns),
        "win_rate": win_rate(returns),
        "profit_factor": profit_factor(returns),
        "total_return": float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1)
            if len(equity_curve) >= 2 else 0.0,
        "num_trading_days": len(returns),
    }
