"""Robustness testing framework.

Generates parameter variations for a strategy and determines which
robustness tests make sense based on the strategy specification.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


@dataclass
class RobustnessVariation:
    """A single parameter variation to test."""
    name: str
    category: str  # universe, rebalance, weighting, signal, time_period
    description: str
    parameters: dict  # Overrides for the strategy spec / code generation
    extra_instructions: str = ""  # Additional instructions for code generator


def get_robustness_variations(spec: dict) -> list[RobustnessVariation]:
    """Determine which robustness tests apply to this strategy and return variations."""
    variations = []
    strategy_type = spec.get("strategy_type", "other")
    asset_class = spec.get("asset_class", "equity")
    long_only = spec.get("long_only", True)
    universe_desc = spec.get("universe_description", "").lower()

    # -----------------------------------------------------------------------
    # I. Universe size tests — only for cross-sectional equity strategies
    # -----------------------------------------------------------------------
    is_cross_sectional = asset_class == "equity" and not _is_single_instrument(spec)
    if is_cross_sectional:
        for n, label in [(100, "Top 100"), (500, "Top 500"), (1000, "Top 1000")]:
            variations.append(RobustnessVariation(
                name=f"universe_{n}",
                category="universe",
                description=f"Universe: {label} most liquid stocks by dollar volume",
                parameters={"universe_size": n},
                extra_instructions=(
                    f"Filter the universe to the top {n} stocks by average daily dollar volume "
                    f"(price * volume) over the past 60 trading days. Recompute universe monthly."
                ),
            ))

        # Microcaps
        variations.append(RobustnessVariation(
            name="universe_microcap",
            category="universe",
            description="Universe: Microcap stocks (market cap < $300M)",
            parameters={"universe_filter": "microcap"},
            extra_instructions=(
                "Filter to stocks with market cap below $300 million. "
                "Use the market cap data from equity_market_cap dataset."
            ),
        ))

    # -----------------------------------------------------------------------
    # II. Rebalancing frequency tests
    # -----------------------------------------------------------------------
    for freq, label in [("D", "Daily"), ("W", "Weekly"), ("M", "Monthly")]:
        variations.append(RobustnessVariation(
            name=f"rebalance_{freq}",
            category="rebalance",
            description=f"Rebalance frequency: {label}",
            parameters={"rebalance_frequency": freq},
            extra_instructions=f"Set the rebalancing frequency to {label.lower()}.",
        ))

    # -----------------------------------------------------------------------
    # III. Weighting scheme tests
    # -----------------------------------------------------------------------
    if is_cross_sectional:
        variations.append(RobustnessVariation(
            name="weight_equal",
            category="weighting",
            description="Weighting: Equal weight",
            parameters={"weighting": "equal"},
            extra_instructions="Use equal weighting for all positions.",
        ))

        variations.append(RobustnessVariation(
            name="weight_inv_vol",
            category="weighting",
            description="Weighting: Inverse volatility",
            parameters={"weighting": "inverse_volatility"},
            extra_instructions=(
                "Weight positions by inverse of their trailing 60-day volatility. "
                "Normalize so weights sum to 1."
            ),
        ))

        variations.append(RobustnessVariation(
            name="weight_risk_parity",
            category="weighting",
            description="Weighting: Risk parity (equal risk contribution)",
            parameters={"weighting": "risk_parity"},
            extra_instructions=(
                "Use a simple risk parity approach: weight each position inversely "
                "proportional to its trailing 60-day volatility, then normalize. "
                "This approximates equal risk contribution."
            ),
        ))

    # -----------------------------------------------------------------------
    # IV. Signal variations (lookback windows)
    # -----------------------------------------------------------------------
    lookback = spec.get("lookback_periods", {})
    if lookback or strategy_type in ("momentum", "mean_reversion"):
        for window, label in [(21, "1 month"), (63, "3 months"), (126, "6 months"), (252, "12 months")]:
            variations.append(RobustnessVariation(
                name=f"lookback_{window}d",
                category="signal",
                description=f"Signal lookback: {label} ({window} trading days)",
                parameters={"lookback_days": window},
                extra_instructions=(
                    f"Modify the signal lookback period to {window} trading days ({label})."
                ),
            ))

    # -----------------------------------------------------------------------
    # V. Time-period sensitivity tests
    # -----------------------------------------------------------------------
    variations.append(RobustnessVariation(
        name="period_2005_2015",
        category="time_period",
        description="Time period: 2005-2015",
        parameters={"start_date": "2005-01-01", "end_date": "2015-12-31"},
        extra_instructions="Restrict the backtest to the period 2005-01-01 to 2015-12-31.",
    ))
    variations.append(RobustnessVariation(
        name="period_2015_2025",
        category="time_period",
        description="Time period: 2015-2025",
        parameters={"start_date": "2015-01-01", "end_date": "2025-12-31"},
        extra_instructions="Restrict the backtest to the period 2015-01-01 to 2025-12-31.",
    ))
    variations.append(RobustnessVariation(
        name="period_2010_2020",
        category="time_period",
        description="Time period: 2010-2020",
        parameters={"start_date": "2010-01-01", "end_date": "2020-12-31"},
        extra_instructions="Restrict the backtest to the period 2010-01-01 to 2020-12-31.",
    ))

    log.info("Generated %d robustness variations for strategy '%s'",
             len(variations), spec.get("strategy_name", "?"))
    return variations


def _is_single_instrument(spec: dict) -> bool:
    """Check if the strategy trades only a single instrument."""
    desc = (spec.get("universe_description", "") + " " +
            spec.get("signal_description", "")).lower()
    single_indicators = ["vix", "spy only", "single etf", "single stock",
                         "one instrument", "btc only", "bitcoin only"]
    return any(ind in desc for ind in single_indicators)
