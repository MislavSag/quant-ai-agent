"""Efficient data loading with Parquet caching.

The per-date FMP CSV files are slow to load individually. This module provides
fast data loading by:
1. On first load, reading CSVs and caching as a consolidated Parquet file
2. On subsequent loads, reading directly from the cached Parquet
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from quant_agent.config import settings

log = logging.getLogger(__name__)

CACHE_DIR = Path("cache")


def load_equity_daily(
    start_date: str = "2000-01-01",
    end_date: str = "2025-12-31",
    columns: list[str] | None = None,
    min_avg_dollar_volume: float = 0,
) -> pd.DataFrame:
    """Load US equity daily data efficiently.

    Returns a long-format DataFrame with columns:
    symbol, date, open, high, low, close, adjClose, volume

    Uses Parquet cache for speed. First call builds the cache (~20 min),
    subsequent calls load in seconds.

    Parameters
    ----------
    min_avg_dollar_volume : float
        If > 0, pre-filter to symbols whose average daily dollar volume
        (close * volume) over the date range exceeds this threshold.
        Dramatically reduces data size (e.g. 1M threshold → ~5K symbols).
    """
    cache_path = CACHE_DIR / "equity_daily_fmp.parquet"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        log.info("Loading from Parquet cache: %s", cache_path)
        df = pd.read_parquet(cache_path)
    else:
        log.info("Building Parquet cache (first time, may take a few minutes)...")
        df = _build_cache_from_csvs(cache_path)

    # Filter date range
    df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]

    # Pre-filter illiquid symbols
    if min_avg_dollar_volume > 0:
        df["_dv"] = df["close"].abs() * df["volume"].abs()
        avg_dv = df.groupby("symbol")["_dv"].mean()
        keep = avg_dv[avg_dv >= min_avg_dollar_volume].index
        df = df[df["symbol"].isin(keep)].drop(columns=["_dv"])
        log.info("Filtered to %d symbols with avg dollar volume >= %s",
                 len(keep), f"{min_avg_dollar_volume:,.0f}")

    if columns:
        avail = [c for c in columns if c in df.columns]
        df = df[avail]

    return df


def load_equity_wide(
    start_date: str = "2000-01-01",
    end_date: str = "2025-12-31",
    value_col: str = "adjClose",
    min_avg_dollar_volume: float = 100_000,
) -> pd.DataFrame:
    """Load equity data and return as a wide (pivot) DataFrame.

    Index = dates, columns = tickers, values = value_col.
    Pre-filters illiquid symbols for performance.
    """
    df = load_equity_daily(start_date, end_date,
                           columns=["symbol", "date", value_col],
                           min_avg_dollar_volume=min_avg_dollar_volume)
    wide = df.pivot_table(index="date", columns="symbol", values=value_col, aggfunc="last")
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index()


def load_equity_prices_and_volumes(
    start_date: str = "2000-01-01",
    end_date: str = "2025-12-31",
    min_avg_dollar_volume: float = 100_000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load prices (adjClose), close prices, and volumes as wide DataFrames.

    Returns (adjclose_wide, close_wide, volume_wide) — all aligned.
    Pre-filters illiquid symbols for performance.
    """
    df = load_equity_daily(start_date, end_date,
                           columns=["symbol", "date", "adjClose", "close", "volume"],
                           min_avg_dollar_volume=min_avg_dollar_volume)

    prices = df.pivot_table(index="date", columns="symbol", values="adjClose", aggfunc="last")
    close = df.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    volume = df.pivot_table(index="date", columns="symbol", values="volume", aggfunc="last")

    for w in (prices, close, volume):
        w.index = pd.to_datetime(w.index)
        w.sort_index(inplace=True)

    # Align columns
    common = prices.columns.intersection(close.columns).intersection(volume.columns)
    return prices[common], close[common], volume[common]


def _build_cache_from_csvs(cache_path: Path) -> pd.DataFrame:
    """Read all per-date CSVs and consolidate into a single Parquet file."""
    data_dir = settings.data_root / "equity" / "daily_fmp"
    files = sorted(data_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    log.info("Found %d daily CSV files in %s", len(files), data_dir)

    # Read in chunks for memory efficiency
    chunk_size = 500
    all_chunks = []

    for i in range(0, len(files), chunk_size):
        batch = files[i:i + chunk_size]
        dfs = []
        for f in batch:
            try:
                df = pd.read_csv(f, usecols=["symbol", "date", "open", "high", "low",
                                               "close", "adjClose", "volume"],
                                 dtype={"symbol": "str"})
                dfs.append(df)
            except (ValueError, KeyError):
                # Try with flexible column detection
                try:
                    df = pd.read_csv(f)
                    col_map = {}
                    for c in df.columns:
                        cl = c.lower().strip()
                        if cl == "symbol":
                            col_map[c] = "symbol"
                        elif cl == "date":
                            col_map[c] = "date"
                        elif cl in ("adjclose", "adjusted_close"):
                            col_map[c] = "adjClose"
                        elif cl == "open":
                            col_map[c] = "open"
                        elif cl == "high":
                            col_map[c] = "high"
                        elif cl == "low":
                            col_map[c] = "low"
                        elif cl == "close":
                            col_map[c] = "close"
                        elif cl == "volume":
                            col_map[c] = "volume"
                    df = df.rename(columns=col_map)
                    needed = ["symbol", "date", "adjClose", "volume"]
                    if all(c in df.columns for c in needed):
                        dfs.append(df[["symbol", "date", "open", "high", "low",
                                       "close", "adjClose", "volume"]])
                except Exception:
                    continue

        if dfs:
            chunk = pd.concat(dfs, ignore_index=True)
            all_chunks.append(chunk)

        loaded = min(i + chunk_size, len(files))
        log.info("  Loaded %d/%d files...", loaded, len(files))

    result = pd.concat(all_chunks, ignore_index=True)

    # Clean up types
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    for col in ["open", "high", "low", "close", "adjClose", "volume"]:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    result = result.dropna(subset=["date", "symbol", "adjClose"])
    result = result.sort_values(["date", "symbol"]).reset_index(drop=True)

    # Convert to efficient types
    result["symbol"] = result["symbol"].astype("category")
    result["date"] = result["date"].dt.strftime("%Y-%m-%d")  # Store as string for Parquet compat

    # Save cache
    result.to_parquet(cache_path, index=False)
    log.info("Cached %d rows to %s (%.1f MB)",
             len(result), cache_path, cache_path.stat().st_size / 1e6)

    return result
