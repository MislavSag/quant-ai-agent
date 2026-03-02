"""Scan the local data folder and build a structured metadata catalog.

The catalog is a JSON file describing every dataset: path, format, columns,
date range, frequency, and description. The agent uses this to decide
whether it has the data needed for a given strategy.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from quant_agent.config import settings

log = logging.getLogger(__name__)

CATALOG_PATH = Path("data_catalog.json")

# ---------------------------------------------------------------------------
# Known dataset definitions — we describe the major datasets explicitly
# so the catalog is rich and useful without needing to read every file.
# ---------------------------------------------------------------------------

KNOWN_DATASETS: list[dict] = [
    {
        "id": "equity_daily_fmp",
        "name": "US Equity Daily (FMP, per-date files)",
        "path": "equity/daily_fmp",
        "format": "csv_per_date",
        "columns": ["symbol", "date", "open", "low", "high", "close", "adjClose", "volume"],
        "frequency": "daily",
        "asset_class": "equity",
        "region": "US",
        "description": "Daily OHLCV for all US equities from Financial Modeling Prep. "
                       "One CSV per trading date since 1990. ~256M rows total.",
    },
    {
        "id": "equity_daily_fmp_all",
        "name": "US Equity Daily (FMP, single file)",
        "path": "equity/daily_fmp_all.csv",
        "format": "csv",
        "columns": ["symbol", "date", "open", "low", "high", "close", "adjClose", "volume"],
        "frequency": "daily",
        "asset_class": "equity",
        "region": "US",
        "description": "Same as equity_daily_fmp but consolidated into one large CSV (~256M rows). "
                       "Use per-date files for efficiency.",
    },
    {
        "id": "equity_daily_eodhd",
        "name": "US Equity Daily (EODHD, per-ticker files)",
        "path": "equity/us/us_daily_eodhd",
        "format": "csv_per_ticker",
        "columns": ["Date", "Open", "High", "Low", "Close", "Adjusted_close", "Volume"],
        "frequency": "daily",
        "asset_class": "equity",
        "region": "US",
        "description": "Daily OHLCV from EODHD. ~14,391 individual ticker CSV files.",
    },
    {
        "id": "equity_market_cap",
        "name": "US Equity Market Cap + Adjusted Prices (FMP)",
        "path": "equity/us/fundamentals/fmp_eod_prices_adj_and_market_cap.parquet",
        "format": "parquet",
        "columns": ["symbol", "date", "adjClose", "market_cap"],
        "frequency": "daily",
        "asset_class": "equity",
        "region": "US",
        "description": "Daily adjusted close prices and market capitalization.",
    },
    {
        "id": "equity_fundamentals",
        "name": "US Equity Fundamentals",
        "path": "equity/us/fundamentals/fundamentals.parquet",
        "format": "parquet",
        "columns": [],
        "frequency": "quarterly",
        "asset_class": "equity",
        "region": "US",
        "description": "Fundamental data (P/E, P/B, etc.) for US equities.",
    },
    {
        "id": "equity_balance_sheet_fmp",
        "name": "US Balance Sheet (FMP bulk)",
        "path": "equity/us/fundamentals/balance-sheet-statement-bulk",
        "format": "csv_dir",
        "columns": [],
        "frequency": "quarterly",
        "asset_class": "equity",
        "region": "US",
        "description": "Quarterly balance sheet statements from FMP.",
    },
    {
        "id": "equity_income_fmp",
        "name": "US Income Statement (FMP bulk)",
        "path": "equity/us/fundamentals/income-statement-bulk",
        "format": "csv_dir",
        "columns": [],
        "frequency": "quarterly",
        "asset_class": "equity",
        "region": "US",
        "description": "Quarterly income statements from FMP.",
    },
    {
        "id": "equity_cashflow_fmp",
        "name": "US Cash Flow Statement (FMP bulk)",
        "path": "equity/us/fundamentals/cash-flow-statement-bulk",
        "format": "csv_dir",
        "columns": [],
        "frequency": "quarterly",
        "asset_class": "equity",
        "region": "US",
        "description": "Quarterly cash flow statements from FMP.",
    },
    {
        "id": "equity_dividends",
        "name": "US Equity Dividends",
        "path": "equity/us/fundamentals/dividends.parquet",
        "format": "parquet",
        "columns": [],
        "frequency": "event",
        "asset_class": "equity",
        "region": "US",
        "description": "Dividend payment history.",
    },
    {
        "id": "equity_earnings",
        "name": "US Earnings Announcements",
        "path": "equity/us/fundamentals/earning_announcements.parquet",
        "format": "parquet",
        "columns": [],
        "frequency": "event",
        "asset_class": "equity",
        "region": "US",
        "description": "Earnings announcement dates and surprises.",
    },
    {
        "id": "equity_earning_surprises",
        "name": "US Earnings Surprises",
        "path": "equity/us/fundamentals/earning_surprises.parquet",
        "format": "parquet",
        "columns": [],
        "frequency": "event",
        "asset_class": "equity",
        "region": "US",
        "description": "Earnings surprise data (actual vs estimate).",
    },
    {
        "id": "equity_grades",
        "name": "US Analyst Grades",
        "path": "equity/us/fundamentals/grades.parquet",
        "format": "parquet",
        "columns": [],
        "frequency": "event",
        "asset_class": "equity",
        "region": "US",
        "description": "Analyst grade changes (upgrades/downgrades).",
    },
    {
        "id": "equity_targets",
        "name": "US Price Targets",
        "path": "equity/us/fundamentals/targets.parquet",
        "format": "parquet",
        "columns": [],
        "frequency": "event",
        "asset_class": "equity",
        "region": "US",
        "description": "Analyst price target updates.",
    },
    {
        "id": "equity_industry_sector",
        "name": "Industry/Sector Classification",
        "path": "equity/industry_sector.csv",
        "format": "csv",
        "columns": ["symbol", "sector_yf", "sector_fmp", "industry_yf", "industry_fmp"],
        "frequency": "static",
        "asset_class": "equity",
        "region": "global",
        "description": "Sector and industry classification from Yahoo Finance and FMP.",
    },
    {
        "id": "equity_etf_constituents",
        "name": "ETF Constituents (historical)",
        "path": "equity/us/etf_constituents",
        "format": "csv_per_etf",
        "columns": ["date", "ticker", "symbol", "last_update", "weight", "shares_held", "market_value"],
        "frequency": "daily",
        "asset_class": "equity",
        "region": "US",
        "description": "Historical ETF constituent holdings with weights.",
    },
    {
        "id": "equity_key_metrics",
        "name": "US Key Metrics (FMP bulk)",
        "path": "equity/us/fundamentals/key-metrics-bulk",
        "format": "csv_dir",
        "columns": [],
        "frequency": "quarterly",
        "asset_class": "equity",
        "region": "US",
        "description": "Key financial metrics (ROE, ROA, etc.) from FMP.",
    },
    {
        "id": "equity_ratios",
        "name": "US Financial Ratios (FMP bulk)",
        "path": "equity/us/fundamentals/ratios-bulk",
        "format": "csv_dir",
        "columns": [],
        "frequency": "quarterly",
        "asset_class": "equity",
        "region": "US",
        "description": "Financial ratios from FMP.",
    },
    {
        "id": "equity_transcripts",
        "name": "Earnings Call Transcripts",
        "path": "equity/us/fundamentals/transcripts",
        "format": "dir",
        "columns": [],
        "frequency": "event",
        "asset_class": "equity",
        "region": "US",
        "description": "Earnings call transcripts text.",
    },
    {
        "id": "equity_transcript_sentiment",
        "name": "Transcript Sentiment (FinBERT)",
        "path": "equity/us/fundamentals/transcripts_sentiment_finbert",
        "format": "dir",
        "columns": [],
        "frequency": "event",
        "asset_class": "equity",
        "region": "US",
        "description": "FinBERT sentiment scores for earnings call transcripts.",
    },
    {
        "id": "macro_fred",
        "name": "FRED Macroeconomic Data",
        "path": "macro/fred.csv",
        "format": "csv",
        "columns": ["date", "series_id", "value", "realtime_start", "realtime_end", "vintage"],
        "frequency": "mixed",
        "asset_class": "macro",
        "region": "US",
        "description": "FRED macroeconomic time series (GDP, CPI, unemployment, etc.).",
    },
    {
        "id": "macro_fred_meta",
        "name": "FRED Series Metadata",
        "path": "macro/fred_meta.csv",
        "format": "csv",
        "columns": [],
        "frequency": "static",
        "asset_class": "macro",
        "region": "US",
        "description": "Metadata for FRED series (names, categories).",
    },
    {
        "id": "crypto_binance_spot",
        "name": "Binance Spot OHLC (hourly)",
        "path": "crypto/binance/binance_spot_1h.feather",
        "format": "feather",
        "columns": [],
        "frequency": "hourly",
        "asset_class": "crypto",
        "region": "global",
        "description": "Hourly spot OHLC from Binance.",
    },
    {
        "id": "crypto_binance_spot_daily",
        "name": "Binance Spot Daily OHLC",
        "path": "crypto/binance/binance_spot_production_1d_ohlc.csv",
        "format": "csv",
        "columns": [],
        "frequency": "daily",
        "asset_class": "crypto",
        "region": "global",
        "description": "Daily spot OHLC from Binance.",
    },
    {
        "id": "crypto_binance_perps",
        "name": "Binance Perpetuals OHLC (hourly)",
        "path": "crypto/binance/binance_perps_1h.feather",
        "format": "feather",
        "columns": [],
        "frequency": "hourly",
        "asset_class": "crypto",
        "region": "global",
        "description": "Hourly perpetual futures OHLC from Binance.",
    },
    {
        "id": "crypto_binance_funding",
        "name": "Binance Funding Rates",
        "path": "crypto/binance/binance_perps_funding.feather",
        "format": "feather",
        "columns": [],
        "frequency": "8h",
        "asset_class": "crypto",
        "region": "global",
        "description": "Perpetual futures funding rate data from Binance.",
    },
    {
        "id": "options_data",
        "name": "US Options Data",
        "path": "option",
        "format": "dir_by_year",
        "columns": [],
        "frequency": "daily",
        "asset_class": "options",
        "region": "US",
        "description": "Options data organized by year (2007-2024).",
    },
    {
        "id": "bonds_predictors",
        "name": "Bond Predictors (monthly)",
        "path": "bonds-predictors-month-20240616.csv",
        "format": "csv",
        "columns": [],
        "frequency": "monthly",
        "asset_class": "bonds",
        "region": "US",
        "description": "Monthly bond return predictors.",
    },
    {
        "id": "equity_eu",
        "name": "European Equity Data",
        "path": "equity/eu",
        "format": "dir",
        "columns": [],
        "frequency": "daily",
        "asset_class": "equity",
        "region": "EU",
        "description": "European equity price data.",
    },
    {
        "id": "equity_hr",
        "name": "Croatian Equity Data",
        "path": "equity/hr/prices.csv",
        "format": "csv",
        "columns": ["isin", "date", "open", "high", "low", "close", "volume"],
        "frequency": "daily",
        "asset_class": "equity",
        "region": "HR",
        "description": "Croatian equity daily prices (ISIN-based).",
    },
    {
        "id": "equity_minute",
        "name": "US Equity Minute Data",
        "path": "equity/us/minute",
        "format": "dir",
        "columns": [],
        "frequency": "minute",
        "asset_class": "equity",
        "region": "US",
        "description": "Minute-level US equity data.",
    },
    {
        "id": "equity_predictors_hour",
        "name": "US Equity Hourly Predictors",
        "path": "equity/us/predictors_hour",
        "format": "dir",
        "columns": [],
        "frequency": "hourly",
        "asset_class": "equity",
        "region": "US",
        "description": "Hourly equity predictors/features.",
    },
]


def _probe_date_range(full_path: Path) -> dict:
    """Try to determine date range from a dataset — fast, no full file reads."""
    info = {}
    try:
        if full_path.suffix == ".csv" and full_path.is_file():
            info["size_mb"] = round(full_path.stat().st_size / 1e6, 1)
            df = pd.read_csv(full_path, nrows=3)
            info["columns_sample"] = list(df.columns)
        elif full_path.suffix == ".parquet" and full_path.is_file():
            import pyarrow.parquet as pq
            meta = pq.read_metadata(full_path)
            info["approx_rows"] = meta.num_rows
            schema = pq.read_schema(full_path)
            info["columns_sample"] = schema.names[:15]
        elif full_path.suffix == ".feather" and full_path.is_file():
            info["size_mb"] = round(full_path.stat().st_size / 1e6, 1)
        elif full_path.is_dir():
            all_files = list(full_path.iterdir())
            info["num_files"] = len(all_files)
            if all_files:
                names = sorted(f.name for f in all_files)
                info["first_file"] = names[0]
                info["last_file"] = names[-1]
    except Exception as e:
        info["probe_error"] = str(e)[:200]
    return info


def build_catalog(data_root: Path | None = None) -> list[dict]:
    """Build the data catalog by enriching known datasets with probed info."""
    root = data_root or settings.data_root
    catalog = []

    for ds in KNOWN_DATASETS:
        entry = dict(ds)
        full_path = root / ds["path"]
        entry["exists"] = full_path.exists()
        if entry["exists"]:
            probe = _probe_date_range(full_path)
            entry.update(probe)
        catalog.append(entry)

    return catalog


def save_catalog(catalog: list[dict], path: Path | None = None) -> Path:
    """Save catalog to JSON."""
    out = path or CATALOG_PATH
    with open(out, "w") as f:
        json.dump(catalog, f, indent=2, default=str)
    log.info("Saved data catalog to %s (%d datasets)", out, len(catalog))
    return out


def load_catalog(path: Path | None = None) -> list[dict]:
    """Load catalog from JSON."""
    p = path or CATALOG_PATH
    if not p.exists():
        log.warning("Catalog not found at %s, building fresh...", p)
        catalog = build_catalog()
        save_catalog(catalog, p)
        return catalog
    with open(p) as f:
        return json.load(f)


def catalog_summary(catalog: list[dict] | None = None) -> str:
    """Return a concise text summary of the catalog for LLM context."""
    if catalog is None:
        catalog = load_catalog()

    lines = ["Available datasets:\n"]
    for ds in catalog:
        if not ds.get("exists", False):
            continue
        line = f"- **{ds['name']}** (id: {ds['id']})"
        line += f"\n  Path: {ds['path']}"
        line += f"\n  Format: {ds['format']}, Frequency: {ds['frequency']}"
        line += f"\n  Asset class: {ds['asset_class']}, Region: {ds['region']}"
        if ds.get("columns"):
            line += f"\n  Columns: {', '.join(ds['columns'])}"
        line += f"\n  {ds['description']}"
        if ds.get("num_files"):
            line += f"\n  Files: {ds['num_files']}"
        lines.append(line)
    return "\n".join(lines)
