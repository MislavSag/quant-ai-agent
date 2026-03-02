# Quant AI Agent — Project Plan

AI agent for automated quantitative investment research. It reads trading ideas
from markdown files, checks available data, generates backtest code, executes it,
runs robustness tests, and produces a structured report with performance metrics.

## Pipeline

```
1. Ingest         → Read markdown strategy file (local or Azure blob)
2. Catalog        → Scan local data folder (F:\data), build metadata index
3. Spec           → AI outputs structured strategy specification (JSON)
4. Feasibility    → Match spec against data catalog, confirm or reject
5. Code gen       → Generate vectorized backtest code using built-in backtester
6. Execute        → Run in subprocess with timeout
7. Retry loop     → If errors, feed traceback back to AI (max 3 attempts)
8. Metrics        → CAGR, Max DD, Sharpe, Sortino, Calmar, etc.
9. Robustness     → Universe / rebalance / weighting / signal / time-period tests
10. Confirm       → Optional: cross-validate with vectorbt
11. Store         → Save results (Parquet for time series, SQLite for metadata)
12. Report        → Generate summary report with key metrics and charts
```

## Architecture

Two clean layers:

1. **Agent layer** — LLM calls (via OpenClaw), markdown parsing, decision-making,
   code generation, error recovery
2. **Quant library** — backtester, metrics, data loading, robustness tests
   (pure Python, no LLM dependency, independently testable)

## Project Structure

```
quant-ai-agent/
├── pyproject.toml
├── .env                          # OpenClaw credentials, paths
├── PLAN.md
├── src/
│   └── quant_agent/
│       ├── __init__.py
│       ├── config.py             # Settings via pydantic-settings
│       ├── llm.py                # OpenAI-compatible LLM client
│       ├── data_catalog.py       # Scan F:\data, build JSON metadata
│       ├── strategy_parser.py    # Parse markdown → structured spec
│       ├── feasibility.py        # Check data availability for spec
│       ├── code_generator.py     # LLM generates backtest code
│       ├── executor.py           # Run code in subprocess with timeout
│       ├── backtester.py         # Vectorized pandas/numpy backtester
│       ├── metrics.py            # CAGR, Sharpe, MaxDD, Sortino, Calmar
│       ├── robustness.py         # Parametric robustness test runner
│       ├── storage.py            # SQLite metadata + Parquet results
│       ├── reporter.py           # Summary report generation
│       └── agent.py              # Main orchestrator pipeline
├── strategies/                   # Input: markdown strategy files
│   └── example_momentum.md
├── results/                      # Output: per-strategy results
└── tests/
```

## Data Sources (F:\data)

| Source | Path | Format | Description |
|--------|------|--------|-------------|
| US Daily (FMP) | equity/daily_fmp/ | CSV per date | OHLCV since 1990, ~256M rows total |
| US Daily (EODHD) | equity/us/us_daily_eodhd/ | CSV per ticker | 14,391 tickers, OHLCV |
| Fundamentals | equity/us/fundamentals/ | Parquet/CSV | Balance sheets, income, cash flow, dividends, earnings |
| ETF Constituents | equity/us/etf_constituents/ | CSV | Historical holdings with weights |
| Industry/Sector | equity/industry_sector.csv | CSV | Sector and industry classification |
| Market Cap | equity/us/fundamentals/fmp_eod_prices_adj_and_market_cap.parquet | Parquet | Daily market cap |
| Macro (FRED) | macro/fred.csv | CSV | FRED macroeconomic series |
| Crypto | crypto/binance/ | Feather/CSV | Spot + perps OHLC, funding rates |
| Options | option/ | By year | Options data 2007-2024 |
| Bonds | bonds-predictors-month-20240616.csv | CSV | Bond predictors |
| Indices/ETF | indecies/etf/hour/ | — | Hourly ETF data |
| EU Equity | equity/eu/ | — | European equity data |
| HR Equity | equity/hr/ | CSV | Croatian market (ISIN-based) |

## Robustness Tests (Hardcoded When Applicable)

1. **Universe size**: Top 100 / 500 / 1000 most liquid stocks, microcaps
2. **Rebalance frequency**: Daily, weekly, monthly, adaptive
3. **Weighting**: Equal weight, inverse volatility, min variance
4. **Signal variations**: Different lookback windows, ensemble of signals
5. **Time-period sensitivity**: Split into sub-periods, check consistency

Each robustness test re-runs the full backtest with modified parameters.
The agent skips tests that don't make sense (e.g., universe tests for a
single-instrument VIX strategy).

## LLM Integration

- Provider: OpenClaw (OpenAI-compatible API)
- Endpoint: configurable via .env (default localhost:18789)
- Used for: strategy parsing, feasibility assessment, code generation, error fixing

## Storage

- **SQLite** (`results/strategies.db`): strategy metadata, specs, run configs,
  summary metrics
- **Parquet** (`results/<strategy_id>/`): daily returns, positions, equity curves

## Tech Stack

- Python 3.14+
- uv package manager
- pandas, numpy, pyarrow (data/backtest)
- openai (LLM client)
- pydantic-settings (config)
- sqlite3 (stdlib, metadata storage)
