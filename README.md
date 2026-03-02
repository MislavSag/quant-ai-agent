# quant-ai-agent

AI agent for automated quantitative investment research. Describe a trading strategy in plain English (as a markdown file), and the agent will parse it, check data availability, generate backtest code, execute it, run robustness tests, and produce a performance report — all automatically.

## How It Works

The agent runs a multi-step pipeline:

1. **Parse** — An LLM reads your strategy markdown and extracts a structured specification (signal logic, universe, rebalance rules, required data)
2. **Feasibility check** — Compares required data against the local data catalog to verify everything is available
3. **Code generation** — The LLM writes a complete Python backtest script using the project's built-in data loader and backtester
4. **Execution with self-healing** — Runs the script in a subprocess; if it fails, the LLM reads the error and generates a fixed version (up to 3 retries)
5. **Robustness testing** — Automatically generates and runs parameter variations (universe size, rebalance frequency, weighting scheme, signal lookback, time period)
6. **Reporting** — Produces a markdown report with baseline and robustness results

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- Market data in the expected directory structure (default: `F:\data`)
- An OpenAI-compatible LLM endpoint (configured via `.env`)

## Installation

```bash
# Clone the repo
git clone <repo-url>
cd quant-ai-agent

# Install with uv
uv sync

# Copy and configure environment variables
cp .env.example .env
# Edit .env with your LLM endpoint and data path
```

## Configuration

Create a `.env` file in the project root:

```env
# LLM endpoint (OpenAI-compatible)
OPENCLAW_BASE_URL=http://localhost:18789/v1
OPENCLAW_GATEWAY_TOKEN=your_token_here
OPENCLAW_MODEL=openclaw:main
OPENCLAW_TIMEOUT_SECS=120

# Path to your market data
DATA_ROOT=F:/data

# Where results are saved
RESULTS_DIR=results
```

The agent uses any OpenAI-compatible API. Point `OPENCLAW_BASE_URL` to your endpoint (e.g., OpenAI, Ollama, vLLM, LiteLLM, or a custom gateway).

## Usage

### Run a strategy

Write your strategy as a markdown file (see `strategies/example_momentum.md` for the format), then:

```bash
uv run quant-agent run strategies/example_momentum.md
```

This runs the full pipeline: parse, feasibility check, baseline backtest, robustness tests, and report generation.

#### Options

```bash
# Skip robustness tests (baseline only, much faster)
uv run quant-agent run strategies/my_strategy.md --skip-robustness

# Limit the number of robustness variations
uv run quant-agent run strategies/my_strategy.md --max-robustness 5

# Verbose logging
uv run quant-agent run strategies/my_strategy.md -v
```

### View the data catalog

```bash
# Show available datasets
uv run quant-agent catalog

# Force rebuild the catalog
uv run quant-agent catalog --rebuild
```

### List past strategies

```bash
uv run quant-agent list
```

## Writing a Strategy File

Strategy files are plain markdown. The LLM parses them, so there's no rigid schema — just describe your strategy clearly. A good strategy file includes:

- **Overview** — What the strategy does in one paragraph
- **Universe** — Which instruments to trade and any filters (liquidity, price, sector)
- **Signal** — How to compute the trading signal (be specific about lookback windows, formulas)
- **Positions** — How to go from signal to positions (long/short, weighting, rebalance frequency)
- **Data Needed** — What data the strategy requires

Example (`strategies/example_momentum.md`):

```markdown
# Cross-Sectional Momentum Strategy

## Overview
Classic cross-sectional momentum on US equities. Rank by past 12-month return
(skipping most recent month), long top decile, short bottom decile.

## Universe
All US stocks with >= $1M average daily dollar volume. Exclude price < $5.

## Signal
Cumulative return from t-252 to t-21 (12 months minus 1 month skip).

## Positions
- Long: Top 10% by signal (equal weight)
- Short: Bottom 10% by signal (equal weight)
- Rebalance monthly

## Data Needed
- Daily adjusted close prices for US equities
- Daily volume for liquidity filtering
```

## Output Structure

Results are saved under `results/<strategy_id>/`:

```
results/example_momentum_3a3b0ff9/
  spec.json                  # Parsed strategy specification
  baseline/
    backtest_v1.py           # Generated backtest code (v2, v3 if retries needed)
    results.json             # Performance metrics
    returns.csv              # Daily strategy returns
    equity_curve.csv         # Cumulative equity curve
    positions.csv            # Daily position weights
  robustness_rebalance_W/    # One folder per robustness variation
    ...
  report.md                  # Final summary report
```

## Data Layout

The agent expects market data organized under `DATA_ROOT`:

```
F:/data/
  equity/
    daily_fmp/               # Per-date CSVs with columns: symbol, date, open, high, low, close, adjClose, volume
  macro/
    fred.csv                 # FRED macro indicators
  crypto/
    binance/                 # Binance spot, perps, funding rates
  option/                    # Options data
```

On first run, the agent builds a Parquet cache (`cache/equity_daily_fmp.parquet`) from the per-date CSVs. This takes ~20 minutes the first time but makes subsequent loads near-instant.

## Key Modules

| Module | Purpose |
|---|---|
| `agent.py` | Main orchestrator — runs the full pipeline |
| `cli.py` | Command-line interface |
| `strategy_parser.py` | LLM-based markdown to structured spec |
| `feasibility.py` | Checks data availability against catalog |
| `code_generator.py` | LLM generates runnable Python backtest scripts |
| `executor.py` | Runs generated scripts in subprocess with timeout |
| `backtester.py` | Vectorized pandas/numpy backtester |
| `metrics.py` | Sharpe, CAGR, max drawdown, Sortino, Calmar, etc. |
| `robustness.py` | Generates parameter variations for robustness tests |
| `data_loader.py` | Fast data loading with Parquet caching |
| `data_catalog.py` | Discovers and describes available datasets |
| `storage.py` | SQLite metadata + Parquet time series storage |
| `reporter.py` | Generates markdown performance reports |
| `llm.py` | OpenAI-compatible LLM client with retry logic |
| `config.py` | Pydantic-settings configuration from `.env` |

## Performance Notes

- **First data load**: ~20 min to build Parquet cache from ~9000 per-date CSVs (138M rows)
- **Subsequent loads**: ~10 seconds from cached Parquet
- **Baseline backtest**: ~5-8 min total (data loading + LLM code generation + execution)
- **Full pipeline with robustness**: ~1-2 hours depending on the number of variations and LLM response time
