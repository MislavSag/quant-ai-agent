"""LLM-based backtest code generation.

Given a strategy specification and the data catalog, the LLM generates
a complete Python script that:
1. Loads the required data
2. Constructs the signal
3. Builds positions
4. Runs the backtest using our built-in backtester
5. Saves results to a standardized output path
"""

from __future__ import annotations

import logging
from pathlib import Path

from quant_agent import llm
from quant_agent.config import settings
from quant_agent.data_catalog import catalog_summary

log = logging.getLogger(__name__)

CODEGEN_SYSTEM_PROMPT = """\
You are an expert quantitative developer. Generate a COMPLETE, RUNNABLE Python
script that implements a trading strategy backtest.

## Rules

1. The script must be self-contained and runnable with: python script.py
2. Use only these imports: pandas, numpy, pathlib, json, sys
3. You MUST import and use the built-in backtester and metrics:
   ```python
   # Add project to path
   import sys
   sys.path.insert(0, "{project_root}/src")
   from quant_agent.backtester import backtest_from_positions, backtest_long_short
   from quant_agent.metrics import compute_all_metrics
   ```
4. Data is at: {data_root}
5. Save results to: {output_dir}
   - Save a JSON file "results.json" with the metrics dict
   - Save a CSV "returns.csv" with columns: date, strategy_return
   - Save a CSV "equity_curve.csv" with columns: date, equity
   - Save a CSV "positions.csv" with the positions DataFrame
6. Print the BacktestResult.summary() to stdout
7. Handle missing data gracefully (drop NaN, forward-fill prices)
8. Use adjusted close prices for backtesting (adjClose or Adjusted_close)
9. DO NOT use matplotlib or any plotting library
10. DO NOT install any packages — only use what's available
11. Make the code efficient — use vectorized operations, avoid loops over dates
12. The script must complete within 5 minutes on a normal machine

## Data loading — USE THE BUILT-IN DATA LOADER

IMPORTANT: For US equity daily data, ALWAYS use the built-in data loader.
It has Parquet caching and is much faster than reading raw CSVs.

```python
from quant_agent.data_loader import (
    load_equity_daily,           # Returns long-format DataFrame
    load_equity_wide,            # Returns wide pivot (dates x tickers)
    load_equity_prices_and_volumes,  # Returns (adjclose_wide, close_wide, volume_wide)
)

# Example 1: Load prices + volumes as wide DataFrames (most common)
# IMPORTANT: Use min_avg_dollar_volume to pre-filter illiquid symbols — this is
# critical for performance. 100_000 is a good default; use a higher value for
# strategies that only care about liquid stocks.
prices, close, volume = load_equity_prices_and_volumes(
    "2010-01-01", "2024-12-31", min_avg_dollar_volume=100_000
)
# prices: index=dates, columns=tickers, values=adjClose
# close:  index=dates, columns=tickers, values=close
# volume: index=dates, columns=tickers, values=volume

# Example 2: Load long-format for custom processing
df = load_equity_daily("2010-01-01", "2024-12-31")
# columns: symbol, date, open, high, low, close, adjClose, volume
```

- For per-ticker EODHD files (equity/us/us_daily_eodhd/TICKER_US.csv):
  ```python
  df = pd.read_csv(f"{data_root}/equity/us/us_daily_eodhd/AAPL_US.csv", parse_dates=["Date"])
  ```

- For market cap data:
  ```python
  df = pd.read_parquet(f"{data_root}/equity/us/fundamentals/fmp_eod_prices_adj_and_market_cap.parquet")
  ```

- For FRED macro data:
  ```python
  df = pd.read_csv(f"{data_root}/macro/fred.csv")
  # Filter by series_id, e.g. df[df["series_id"] == "GDP"]
  ```

## Output format

The script MUST print results to stdout AND save files. Example ending:
```python
result = backtest_from_positions(prices_wide, positions)
print(result.summary())

# Save
output_dir = Path("{output_dir}")
output_dir.mkdir(parents=True, exist_ok=True)
import json
with open(output_dir / "results.json", "w") as f:
    json.dump(result.metrics, f, indent=2)
result.returns.to_frame("strategy_return").to_csv(output_dir / "returns.csv")
result.equity_curve.to_frame("equity").to_csv(output_dir / "equity_curve.csv")
if isinstance(result.positions, pd.DataFrame):
    # Save only non-zero columns to keep file small
    non_zero = result.positions.loc[:, (result.positions != 0).any()]
    non_zero.to_csv(output_dir / "positions.csv")
```

Output ONLY the Python code. No explanations, no markdown fences.
"""

QC_CODEGEN_SYSTEM_PROMPT = """\
You are an expert QuantConnect LEAN algorithm engineer.

Generate a COMPLETE, RUNNABLE Python `QCAlgorithm` script for QuantConnect Cloud.

Requirements:
1. Use LEAN Python style with:
   - `# region imports`
   - `from AlgorithmImports import *`
   - class inheriting `QCAlgorithm`
2. Use ONLY QuantConnect data APIs (no local files, no pandas CSV/parquet reads).
3. Set the backtest period exactly:
   - Start date: {start_date}
   - End date: {end_date}
4. Use `self.set_cash(100000)`.
5. Add assets via `self.add_equity(...)` and/or other supported subscriptions.
6. Implement the same strategy intent from the provided strategy spec and baseline code.
7. Keep logic deterministic and robust:
   - defensive checks for warmup/history availability
   - avoid crashing on missing symbols/data
8. Implement reasonable risk controls (max exposure bounds, basic de-risking).
9. Do not use unsupported external packages.
10. Output ONLY the Python code (no markdown).
"""


def generate_backtest_code(
    spec: dict,
    output_dir: Path,
    *,
    extra_instructions: str = "",
) -> str:
    """Generate a backtest Python script from a strategy spec."""
    project_root = Path(__file__).resolve().parent.parent.parent
    catalog_text = catalog_summary()

    system = CODEGEN_SYSTEM_PROMPT.format(
        data_root=str(settings.data_root).replace("\\", "/"),
        output_dir=str(output_dir).replace("\\", "/"),
        project_root=str(project_root).replace("\\", "/"),
    )

    user_msg = (
        f"## Strategy Specification\n\n"
        f"```json\n{_format_spec(spec)}\n```\n\n"
        f"## Available Data\n\n{catalog_text}\n\n"
    )
    if extra_instructions:
        user_msg += f"## Additional Instructions\n\n{extra_instructions}\n\n"

    user_msg += "Generate the complete Python backtest script now."

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]

    log.info("Generating backtest code for: %s", spec.get("strategy_name", "?"))
    code = llm.chat(messages, temperature=0.1, max_tokens=8192)

    # Strip markdown fences if present
    code = code.strip()
    if code.startswith("```"):
        lines = code.split("\n")
        lines = lines[1:]  # Remove opening fence
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        code = "\n".join(lines)

    return code


def generate_fix(
    code: str,
    error: str,
    spec: dict,
) -> str:
    """Given code that failed, ask the LLM to fix it."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert Python debugger. Fix the code below so it runs "
                "without errors. Output ONLY the complete fixed Python script. "
                "No explanations, no markdown fences."
            ),
        },
        {
            "role": "user",
            "content": (
                f"## Strategy\n{spec.get('strategy_name', 'unknown')}\n\n"
                f"## Code that failed\n```python\n{code}\n```\n\n"
                f"## Error\n```\n{error[-3000:]}\n```\n\n"
                f"Fix the code and output the complete corrected script."
            ),
        },
    ]

    log.info("Asking LLM to fix code error...")
    fixed = llm.chat(messages, temperature=0.1, max_tokens=8192)

    fixed = fixed.strip()
    if fixed.startswith("```"):
        lines = fixed.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        fixed = "\n".join(lines)

    return fixed


def generate_quantconnect_algorithm(
    spec: dict,
    baseline_code: str,
    *,
    start_date: str,
    end_date: str,
) -> str:
    """Generate a QuantConnect LEAN Python algorithm from strategy spec + baseline."""
    system = QC_CODEGEN_SYSTEM_PROMPT.format(start_date=start_date, end_date=end_date)

    user_msg = (
        "## Strategy Specification\n\n"
        f"```json\n{_format_spec(spec)}\n```\n\n"
        "## Local Baseline Backtest Code\n\n"
        f"```python\n{baseline_code}\n```\n\n"
        "Generate the complete QuantConnect `main.py` algorithm now."
    )

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]

    log.info("Generating QuantConnect LEAN code for: %s", spec.get("strategy_name", "?"))
    code = llm.chat(messages, temperature=0.1, max_tokens=8192)

    code = code.strip()
    if code.startswith("```"):
        lines = code.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        code = "\n".join(lines)

    return code


def _format_spec(spec: dict) -> str:
    """Format spec dict as readable JSON."""
    import json
    return json.dumps(spec, indent=2, default=str)
