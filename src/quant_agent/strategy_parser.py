"""Parse a markdown strategy file and extract a structured specification via LLM."""

from __future__ import annotations

import logging
from pathlib import Path

from quant_agent import llm
from quant_agent.data_catalog import catalog_summary

log = logging.getLogger(__name__)

SPEC_SYSTEM_PROMPT = """\
You are a quantitative research assistant. The user provides a trading strategy
description (from a markdown file) and a catalog of available datasets.

Your job is to produce a **structured strategy specification** as JSON.

Output ONLY a valid JSON object with these fields:
{
  "strategy_name": "short descriptive name",
  "strategy_type": "momentum | mean_reversion | value | carry | volatility | event_driven | statistical_arbitrage | macro | other",
  "asset_class": "equity | crypto | bonds | options | macro | multi_asset",
  "region": "US | EU | global | other",
  "universe_description": "description of the investment universe",
  "signal_description": "how the trading signal is constructed",
  "signal_logic": "step-by-step pseudocode for signal construction",
  "entry_rule": "when to enter positions",
  "exit_rule": "when to exit positions",
  "rebalance_frequency": "daily | weekly | monthly | quarterly",
  "weighting_scheme": "equal | market_cap | inverse_vol | optimization | other",
  "long_only": true or false,
  "required_data": ["list of dataset IDs from the catalog that are needed"],
  "required_columns": {"dataset_id": ["col1", "col2"]},
  "lookback_periods": {"description": "e.g. 12 months for momentum"},
  "estimated_feasibility": "high | medium | low",
  "feasibility_notes": "any concerns about implementing this strategy",
  "parameters": {
    "param_name": {"default": value, "description": "what it controls"}
  }
}

Be precise about which datasets from the catalog are needed. If the strategy
cannot be implemented with the available data, set estimated_feasibility to "low"
and explain why in feasibility_notes.
"""


def parse_strategy_file(md_path: str | Path) -> dict:
    """Read a markdown file and produce a structured strategy spec via LLM."""
    md_path = Path(md_path)
    content = md_path.read_text(encoding="utf-8")
    return parse_strategy_text(content, source=str(md_path))


def parse_strategy_text(text: str, source: str = "unknown") -> dict:
    """Parse strategy text into a structured spec via LLM."""
    catalog_text = catalog_summary()

    messages = [
        {"role": "system", "content": SPEC_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"## Strategy Description\n\n"
                f"Source: {source}\n\n"
                f"{text}\n\n"
                f"---\n\n"
                f"## Available Data Catalog\n\n"
                f"{catalog_text}"
            ),
        },
    ]

    log.info("Parsing strategy from: %s", source)
    spec = llm.chat_json(messages, max_tokens=4096)
    spec["_source"] = source
    log.info("Parsed strategy: %s (feasibility: %s)",
             spec.get("strategy_name", "?"), spec.get("estimated_feasibility", "?"))
    return spec
