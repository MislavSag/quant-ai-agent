"""Central configuration loaded from .env / environment variables."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM
    openclaw_base_url: str = "http://localhost:18789/v1"
    openclaw_gateway_token: str = ""
    openclaw_model: str = "openclaw:main"
    openclaw_timeout_secs: int = 120

    # Data
    data_root: Path = Path("F:/data")

    # Results
    results_dir: Path = Path("results")

    # Execution
    max_retries: int = 3
    exec_timeout_secs: int = 600

    # QuantConnect MCP automation
    qc_auto_enabled: bool = False
    qc_sharpe_threshold: float = 1.0
    qc_start_date: str = "2019-01-01"
    qc_end_date: str = date.today().isoformat()
    qc_project_prefix: str = "qa-auto"

    # MCP stdio server command used for QuantConnect tools
    # Example:
    # QC_MCP_COMMAND=uvx
    # QC_MCP_ARGS=--from git+https://github.com/QuantConnect/qc-mcp-server.git qc-mcp-server
    qc_mcp_command: str = ""
    qc_mcp_args: str = ""
    qc_mcp_startup_timeout_secs: int = 15
    qc_mcp_timeout_secs: int = 60
    qc_poll_interval_secs: int = 10
    qc_max_wait_secs: int = 1200

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
