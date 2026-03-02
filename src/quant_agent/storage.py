"""Storage layer: SQLite for metadata/metrics, Parquet for time series."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from quant_agent.config import settings

log = logging.getLogger(__name__)


def _db_path() -> Path:
    p = settings.results_dir / "strategies.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()))
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    """Create tables if they don't exist."""
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS strategies (
            strategy_id   TEXT PRIMARY KEY,
            strategy_name TEXT NOT NULL,
            source_file   TEXT,
            spec_json     TEXT,
            created_at    TEXT NOT NULL,
            status        TEXT DEFAULT 'pending'
        );

        CREATE TABLE IF NOT EXISTS runs (
            run_id        INTEGER PRIMARY KEY AUTOINCREMENT,
            strategy_id   TEXT NOT NULL REFERENCES strategies(strategy_id),
            variation     TEXT DEFAULT 'baseline',
            status        TEXT DEFAULT 'pending',
            started_at    TEXT,
            finished_at   TEXT,
            config_json   TEXT,
            metrics_json  TEXT,
            output_dir    TEXT,
            stdout        TEXT,
            stderr        TEXT,
            error         TEXT,
            UNIQUE(strategy_id, variation)
        );
    """)
    conn.commit()
    conn.close()
    log.info("Database initialized at %s", _db_path())


def save_strategy(
    strategy_id: str,
    strategy_name: str,
    source_file: str,
    spec: dict,
) -> None:
    """Insert or update a strategy record."""
    conn = _get_conn()
    conn.execute(
        """INSERT OR REPLACE INTO strategies
           (strategy_id, strategy_name, source_file, spec_json, created_at, status)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (strategy_id, strategy_name, source_file,
         json.dumps(spec, default=str), datetime.now().isoformat(), "running"),
    )
    conn.commit()
    conn.close()


def save_run(
    strategy_id: str,
    variation: str,
    *,
    status: str = "pending",
    config: dict | None = None,
    metrics: dict | None = None,
    output_dir: str | None = None,
    stdout: str = "",
    stderr: str = "",
    error: str = "",
) -> int:
    """Insert or update a run record. Returns run_id."""
    conn = _get_conn()
    now = datetime.now().isoformat()

    # Check if run exists
    row = conn.execute(
        "SELECT run_id FROM runs WHERE strategy_id = ? AND variation = ?",
        (strategy_id, variation),
    ).fetchone()

    if row:
        conn.execute(
            """UPDATE runs SET status=?, finished_at=?, config_json=?,
               metrics_json=?, output_dir=?, stdout=?, stderr=?, error=?
               WHERE run_id=?""",
            (status, now if status in ("success", "failed") else None,
             json.dumps(config, default=str) if config else None,
             json.dumps(metrics, default=str) if metrics else None,
             output_dir, stdout[-5000:], stderr[-5000:], error[:2000], row[0]),
        )
        conn.commit()
        conn.close()
        return row[0]
    else:
        cur = conn.execute(
            """INSERT INTO runs
               (strategy_id, variation, status, started_at, config_json,
                metrics_json, output_dir, stdout, stderr, error)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (strategy_id, variation, status, now,
             json.dumps(config, default=str) if config else None,
             json.dumps(metrics, default=str) if metrics else None,
             output_dir, stdout[-5000:], stderr[-5000:], error[:2000]),
        )
        conn.commit()
        run_id = cur.lastrowid
        conn.close()
        return run_id


def update_strategy_status(strategy_id: str, status: str) -> None:
    conn = _get_conn()
    conn.execute("UPDATE strategies SET status = ? WHERE strategy_id = ?", (status, strategy_id))
    conn.commit()
    conn.close()


def get_strategy_runs(strategy_id: str) -> list[dict]:
    """Get all runs for a strategy."""
    conn = _get_conn()
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM runs WHERE strategy_id = ? ORDER BY run_id", (strategy_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_strategies() -> list[dict]:
    """Get all strategies."""
    conn = _get_conn()
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM strategies ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_timeseries(df: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame as Parquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    log.debug("Saved %d rows to %s", len(df), path)
