"""Command-line interface for the quant AI agent."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

SUPPORTED_STRATEGY_EXTENSIONS = {".md", ".markdown", ".json", ".txt"}


def _discover_strategy_files(folder: Path, recursive: bool = True) -> list[Path]:
    """Find supported strategy files in a folder."""
    glob_pattern = "**/*" if recursive else "*"
    files = [p for p in folder.glob(glob_pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_STRATEGY_EXTENSIONS]
    return sorted(p.resolve() for p in files)


def _already_seen_sources() -> set[str]:
    """Return a set of absolute source paths already present in the DB."""
    from quant_agent.storage import get_all_strategies, init_db

    init_db()
    seen = set()
    for row in get_all_strategies():
        source = row.get("source_file")
        if source:
            seen.add(str(Path(source).resolve()))
    return seen


def _run_folder(
    folder: Path,
    *,
    skip_robustness: bool = False,
    max_robustness: int | None = None,
    qc_auto: bool = False,
    qc_sharpe_threshold: float | None = None,
    qc_start_date: str | None = None,
    qc_end_date: str | None = None,
    continuous: bool = False,
    poll_seconds: int = 60,
    recursive: bool = True,
    rerun_existing: bool = False,
) -> None:
    """Run all strategy files in a folder once or continuously."""
    from quant_agent.agent import run_strategy

    folder = folder.resolve()
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")

    while True:
        files = _discover_strategy_files(folder, recursive=recursive)
        if rerun_existing:
            pending = files
        else:
            seen = _already_seen_sources()
            pending = [p for p in files if str(p) not in seen]

        if not pending:
            print(f"No new strategy files in {folder}")
        else:
            print(f"Found {len(pending)} strategy file(s) to run.")

        for strategy_file in pending:
            print(f"\nRunning: {strategy_file}")
            try:
                strategy_id = run_strategy(
                    strategy_file,
                    skip_robustness=skip_robustness,
                    max_robustness=max_robustness,
                    qc_auto=qc_auto,
                    qc_sharpe_threshold=qc_sharpe_threshold,
                    qc_start_date=qc_start_date,
                    qc_end_date=qc_end_date,
                )
                print(f"Done. Strategy ID: {strategy_id}")
            except KeyboardInterrupt:
                raise
            except Exception:
                logging.exception("Failed while processing %s", strategy_file)

        if not continuous:
            return

        print(f"\nSleeping {poll_seconds}s before next scan... (Ctrl+C to stop)")
        time.sleep(poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="quant-agent",
        description="AI agent for automated quantitative investment research",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- run ---
    run_p = sub.add_parser("run", help="Run a strategy from a strategy text file")
    run_p.add_argument(
        "strategy_file",
        type=Path,
        help="Path to strategy file (.md/.markdown/.json/.txt)",
    )
    run_p.add_argument("--skip-robustness", action="store_true", help="Skip robustness tests")
    run_p.add_argument("--max-robustness", type=int, default=None,
                       help="Max number of robustness variations to run")
    run_p.add_argument("--qc-auto", action="store_true",
                       help="If baseline Sharpe exceeds threshold, auto-run QuantConnect via MCP")
    run_p.add_argument("--qc-sharpe-threshold", type=float, default=None,
                       help="Sharpe threshold for QuantConnect auto-run (default from config)")
    run_p.add_argument("--qc-start-date", type=str, default=None,
                       help="QuantConnect backtest start date (YYYY-MM-DD)")
    run_p.add_argument("--qc-end-date", type=str, default=None,
                       help="QuantConnect backtest end date (YYYY-MM-DD)")
    run_p.add_argument("-v", "--verbose", action="store_true")

    # --- run-folder ---
    run_folder_p = sub.add_parser(
        "run-folder",
        help="Run all strategy files from a folder (optionally continuous)",
    )
    run_folder_p.add_argument("folder", type=Path, help="Folder with strategy files")
    run_folder_p.add_argument("--skip-robustness", action="store_true", help="Skip robustness tests")
    run_folder_p.add_argument("--max-robustness", type=int, default=None,
                              help="Max number of robustness variations to run")
    run_folder_p.add_argument("--qc-auto", action="store_true",
                              help="If baseline Sharpe exceeds threshold, auto-run QuantConnect via MCP")
    run_folder_p.add_argument("--qc-sharpe-threshold", type=float, default=None,
                              help="Sharpe threshold for QuantConnect auto-run (default from config)")
    run_folder_p.add_argument("--qc-start-date", type=str, default=None,
                              help="QuantConnect backtest start date (YYYY-MM-DD)")
    run_folder_p.add_argument("--qc-end-date", type=str, default=None,
                              help="QuantConnect backtest end date (YYYY-MM-DD)")
    run_folder_p.add_argument(
        "--continuous",
        action="store_true",
        help="Keep scanning folder and run newly added strategy files",
    )
    run_folder_p.add_argument(
        "--poll-seconds",
        type=int,
        default=60,
        help="Scan interval in seconds when --continuous is enabled",
    )
    run_folder_p.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Recursively scan subfolders (default: true)",
    )
    run_folder_p.add_argument(
        "--rerun-existing",
        action="store_true",
        help="Rerun files even if they already exist in the DB",
    )
    run_folder_p.add_argument("-v", "--verbose", action="store_true")

    # --- catalog ---
    cat_p = sub.add_parser("catalog", help="Build or show the data catalog")
    cat_p.add_argument("--rebuild", action="store_true", help="Force rebuild the catalog")
    cat_p.add_argument("-v", "--verbose", action="store_true")

    # --- list ---
    list_p = sub.add_parser("list", help="List all strategies and their status")
    list_p.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()

    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.command == "run":
        from quant_agent.agent import run_strategy
        strategy_id = run_strategy(
            args.strategy_file,
            skip_robustness=args.skip_robustness,
            max_robustness=args.max_robustness,
            qc_auto=args.qc_auto,
            qc_sharpe_threshold=args.qc_sharpe_threshold,
            qc_start_date=args.qc_start_date,
            qc_end_date=args.qc_end_date,
        )
        print(f"\nDone. Strategy ID: {strategy_id}")

    elif args.command == "run-folder":
        _run_folder(
            args.folder,
            skip_robustness=args.skip_robustness,
            max_robustness=args.max_robustness,
            qc_auto=args.qc_auto,
            qc_sharpe_threshold=args.qc_sharpe_threshold,
            qc_start_date=args.qc_start_date,
            qc_end_date=args.qc_end_date,
            continuous=args.continuous,
            poll_seconds=args.poll_seconds,
            recursive=args.recursive,
            rerun_existing=args.rerun_existing,
        )

    elif args.command == "catalog":
        from quant_agent.data_catalog import build_catalog, catalog_summary, save_catalog
        if args.rebuild or not Path("data_catalog.json").exists():
            print("Building data catalog...")
            catalog = build_catalog()
            save_catalog(catalog)
            print(f"Saved {len(catalog)} datasets to data_catalog.json")
        print(catalog_summary())

    elif args.command == "list":
        from quant_agent.storage import get_all_strategies, init_db
        init_db()
        strategies = get_all_strategies()
        if not strategies:
            print("No strategies found.")
            return
        print(f"{'ID':<30} {'Name':<35} {'Status':<12} {'Created'}")
        print("-" * 100)
        for s in strategies:
            print(f"{s['strategy_id']:<30} {s['strategy_name']:<35} {s['status']:<12} {s['created_at']}")


if __name__ == "__main__":
    main()
