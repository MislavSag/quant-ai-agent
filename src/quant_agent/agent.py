"""Main agent orchestrator — runs the full pipeline from markdown to report."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

from quant_agent.code_generator import generate_backtest_code, generate_fix
from quant_agent.config import settings
from quant_agent.data_catalog import build_catalog, load_catalog, save_catalog
from quant_agent.executor import execute_code
from quant_agent.feasibility import check_feasibility
from quant_agent.quantconnect_mcp import maybe_run_quantconnect_from_baseline
from quant_agent.reporter import save_report
from quant_agent.robustness import get_robustness_variations
from quant_agent.storage import (
    init_db,
    save_run,
    save_strategy,
    update_strategy_status,
)
from quant_agent.strategy_parser import parse_strategy_file

log = logging.getLogger(__name__)


def _strategy_id(source: str) -> str:
    """Generate a short deterministic ID from the source path."""
    name = Path(source).stem
    h = hashlib.md5(source.encode()).hexdigest()[:8]
    return f"{name}_{h}"


def run_single_backtest(
    spec: dict,
    strategy_id: str,
    variation: str,
    output_dir: Path,
    *,
    extra_instructions: str = "",
) -> dict | None:
    """Generate code, execute with retries, return metrics or None on failure."""
    save_run(strategy_id, variation, status="running", output_dir=str(output_dir))

    # Generate code
    code = generate_backtest_code(spec, output_dir, extra_instructions=extra_instructions)

    # Execute with retry loop
    for attempt in range(1, settings.max_retries + 1):
        result = execute_code(code, output_dir, attempt=attempt)

        if result.success:
            # Try to load metrics from results.json
            metrics_file = output_dir / "results.json"
            metrics = None
            if metrics_file.exists():
                try:
                    metrics = json.loads(metrics_file.read_text())
                except json.JSONDecodeError:
                    log.warning("Could not parse results.json")

            save_run(
                strategy_id, variation,
                status="success",
                metrics=metrics,
                output_dir=str(output_dir),
                stdout=result.stdout,
                stderr=result.stderr,
            )
            log.info("[%s/%s] Backtest succeeded (attempt %d)", strategy_id, variation, attempt)
            if result.stdout:
                print(f"\n--- {variation} output ---")
                print(result.stdout[-2000:])
            return metrics

        # Failed — try to fix
        log.warning("[%s/%s] Attempt %d failed: %s",
                    strategy_id, variation, attempt, result.error_text[:200])

        if attempt < settings.max_retries:
            log.info("Asking LLM to fix the error...")
            code = generate_fix(code, result.error_text, spec)
        else:
            save_run(
                strategy_id, variation,
                status="failed",
                output_dir=str(output_dir),
                stdout=result.stdout,
                stderr=result.stderr,
                error=result.error_text,
            )
            log.error("[%s/%s] All %d attempts failed", strategy_id, variation, settings.max_retries)
            return None

    return None


def run_strategy(
    md_path: str | Path,
    *,
    skip_robustness: bool = False,
    max_robustness: int | None = None,
    qc_auto: bool | None = None,
    qc_sharpe_threshold: float | None = None,
    qc_start_date: str | None = None,
    qc_end_date: str | None = None,
) -> str:
    """Run the full pipeline for a strategy markdown file.

    Returns the strategy_id.
    """
    md_path = Path(md_path)
    if not md_path.exists():
        raise FileNotFoundError(f"Strategy file not found: {md_path}")

    strategy_id = _strategy_id(str(md_path))
    base_output = settings.results_dir / strategy_id
    base_output.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("STRATEGY: %s", md_path.name)
    log.info("ID: %s", strategy_id)
    log.info("=" * 60)

    # Step 0: Ensure data catalog exists
    log.info("[Step 0] Checking data catalog...")
    catalog_path = Path("data_catalog.json")
    if not catalog_path.exists():
        log.info("Building data catalog...")
        catalog = build_catalog()
        save_catalog(catalog)
    else:
        catalog = load_catalog()
    log.info("Catalog: %d datasets", len(catalog))

    # Step 1: Initialize database
    init_db()

    # Step 2: Parse strategy → structured spec
    log.info("[Step 2] Parsing strategy file...")
    spec = parse_strategy_file(md_path)
    log.info("Strategy: %s (type: %s, feasibility: %s)",
             spec.get("strategy_name"), spec.get("strategy_type"),
             spec.get("estimated_feasibility"))

    # Save spec
    spec_path = base_output / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=2, default=str), encoding="utf-8")

    save_strategy(strategy_id, spec.get("strategy_name", "unknown"), str(md_path), spec)

    # Step 3: Feasibility check
    log.info("[Step 3] Checking feasibility...")
    feas = check_feasibility(spec)
    print(f"\n{feas.summary()}")

    if not feas.feasible:
        log.error("Strategy is NOT feasible. Stopping.")
        update_strategy_status(strategy_id, "infeasible")
        (base_output / "INFEASIBLE.txt").write_text(feas.summary(), encoding="utf-8")
        return strategy_id

    # Step 4: Baseline backtest
    log.info("[Step 4] Running baseline backtest...")
    baseline_dir = base_output / "baseline"
    baseline_metrics = run_single_backtest(spec, strategy_id, "baseline", baseline_dir)

    if baseline_metrics is None:
        log.error("Baseline backtest failed after all retries.")
        update_strategy_status(strategy_id, "failed")
        return strategy_id

    print(f"\nBaseline metrics:")
    for k, v in baseline_metrics.items():
        if isinstance(v, float):
            print(f"  {k:25s}: {v:.4f}")
        else:
            print(f"  {k:25s}: {v}")

    # Step 4.5: Optional QuantConnect MCP pipeline (Sharpe-gated)
    qc_enabled = settings.qc_auto_enabled if qc_auto is None else qc_auto
    if qc_enabled:
        log.info("[Step 4.5] Evaluating QuantConnect handoff...")
        qc_variation = "quantconnect_mcp"
        qc_dir = base_output / "quantconnect"
        baseline_scripts = sorted(baseline_dir.glob("backtest_v*.py"))
        baseline_code_path = baseline_scripts[-1] if baseline_scripts else (baseline_dir / "backtest_v1.py")
        save_run(strategy_id, qc_variation, status="running", output_dir=str(qc_dir))
        try:
            qc_result = maybe_run_quantconnect_from_baseline(
                strategy_id=strategy_id,
                spec=spec,
                baseline_metrics=baseline_metrics,
                baseline_code_path=baseline_code_path,
                output_dir=base_output,
                sharpe_threshold=qc_sharpe_threshold,
                start_date=qc_start_date,
                end_date=qc_end_date,
            )
            if qc_result is None:
                save_run(
                    strategy_id,
                    qc_variation,
                    status="success",
                    output_dir=str(qc_dir),
                    metrics={"qc_skipped": True},
                    stderr="Skipped (Sharpe below threshold or MCP not configured).",
                )
            else:
                metrics = {}
                sharpe = qc_result.statistics.get("Sharpe Ratio")
                cagr = qc_result.statistics.get("Compounding Annual Return")
                mdd = qc_result.statistics.get("Drawdown")
                if sharpe is not None:
                    metrics["qc_sharpe_ratio"] = sharpe
                if cagr is not None:
                    metrics["qc_compounding_annual_return"] = cagr
                if mdd is not None:
                    metrics["qc_drawdown"] = mdd
                metrics["qc_project_id"] = qc_result.project_id
                metrics["qc_compile_id"] = qc_result.compile_id
                metrics["qc_backtest_id"] = qc_result.backtest_id
                metrics["qc_backtest_status"] = qc_result.backtest_status
                save_run(
                    strategy_id,
                    qc_variation,
                    status="success",
                    output_dir=str(qc_dir),
                    metrics=metrics,
                )
                log.info(
                    "QuantConnect backtest completed: project=%s compile=%s backtest=%s",
                    qc_result.project_id,
                    qc_result.compile_id,
                    qc_result.backtest_id,
                )
        except Exception as e:
            log.exception("QuantConnect MCP pipeline failed: %s", e)
            save_run(
                strategy_id,
                qc_variation,
                status="failed",
                output_dir=str(qc_dir),
                error=str(e),
            )

    # Step 5: Robustness tests
    if not skip_robustness:
        log.info("[Step 5] Running robustness tests...")
        variations = get_robustness_variations(spec)
        if max_robustness:
            variations = variations[:max_robustness]
        log.info("Will run %d robustness variations", len(variations))

        for i, var in enumerate(variations, 1):
            log.info("[Robustness %d/%d] %s: %s", i, len(variations), var.name, var.description)
            var_dir = base_output / f"robustness_{var.name}"
            run_single_backtest(
                spec, strategy_id, var.name, var_dir,
                extra_instructions=var.extra_instructions,
            )

    # Step 6: Generate report
    log.info("[Step 6] Generating report...")
    report_path = save_report(strategy_id, spec, base_output)
    print(f"\nReport saved to: {report_path}")

    # Read and print report
    report_text = report_path.read_text(encoding="utf-8")
    print(f"\n{report_text}")

    update_strategy_status(strategy_id, "completed")
    log.info("Strategy %s completed.", strategy_id)
    return strategy_id
