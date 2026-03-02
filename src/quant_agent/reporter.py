"""Generate a text summary report for a strategy run."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from quant_agent.storage import get_strategy_runs

log = logging.getLogger(__name__)


def generate_report(strategy_id: str, spec: dict) -> str:
    """Generate a markdown report summarizing all runs for a strategy."""
    runs = get_strategy_runs(strategy_id)

    lines = [
        f"# Strategy Report: {spec.get('strategy_name', strategy_id)}",
        "",
        f"**Type:** {spec.get('strategy_type', 'N/A')}",
        f"**Asset class:** {spec.get('asset_class', 'N/A')}",
        f"**Region:** {spec.get('region', 'N/A')}",
        f"**Universe:** {spec.get('universe_description', 'N/A')}",
        f"**Signal:** {spec.get('signal_description', 'N/A')}",
        f"**Rebalance:** {spec.get('rebalance_frequency', 'N/A')}",
        f"**Weighting:** {spec.get('weighting_scheme', 'N/A')}",
        "",
    ]

    # Baseline results
    baseline = [r for r in runs if r["variation"] == "baseline"]
    if baseline:
        b = baseline[0]
        lines.append("## Baseline Results")
        lines.append("")
        if b.get("metrics_json"):
            metrics = json.loads(b["metrics_json"]) if isinstance(b["metrics_json"], str) else b["metrics_json"]
            lines.append("| Metric | Value |")
            lines.append("|--------|-------|")
            for k, v in metrics.items():
                if isinstance(v, float):
                    if "ratio" in k or k in ("cagr", "max_drawdown", "annual_volatility",
                                              "win_rate", "total_return"):
                        lines.append(f"| {k} | {v:.4f} ({v*100:.2f}%) |")
                    else:
                        lines.append(f"| {k} | {v:.4f} |")
                else:
                    lines.append(f"| {k} | {v} |")
            lines.append("")
        if b["status"] == "failed":
            lines.append(f"**Status: FAILED**")
            lines.append(f"```\n{b.get('error', 'Unknown error')}\n```")
            lines.append("")

    # Robustness results
    robustness = [r for r in runs if r["variation"] != "baseline"]
    if robustness:
        lines.append("## Robustness Tests")
        lines.append("")

        # Group by category
        categories = {}
        for r in robustness:
            cat = r["variation"].split("_")[0] if "_" in r["variation"] else "other"
            categories.setdefault(cat, []).append(r)

        # Summary table
        lines.append("| Variation | Status | CAGR | Sharpe | Max DD |")
        lines.append("|-----------|--------|------|--------|--------|")
        for r in robustness:
            status = r["status"]
            if r.get("metrics_json") and status == "success":
                m = json.loads(r["metrics_json"]) if isinstance(r["metrics_json"], str) else r["metrics_json"]
                cagr = m.get("cagr", 0)
                sharpe = m.get("sharpe_ratio", 0)
                mdd = m.get("max_drawdown", 0)
                lines.append(
                    f"| {r['variation']} | {status} | {cagr:.2%} | {sharpe:.2f} | {mdd:.2%} |"
                )
            else:
                lines.append(f"| {r['variation']} | {status} | — | — | — |")
        lines.append("")

    # Overall assessment
    lines.append("## Summary")
    lines.append("")
    successful = [r for r in runs if r["status"] == "success"]
    failed = [r for r in runs if r["status"] == "failed"]
    lines.append(f"- Total runs: {len(runs)}")
    lines.append(f"- Successful: {len(successful)}")
    lines.append(f"- Failed: {len(failed)}")

    if baseline and baseline[0].get("metrics_json") and baseline[0]["status"] == "success":
        m = json.loads(baseline[0]["metrics_json"]) if isinstance(baseline[0]["metrics_json"], str) else baseline[0]["metrics_json"]
        sharpe = m.get("sharpe_ratio", 0)
        if sharpe > 1.0:
            lines.append("- **Assessment: PROMISING** — Sharpe > 1.0 in baseline")
        elif sharpe > 0.5:
            lines.append("- **Assessment: MODERATE** — Sharpe between 0.5 and 1.0")
        else:
            lines.append("- **Assessment: WEAK** — Sharpe below 0.5")

    return "\n".join(lines)


def save_report(strategy_id: str, spec: dict, output_dir: Path) -> Path:
    """Generate and save the report."""
    report = generate_report(strategy_id, spec)
    path = output_dir / "REPORT.md"
    path.write_text(report, encoding="utf-8")
    log.info("Report saved to %s", path)
    return path
