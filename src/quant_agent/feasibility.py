"""Check whether a strategy specification is feasible given the data catalog."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from quant_agent.config import settings
from quant_agent.data_catalog import load_catalog

log = logging.getLogger(__name__)


@dataclass
class FeasibilityResult:
    feasible: bool
    score: str  # "high", "medium", "low"
    available_datasets: list[str] = field(default_factory=list)
    missing_datasets: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: str = ""

    def summary(self) -> str:
        lines = [f"Feasibility: {self.score.upper()} ({'PASS' if self.feasible else 'FAIL'})"]
        if self.available_datasets:
            lines.append(f"  Available: {', '.join(self.available_datasets)}")
        if self.missing_datasets:
            lines.append(f"  Missing:   {', '.join(self.missing_datasets)}")
        for w in self.warnings:
            lines.append(f"  Warning:   {w}")
        if self.notes:
            lines.append(f"  Notes:     {self.notes}")
        return "\n".join(lines)


def check_feasibility(spec: dict) -> FeasibilityResult:
    """Check if the required datasets exist and are accessible."""
    catalog = load_catalog()
    catalog_ids = {ds["id"]: ds for ds in catalog}

    required = spec.get("required_data", [])
    available = []
    missing = []
    warnings = []

    for ds_id in required:
        if ds_id in catalog_ids:
            ds = catalog_ids[ds_id]
            if ds.get("exists", False):
                # Verify the file/dir actually exists on disk
                full_path = settings.data_root / ds["path"]
                if full_path.exists():
                    available.append(ds_id)
                else:
                    missing.append(ds_id)
                    warnings.append(f"{ds_id}: listed in catalog but not found on disk at {full_path}")
            else:
                missing.append(ds_id)
                warnings.append(f"{ds_id}: marked as not existing in catalog")
        else:
            missing.append(ds_id)
            warnings.append(f"{ds_id}: not found in catalog at all")

    # Determine feasibility score
    llm_score = spec.get("estimated_feasibility", "medium")

    if not required:
        warnings.append("No required datasets specified in spec — LLM may not have identified data needs")
        score = "low"
        feasible = False
    elif len(missing) == 0:
        score = "high"
        feasible = True
    elif len(missing) <= len(required) * 0.3:
        score = "medium"
        feasible = True
        warnings.append(f"Some data missing but may still be workable")
    else:
        score = "low"
        feasible = False

    notes = spec.get("feasibility_notes", "")

    result = FeasibilityResult(
        feasible=feasible,
        score=score,
        available_datasets=available,
        missing_datasets=missing,
        warnings=warnings,
        notes=notes,
    )
    log.info(result.summary())
    return result
