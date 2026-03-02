"""Execute generated backtest code in a subprocess with timeout and retries."""

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from quant_agent.config import settings

log = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    success: bool
    stdout: str
    stderr: str
    return_code: int
    script_path: Path
    attempt: int

    @property
    def error_text(self) -> str:
        """Combine stderr and any traceback from stdout."""
        parts = []
        if self.stderr.strip():
            parts.append(self.stderr.strip())
        # Sometimes tracebacks end up in stdout
        for line in self.stdout.split("\n"):
            if "Error" in line or "Traceback" in line:
                parts.append(line)
        return "\n".join(parts) if parts else ""


def execute_code(
    code: str,
    output_dir: Path,
    *,
    timeout: int | None = None,
    attempt: int = 1,
) -> ExecutionResult:
    """Write code to a temp file and execute it in a subprocess."""
    timeout = timeout or settings.exec_timeout_secs
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the script with an absolute path
    script_path = output_dir.resolve() / f"backtest_v{attempt}.py"
    script_path.write_text(code, encoding="utf-8")

    # Run from the project root so relative imports/paths in the script work
    project_root = Path(__file__).resolve().parent.parent.parent
    log.info("Executing script: %s (attempt %d, timeout %ds)", script_path, attempt, timeout)

    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(project_root),
        )
        success = result.returncode == 0
        if success:
            log.info("Execution succeeded (attempt %d)", attempt)
        else:
            log.warning("Execution failed (attempt %d, rc=%d)", attempt, result.returncode)
            log.warning("stderr: %s", result.stderr[:500])

        return ExecutionResult(
            success=success,
            stdout=result.stdout,
            stderr=result.stderr,
            return_code=result.returncode,
            script_path=script_path,
            attempt=attempt,
        )

    except subprocess.TimeoutExpired:
        log.error("Script timed out after %d seconds", timeout)
        return ExecutionResult(
            success=False,
            stdout="",
            stderr=f"Script execution timed out after {timeout} seconds",
            return_code=-1,
            script_path=script_path,
            attempt=attempt,
        )
    except Exception as e:
        log.error("Script execution error: %s", e)
        return ExecutionResult(
            success=False,
            stdout="",
            stderr=str(e),
            return_code=-1,
            script_path=script_path,
            attempt=attempt,
        )
