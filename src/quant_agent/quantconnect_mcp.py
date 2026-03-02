"""QuantConnect automation via MCP server tools."""

from __future__ import annotations

import json
import logging
import shlex
import time
from dataclasses import dataclass
from pathlib import Path

from quant_agent.code_generator import generate_quantconnect_algorithm
from quant_agent.config import settings
from quant_agent.mcp_stdio import MCPStdioClient

log = logging.getLogger(__name__)


@dataclass
class QuantConnectRunResult:
    """Result bundle for a QC MCP run."""

    project_id: int | None
    compile_id: str | None
    backtest_id: str | None
    compile_state: str | None
    backtest_completed: bool
    backtest_status: str | None
    statistics: dict
    runtime_statistics: dict
    raw: dict


def maybe_run_quantconnect_from_baseline(
    *,
    strategy_id: str,
    spec: dict,
    baseline_metrics: dict | None,
    baseline_code_path: Path,
    output_dir: Path,
    sharpe_threshold: float | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> QuantConnectRunResult | None:
    """Run QC pipeline if baseline Sharpe passes threshold and MCP is configured."""
    threshold = settings.qc_sharpe_threshold if sharpe_threshold is None else sharpe_threshold
    sharpe = _extract_float((baseline_metrics or {}).get("sharpe_ratio"))
    if sharpe is None or sharpe <= threshold:
        log.info(
            "Skipping QuantConnect: sharpe_ratio=%s <= threshold=%s",
            sharpe,
            threshold,
        )
        return None

    if not settings.qc_mcp_command.strip():
        log.warning(
            "QC auto requested but QC_MCP_COMMAND is not configured; skipping QuantConnect run."
        )
        return None

    if not baseline_code_path.exists():
        log.warning("Baseline code not found at %s; skipping QuantConnect run.", baseline_code_path)
        return None

    qc_start = start_date or settings.qc_start_date
    qc_end = end_date or settings.qc_end_date
    baseline_code = baseline_code_path.read_text(encoding="utf-8")

    algo_code = generate_quantconnect_algorithm(
        spec,
        baseline_code,
        start_date=qc_start,
        end_date=qc_end,
    )

    qc_dir = output_dir / "quantconnect"
    qc_dir.mkdir(parents=True, exist_ok=True)
    (qc_dir / "main.py").write_text(algo_code, encoding="utf-8")

    result = _run_quantconnect_mcp(
        strategy_id=strategy_id,
        algo_code=algo_code,
        start_date=qc_start,
        end_date=qc_end,
    )

    (qc_dir / "run_result.json").write_text(
        json.dumps(
            {
                "project_id": result.project_id,
                "compile_id": result.compile_id,
                "backtest_id": result.backtest_id,
                "compile_state": result.compile_state,
                "backtest_completed": result.backtest_completed,
                "backtest_status": result.backtest_status,
                "statistics": result.statistics,
                "runtime_statistics": result.runtime_statistics,
                "raw": result.raw,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return result


def _run_quantconnect_mcp(
    *,
    strategy_id: str,
    algo_code: str,
    start_date: str,
    end_date: str,
) -> QuantConnectRunResult:
    args = shlex.split(settings.qc_mcp_args, posix=False) if settings.qc_mcp_args.strip() else []
    with MCPStdioClient(
        settings.qc_mcp_command,
        args,
        startup_timeout_secs=settings.qc_mcp_startup_timeout_secs,
        request_timeout_secs=settings.qc_mcp_timeout_secs,
    ) as client:
        project_name = f"{settings.qc_project_prefix}-{strategy_id}"
        payload = _call_qc_tool(
            client,
            "create_project",
            {"name": project_name[:64], "language": "Py"},
        )
        project_id = _extract_project_id(payload)
        if project_id is None:
            raise RuntimeError(f"Could not extract project_id from create_project response: {payload}")

        _call_qc_tool(
            client,
            "update_file_contents",
            {"projectId": project_id, "name": "main.py", "content": algo_code},
        )

        compile_resp = _call_qc_tool(client, "create_compile", {"projectId": project_id})
        compile_id = compile_resp.get("compileId")
        if not compile_id:
            raise RuntimeError(f"Missing compileId in create_compile response: {compile_resp}")

        compile_done = _poll_compile(client, project_id=project_id, compile_id=compile_id)
        compile_state = str(compile_done.get("state"))
        if compile_state != "BuildSuccess":
            raise RuntimeError(f"QuantConnect compile failed: state={compile_state} response={compile_done}")

        bt_name = f"{strategy_id}-{start_date}-to-{end_date}"[:64]
        bt_resp = _call_qc_tool(
            client,
            "create_backtest",
            {"projectId": project_id, "compileId": compile_id, "backtestName": bt_name},
        )
        backtest = bt_resp.get("backtest", {})
        backtest_id = backtest.get("backtestId")
        if not backtest_id:
            raise RuntimeError(f"Missing backtestId in create_backtest response: {bt_resp}")

        bt_done = _poll_backtest(client, project_id=project_id, backtest_id=backtest_id)
        backtest_obj = bt_done.get("backtest", {})
        return QuantConnectRunResult(
            project_id=project_id,
            compile_id=compile_id,
            backtest_id=backtest_id,
            compile_state=compile_state,
            backtest_completed=bool(backtest_obj.get("completed", False)),
            backtest_status=backtest_obj.get("status"),
            statistics=backtest_obj.get("statistics") or {},
            runtime_statistics=backtest_obj.get("runtimeStatistics") or {},
            raw={"compile": compile_done, "backtest": bt_done},
        )


def _poll_compile(client: MCPStdioClient, *, project_id: int, compile_id: str) -> dict:
    deadline = time.time() + settings.qc_max_wait_secs
    last = {}
    while time.time() < deadline:
        last = _call_qc_tool(
            client,
            "read_compile",
            {"projectId": project_id, "compileId": compile_id},
        )
        state = str(last.get("state", ""))
        if state in {"BuildSuccess", "BuildError"}:
            return last
        time.sleep(settings.qc_poll_interval_secs)
    raise TimeoutError(f"Timed out waiting for compile {compile_id}. Last response: {last}")


def _poll_backtest(client: MCPStdioClient, *, project_id: int, backtest_id: str) -> dict:
    deadline = time.time() + settings.qc_max_wait_secs
    last = {}
    while time.time() < deadline:
        last = _call_qc_tool(
            client,
            "read_backtest",
            {"projectId": project_id, "backtestId": backtest_id},
        )
        bt = last.get("backtest", {})
        if bool(bt.get("completed", False)):
            return last
        time.sleep(settings.qc_poll_interval_secs)
    raise TimeoutError(f"Timed out waiting for backtest {backtest_id}. Last response: {last}")


def _call_qc_tool(client: MCPStdioClient, tool_name: str, model_payload: dict) -> dict:
    resp = client.call_tool(tool_name, {"model": json.dumps(model_payload)})
    if not resp.ok:
        raise RuntimeError(f"MCP call failed for {tool_name}: {resp.error}")

    payload = _decode_mcp_tool_result(resp.result)
    if isinstance(payload, dict) and payload.get("success") is False:
        raise RuntimeError(f"QuantConnect tool {tool_name} failed: {payload.get('errors')}")
    if not isinstance(payload, dict):
        raise RuntimeError(f"Unexpected payload from {tool_name}: {payload}")
    return payload


def _decode_mcp_tool_result(result) -> dict | list | str | None:
    if result is None:
        return None

    # Common shape: {"content":[{"type":"text","text":"{...json...}"}], ...}
    if isinstance(result, dict) and "content" in result and isinstance(result["content"], list):
        texts: list[str] = []
        for c in result["content"]:
            if isinstance(c, dict) and c.get("type") == "text":
                txt = c.get("text", "")
                if txt:
                    texts.append(txt)
        if texts:
            joined = "\n".join(texts).strip()
            try:
                return json.loads(joined)
            except Exception:
                return {"text": joined}
        return result

    # Some servers may return structured content directly.
    if isinstance(result, dict) and "structuredContent" in result:
        return result["structuredContent"]

    return result


def _extract_project_id(payload: dict) -> int | None:
    projects = payload.get("projects")
    if isinstance(projects, list) and projects:
        pid = projects[-1].get("projectId")
        return int(pid) if pid is not None else None
    pid = payload.get("projectId")
    if pid is not None:
        return int(pid)
    return None


def _extract_float(x) -> float | None:
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        return None
