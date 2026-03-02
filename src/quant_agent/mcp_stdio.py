"""Minimal MCP stdio client for tool calls.

This client implements just enough of the MCP JSON-RPC transport to:
- initialize a session
- call tools via `tools/call`
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class MCPResponse:
    """Container for a tool call response."""

    result: dict | list | str | None = None
    error: dict | str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class MCPStdioClient:
    """A tiny MCP client over stdio.

    Notes
    -----
    - Uses framed messages with `Content-Length`.
    - Ignores notifications and waits for matching response `id`.
    """

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        startup_timeout_secs: int = 15,
        request_timeout_secs: int = 60,
    ) -> None:
        self.command = command
        self.args = args or []
        self.startup_timeout_secs = startup_timeout_secs
        self.request_timeout_secs = request_timeout_secs

        self._proc: subprocess.Popen | None = None
        self._next_id = 1
        self._stderr_thread: threading.Thread | None = None

    def __enter__(self) -> "MCPStdioClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def start(self) -> None:
        if self._proc is not None:
            return
        if not self.command:
            raise RuntimeError("MCP command is empty")

        cmd = [self.command, *self.args]
        log.info("Starting MCP server: %s", " ".join(cmd))
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            bufsize=0,
        )
        self._start_stderr_drain()
        self._initialize()

    def close(self) -> None:
        p = self._proc
        self._proc = None
        if p is None:
            return
        try:
            p.terminate()
            p.wait(timeout=5)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass

    def call_tool(self, name: str, arguments: dict | None = None) -> MCPResponse:
        payload = {
            "jsonrpc": "2.0",
            "id": self._alloc_id(),
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        }
        response = self._request(payload, timeout_secs=self.request_timeout_secs)
        return MCPResponse(result=response.get("result"), error=response.get("error"))

    def _initialize(self) -> None:
        req = {
            "jsonrpc": "2.0",
            "id": self._alloc_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "quant-ai-agent", "version": "0.1.0"},
            },
        }
        resp = self._request(req, timeout_secs=self.startup_timeout_secs)
        if "error" in resp:
            raise RuntimeError(f"MCP initialize failed: {resp['error']}")

        # Fire-and-forget initialized notification
        note = {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {},
        }
        self._write_message(note)

    def _alloc_id(self) -> int:
        x = self._next_id
        self._next_id += 1
        return x

    def _request(self, payload: dict, *, timeout_secs: int) -> dict:
        req_id = payload["id"]
        self._write_message(payload)
        deadline = time.time() + timeout_secs

        while time.time() < deadline:
            msg = self._read_message(timeout_secs=max(0.1, deadline - time.time()))
            if msg is None:
                continue
            if msg.get("id") == req_id:
                return msg
            # Ignore notifications / responses for other ids.
        raise TimeoutError(f"MCP request timed out for id={req_id} method={payload.get('method')}")

    def _write_message(self, payload: dict) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("MCP process not started")
        raw = json.dumps(payload).encode("utf-8")
        msg = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw
        self._proc.stdin.write(msg)
        self._proc.stdin.flush()

    def _read_message(self, *, timeout_secs: float) -> dict | None:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("MCP process not started")
        if timeout_secs <= 0:
            return None

        start = time.time()
        headers = {}
        while True:
            if time.time() - start > timeout_secs:
                return None
            line = self._readline_with_timeout(self._proc.stdout, timeout_secs - (time.time() - start))
            if line is None:
                return None
            if line in (b"\r\n", b"\n", b""):
                break
            try:
                key, val = line.decode("ascii").split(":", 1)
            except Exception:
                continue
            headers[key.strip().lower()] = val.strip()

        content_len = int(headers.get("content-length", "0"))
        if content_len <= 0:
            return None
        body = self._readexactly_with_timeout(
            self._proc.stdout, content_len, timeout_secs=max(0.1, timeout_secs - (time.time() - start))
        )
        if body is None:
            return None
        try:
            return json.loads(body.decode("utf-8"))
        except Exception:
            log.warning("Failed to decode MCP message body")
            return None

    @staticmethod
    def _readline_with_timeout(stream, timeout_secs: float) -> bytes | None:
        box: list[bytes | Exception | None] = [None]

        def _reader():
            try:
                box[0] = stream.readline()
            except Exception as e:  # pragma: no cover - defensive
                box[0] = e

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout=timeout_secs)
        if t.is_alive():
            return None
        val = box[0]
        if isinstance(val, Exception):
            raise val
        return val

    @staticmethod
    def _readexactly_with_timeout(stream, n: int, *, timeout_secs: float) -> bytes | None:
        box: list[bytes | Exception | None] = [None]

        def _reader():
            try:
                box[0] = stream.read(n)
            except Exception as e:  # pragma: no cover - defensive
                box[0] = e

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout=timeout_secs)
        if t.is_alive():
            return None
        val = box[0]
        if isinstance(val, Exception):
            raise val
        return val

    def _start_stderr_drain(self) -> None:
        if self._proc is None or self._proc.stderr is None:
            return

        def _drain(stderr):
            while True:
                try:
                    line = stderr.readline()
                except Exception:
                    return
                if not line:
                    return
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    log.debug("MCP stderr: %s", text)

        self._stderr_thread = threading.Thread(
            target=_drain, args=(self._proc.stderr,), daemon=True
        )
        self._stderr_thread.start()
