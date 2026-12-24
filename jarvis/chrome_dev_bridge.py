"""Bidirectional Chrome Dev Bridge command broker and localhost HTTP client.

Security invariants:
- Only allowlisted read-only browser inspection actions are accepted (list_tabs, inspect_tab, capture_tab_screenshot).
- Dispatch from Python/CLI requires the DPAPI bearer token and rejects any browser Origin header.
- Extension polling/result submission is token- and paired-extension-origin locked by BridgeServer.
- Strict import boundary: never imports PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from .cancellation import check_turn
from .tool_schema import ToolError


READ_ONLY_DEV_ACTIONS = frozenset({
    "list_tabs",
    "inspect_tab",
    "describe_target",
    "capture_tab_screenshot",
    "reload_tab",
})
MUTATING_DEV_ACTIONS = frozenset({
    "browser_navigate",
    "browser_click",
    "browser_type",
})
ALLOWED_DEV_ACTIONS = READ_ONLY_DEV_ACTIONS | MUTATING_DEV_ACTIONS

MAX_DEV_RESULT_BYTES = 6 * 1024 * 1024  # 6 MiB ceiling for base64 PNG tab screenshots.
MAX_PENDING_COMMANDS = 16
DEFAULT_DEV_TIMEOUT = 15.0
MAX_DEV_TIMEOUT = 45.0


@dataclass
class _PendingCommand:
    id: str
    action: str
    params: dict[str, Any]
    created_at: float
    done: threading.Event = field(default_factory=threading.Event)
    ok: bool = False
    data: dict[str, Any] | None = None
    error: str = ""


class ChromeDevBridge:
    """In-process thread-safe command queue connecting CodingAgent <-> paired Chrome extension."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._has_work = threading.Condition(self._lock)
        self._queue: deque[_PendingCommand] = deque()
        self._inflight: dict[str, _PendingCommand] = {}
        self._last_poll_ts: float = 0.0

    def record_heartbeat(self) -> None:
        with self._lock:
            self._last_poll_ts = time.monotonic()

    def status(self, *, max_age: float = 35.0) -> dict[str, Any]:
        with self._lock:
            age = (time.monotonic() - self._last_poll_ts) if self._last_poll_ts > 0 else None
            return {
                "connected": age is not None and age <= max_age,
                "last_seen_age_s": round(age, 2) if age is not None else None,
                "queued": len(self._queue),
                "inflight": len(self._inflight),
            }

    def is_connected(self, *, max_age: float = 35.0) -> bool:
        return bool(self.status(max_age=max_age)["connected"])

    def dispatch(
        self,
        action: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = DEFAULT_DEV_TIMEOUT,
        cancel=None,
    ) -> dict[str, Any]:
        """Enqueue one read-only Chrome inspection command and wait for the extension's reply."""
        if action not in ALLOWED_DEV_ACTIONS:
            raise ToolError("permission_denied", f"Chrome Dev Bridge action '{action}' is not allowed.")
        clean_params = dict(params) if isinstance(params, dict) else {}
        bounded_timeout = max(0.5, min(MAX_DEV_TIMEOUT, float(timeout)))
        cmd = _PendingCommand(
            id=uuid4().hex,
            action=action,
            params=clean_params,
            created_at=time.monotonic(),
        )
        with self._has_work:
            if len(self._queue) + len(self._inflight) >= MAX_PENDING_COMMANDS:
                raise ToolError("chrome_busy", "Too many pending Chrome Dev Bridge commands.")
            self._queue.append(cmd)
            self._inflight[cmd.id] = cmd
            self._has_work.notify_all()

        deadline = time.monotonic() + bounded_timeout
        try:
            while not cmd.done.is_set():
                check_turn(cancel)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ToolError(
                        "chrome_timeout",
                        "Chrome extension did not respond in time. Ensure Chrome is open with the paired Jarvis extension.",
                    )
                cmd.done.wait(timeout=min(0.1, remaining))
        finally:
            with self._lock:
                self._inflight.pop(cmd.id, None)
                try:
                    self._queue.remove(cmd)
                except ValueError:
                    pass

        if not cmd.ok:
            raise ToolError("chrome_error", cmd.error or f"Chrome Dev Bridge action '{action}' failed.")
        return cmd.data if isinstance(cmd.data, dict) else {}

    def poll_next(self, *, wait_seconds: float = 15.0) -> dict[str, Any] | None:
        """Long-poll for the next command for the Chrome extension (updates connection heartbeat)."""
        bounded_wait = max(0.0, min(25.0, float(wait_seconds)))
        deadline = time.monotonic() + bounded_wait
        with self._has_work:
            self._last_poll_ts = time.monotonic()
            while not self._queue:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._last_poll_ts = time.monotonic()
                    return None
                self._has_work.wait(timeout=remaining)
            cmd = self._queue.popleft()
            self._last_poll_ts = time.monotonic()
            return {
                "id": cmd.id,
                "action": cmd.action,
                "params": cmd.params,
            }

    def submit_result(
        self,
        command_id: str,
        *,
        ok: bool,
        data: dict[str, Any] | None = None,
        error: str = "",
    ) -> bool:
        """Deliver the Chrome extension's result for *command_id* and wake the waiting caller."""
        with self._lock:
            self._last_poll_ts = time.monotonic()
            cmd = self._inflight.get(command_id)
            if cmd is None:
                return False
            cmd.ok = bool(ok)
            cmd.data = data if isinstance(data, dict) else {}
            cmd.error = str(error or "")[:500]
            cmd.done.set()
            return True


class ChromeDevClient:
    """Localhost HTTP client letting CLI/standalone agents dispatch commands through a running BridgeServer."""

    def __init__(self, *, host: str = "127.0.0.1", port: int = 17420, token: str = "") -> None:
        if host != "127.0.0.1":
            raise ToolError("permission_denied", "ChromeDevClient may only connect to 127.0.0.1.")
        self.host = host
        self.port = int(port)
        self.token = token

    @classmethod
    def from_state_dir(cls, state_dir: Path, *, port: int = 17420) -> ChromeDevClient | None:
        from .bridge_api import BridgeAuth

        data = BridgeAuth(state_dir).load()
        if not data or not data.get("token"):
            return None
        return cls(port=port, token=str(data["token"]))

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None, *, timeout: float = 20.0) -> dict[str, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        headers = {"Authorization": f"Bearer {self.token}"}
        encoded: bytes | None = None
        if body is not None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        try:
            conn.request(method, path, body=encoded, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(MAX_DEV_RESULT_BYTES + 1)
            if len(raw) > MAX_DEV_RESULT_BYTES:
                raise ToolError("size_limit", "Chrome Dev Bridge response exceeded size limit.")
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
            if resp.status >= 400:
                err_msg = parsed.get("error") if isinstance(parsed, dict) else f"HTTP {resp.status}"
                raise ToolError("chrome_error", str(err_msg or f"HTTP {resp.status}"))
            return parsed if isinstance(parsed, dict) else {}
        except ToolError:
            raise
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
            raise ToolError("chrome_unavailable", f"Jarvis Chrome bridge is unreachable on 127.0.0.1:{self.port}: {exc}") from None
        finally:
            conn.close()

    def status(self) -> dict[str, Any]:
        return self._request("GET", "/v1/dev/status", timeout=3.0)

    def is_connected(self) -> bool:
        try:
            return bool(self.status().get("connected"))
        except ToolError:
            return False

    def dispatch(
        self,
        action: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = DEFAULT_DEV_TIMEOUT,
        cancel=None,
    ) -> dict[str, Any]:
        check_turn(cancel)
        res = self._request(
            "POST",
            "/v1/dev/dispatch",
            {"action": action, "params": params or {}, "timeout": float(timeout)},
            timeout=float(timeout) + 5.0,
        )
        return res.get("data", {}) if isinstance(res.get("data"), dict) else {}
