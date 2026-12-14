"""The stored run event stream, finished steps of a run, and which process owns a run.

Every event that matters after a crash is written to SQLite before it is shown. Another Jarvis process reads the
same stream, so the window shows what `jarvis exec` is doing.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import fields
import functools
import hashlib
import json
import os
import sqlite3
import threading
from typing import Any, Callable

from .runtime_events import (
    PermissionRequestedEvent,
    PermissionResolvedEvent,
    PhaseChangedEvent,
    RunCanceledEvent,
    RunCompletedEvent,
    RunErrorEvent,
    RunStartedEvent,
    RuntimeEvent,
    ToolProgressEvent,
)
from .steering import Steering
from .tool_schema import ToolError

# What each stored event keeps, with a length limit for text. Tokens are left out, the full reply is in the chat,
# and the full text of an approval is in permission_records.
STORED = {
    RunStartedEvent: {"kind": None, "task_id": None, "prompt": 200},
    PhaseChangedEvent: {"phase": 200, "detail": 300},
    ToolProgressEvent: {"tool": None, "stage": None, "status": None, "detail": 300, "target": 300},
    PermissionRequestedEvent: {"request_id": None, "tool": None, "summary": 300, "gate_notes": None},
    PermissionResolvedEvent: {"request_id": None, "decision": None, "reason": 300},
    RunCanceledEvent: {"reason": 300},
    RunErrorEvent: {"code": None, "user_message": 500, "recoverable": None, "category": None},
    RunCompletedEvent: {"status": None, "text": 2000},
}
TYPES = {cls.__name__.removesuffix("Event"): cls for cls in STORED}
KEEP_DAYS = 30


class ApprovalPending(ToolError):
    """A headless run reached a write that needs approval. The run is saved and continues after the decision."""

    def __init__(self, request_id: str, summary: str) -> None:
        super().__init__("approval_pending", f"Waiting for your approval: {summary}")
        self.request_id = request_id


def content_fingerprint(tool: str, summary: str, content: str) -> str:
    """Identify exactly what the user is asked to approve, so an approval never covers other content."""
    return hashlib.sha256(json.dumps([tool, summary, content]).encode("utf-8")).hexdigest()


def _windows_start_time(pid: int) -> int | None:
    """When a running process started, or None when no process has this ID."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel32.GetProcessTimes.argtypes = (wintypes.HANDLE, *(ctypes.POINTER(wintypes.FILETIME),) * 4)
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel32.OpenProcess(0x1000 | 0x100000, False, pid)  # QUERY_LIMITED_INFORMATION | SYNCHRONIZE
    if not handle:
        return None
    try:
        # An ended process keeps its ID while anything holds a handle to it.
        if kernel32.WaitForSingleObject(handle, 0) == 0:
            return None
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel32.GetProcessTimes(handle, *(ctypes.byref(item) for item in times)):
            return None
        return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
    finally:
        kernel32.CloseHandle(handle)


def _start_time(pid: int) -> int | None:
    if os.name == "nt":
        return _windows_start_time(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except OSError:
        pass
    return 0


@functools.cache
def process_owner() -> str:
    """This process as "pid:start time". Windows reuses process IDs, so the start time is needed too."""
    return f"{os.getpid()}:{_start_time(os.getpid())}"


def owner_alive(owner: str | None) -> bool:
    pid, _, started = (owner or "").partition(":")
    return pid.isdigit() and str(_start_time(int(pid))) == started


def encode_event(event: RuntimeEvent) -> tuple[str, dict[str, Any]] | None:
    keep = STORED.get(type(event))
    if keep is None:
        return None
    payload: dict[str, Any] = {"tool_call_id": event.tool_call_id} if event.tool_call_id else {}
    for name, limit in keep.items():
        value = getattr(event, name)
        payload[name] = value[:limit] if limit and isinstance(value, str) else value
    return type(event).__name__.removesuffix("Event"), payload


def decode_event(row: Any) -> RuntimeEvent | None:
    cls = TYPES.get(row["type"])
    if cls is None:
        return None
    known = {item.name for item in fields(cls)}
    payload = {key: tuple(value) if key == "gate_notes" else value
               for key, value in json.loads(row["payload"]).items() if key in known}
    return cls(turn_id=row["turn_id"], run_id=row["run_id"], sequence=row["seq"], origin=row["origin"], **payload)


class RunEvents:
    """Appends to and reads the stored event stream of one project."""

    def __init__(self, state: Any) -> None:
        self.state = state

    def append(self, event: RuntimeEvent) -> int | None:
        encoded = encode_event(event)
        if encoded is None:
            return None
        kind, payload = encoded
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            return db.execute(
                "INSERT INTO run_events(project, run_id, turn_id, type, payload, origin) VALUES (?, ?, ?, ?, ?, ?)",
                (self.state.project, event.run_id, event.turn_id, kind, json.dumps(payload, ensure_ascii=False),
                 process_owner()),
            ).lastrowid

    def last(self) -> int:
        with self.state.transaction("BEGIN") as db:
            return int(db.execute("SELECT coalesce(max(seq), 0) FROM run_events").fetchone()[0])

    def since(self, seq: int = 0, *, run_id: str | None = None, others_only: bool = False,
              limit: int = 500) -> list[Any]:
        where, values = ["project=?", "seq>?"], [self.state.project, seq]
        if run_id is not None:
            where.append("run_id=?")
            values.append(run_id)
        if others_only:
            where.append("origin<>?")
            values.append(process_owner())
        with self.state.transaction("BEGIN") as db:
            return db.execute(f"SELECT * FROM run_events WHERE {' AND '.join(where)} ORDER BY seq LIMIT ?",
                              (*values, limit)).fetchall()


class EventTail:
    """Delivers events that other Jarvis processes store, in order, from a background thread."""

    def __init__(self, state: Any, deliver: Callable[[RuntimeEvent], None], interval: float = 1.0) -> None:
        self.events, self.deliver, self.interval = RunEvents(state), deliver, interval
        self.seq = self.events.last()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="jarvis-event-tail", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        # data_version changes only when another connection commits, so an idle check reads no table.
        db = sqlite3.connect(self.events.state.path, timeout=5, isolation_level=None)
        try:
            seen = None
            while not self._stop.wait(self.interval):
                try:
                    version = db.execute("PRAGMA data_version").fetchone()[0]
                    if version != seen:
                        self._deliver_new()
                        seen = version
                except sqlite3.Error:
                    continue
        finally:
            db.close()

    def _deliver_new(self) -> None:
        while not self._stop.is_set():
            rows = self.events.since(self.seq, others_only=True)
            for row in rows:
                event = decode_event(row)
                if event is not None:
                    self.deliver(event)
                self.seq = row["seq"]
            if len(rows) < 500:
                return

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=5)


class LocalSteps:
    """Finished steps of a run that is not stored. Nothing is kept after it ends."""

    resumed = False

    def __init__(self) -> None:
        self._values: dict[str, Any] = {}
        self.steering = Steering()

    def __contains__(self, key: str) -> bool:
        return key in self._values

    def get(self, key: str, default: Any = None) -> Any:
        return self._values.get(key, default)

    def put(self, key: str, value: Any) -> Any:
        # The same round trip as the stored form, so a resumed run sees the same types as the first.
        self._values[key] = json.loads(json.dumps(value))
        return self._values[key]

    def memo(self, key: str, work: Callable[[], Any]) -> Any:
        """Return the stored result of a step, or run it once and store it."""
        return self._values[key] if key in self._values else self.put(key, work())

    def memo_write(self, state: Any, key: str, work: Callable[[sqlite3.Connection], Any]) -> Any:
        """Like memo, for work that only writes to the database of state.

        The work and its step are saved together, so a run that stops between them cannot repeat the work.
        """
        if key not in self._values:
            with state.transaction("BEGIN IMMEDIATE") as db:
                encoded = json.dumps(work(db), ensure_ascii=False)
                self._store(db, key, encoded)
            self._values[key] = json.loads(encoded)
        return self._values[key]

    def _store(self, db: sqlite3.Connection, key: str, encoded: str) -> None:
        """Nothing to store. The values in memory are enough."""

    @property
    def steered(self) -> list[str]:
        """What the user added while this run worked, oldest first."""
        return self.get("steered", [])

    def take_steering(self, accept: Callable[[str], bool] | None = None) -> list[str]:
        """Take the user's waiting messages and store them, so a resumed run still follows them."""
        taken = self.steering.take(accept)
        if taken:
            self.put("steered", [*self.steered, *(text for _, text in taken)])
            if self.steering.on_taken is not None:
                self.steering.on_taken(taken)
        return [text for _, text in taken]


class ScopedSteps(LocalSteps):
    """One part of a run, such as a step of a plan. Its keys cannot clash with those of the other parts."""

    def __init__(self, run: LocalSteps, scope: str) -> None:
        self.run, self.scope = run, scope + ":"
        self.steering, self.resumed = run.steering, run.resumed

    def __contains__(self, key: str) -> bool:
        return self.scope + key in self.run

    def get(self, key: str, default: Any = None) -> Any:
        return self.run.get(self.scope + key, default)

    def put(self, key: str, value: Any) -> Any:
        return self.run.put(self.scope + key, value)

    def memo(self, key: str, work: Callable[[], Any]) -> Any:
        return self.run.memo(self.scope + key, work)

    def memo_write(self, state: Any, key: str, work: Callable[[sqlite3.Connection], Any]) -> Any:
        return self.run.memo_write(state, self.scope + key, work)

    @property
    def steered(self) -> list[str]:
        return self.run.steered

    def take_steering(self, accept: Callable[[str], bool] | None = None) -> list[str]:
        return self.run.take_steering(accept)


class RunSteps(LocalSteps):
    """Finished steps of one run in SQLite, so a resumed run does not repeat them."""

    def __init__(self, state: Any, run_id: str, *, resumed: bool = False) -> None:
        self.state, self.run_id, self.resumed = state, run_id, resumed
        self.steering = Steering()
        with state.transaction("BEGIN") as db:
            self._values = {row["key"]: json.loads(row["value"]) for row in
                            db.execute("SELECT key, value FROM run_steps WHERE run_id=? ORDER BY rowid", (run_id,))}

    def put(self, key: str, value: Any) -> Any:
        encoded = json.dumps(value, ensure_ascii=False)
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            self._store(db, key, encoded)
        self._values[key] = json.loads(encoded)
        return self._values[key]

    def _store(self, db: sqlite3.Connection, key: str, encoded: str) -> None:
        db.execute("""INSERT INTO run_steps(run_id, key, value) VALUES (?, ?, ?)
                      ON CONFLICT(run_id, key) DO UPDATE SET value=excluded.value,
                      updated_at=CURRENT_TIMESTAMP""", (self.run_id, key, encoded))


def prune_runs(db: sqlite3.Connection, project: str) -> None:
    """Drop the events and leftover steps of runs that ended long ago."""
    old = f"-{KEEP_DAYS} days"
    ended = ("SELECT run_id FROM workflow_runs WHERE project=? AND updated_at < datetime('now', ?) "
             "AND (status IN ('completed', 'canceled', 'failed', 'resumed') OR dismissed=1)")
    db.execute(f"DELETE FROM run_steps WHERE run_id IN ({ended})", (project, old))
    db.execute(f"""DELETE FROM run_events WHERE project=? AND created_at < datetime('now', ?)
                   AND run_id NOT IN (SELECT run_id FROM workflow_runs
                                      WHERE status IN ('running', 'awaiting_approval', 'interrupted')
                                      AND dismissed=0)""", (project, old))
