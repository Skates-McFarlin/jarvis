"""Persistent, resumable JSON session store for Jarvis CodingAgent."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from .persistence import atomic_write_bytes
from .secret_redaction import scrub_sensitive_text
from .tool_schema import ToolError


_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
MAX_SAVED_MESSAGES = 80
MAX_SESSION_BYTES = 2 * 1024 * 1024


def sessions_dir(state_dir: Path) -> Path:
    return Path(state_dir) / "agent-sessions"


def new_session_id() -> str:
    return uuid4().hex[:12]


def _validate_session_id(session_id: str) -> str:
    cleaned = str(session_id or "").strip()
    if not _SESSION_ID_RE.fullmatch(cleaned):
        raise ToolError("invalid_session", "Session ID must be 4-64 letters, digits, underscores, or hyphens.")
    return cleaned


def whole_exchanges(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages after a cut, starting at a request, so no tool result is left without the call it answers."""
    for role in ({"user"}, {"user", "assistant"}):
        for index, item in enumerate(messages):
            if item.get("role") in role:
                return messages[index:]
    return []


def _scrub_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep system prompt + recent messages with secrets redacted."""
    if not messages:
        return []
    kept = ([messages[0], *whole_exchanges(messages[1:][-MAX_SAVED_MESSAGES:])]
            if len(messages) > MAX_SAVED_MESSAGES + 1 else list(messages))
    cleaned: list[dict[str, Any]] = []
    for msg in kept:
        item = dict(msg)
        if isinstance(item.get("content"), str):
            item["content"] = scrub_sensitive_text(item["content"])
        cleaned.append(item)
    return cleaned


def save_agent_session(
    state_dir: Path,
    *,
    session_id: str,
    workspace_root: Path,
    permission_mode: str,
    messages: list[dict[str, Any]],
    modified_files: list[str],
    always_allow: set[str] | list[str],
    compactions: int = 0,
    title: str = "",
    task_id: int | None = None,
    tasks: list[dict[str, str]] | None = None,
) -> Path:
    sid = _validate_session_id(session_id)
    folder = sessions_dir(state_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sid}.json"
    now = time.time()
    created_at = now
    if path.is_file():
        try:
            prev = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and isinstance(prev.get("created_at"), (int, float)):
                created_at = float(prev["created_at"])
            # A terminal that continues a chat's session keeps the link to that chat.
            if task_id is None and isinstance(prev, dict) and isinstance(prev.get("task_id"), int):
                task_id = prev["task_id"]
        except Exception:
            pass

    if not title:
        for msg in messages:
            if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                text = msg["content"].strip()
                if text and not text.startswith("Untrusted "):
                    title = text.splitlines()[0][:80]
                    break

    payload = {
        "version": 1,
        "session_id": sid,
        "workspace_root": str(Path(workspace_root).resolve()),
        "permission_mode": permission_mode,
        "title": scrub_sensitive_text(title or "Coding session"),
        "task_id": task_id,
        "created_at": created_at,
        "updated_at": now,
        "modified_files": list(dict.fromkeys(modified_files)),
        "always_allow": sorted(set(always_allow)),
        "compactions": int(compactions),
        "tasks": list(tasks or ()),
        "messages": _scrub_messages(messages),
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    if len(encoded) > MAX_SESSION_BYTES:
        # Trim oldest messages until under ceiling.
        trimmed = list(payload["messages"])
        while len(encoded) > MAX_SESSION_BYTES and len(trimmed) > 4:
            trimmed = [trimmed[0], *whole_exchanges(trimmed[2:])]
            payload["messages"] = trimmed
            encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    atomic_write_bytes(path, encoded)
    return path


def list_agent_sessions(
    state_dir: Path,
    *,
    workspace_root: Path | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    folder = sessions_dir(state_dir)
    if not folder.is_dir():
        return []
    target_root = str(Path(workspace_root).resolve()).casefold() if workspace_root is not None else None
    rows: list[dict[str, Any]] = []
    for path in folder.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or not data.get("session_id"):
            continue
        ws = str(data.get("workspace_root") or "")
        if target_root is not None and ws.casefold() != target_root:
            continue
        rows.append({
            "session_id": str(data["session_id"]),
            "workspace_root": ws,
            "permission_mode": str(data.get("permission_mode") or "ask"),
            "title": str(data.get("title") or "Coding session"),
            "task_id": data.get("task_id") if isinstance(data.get("task_id"), int) else None,
            "updated_at": float(data.get("updated_at") or 0.0),
            "message_count": len(data.get("messages") or ()),
            "modified_files": list(data.get("modified_files") or ()),
        })
    rows.sort(key=lambda r: r["updated_at"], reverse=True)
    return rows[: max(1, int(limit))]


def load_agent_session(
    state_dir: Path,
    session_id: str,
    *,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    if str(session_id or "").strip().lower() == "last":
        recent = list_agent_sessions(state_dir, workspace_root=workspace_root, limit=1)
        if not recent:
            raise ToolError("not_found", "No saved coding session found to resume.")
        session_id = recent[0]["session_id"]
    sid = _validate_session_id(session_id)
    path = sessions_dir(state_dir) / f"{sid}.json"
    if not path.is_file():
        raise ToolError("not_found", f"Coding session '{sid}' was not found.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ToolError("invalid_session", f"Could not read saved session '{sid}': {exc}") from None
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        raise ToolError("invalid_session", f"Saved session '{sid}' is corrupted.")
    return data
