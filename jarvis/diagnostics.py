"""Diagnostic bundle export with deterministic sensitive-data scrubbing.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import sys
from typing import Any, Mapping, Sequence
import zipfile

from .persistence import atomic_write_bytes
from .request_dump import KEEP as REQUEST_DUMP_KEEP, dump_dir as request_dump_dir, dump_enabled


BUNDLE_SCHEMA_VERSION = 1

# Keys whose values are always scrubbed as secrets/auth credentials.
_SECRET_KEYS = frozenset({
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "token",
    "access_token",
    "refresh_token",
    "private_key",
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "x-subscription-token",
    "brave_search_api_key",
    "brave_api_key",
})

# Keys that contain raw screen capture payloads (never exported).
_SCREEN_CAPTURE_KEYS = frozenset({
    "image_png_base64",
    "image_base64",
    "raw_capture",
    "screenshot_bytes",
    "pixels",
})

# Keys that contain user prompt, reply, draft, or knowledge document text.
_CONTENT_KEYS = frozenset({
    "user_text",
    "final_text",
    "prompt",
    "body",
    "text",
    "goal",
    "content",
    "note",
    "passage",
    "ocr_lines",
    "query",
    "drafts",
    "failed_drafts",
    "answer",
    "heading",
})

# Deterministic regex rules for scrubbing freeform text.
_DATA_IMAGE_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+", re.IGNORECASE)
_AUTH_HEADER_RE = re.compile(
    r"(?im)\b(authorization|proxy-authorization|x-subscription-token|x-api-key|cookie|set-cookie)\s*:\s*([^\r\n]+)"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_KNOWN_TOKEN_RE = re.compile(
    r"\b(?:"
    r"sk-(?:proj-|ant-)?[A-Za-z0-9_-]{12,}"
    r"|gh[pousr]_[A-Za-z0-9_]{16,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{12,}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|BSA[A-Za-z0-9_-]{16,}"
    r")\b"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b([a-z0-9_.-]*(?:api_key|apikey|secret|token|password|passwd|private_key)[a-z0-9_.-]*)"
    r"(\s*[=:]\s*)(['\"]?)([^\s'\",;}\]]{4,})\3"
)
_WIN_USER_PATH_RE = re.compile(r"(?i)[a-z]:[\\/]users[\\/][^\\/\s\"'<>|]+")
_POSIX_USER_PATH_RE = re.compile(r"/(?:Users|home)/[^/\s\"'<>|]+")
_UNC_PATH_RE = re.compile(r"\\\\[^\\/\s\"'<>|]+\\[^\\/\s\"'<>|]+")


@dataclass(frozen=True)
class DiagnosticBundleReport:
    output_path: Path
    files: tuple[str, ...]
    redact_content: bool
    screen_audits_excluded: int
    bytes_written: int


def redact_content_token(value: str) -> str:
    """Deterministically replace prompt/knowledge text with a length + short hash token."""
    digest = hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"<REDACTED_CONTENT:len={len(value)},sha256={digest}>"


def _build_path_replacements(extra_paths: Sequence[tuple[str, Path | str | None]]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    candidates: list[tuple[str, str]] = []
    for label, raw in extra_paths:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        for variant in {text, text.replace("\\", "/"), text.replace("/", "\\")}:
            cleaned = variant.rstrip("\\/")
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                candidates.append((cleaned, label))
    # Replace longest prefixes first so nested paths match their most specific label.
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    pairs.extend(candidates)
    return pairs


def scrub_text(
    text: str,
    *,
    path_replacements: Sequence[tuple[str, str]] = (),
) -> str:
    """Deterministically scrub secrets, auth headers, screen captures, and absolute user paths."""
    if not text:
        return text

    result = _DATA_IMAGE_RE.sub("<REDACTED_SCREEN_CAPTURE>", text)
    result = _AUTH_HEADER_RE.sub(lambda m: f"{m.group(1)}: <REDACTED_AUTH>", result)
    result = _BEARER_RE.sub(lambda m: f"{m.group(1)} <REDACTED_TOKEN>", result)
    result = _JWT_RE.sub("<REDACTED_JWT>", result)
    result = _KNOWN_TOKEN_RE.sub("<REDACTED_TOKEN>", result)
    result = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<REDACTED_SECRET>", result)

    for raw_prefix, label in path_replacements:
        result = re.sub(re.escape(raw_prefix), label, result, flags=re.IGNORECASE)

    result = _WIN_USER_PATH_RE.sub("<USER_HOME>", result)
    result = _POSIX_USER_PATH_RE.sub("<USER_HOME>", result)
    result = _UNC_PATH_RE.sub("<UNC_SHARE>", result)
    return result


def scrub_data(
    obj: Any,
    *,
    redact_content: bool = True,
    path_replacements: Sequence[tuple[str, str]] = (),
    _key_hint: str | None = None,
) -> Any:
    """Recursively scrub a JSON-serializable structure with deterministic redaction."""
    key_lower = (_key_hint or "").strip().lower()

    if key_lower in _SCREEN_CAPTURE_KEYS:
        return "<REDACTED_SCREEN_CAPTURE>"

    if key_lower in _SECRET_KEYS:
        return "<REDACTED_SECRET>"

    if isinstance(obj, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            k_low = ks.strip().lower()
            if k_low in _SCREEN_CAPTURE_KEYS:
                cleaned[ks] = "<REDACTED_SCREEN_CAPTURE>"
            elif k_low in _SECRET_KEYS:
                cleaned[ks] = "<REDACTED_SECRET>"
            elif redact_content and k_low in _CONTENT_KEYS:
                if isinstance(v, str):
                    cleaned[ks] = redact_content_token(v)
                elif isinstance(v, Mapping):
                    cleaned[ks] = {
                        str(ik): redact_content_token(iv) if isinstance(iv, str) else scrub_data(
                            iv, redact_content=True, path_replacements=path_replacements
                        )
                        for ik, iv in v.items()
                    }
                elif isinstance(v, list):
                    cleaned[ks] = [
                        redact_content_token(item) if isinstance(item, str) else scrub_data(
                            item, redact_content=True, path_replacements=path_replacements
                        )
                        for item in v
                    ]
                else:
                    cleaned[ks] = "<REDACTED_CONTENT>"
            else:
                cleaned[ks] = scrub_data(
                    v,
                    redact_content=redact_content,
                    path_replacements=path_replacements,
                    _key_hint=ks,
                )
        return cleaned

    if isinstance(obj, (list, tuple)):
        return [
            scrub_data(item, redact_content=redact_content, path_replacements=path_replacements)
            for item in obj
        ]

    if isinstance(obj, Path):
        return scrub_text(str(obj), path_replacements=path_replacements)

    if isinstance(obj, str):
        if redact_content and key_lower in _CONTENT_KEYS:
            return redact_content_token(obj)
        return scrub_text(obj, path_replacements=path_replacements)

    if isinstance(obj, bytes):
        return f"<REDACTED_BYTES:len={len(obj)}>"

    return obj


def request_dump_summary(config: Any) -> dict[str, Any]:
    """Say whether per-request dumps are on, where they go and how many are kept. Never their content."""
    if getattr(config, "state_dir", None) is None:
        return {"dump_requests": False, "folder": None, "files": 0, "keep": REQUEST_DUMP_KEEP}
    folder = request_dump_dir(config)
    files = sum(1 for _ in folder.glob("*.json")) if folder.is_dir() else 0
    return {"dump_requests": dump_enabled(config), "folder": str(folder), "files": files, "keep": REQUEST_DUMP_KEEP}


def _collect_config_summary(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    endpoints = {}
    for name, ep in getattr(config, "endpoints", {}).items():
        endpoints[name] = {
            "url": getattr(ep, "url", ""),
            "model": getattr(ep, "model", ""),
            "keep_alive": getattr(ep, "keep_alive", ""),
        }
    modes = {}
    for name, mode in getattr(config, "modes", {}).items():
        modes[name] = {
            "max_tokens": getattr(mode, "max_tokens", None),
            "temperature": getattr(mode, "temperature", None),
            "top_p": getattr(mode, "top_p", None),
            "top_k": getattr(mode, "top_k", None),
            "seed": getattr(mode, "seed", None),
        }
    return {
        "backend": getattr(config, "backend", None),
        "project": getattr(config, "project", None),
        "context": getattr(config, "context", None),
        "timeout_seconds": getattr(config, "timeout_seconds", None),
        "max_history_pairs": getattr(config, "max_history_pairs", None),
        "max_prompt_bytes": getattr(config, "max_prompt_bytes", None),
        "state_dir": str(getattr(config, "state_dir", "")),
        "config_dir": str(getattr(config, "config_dir", "")),
        "knowledge_root": str(getattr(config, "knowledge_root", "")) if getattr(config, "knowledge_root", None) else None,
        "endpoints": endpoints,
        "modes": modes,
        "search": dict(getattr(config, "search", {}) or {}),
        "vision": dict(getattr(config, "vision", {}) or {}),
        "voice": dict(getattr(config, "voice", {}) or {}),
        "system_one": dict(getattr(config, "system_one", {}) or {}),
        "diagnostics": request_dump_summary(config),
    }


def _collect_state_sections(state: Any) -> dict[str, Any]:
    with state.transaction("BEGIN") as db:
        quick_check = db.execute("PRAGMA quick_check").fetchone()[0]
        user_version = int(db.execute("PRAGMA user_version").fetchone()[0])
        migrations = [
            dict(row) for row in db.execute(
                "SELECT version, name, applied_at FROM schema_migrations ORDER BY version"
            ).fetchall()
        ]
        tasks = [
            dict(row) for row in db.execute(
                "SELECT id, role, goal, status, source_id, revision, completed_generation "
                "FROM tasks WHERE project=? ORDER BY id",
                (state.project,),
            ).fetchall()
        ]
        turns = [
            dict(row) for row in db.execute(
                """SELECT t.id, t.task_id, t.generation, t.user_text, t.final_text
                   FROM turns t JOIN tasks k ON k.id = t.task_id
                   WHERE k.project=? ORDER BY t.id DESC LIMIT 100""",
                (state.project,),
            ).fetchall()
        ]
        tool_events = [
            dict(row) for row in db.execute(
                """SELECT e.id, e.task_id, e.attempt, e.time, e.stage, e.channel, e.names, e.code
                   FROM tool_events e JOIN tasks k ON k.id = e.task_id
                   WHERE k.project=? ORDER BY e.id DESC LIMIT 200""",
                (state.project,),
            ).fetchall()
        ]
        knowledge_tables = {
            row[0] for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'knowledge_%'"
            ).fetchall()
        }
        knowledge_sections: list[dict[str, Any]] = []
        if "knowledge_sections" in knowledge_tables:
            knowledge_sections = [
                dict(row) for row in db.execute(
                    "SELECT id, path, heading, first_line, last_line, body "
                    "FROM knowledge_sections WHERE project=? ORDER BY id LIMIT 100",
                    (state.project,),
                ).fetchall()
            ]

    return {
        "schema": {
            "user_version": user_version,
            "quick_check": str(quick_check),
            "migrations": migrations,
            "project_metadata": state.project_metadata(),
        },
        "tasks": tasks,
        "turns": turns,
        "tool_events": tool_events,
        "knowledge_sections": knowledge_sections,
        "screen_events": state.screen_events(limit=100),
        "workflow_runs": state.workflow_runs(limit=100),
        "permission_records": state.permission_records(limit=100),
        "uncertain_tool_writes": state.uncertain_tool_writes(),
        "errors": state.error_events(limit=100),
        "system_one_audits": state.system_one_audits(limit=200) if hasattr(state, "system_one_audits") else [],
    }


def export_diagnostic_bundle(
    output_path: Path,
    *,
    config: Any | None = None,
    state: Any | None = None,
    settings: Mapping[str, Any] | None = None,
    recovery_report: Any | None = None,
    governor: Any | None = None,
    system_one: Any | None = None,
    extra_logs: Mapping[str, Any] | None = None,
    redact_content: bool = True,
    extra_paths: Sequence[tuple[str, Path | str | None]] = (),
) -> DiagnosticBundleReport:
    """Export a deterministically scrubbed diagnostic zip bundle using atomic file writes.

    - Always scrubs secrets/tokens, auth headers, absolute user paths, and raw screen captures.
    - Never includes raw screen-review capture files (`screen-audits/*.json`).
    - When `redact_content=True` (default), deterministically redacts prompt, reply, draft, and
      knowledge passage text.
    """
    state_dir = getattr(config, "state_dir", None) or (getattr(state, "path", None).parent if state else None)
    path_pairs = list(extra_paths)
    if state_dir is not None:
        path_pairs.append(("<STATE_DIR>", state_dir))
    if config is not None:
        path_pairs.append(("<CONFIG_DIR>", getattr(config, "config_dir", None)))
        path_pairs.append(("<KNOWLEDGE_ROOT>", getattr(config, "knowledge_root", None)))
        path_pairs.append(("<FIXTURES_DIR>", getattr(config, "fixtures_dir", None)))
    path_pairs.append(("<USER_HOME>", Path.home()))
    replacements = _build_path_replacements(path_pairs)

    screen_audits_excluded = 0
    if state_dir is not None:
        audits_dir = Path(state_dir) / "screen-audits"
        if audits_dir.is_dir():
            screen_audits_excluded = sum(1 for item in audits_dir.iterdir() if item.is_file())

    sections: dict[str, Any] = {}
    if config is not None:
        sections["config.json"] = _collect_config_summary(config)

    if state is not None:
        state_data = _collect_state_sections(state)
        sections["schema.json"] = state_data["schema"]
        sections["tasks.json"] = state_data["tasks"]
        sections["turns.json"] = state_data["turns"]
        sections["tool_events.json"] = state_data["tool_events"]
        sections["knowledge_sections.json"] = state_data["knowledge_sections"]
        sections["screen_events.json"] = {
            "screen_audits_excluded": screen_audits_excluded,
            "events": state_data["screen_events"],
        }
        sections["workflow_runs.json"] = {
            "workflow_runs": state_data["workflow_runs"],
            "permission_records": state_data["permission_records"],
            "uncertain_tool_writes": state_data["uncertain_tool_writes"],
        }
        sections["errors.json"] = state_data["errors"]
        if state_data.get("system_one_audits"):
            sections["system_one_audits.json"] = state_data["system_one_audits"]

    if settings is not None:
        sections["settings.json"] = dict(settings)

    if recovery_report is not None:
        sections["recovery.json"] = (
            recovery_report.as_dict() if hasattr(recovery_report, "as_dict") else recovery_report
        )

    if governor is not None:
        gov_payload: dict[str, Any] = governor.status() if hasattr(governor, "status") else {}
        if hasattr(governor, "history"):
            gov_payload["history"] = [
                item.to_dict() if hasattr(item, "to_dict") else item
                for item in governor.history[-50:]
            ]
        sections["governor.json"] = gov_payload

    if system_one is not None and hasattr(system_one, "status"):
        sys1_status = system_one.status()
    elif governor is not None and getattr(governor, "system_one", None) is not None and hasattr(governor.system_one, "status"):
        sys1_status = governor.system_one.status()
    else:
        sys1_status = {"status": "unavailable", "available": False, "loaded": False, "device": "cpu", "n_gpu_layers": 0}
    sections["system_one.json"] = sys1_status

    if extra_logs:
        sections["extra_logs.json"] = dict(extra_logs)

    manifest = {
        "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "redact_content": bool(redact_content),
        "screen_audits_excluded": screen_audits_excluded,
        "system_one": sys1_status.get("status", "unavailable"),
        "files": sorted(["manifest.json", *sections.keys()]),
    }

    buffer = io.BytesIO()
    written_files: list[str] = []
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        all_entries = {"manifest.json": manifest, **sections}
        for name in sorted(all_entries.keys()):
            scrubbed = scrub_data(
                all_entries[name],
                redact_content=redact_content,
                path_replacements=replacements,
            )
            payload = json.dumps(scrubbed, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
            info = zipfile.ZipInfo(filename=name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, payload)
            written_files.append(name)

    data = buffer.getvalue()
    target = atomic_write_bytes(Path(output_path), data)
    return DiagnosticBundleReport(
        output_path=target,
        files=tuple(written_files),
        redact_content=bool(redact_content),
        screen_audits_excluded=screen_audits_excluded,
        bytes_written=len(data),
    )
