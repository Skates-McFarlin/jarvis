"""Structured, sanitized workflow trace capture for Layer 3 (Skill Compilation).

Records deterministic intent signatures, ordered tool step schemas (argument keys, structural
types, safe non-secret literals, and output schema/counts), taint sources, and outcomes into
SQLite while strictly excluding raw untrusted content and credentials.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Sequence
import json
from pathlib import Path
import re
from typing import Any
import unicodedata

from .secret_redaction import (
    EMAIL_RE as _EMAIL_RE,
    KV_SECRET_RE as _KV_SECRET_RE,
    PEM_BLOCK_RE as _PEM_BLOCK_RE,
    SECRET_VALUE_RE as _SECRET_VALUE_RE,
    UNIX_PATH_RE as _UNIX_PATH_RE,
    URL_RE as _URL_RE,
    WIN_PATH_RE as _WIN_PATH_RE,
    scrub_sensitive_text,
)


SKILL_TRACE_OUTCOMES = ("completed", "failed", "canceled")
MAX_INTENT_CHARS = 160
MAX_JSON_SCHEMA_KEYS = 32
MAX_SAFE_LITERAL_CHARS = 64

SKILL_TRACES_SCHEMA = """
CREATE TABLE IF NOT EXISTS workflow_traces (
    id INTEGER PRIMARY KEY,
    project TEXT NOT NULL REFERENCES projects(name),
    run_id TEXT,
    task_id INTEGER,
    intent_signature TEXT NOT NULL,
    harness_tier TEXT NOT NULL DEFAULT 'compact',
    steps_json TEXT NOT NULL DEFAULT '[]',
    step_count INTEGER NOT NULL DEFAULT 0 CHECK(step_count >= 0),
    outcome TEXT NOT NULL CHECK(outcome IN ('completed', 'failed', 'canceled')),
    taint_sources_json TEXT NOT NULL DEFAULT '[]',
    duration_ms INTEGER NOT NULL DEFAULT 0 CHECK(duration_ms >= 0),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_workflow_traces_intent
    ON workflow_traces(project, intent_signature, outcome);
CREATE INDEX IF NOT EXISTS idx_workflow_traces_created
    ON workflow_traces(project, created_at);
"""

_KNOWN_FILE_EXTENSIONS = frozenset({
    ".csv", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".xml",
    ".html", ".htm", ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".sql", ".sqlite", ".sqlite3", ".db",
    ".log", ".ini", ".cfg", ".env", ".pem", ".key", ".crt", ".zip", ".tar", ".gz",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp3", ".wav", ".mp4",
})

_SAFE_EXT_RE = re.compile(r"^\.[a-z0-9]{1,10}$")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")
_SAFE_TAINT_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")

_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|[_.-])(?:password|passwd|pwd|secret|token|api[_-]?key|apikey|auth|authorization|cookie|"
    r"credential|private[_-]?key|bearer|session[_-]?id|body|content|text|html|email|"
    r"message|subject|clipboard|script|payload|summary|query|prompt|snippet|passage|"
    r"to|cc|bcc|from|recipient|sender|address|url|uri|href|link|headers?)(?:$|[_.-])",
    re.I,
)

_REL_FILE_PATH_RE = re.compile(r"(?<![:<A-Za-z0-9])(?:[\w.-]+[/\\])+[\w.-]+\.[A-Za-z0-9]{1,8}\b")
_DOUBLE_QUOTED_RE = re.compile(r'"[^"\n]{1,400}"')
_BACKTICK_QUOTED_RE = re.compile(r"`[^`\n]{1,400}`")
_SINGLE_QUOTED_RE = re.compile(r"(?<![A-Za-z0-9])'[^'\n]{1,400}'(?![A-Za-z0-9])")
_BARE_FILE_RE = re.compile(
    r"(?<![:<A-Za-z0-9])[\w.-]+(\.(?:"
    + "|".join(ext.lstrip(".") for ext in sorted(_KNOWN_FILE_EXTENSIONS))
    + r"))\b",
    re.I,
)
_MAIL_FILTER_VALUE_RE = re.compile(r"\b(from|to|cc|bcc|subject):([^\s]+)", re.I)
_MAIL_FILTER_DATE_RE = re.compile(r"\b(after|before):([^\s]+)", re.I)
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_ISO_DATE_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_SLASH_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_MONTH_DATE_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b",
    re.I,
)
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm)?\b", re.I)
_IPV4_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_LONG_HEX_RE = re.compile(r"\b[0-9a-fA-F]{16,}\b")
_OPAQUE_TOKEN_RE = re.compile(r"\b(?=[A-Za-z0-9_-]{20,}\b)(?=.*[0-9])(?=.*[A-Za-z])[A-Za-z0-9_-]+\b")
_CURRENCY_NUM_RE = re.compile(r"[$€£¥]\s*\d[\d,]*(?:\.\d+)?\b")
_HASH_NUM_RE = re.compile(r"#\d+\b")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|ok|hi)\s+jarvis\s+|jarvis\s+|please\s+|"
    r"(?:can|could|would|will)\s+you\s+|i\s+need\s+you\s+to\s+)+",
    re.I,
)
_NON_TOKEN_PUNCT_RE = re.compile(r"[^\w<>:.\-/'\s]+")
_CSV_ROWS_RE = re.compile(r"(?m)^Data rows:\s*(\d+)\s*$")
_CSV_COLUMNS_RE = re.compile(r"(?m)^Columns:\s*(.+)$")
_EXCLUSIONS_SCANNED_RE = re.compile(r"(?m)^Sent emails scanned:\s*(\d+)")
_EXCLUSIONS_FOUND_RE = re.compile(r"(?m)^Addresses found in this scan:\s*(\d+)")
_EXCLUSIONS_TOTAL_RE = re.compile(r"(?m)^Exclusion list total:\s*(\d+)")

_SAFE_INT_KEYS = frozenset({"limit", "max_emails", "start", "count", "page", "top_k", "max_results", "timeout"})
_SAFE_ENUM_VALUES: dict[str, frozenset[str]] = {
    "source": frozenset({"web", "mail"}),
    "format": frozenset({"markdown", "text"}),
    "people": frozenset({"senders", "recipients"}),
    "match_on": frozenset({"email", "domain", "name"}),
    "keep": frozenset({"matches", "non_matches", "all"}),
}
_PATH_KEYS = frozenset({"path", "name", "file", "other", "save_as"})
_MAIL_QUERY_SAFE_FLAGS = frozenset({"in:inbox", "in:sent", "in:drafts", "is:unread", "is:read", "has:attachment"})
_MAIL_QUERY_VALUE_KEYS = frozenset({"from", "to", "cc", "bcc", "subject", "after", "before"})
_BATCH_HELPER_NAMES = frozenset({
    "read_csv", "save_csv", "file_read", "draft_read", "email_search",
    "email_read", "draft_create", "email_draft_create", "print",
})
_DRAFT_TOOLS = frozenset({
    "draft_read", "draft_create", "list_gather", "list_compare",
    "list_write_emails", "list_email_drafts", "email_exclusions", "batch_run",
})
_MAIL_TOOLS = frozenset({"email_search", "email_read", "email_draft_create", "email_exclusions"})
_MCP_TOOLS = frozenset({"mcp_read", "mcp_list_tools", "mcp_call"})


def ensure_skill_traces_schema(db) -> None:
    """Create the workflow_traces table and its indexes if missing."""
    db.executescript(SKILL_TRACES_SCHEMA)


def _safe_extension(value: str) -> str | None:
    """Return a validated lowercase file extension (e.g. '.csv') or None."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().strip("\"'`")
    if not cleaned or _EMAIL_RE.search(cleaned) or _URL_RE.search(cleaned):
        return None
    name = cleaned.replace("\\", "/").rsplit("/", 1)[-1]
    if "." not in name:
        return None
    ext = "." + name.rsplit(".", 1)[-1].lower()
    if _SAFE_EXT_RE.fullmatch(ext) and ext in _KNOWN_FILE_EXTENSIONS:
        return ext
    return None


def _replace_path_match(match: re.Match[str]) -> str:
    ext = _safe_extension(match.group(0))
    return f"<file:{ext}>" if ext else "<path>"


def _replace_quoted_match(match: re.Match[str]) -> str:
    inner = match.group(0)[1:-1].strip()
    if not inner:
        return "<text>"
    if _SECRET_VALUE_RE.search(inner) or _EMAIL_RE.search(inner) or _URL_RE.search(inner):
        return "<text>"
    ext = _safe_extension(inner)
    if ext and len(inner) <= 200 and (" " not in inner or "\\" in inner or "/" in inner):
        return f"<file:{ext}>"
    return "<text>"


def normalize_intent_signature(text: str, *, fallback_tools: Sequence[str] = ()) -> str:
    """Normalize a user request into a deterministic, sanitized pattern for skill compilation.

    Strips secrets, emails, URLs, paths/filenames (retaining safe extensions), quoted payloads,
    dates, times, IDs, and numbers so structurally identical requests map to the same signature.
    """
    raw = unicodedata.normalize("NFKC", str(text or "")).strip()
    if raw:
        sample = " ".join(raw[:1000].split())
        sample = scrub_sensitive_text(sample)
        sample = _URL_RE.sub("<url>", sample)
        sample = _EMAIL_RE.sub("<email>", sample)
        sample = _DOUBLE_QUOTED_RE.sub(_replace_quoted_match, sample)
        sample = _BACKTICK_QUOTED_RE.sub(_replace_quoted_match, sample)
        sample = _SINGLE_QUOTED_RE.sub(_replace_quoted_match, sample)
        sample = _WIN_PATH_RE.sub(_replace_path_match, sample)
        sample = _UNIX_PATH_RE.sub(_replace_path_match, sample)
        sample = _REL_FILE_PATH_RE.sub(_replace_path_match, sample)
        sample = _BARE_FILE_RE.sub(lambda m: f"<file:{m.group(1).lower()}>", sample)
        sample = _MAIL_FILTER_VALUE_RE.sub(lambda m: f"{m.group(1).lower()}:<value>", sample)
        sample = _MAIL_FILTER_DATE_RE.sub(lambda m: f"{m.group(1).lower()}:<date>", sample)
        sample = _UUID_RE.sub("<id>", sample)
        sample = _ISO_DATE_RE.sub("<date>", sample)
        sample = _SLASH_DATE_RE.sub("<date>", sample)
        sample = _MONTH_DATE_RE.sub("<date>", sample)
        sample = _TIME_RE.sub("<time>", sample)
        sample = _IPV4_RE.sub("<ip>", sample)
        sample = _LONG_HEX_RE.sub("<token>", sample)
        sample = _OPAQUE_TOKEN_RE.sub("<token>", sample)
        sample = _CURRENCY_NUM_RE.sub("<num>", sample)
        sample = _HASH_NUM_RE.sub("<num>", sample)
        sample = _NUMBER_RE.sub("<num>", sample)

        sample = sample.casefold()
        # Strip punctuation outside placeholders while keeping placeholder delimiters and safe symbols.
        tokens = []
        for token in sample.split():
            if token.startswith("<") and token.endswith(">"):
                tokens.append(token)
                continue
            cleaned = _NON_TOKEN_PUNCT_RE.sub(" ", token)
            for piece in cleaned.split():
                piece = piece.strip(".:/-'")
                if piece:
                    tokens.append(piece)
        normalized = " ".join(tokens)
        normalized = _POLITE_PREFIX_RE.sub("", normalized).strip()
        normalized = " ".join(normalized.split())
        if len(normalized) > MAX_INTENT_CHARS:
            normalized = normalized[:MAX_INTENT_CHARS].rstrip()
        if normalized:
            return normalized

    safe_tools = [t for t in fallback_tools if isinstance(t, str) and _SAFE_KEY_RE.fullmatch(t)]
    return "workflow:" + "+".join(safe_tools) if safe_tools else "workflow:empty"


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _safe_key(key: Any) -> str | None:
    if not isinstance(key, str):
        return None
    if not _SAFE_KEY_RE.fullmatch(key):
        return None
    if _SECRET_VALUE_RE.search(key) or _EMAIL_RE.search(key):
        return None
    return key


def _is_safe_literal_str(value: str) -> bool:
    if not isinstance(value, str) or not value or len(value) > MAX_SAFE_LITERAL_CHARS:
        return False
    if any(ch in value for ch in ("\n", "\r", "\t", "\0", "\\", "@", " ")):
        return False
    if "://" in value:
        return False
    if _SECRET_VALUE_RE.search(value) or _EMAIL_RE.search(value) or _URL_RE.search(value):
        return False
    return bool(_SAFE_IDENT_RE.fullmatch(value))


def _summarize_value(value: Any, *, depth: int = 0) -> dict[str, Any]:
    if value is None:
        return {"type": "null"}
    if isinstance(value, bool):
        return {"type": "bool"}
    if isinstance(value, int):
        return {"type": "int"}
    if isinstance(value, float):
        return {"type": "float"}
    if isinstance(value, str):
        return {"type": "str", "length": len(value)}
    if isinstance(value, list):
        return {
            "type": "list",
            "count": len(value),
            "item_types": sorted({_type_name(item) for item in value}),
        }
    if isinstance(value, dict):
        safe_keys = sorted(k for k in (_safe_key(raw_k) for raw_k in value.keys()) if k is not None)
        summary: dict[str, Any] = {
            "type": "object",
            "key_count": len(value),
            "keys": safe_keys[:MAX_JSON_SCHEMA_KEYS],
        }
        if depth < 2:
            summary["fields"] = {
                k: _summarize_value(value[k], depth=depth + 1)
                for k in safe_keys[:MAX_JSON_SCHEMA_KEYS]
            }
        return summary
    return {"type": _type_name(value)}


def _folder_role(
    tool: str,
    value: str,
    *,
    source_root: Path | None = None,
    draft_root: Path | None = None,
) -> str:
    if tool == "file_read":
        if source_root is not None:
            try:
                p = Path(value)
                rel = p.relative_to(source_root) if p.is_absolute() else Path(value.replace("\\", "/"))
                return "sources_nested" if len(rel.parts) > 1 else "sources"
            except ValueError:
                return "sources"
        norm = value.replace("\\", "/").strip("/")
        return "sources_nested" if "/" in norm else "sources"
    if tool in _DRAFT_TOOLS:
        return "drafts"
    if tool.startswith("workspace_"):
        return "workspace"
    if draft_root is not None:
        try:
            p = Path(value)
            if p.is_absolute() and p.is_relative_to(draft_root):
                return "drafts"
        except (OSError, ValueError):
            pass
    if source_root is not None:
        try:
            p = Path(value)
            if p.is_absolute() and p.is_relative_to(source_root):
                return "sources"
        except (OSError, ValueError):
            pass
    return "absolute" if (":" in value[:3] or value.startswith(("/", "\\"))) else "relative"


def _extract_mail_query_filters(query: str) -> list[str]:
    if not isinstance(query, str) or not query.strip():
        return []
    found: set[str] = set()
    for token in query.split():
        low = token.casefold().strip(",;()")
        if low in _MAIL_QUERY_SAFE_FLAGS:
            found.add(low)
            continue
        key, sep, _ = low.partition(":")
        if sep and key in _MAIL_QUERY_VALUE_KEYS:
            found.add(key)
    return sorted(found)


def _summarize_batch_script(script: str) -> dict[str, Any]:
    """Extract structural helper calls, file extensions, and control counts from a batch script AST."""
    if not isinstance(script, str) or not script.strip():
        return {}
    try:
        tree = ast.parse(script)
    except SyntaxError:
        return {}
    calls: set[str] = set()
    exts: set[str] = set()
    loops = 0
    branches = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _BATCH_HELPER_NAMES:
                calls.add(node.func.id)
        elif isinstance(node, (ast.For, ast.While)):
            loops += 1
        elif isinstance(node, ast.If):
            branches += 1
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if len(text) <= 240:
                ext = _safe_extension(text)
                if ext:
                    exts.add(ext)
                else:
                    for match in _BARE_FILE_RE.finditer(text):
                        exts.add(match.group(1).lower())
    result: dict[str, Any] = {}
    if calls:
        result["batch_calls"] = sorted(calls)
    if exts:
        result["batch_file_exts"] = sorted(exts)
    result["batch_loops"] = loops
    result["batch_branches"] = branches
    return result


def _scrub_safe_literals(literals: dict[str, Any]) -> dict[str, Any]:
    """Defense-in-depth scrub ensuring no secret, email, URL, or raw path survives in safe_literals."""
    cleaned: dict[str, Any] = {}
    for key, value in literals.items():
        if not isinstance(key, str) or not _SAFE_KEY_RE.fullmatch(key):
            continue
        if isinstance(value, bool):
            cleaned[key] = value
        elif isinstance(value, int):
            cleaned[key] = value
        elif isinstance(value, str):
            if _is_safe_literal_str(value):
                cleaned[key] = value
        elif isinstance(value, list):
            safe_items = [item for item in value if isinstance(item, str) and _is_safe_literal_str(item)]
            if safe_items:
                cleaned[key] = safe_items[:MAX_JSON_SCHEMA_KEYS]
    return cleaned


def summarize_arguments(
    tool: str,
    raw_args: str | dict[str, Any] | None,
    *,
    source_root: Path | None = None,
    draft_root: Path | None = None,
) -> dict[str, Any]:
    """Summarize tool arguments into keys, structural types, and strictly allowlisted safe literals.

    Never preserves raw untrusted strings, file/email/clipboard contents, queries, or secrets.
    """
    parsed: Any = None
    if isinstance(raw_args, dict):
        parsed = raw_args
    elif isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
        except ValueError:
            parsed = None

    if not isinstance(parsed, dict):
        return {"keys": [], "schema": {}, "safe_literals": {}}

    safe_keys = sorted(k for k in (_safe_key(raw_k) for raw_k in parsed.keys()) if k is not None)
    schema = {key: _summarize_value(parsed[key], depth=0) for key in safe_keys[:MAX_JSON_SCHEMA_KEYS]}
    safe_literals: dict[str, Any] = {}

    for key in safe_keys[:MAX_JSON_SCHEMA_KEYS]:
        value = parsed[key]
        is_sensitive = bool(_SENSITIVE_KEY_RE.search(key))

        if isinstance(value, bool) and not is_sensitive:
            safe_literals[key] = value
            continue

        if key in _SAFE_INT_KEYS and type(value) is int and not is_sensitive:
            safe_literals[key] = value
            continue

        if key in _SAFE_ENUM_VALUES and isinstance(value, str) and value in _SAFE_ENUM_VALUES[key]:
            # Only record 'source' enum for list_gather; mcp_read.source is an arbitrary alias.
            if key != "source" or tool == "list_gather":
                safe_literals[key] = value
            continue

        if tool in _MCP_TOOLS and key in {"server", "tool"} and isinstance(value, str):
            if _is_safe_literal_str(value):
                safe_literals[f"mcp_{key}"] = value
            continue

        if key in _PATH_KEYS and isinstance(value, str) and value.strip():
            ext = _safe_extension(value)
            if ext:
                safe_literals[f"{key}_ext"] = ext
            safe_literals[f"{key}_role"] = _folder_role(
                tool, value, source_root=source_root, draft_root=draft_root
            )
            continue

        if tool in _MAIL_TOOLS and key == "query" and isinstance(value, str):
            filters = _extract_mail_query_filters(value)
            if filters:
                safe_literals["query_filters"] = filters
            continue

        if tool == "batch_run" and key == "script" and isinstance(value, str):
            safe_literals.update(_summarize_batch_script(value))
            continue

        if tool == "mcp_call" and key == "arguments" and isinstance(value, dict):
            for sub_raw_k, sub_val in sorted(value.items(), key=lambda item: str(item[0])):
                sub_k = _safe_key(sub_raw_k)
                if sub_k is None or _SENSITIVE_KEY_RE.search(sub_k):
                    continue
                if isinstance(sub_val, bool):
                    safe_literals[f"arg_{sub_k}"] = sub_val
                elif sub_k in _SAFE_INT_KEYS and type(sub_val) is int:
                    safe_literals[f"arg_{sub_k}"] = sub_val
                elif sub_k in _PATH_KEYS and isinstance(sub_val, str):
                    ext = _safe_extension(sub_val)
                    if ext:
                        safe_literals[f"arg_{sub_k}_ext"] = ext

    return {
        "keys": safe_keys[:MAX_JSON_SCHEMA_KEYS],
        "schema": schema,
        "safe_literals": _scrub_safe_literals(safe_literals),
    }


def _target_role(
    tool: str,
    target: str | None,
    *,
    source_root: Path | None = None,
    draft_root: Path | None = None,
) -> str | None:
    if tool == "file_read":
        return "sources"
    if tool in _DRAFT_TOOLS:
        return "drafts"
    if tool in _MAIL_TOOLS:
        return "mailbox"
    if tool in _MCP_TOOLS:
        return "mcp"
    if tool in {"clipboard_read", "clipboard_write"}:
        return "clipboard"
    if tool == "web_search":
        return "web"
    if tool.startswith("workspace_"):
        return "workspace"
    if target:
        return _folder_role(tool, target, source_root=source_root, draft_root=draft_root)
    return None


def summarize_output(
    receipt: Any,
    *,
    source_root: Path | None = None,
    draft_root: Path | None = None,
) -> dict[str, Any]:
    """Summarize a tool Receipt into structural format, schema keys, and counts only.

    Never stores raw receipt.source, receipt.output, receipt.message, receipt.summary, or paths.
    """
    tool = str(getattr(receipt, "tool", "") or "")
    status = str(getattr(receipt, "status", "") or "")
    target = getattr(receipt, "target", None)
    source = getattr(receipt, "source", None)
    output = getattr(receipt, "output", None)
    message = getattr(receipt, "message", None)

    summary: dict[str, Any] = {
        "status": status if _is_safe_literal_str(status) else "unknown",
        "has_source": source is not None,
        "has_output": bool(output),
        "has_message": bool(message),
    }
    role = _target_role(tool, target, source_root=source_root, draft_root=draft_root)
    if role:
        summary["target_role"] = role
    ext = _safe_extension(target) if isinstance(target, str) else None
    if ext:
        summary["target_ext"] = ext

    if isinstance(source, str):
        summary["source_chars"] = len(source)
        summary["source_lines"] = source.count("\n") + 1 if source else 0
        stripped = source.lstrip()
        parsed_json = None
        if stripped[:1] in {"{", "["}:
            try:
                parsed_json = json.loads(stripped)
            except ValueError:
                parsed_json = None

        if isinstance(parsed_json, dict):
            safe_keys = sorted(k for k in (_safe_key(rk) for rk in parsed_json.keys()) if k is not None)
            limited_keys = safe_keys[:MAX_JSON_SCHEMA_KEYS]
            summary["format"] = "json_object"
            summary["key_count"] = len(parsed_json)
            summary["keys"] = limited_keys
            summary["value_types"] = {k: _type_name(parsed_json[k]) for k in limited_keys}
            list_counts = {k: len(parsed_json[k]) for k in limited_keys if isinstance(parsed_json[k], list)}
            if list_counts:
                summary["list_counts"] = list_counts
        elif isinstance(parsed_json, list):
            summary["format"] = "json_array"
            summary["item_count"] = len(parsed_json)
            summary["item_types"] = sorted({_type_name(item) for item in parsed_json})
            item_keys: set[str] = set()
            for item in parsed_json[:8]:
                if isinstance(item, dict):
                    for rk in item.keys():
                        sk = _safe_key(rk)
                        if sk is not None:
                            item_keys.add(sk)
            if item_keys:
                summary["item_keys"] = sorted(item_keys)[:MAX_JSON_SCHEMA_KEYS]
        elif tool == "draft_read" and ext == ".csv":
            summary["format"] = "csv_preview"
            if row_match := _CSV_ROWS_RE.search(source):
                summary["row_count"] = int(row_match.group(1))
            if col_match := _CSV_COLUMNS_RE.search(source):
                cols_text = col_match.group(1).strip()
                summary["column_count"] = 0 if cols_text.casefold() == "none" else len(cols_text.split(","))
        else:
            summary["format"] = "text"
            if tool == "email_exclusions":
                if m := _EXCLUSIONS_SCANNED_RE.search(source):
                    summary["scanned_count"] = int(m.group(1))
                if m := _EXCLUSIONS_FOUND_RE.search(source):
                    summary["found_count"] = int(m.group(1))
                if m := _EXCLUSIONS_TOTAL_RE.search(source):
                    summary["total_count"] = int(m.group(1))
    else:
        summary["format"] = "none"

    if isinstance(output, str) and output:
        summary["output_chars"] = len(output)
        summary["output_lines"] = output.count("\n") + 1

    return summary


def build_trace_steps(
    step_records: Sequence[tuple[Any, ...]],
    *,
    llm_synthesis_followed: bool,
    source_root: Path | None = None,
    draft_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Convert ordered (receipt, call_id, raw) records into sanitized trace step dicts."""
    steps: list[dict[str, Any]] = []
    last_idx = len(step_records) - 1
    for idx, record in enumerate(step_records):
        receipt = record[0]
        raw_args = record[2] if len(record) >= 3 else (record[1] if len(record) == 2 else "")
        tool_name = str(getattr(receipt, "tool", "") or "")
        status = str(getattr(receipt, "status", "") or "")
        steps.append({
            "index": idx,
            "tool": tool_name,
            "status": status if _is_safe_literal_str(status) else "unknown",
            "arguments": summarize_arguments(
                tool_name, raw_args, source_root=source_root, draft_root=draft_root
            ),
            "output": summarize_output(
                receipt, source_root=source_root, draft_root=draft_root
            ),
            "llm_synthesis_followed": bool(llm_synthesis_followed and idx == last_idx),
        })
    return steps


def _sanitize_taint_sources(taint_sources: Iterable[str]) -> list[str]:
    clean = {
        str(src).strip().lower()
        for src in taint_sources
        if isinstance(src, str) and _SAFE_TAINT_RE.fullmatch(src.strip().lower())
    }
    return sorted(clean)


def record_workflow_trace(
    state: Any,
    *,
    run_id: str | None,
    task_id: int | None,
    text: str,
    harness_tier: str,
    steps: Sequence[dict[str, Any]],
    outcome: str,
    taint_sources: Iterable[str] = (),
    duration_ms: int = 0,
    intent_signature: str | None = None,
) -> int:
    """Persist one sanitized workflow trace row into workflow_traces and return its row id."""
    if outcome not in SKILL_TRACE_OUTCOMES:
        raise ValueError(f"Unsupported workflow trace outcome: {outcome!r}")
    step_list = list(steps)
    tools = [str(step.get("tool", "")) for step in step_list if isinstance(step, dict)]
    signature = (
        normalize_intent_signature(intent_signature, fallback_tools=tools)
        if intent_signature is not None
        else normalize_intent_signature(text, fallback_tools=tools)
    )
    tier = str(harness_tier or "compact").strip().lower()
    if tier not in {"compact", "expanded"}:
        tier = "compact"
    safe_taint = _sanitize_taint_sources(taint_sources)
    safe_duration = max(0, int(duration_ms))
    steps_json = json.dumps(step_list, ensure_ascii=False, sort_keys=True)
    taint_json = json.dumps(safe_taint, ensure_ascii=False)
    safe_run_id = str(run_id)[:128] if run_id else None
    safe_task_id = int(task_id) if task_id is not None else None

    with state.transaction("BEGIN IMMEDIATE") as db:
        cursor = db.execute(
            """INSERT INTO workflow_traces (
                   project, run_id, task_id, intent_signature, harness_tier,
                   steps_json, step_count, outcome, taint_sources_json, duration_ms
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                state.project,
                safe_run_id,
                safe_task_id,
                signature,
                tier,
                steps_json,
                len(step_list),
                outcome,
                taint_json,
                safe_duration,
            ),
        )
        return int(cursor.lastrowid)


def safe_record_workflow_trace(
    state: Any,
    *,
    run_id: str | None,
    task_id: int | None,
    text: str,
    harness_tier: str,
    steps: Sequence[dict[str, Any]],
    outcome: str,
    taint_sources: Iterable[str] = (),
    duration_ms: int = 0,
    intent_signature: str | None = None,
) -> int | None:
    """Best-effort wrapper around record_workflow_trace that never raises to callers."""
    if state is None or not hasattr(state, "transaction"):
        return None
    try:
        return record_workflow_trace(
            state,
            run_id=run_id,
            task_id=task_id,
            text=text,
            harness_tier=harness_tier,
            steps=steps,
            outcome=outcome,
            taint_sources=taint_sources,
            duration_ms=duration_ms,
            intent_signature=intent_signature,
        )
    except Exception:
        return None


def _decode_trace_row(row: Any) -> dict[str, Any]:
    item = dict(row)
    try:
        steps = json.loads(item["steps_json"]) if item.get("steps_json") else []
    except ValueError:
        steps = []
    try:
        taint_sources = json.loads(item["taint_sources_json"]) if item.get("taint_sources_json") else []
    except ValueError:
        taint_sources = []
    item["steps"] = steps if isinstance(steps, list) else []
    item["taint_sources"] = taint_sources if isinstance(taint_sources, list) else []
    return item


def list_workflow_traces(
    state: Any,
    *,
    intent_signature: str | None = None,
    outcome: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Query stored workflow traces for state.project, newest first."""
    where = ["project=?"]
    params: list[Any] = [state.project]
    if intent_signature is not None:
        where.append("intent_signature=?")
        params.append(intent_signature)
    if outcome is not None:
        if outcome not in SKILL_TRACE_OUTCOMES:
            raise ValueError(f"Unsupported workflow trace outcome: {outcome!r}")
        where.append("outcome=?")
        params.append(outcome)
    params.append(max(1, int(limit)))
    with state.transaction("BEGIN") as db:
        rows = db.execute(
            f"""SELECT id, project, run_id, task_id, intent_signature, harness_tier,
                       steps_json, step_count, outcome, taint_sources_json, duration_ms, created_at
                FROM workflow_traces
                WHERE {' AND '.join(where)}
                ORDER BY created_at DESC, id DESC
                LIMIT ?""",
            tuple(params),
        ).fetchall()
        return [_decode_trace_row(row) for row in rows]


def completed_traces_for_intent(
    state: Any,
    intent_signature: str,
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return only clean 'completed' workflow traces matching one normalized intent signature."""
    return list_workflow_traces(state, intent_signature=intent_signature, outcome="completed", limit=limit)
