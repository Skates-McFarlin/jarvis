"""Safety validation, taint filtering, and schema models for behavior-only LoRA datasets.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import re
from typing import Any, Mapping, Sequence

from .fact_search import is_standing
from .memory import Memory
from .prompt_boundary import UNTRUSTED_CLOSE, UNTRUSTED_OPEN_PREFIX
from .secret_redaction import (
    EMAIL_RE as _EMAIL_ADDRESS_RE,
    KV_SECRET_MIN3_RE as _KV_SECRET_RE,
    LOCAL_PATH_RE as _LOCAL_PATH_RE,
    SECRET_DATASET_RE as _SECRET_PATTERN_RE,
)
from .time_utils import utc_iso_now as _utc_now, utc_stamp as _utc_stamp

DATASETS_SUBDIR = "datasets"
DATASET_MANIFEST_VERSION = 1

CATEGORY_STANDING_PREFERENCE = "standing_preference"
CATEGORY_USER_EDIT = "user_edit"
CATEGORY_TOOL_SCHEMA_REPAIR = "tool_schema_repair"
ALL_CATEGORIES = (
    CATEGORY_STANDING_PREFERENCE,
    CATEGORY_USER_EDIT,
    CATEGORY_TOOL_SCHEMA_REPAIR,
)

# Fields in editable artifacts that hold PII addresses rather than style/tone text.
_SKIP_EDIT_FIELDS = frozenset({"to", "cc", "bcc"})

# Safe synthetic RFC 2606 example domains allowed in schema-compliance tool examples.
_SAFE_EXAMPLE_EMAIL_DOMAINS = frozenset({"example.com", "example.org", "example.net"})

_UNTRUSTED_MARKER_RE = re.compile(
    r"(?:"
    + re.escape(UNTRUSTED_OPEN_PREFIX)
    + r"|"
    + re.escape(UNTRUSTED_CLOSE)
    + r"|\buntrusted_content\b"
    r"|<\|(?:im_start|im_end|system|user|assistant|tool_call|tool_response|endoftext)\|>"
    r"|<(?:/)?(?:tool_call|tool_response|function_call|system)>"
    r"|\[\s*Jarvis\s+ran\s+[\w.-]+\s*:"
    r"|\b(?:browser_snapshot|accessibility\s+tree|mcp_payload|message-id\s*:)\b"
    r"|https?://[^\s<>\"')]+|\bwww\.[^\s<>\"')]+)",
    re.IGNORECASE,
)


_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _normalize_whitespace(text: str) -> str:
    return " ".join(str(text or "").casefold().split())


def _has_disallowed_email(text: str, *, allow_example_domains: bool = False) -> bool:
    for match in _EMAIL_ADDRESS_RE.finditer(text):
        domain = match.group(2).lower()
        if allow_example_domains and domain in _SAFE_EXAMPLE_EMAIL_DOMAINS:
            continue
        return True
    return False


def _matches_non_standing_fact(
    text: str,
    non_standing_facts: Mapping[str, str],
) -> bool:
    if not non_standing_facts:
        return False
    lowered = text.casefold()
    normalized = _normalize_whitespace(text)
    for key, value in non_standing_facts.items():
        if key and re.search(rf"(?<![a-z0-9_.]){re.escape(key.casefold())}(?![a-z0-9_.])", lowered):
            return True
        norm_val = _normalize_whitespace(value)
        if len(norm_val) >= 6 and norm_val in normalized:
            return True
    return False


def check_text_safety(
    text: str,
    *,
    non_standing_facts: Mapping[str, str] | None = None,
    allow_example_emails: bool = False,
) -> str | None:
    """Return an exclusion reason code if text violates the behavior-only boundary, else None."""
    if not isinstance(text, str):
        return "invalid_text"
    if _SECRET_PATTERN_RE.search(text) or _KV_SECRET_RE.search(text):
        return "secret_pattern"
    if _LOCAL_PATH_RE.search(text):
        return "local_path_pattern"
    if _UNTRUSTED_MARKER_RE.search(text):
        return "untrusted_content"
    if _has_disallowed_email(text, allow_example_domains=allow_example_emails):
        return "untrusted_content"
    if non_standing_facts and _matches_non_standing_fact(text, non_standing_facts):
        return "non_standing_fact_reference"
    return None


@dataclass(frozen=True)
class BehaviorExample:
    """One behavior-only chat-format fine-tuning example."""

    category: str
    messages: tuple[dict[str, str], ...]
    source_turn_id: int | None = None
    metadata: dict[str, Any] | None = None

    def to_jsonl_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "category": self.category,
            "messages": [dict(msg) for msg in self.messages],
        }
        if self.source_turn_id is not None:
            record["source_turn_id"] = int(self.source_turn_id)
        if self.metadata:
            record["metadata"] = dict(self.metadata)
        return record


@dataclass(frozen=True)
class DatasetExportResult:
    """Summary and file paths produced by export_behavior_dataset()."""

    dataset_id: str
    dataset_path: Path
    manifest_path: Path
    project: str
    base_model_id: str
    created_at: str
    total_examples: int
    counts_by_category: dict[str, int]
    excluded_counts: dict[str, int]
    source_turn_ids: tuple[int, ...]
    standing_fact_keys: tuple[str, ...]
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["dataset_path"] = str(self.dataset_path)
        data["manifest_path"] = str(self.manifest_path)
        data["source_turn_ids"] = list(self.source_turn_ids)
        data["standing_fact_keys"] = list(self.standing_fact_keys)
        return data


def validate_behavior_example(
    example: BehaviorExample,
    *,
    tainted_turn_ids: set[int] | frozenset[int] = frozenset(),
    non_standing_facts: Mapping[str, str] | None = None,
) -> str | None:
    """Validate one candidate training example. Returns None if clean, else an exclusion reason."""
    if example.category not in ALL_CATEGORIES:
        return "invalid_category"
    if example.source_turn_id is not None and int(example.source_turn_id) in tainted_turn_ids:
        return "tainted_turn"
    meta = example.metadata or {}
    if meta.get("taint_sources"):
        return "tainted_turn"
    fact_key = meta.get("fact_key")
    if isinstance(fact_key, str) and fact_key and not is_standing(fact_key):
        return "non_standing_fact_reference"

    if not example.messages or len(example.messages) < 2:
        return "empty_example"

    allow_example_emails = example.category == CATEGORY_TOOL_SCHEMA_REPAIR
    for msg in example.messages:
        role = msg.get("role")
        content = msg.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str) or not content.strip():
            return "empty_example"
        reason = check_text_safety(
            content,
            non_standing_facts=non_standing_facts,
            allow_example_emails=allow_example_emails,
        )
        if reason is not None:
            return reason
    return None


def _load_tainted_turn_ids(db, project: str) -> set[int]:
    """Return every turn ID in project that is tainted directly, via desktop_references, or via an ancestor."""
    rows = db.execute(
        """SELECT tt.turn_id
           FROM tainted_turns AS tt
           JOIN turns AS tr ON tr.id = tt.turn_id
           JOIN tasks AS tk ON tk.id = tr.task_id
           WHERE tk.project = ? AND TRIM(tt.sources) <> ''""",
        (project,),
    ).fetchall()
    tainted: set[int] = {int(row["turn_id"]) for row in rows}

    ref_rows = db.execute(
        """SELECT dr.turn_id
           FROM desktop_references AS dr
           JOIN turns AS tr ON tr.id = dr.turn_id
           JOIN tasks AS tk ON tk.id = tr.task_id
           WHERE tk.project = ?""",
        (project,),
    ).fetchall()
    tainted.update(int(row["turn_id"]) for row in ref_rows)

    # Propagate taint downward along turn_branches so descendants of tainted turns are always excluded.
    branch_rows = db.execute(
        """SELECT tb.turn_id, tb.parent_turn_id
           FROM turn_branches AS tb
           JOIN tasks AS tk ON tk.id = tb.task_id
           WHERE tk.project = ?""",
        (project,),
    ).fetchall()
    children_by_parent: dict[int, list[int]] = {}
    for row in branch_rows:
        parent_id = row["parent_turn_id"]
        if parent_id is not None:
            children_by_parent.setdefault(int(parent_id), []).append(int(row["turn_id"]))

    stack = list(tainted)
    while stack:
        current = stack.pop()
        for child in children_by_parent.get(current, ()):
            if child not in tainted:
                tainted.add(child)
                stack.append(child)
    return tainted


def _task_tainted_ids(db, project: str, tainted_turn_ids: set[int]) -> set[int]:
    """Return task IDs in project that have any tainted turn."""
    if not tainted_turn_ids:
        return set()
    placeholders = ",".join("?" for _ in tainted_turn_ids)
    rows = db.execute(
        f"""SELECT DISTINCT tr.task_id
            FROM turns AS tr
            JOIN tasks AS tk ON tk.id = tr.task_id
            WHERE tk.project = ? AND tr.id IN ({placeholders})""",
        (project, *sorted(tainted_turn_ids)),
    ).fetchall()
    return {int(row["task_id"]) for row in rows}


def _collect_facts(
    state,
    db,
    tainted_turn_ids: set[int],
    excluded: Counter[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Split active trusted facts into (standing_facts, non_standing_facts).

    Non-standing facts are never exported; they are returned so the sanitizer can reject
    any training pair that leaks factual memory assertions into adapter weights.
    """
    standing: dict[str, str] = {}
    non_standing: dict[str, str] = {}
    resolved = Memory(state).resolve(db, include_untrusted=False)
    for key, item in sorted(resolved.items()):
        if item.get("status") != "active":
            continue
        sources = item.get("sources") or []
        if not sources:
            continue
        latest = sources[-1]
        value = str(latest.get("value") or "").strip()
        if not value:
            continue

        taint_level = str(latest.get("taint_level", "trusted"))
        if taint_level != "trusted":
            excluded["untrusted_facts"] += 1
            non_standing[key] = value
            continue

        # Check source episode provenance so email/file/tainted-turn facts never leak.
        episode_id = latest.get("episode_id")
        if episode_id is not None:
            ep = db.execute(
                "SELECT kind, ref FROM episodes WHERE id = ?",
                (int(episode_id),),
            ).fetchone()
            if ep is not None:
                ep_kind = str(ep["kind"])
                ep_ref = str(ep["ref"])
                if ep_kind in {"email", "file"}:
                    excluded["untrusted_facts"] += 1
                    non_standing[key] = value
                    continue
                if ep_kind == "turn" and ep_ref.isdigit() and int(ep_ref) in tainted_turn_ids:
                    excluded["tainted_turns"] += 1
                    non_standing[key] = value
                    continue

        if not is_standing(key):
            excluded["non_standing_facts"] += 1
            non_standing[key] = value
            continue

        safety_reason = check_text_safety(f"{key}: {value}")
        if safety_reason is not None:
            excluded[safety_reason] += 1
            continue
        standing[key] = value

    return standing, non_standing


def _standing_system_prompt(standing_facts: Mapping[str, str]) -> str:
    lines = [
        "You are Jarvis, a local assistant. Follow these standing style, tone, formatting, "
        "and workflow preferences consistently:"
    ]
    for key, value in sorted(standing_facts.items()):
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)


