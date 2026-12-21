"""Behavior-only training example extractors (standing preferences, user edits, tool repairs).

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from collections import Counter
import json
import re
from typing import Any, Mapping, Sequence

from .artifacts import revise as revise_artifact
from .lora_dataset_schema import (
    CATEGORY_STANDING_PREFERENCE,
    CATEGORY_TOOL_SCHEMA_REPAIR,
    CATEGORY_USER_EDIT,
    BehaviorExample,
    _SKIP_EDIT_FIELDS,
    _normalize_whitespace,
    _standing_system_prompt,
    check_text_safety,
    validate_behavior_example,
)
from .taint import Approval, LABELS as TAINT_LABELS, UNTRUSTED_NOTE
from .tool_repair import heal_envelope
from .tool_schema import ENVELOPE_MODELS, TOOLS, ToolError, parse_envelope


def _extract_standing_preference_examples(
    state,
    db,
    standing_facts: Mapping[str, str],
    tainted_turn_ids: set[int],
    non_standing_facts: Mapping[str, str],
    excluded: Counter[str],
) -> list[BehaviorExample]:
    if not standing_facts:
        return []
    system_prompt = _standing_system_prompt(standing_facts)
    rows = db.execute(
        """SELECT tr.id, tr.task_id, tr.user_text,
                  COALESCE(tt.shown, tr.final_text) AS final_text
           FROM turns AS tr
           JOIN tasks AS tk ON tk.id = tr.task_id
           LEFT JOIN tool_turns AS tt ON tt.turn_id = tr.id
           WHERE tk.project = ?
           ORDER BY tr.id ASC""",
        (state.project,),
    ).fetchall()

    examples: list[BehaviorExample] = []
    for row in rows:
        turn_id = int(row["id"])
        task_id = int(row["task_id"])
        if turn_id in tainted_turn_ids or state.chat_taint(task_id, parent_turn_id=turn_id):
            excluded["tainted_turns"] += 1
            continue
        user_text = str(row["user_text"] or "").strip()
        final_text = str(row["final_text"] or "").strip()
        if not user_text or not final_text:
            excluded["empty_example"] += 1
            continue
        candidate = BehaviorExample(
            category=CATEGORY_STANDING_PREFERENCE,
            messages=(
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": final_text},
            ),
            source_turn_id=turn_id,
            metadata={"standing_keys": sorted(standing_facts.keys())},
        )
        reason = validate_behavior_example(
            candidate,
            tainted_turn_ids=tainted_turn_ids,
            non_standing_facts=non_standing_facts,
        )
        if reason is not None:
            excluded[reason] += 1
            continue
        examples.append(candidate)
    return examples


def _approval_has_taint_markers(
    summary: str,
    details: str,
    reason: str,
    checkpoint: Mapping[str, Any] | None,
) -> bool:
    combined = f"{summary}\n{details}\n{reason}".lower()
    if UNTRUSTED_NOTE in combined:
        return True
    for label in TAINT_LABELS.values():
        if f"from {label.lower()}" in combined:
            return True
    if checkpoint:
        for key in ("taint", "taint_sources", "sources"):
            val = checkpoint.get(key)
            if isinstance(val, (list, tuple, set)) and len(val) > 0:
                return True
            if isinstance(val, str) and val.strip():
                return True
    return False


def _examples_from_artifact_changes(
    artifact: Mapping[str, Any],
    changes: Mapping[str, Any] | Approval,
    *,
    standing_facts: Mapping[str, str],
    tainted_turn_ids: set[int],
    non_standing_facts: Mapping[str, str],
    excluded: Counter[str],
    source_turn_id: int | None = None,
) -> list[BehaviorExample]:
    raw_changes = changes.changes if isinstance(changes, Approval) else changes
    if not isinstance(artifact, Mapping) or not isinstance(raw_changes, Mapping):
        excluded["invalid_approval"] += 1
        return []
    if not raw_changes.get("edits"):
        return []
    try:
        kept = revise_artifact(dict(artifact), dict(raw_changes))
    except (ToolError, KeyError, TypeError, ValueError):
        excluded["invalid_approval"] += 1
        return []

    kind = str(artifact.get("kind", "draft"))
    items = artifact.get("items") or []
    system_base = (
        "You are Jarvis. Revise draft text to match the user's preferred tone, conciseness, "
        "structure, and formatting without inventing facts."
    )
    if standing_facts:
        system_base = f"{system_base}\n\n{_standing_system_prompt(standing_facts)}"

    results: list[BehaviorExample] = []
    for idx, edited_fields in kept.items():
        if not edited_fields or idx >= len(items):
            continue
        original_item = items[idx]
        if not isinstance(original_item, Mapping):
            continue
        for field_name, after_val in edited_fields.items():
            if field_name in _SKIP_EDIT_FIELDS:
                continue
            before_text = str(original_item.get(field_name, "") or "").strip()
            after_text = str(after_val or "").strip()
            if not before_text or not after_text or before_text == after_text:
                continue
            user_prompt = (
                f"Revise this {kind} {field_name} to match the user's preferred style and formatting:\n\n"
                f"{before_text}"
            )
            candidate = BehaviorExample(
                category=CATEGORY_USER_EDIT,
                messages=(
                    {"role": "system", "content": system_base},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": after_text},
                ),
                source_turn_id=source_turn_id,
                metadata={"artifact_kind": kind, "field": field_name},
            )
            reason = validate_behavior_example(
                candidate,
                tainted_turn_ids=tainted_turn_ids,
                non_standing_facts=non_standing_facts,
            )
            if reason is not None:
                excluded[reason] += 1
                continue
            results.append(candidate)
    return results


def _extract_user_edit_examples(
    state,
    db,
    standing_facts: Mapping[str, str],
    tainted_turn_ids: set[int],
    tainted_task_ids: set[int],
    non_standing_facts: Mapping[str, str],
    excluded: Counter[str],
    extra_approvals: Sequence[Mapping[str, Any]] | None = None,
) -> list[BehaviorExample]:
    rows = db.execute(
        """SELECT p.request_id, p.task_id, p.run_id, p.tool, p.summary, p.details,
                  p.reason, p.artifact, p.changes,
                  r.turn_id AS run_turn_id, r.checkpoint AS run_checkpoint
           FROM permission_records AS p
           LEFT JOIN workflow_runs AS r ON r.run_id = p.run_id AND r.project = p.project
           WHERE p.project = ? AND p.decision = 'approved'
             AND p.artifact IS NOT NULL AND p.changes IS NOT NULL
           ORDER BY p.rowid ASC""",
        (state.project,),
    ).fetchall()

    examples: list[BehaviorExample] = []
    for row in rows:
        task_id = row["task_id"]
        run_turn_id = row["run_turn_id"]
        source_turn_id = int(run_turn_id) if isinstance(run_turn_id, int) or (
            isinstance(run_turn_id, str) and run_turn_id.isdigit()
        ) else None

        checkpoint: dict[str, Any] = {}
        if row["run_checkpoint"]:
            try:
                parsed_cp = json.loads(row["run_checkpoint"])
                if isinstance(parsed_cp, dict):
                    checkpoint = parsed_cp
            except ValueError:
                checkpoint = {}

        if (
            (source_turn_id is not None and source_turn_id in tainted_turn_ids)
            or (task_id is not None and (int(task_id) in tainted_task_ids or bool(state.chat_taint(int(task_id)))))
            or _approval_has_taint_markers(
                str(row["summary"] or ""),
                str(row["details"] or ""),
                str(row["reason"] or ""),
                checkpoint,
            )
        ):
            excluded["tainted_approvals"] += 1
            continue

        try:
            artifact = json.loads(row["artifact"])
            changes = json.loads(row["changes"])
        except ValueError:
            excluded["invalid_approval"] += 1
            continue

        examples.extend(
            _examples_from_artifact_changes(
                artifact,
                changes,
                standing_facts=standing_facts,
                tainted_turn_ids=tainted_turn_ids,
                non_standing_facts=non_standing_facts,
                excluded=excluded,
                source_turn_id=source_turn_id,
            )
        )

    for entry in extra_approvals or ():
        taint_sources = entry.get("taint_sources") or ()
        source_turn_id = entry.get("source_turn_id")
        if taint_sources or (source_turn_id is not None and int(source_turn_id) in tainted_turn_ids):
            excluded["tainted_approvals"] += 1
            continue
        artifact = entry.get("artifact")
        approval = entry.get("approval")
        if approval is None:
            approval = entry.get("changes")
        examples.extend(
            _examples_from_artifact_changes(
                artifact,
                approval,
                standing_facts=standing_facts,
                tainted_turn_ids=tainted_turn_ids,
                non_standing_facts=non_standing_facts,
                excluded=excluded,
                source_turn_id=int(source_turn_id) if source_turn_id is not None else None,
            )
        )

    return examples


# Synthetic schema-valid templates (strictly free of external payloads, PII, or local paths).
_SAFE_TOOL_TEMPLATES: dict[str, tuple[str, dict[str, Any]]] = {
    "file_read": (
        "Read the local project notes file.",
        {"path": "notes.md"},
    ),
    "draft_read": (
        "Read the existing draft outline.",
        {"path": "outline.md"},
    ),
    "draft_create": (
        "Create a short markdown draft file.",
        {"name": "summary.md", "content": "Draft outline placeholder."},
    ),
    "clipboard_read": (
        "Inspect the current clipboard contents.",
        {},
    ),
    "clipboard_write": (
        "Copy a short confirmation message to the clipboard.",
        {"text": "Confirmed and ready."},
    ),
    "mcp_read": (
        "Read a configured MCP data source.",
        {"source": "docs_source"},
    ),
    "mcp_list_tools": (
        "List available tools on a configured MCP server.",
        {"server": "workspace"},
    ),
    "mcp_call": (
        "Call a read-only tool on an MCP server with structured arguments.",
        {"server": "workspace", "tool": "list_items", "arguments": {"limit": 5}},
    ),
    "email_draft_create": (
        "Prepare a concise email draft using the required schema.",
        {
            "to": ["recipient@example.com"],
            "cc": [],
            "bcc": [],
            "subject": "Follow-up summary",
            "body": "Short placeholder body text.",
            "format": "text",
        },
    ),
    "email_search": (
        "Search messages with a bounded result limit.",
        {"query": "project update", "limit": 5},
    ),
    "email_read": (
        "Retrieve a message matching the query filter.",
        {"query": "weekly status"},
    ),
    "email_exclusions": (
        "Collect exclusion domains from recent messages.",
        {"query": "unsubscribe", "max_emails": 50},
    ),
    "list_gather": (
        "Gather a bounded contact list from the selected source.",
        {"source": "mail", "query": "status report", "people": "senders", "limit": 10, "max_emails": 100},
    ),
    "list_compare": (
        "Compare two CSV files by domain and keep non-matches.",
        {"file": "contacts.csv", "other": "exclusions.csv", "match_on": "domain", "keep": "non_matches"},
    ),
    "list_write_emails": (
        "Prepare outreach copy from a CSV list.",
        {"file": "contacts.csv", "limit": 5},
    ),
    "list_email_drafts": (
        "Save prepared drafts from a CSV file.",
        {"file": "drafts.csv", "limit": 5},
    ),
    "batch_run": (
        "Run a bounded batch over a CSV file.",
        {"file": "tasks.csv", "tool": "draft_create", "limit": 5},
    ),
    "none": (
        "Answer directly without invoking a tool.",
        {},
    ),
}


def _sanitize_envelope_arguments(action: str, args_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Strip external payloads from validated tool arguments while keeping exact schema structure."""
    template = _SAFE_TOOL_TEMPLATES.get(action)
    if template is not None:
        base_args = dict(template[1])
        # Preserve safe scalar enum/boolean/integer choices from the repaired call when schema-compatible.
        for key, value in args_dict.items():
            if key not in base_args:
                continue
            if isinstance(value, bool):
                base_args[key] = value
            elif isinstance(value, int) and not isinstance(value, bool):
                base_args[key] = value
            elif key in {"format", "source", "people", "match_on", "keep"} and isinstance(value, str):
                base_args[key] = value
        return base_args
    return {}


def _build_malformed_slip(canonical_payload: Mapping[str, Any]) -> str:
    """Create a deterministic repairable near-JSON envelope (fenced + trailing comma)."""
    body = json.dumps(canonical_payload, ensure_ascii=False, indent=2)
    # Inject a trailing comma before the final closing brace and wrap in a markdown fence.
    last_brace = body.rfind("}")
    slipped = body[:last_brace].rstrip() + ",\n}"
    return f"```json\n{slipped}\n```"


def _make_schema_repair_example(
    action: str,
    malformed_raw: str,
    canonical_json: str,
    intent_hint: str,
    *,
    source_turn_id: int | None = None,
) -> BehaviorExample:
    system_prompt = (
        "You are Jarvis. Emit strictly valid JSON tool-call envelopes matching the exact tool schema "
        "(no markdown fences, no trailing commas, exact parameter types and field names)."
    )
    user_prompt = (
        f"Intent: {intent_hint}\n"
        f"Repair this malformed tool-call proposal into a strict JSON envelope for `{action}`:\n"
        f"{malformed_raw}"
    )
    return BehaviorExample(
        category=CATEGORY_TOOL_SCHEMA_REPAIR,
        messages=(
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": canonical_json},
        ),
        source_turn_id=source_turn_id,
        metadata={"tool": action},
    )


def _extract_tool_repair_examples(
    state,
    db,
    tainted_turn_ids: set[int],
    tainted_task_ids: set[int],
    non_standing_facts: Mapping[str, str],
    excluded: Counter[str],
    repair_proposals: Sequence[str | Mapping[str, Any]] | None = None,
) -> list[BehaviorExample]:
    examples: list[BehaviorExample] = []
    seen_tools: set[str] = set()

    # 1. Extract repaired tool proposal events logged by ToolFlow in SQLite `tool_events`.
    rows = db.execute(
        """SELECT te.task_id, te.names
           FROM tool_events AS te
           JOIN tasks AS tk ON tk.id = te.task_id
           WHERE tk.project = ? AND te.stage = 'proposal' AND te.code = 'repaired'
           ORDER BY te.id ASC""",
        (state.project,),
    ).fetchall()
    for row in rows:
        task_id = int(row["task_id"])
        if task_id in tainted_task_ids or state.chat_taint(task_id):
            excluded["tainted_tool_repairs"] += 1
            continue
        try:
            names = json.loads(row["names"])
        except ValueError:
            excluded["invalid_repair"] += 1
            continue
        if not isinstance(names, list):
            continue
        for raw_name in names:
            action = str(raw_name or "").strip()
            if not action or action in seen_tools or action not in ENVELOPE_MODELS:
                continue
            template = _SAFE_TOOL_TEMPLATES.get(action)
            if template is None:
                continue
            intent_hint, safe_args = template
            payload = {"action": action, "arguments": safe_args}
            malformed = _build_malformed_slip(payload)
            try:
                healed_env, was_healed = heal_envelope(malformed)
                canonical_json = healed_env.model_dump_json()
                parse_envelope(canonical_json)
            except ToolError:
                excluded["invalid_repair"] += 1
                continue
            if not was_healed:
                continue
            candidate = _make_schema_repair_example(action, malformed, canonical_json, intent_hint)
            reason = validate_behavior_example(
                candidate,
                tainted_turn_ids=tainted_turn_ids,
                non_standing_facts=non_standing_facts,
            )
            if reason is not None:
                excluded[reason] += 1
                continue
            seen_tools.add(action)
            examples.append(candidate)

    # 2. Validate and sanitize any explicit raw repair proposals via tool_repair.heal_envelope().
    for item in repair_proposals or ():
        if isinstance(item, str):
            raw_proposal = item
            source_turn_id: int | None = None
            item_taint: tuple[str, ...] = ()
        elif isinstance(item, Mapping):
            raw_proposal = str(item.get("raw", "") or "")
            raw_tid = item.get("source_turn_id")
            source_turn_id = int(raw_tid) if raw_tid is not None else None
            item_taint = tuple(item.get("taint_sources") or ())
        else:
            excluded["invalid_repair"] += 1
            continue

        if item_taint or (source_turn_id is not None and source_turn_id in tainted_turn_ids):
            excluded["tainted_tool_repairs"] += 1
            continue

        raw_secret = check_text_safety(
            raw_proposal,
            non_standing_facts=non_standing_facts,
            allow_example_emails=True,
        )
        if raw_secret in {"secret_pattern", "local_path_pattern", "non_standing_fact_reference"}:
            excluded[raw_secret] += 1
            continue

        try:
            healed_env, was_healed = heal_envelope(raw_proposal)
        except ToolError:
            excluded["invalid_repair"] += 1
            continue
        if not was_healed:
            continue

        action = healed_env.action
        sanitized_args = _sanitize_envelope_arguments(action, healed_env.arguments.model_dump())
        sanitized_payload = {"action": action, "arguments": sanitized_args}
        try:
            canonical_env = parse_envelope(json.dumps(sanitized_payload, ensure_ascii=False))
        except ToolError:
            # Fallback to the clean tool template if preserved integers/enums failed strict constraints.
            template = _SAFE_TOOL_TEMPLATES.get(action)
            if template is None:
                excluded["invalid_repair"] += 1
                continue
            try:
                canonical_env = parse_envelope(
                    json.dumps({"action": action, "arguments": template[1]}, ensure_ascii=False)
                )
            except ToolError:
                excluded["invalid_repair"] += 1
                continue

        canonical_json = canonical_env.model_dump_json()
        # Re-render the malformed prompt from the sanitized payload so zero external payloads leak.
        sanitized_malformed = _build_malformed_slip(canonical_env.model_dump())
        intent_hint = _SAFE_TOOL_TEMPLATES.get(action, (f"Call {action} with valid arguments.", {}))[0]
        candidate = _make_schema_repair_example(
            action,
            sanitized_malformed,
            canonical_json,
            intent_hint,
            source_turn_id=source_turn_id,
        )
        reason = validate_behavior_example(
            candidate,
            tainted_turn_ids=tainted_turn_ids,
            non_standing_facts=non_standing_facts,
        )
        if reason is not None:
            excluded[reason] += 1
            continue
        examples.append(candidate)

    return examples


