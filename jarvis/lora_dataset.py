"""Behavior-only fine-tuning dataset exporter for Tier B Sleep Cycle LoRA training.

Strict security & quality boundary:
- Extracts BEHAVIOR ONLY: standing tone/style/formatting preferences, clean user edits
  to drafts/artifacts, and schema-compliant tool-call envelope repairs.
- NEVER includes non-standing factual memory assertions, credentials/secrets, local
  host paths, or untrusted/tainted external content (email bodies, web pages, external
  files, MCP payloads, browser snapshots, clipboard captures).

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import JarvisError
from .lora_dataset_schema import (
    ALL_CATEGORIES,
    BehaviorExample,
    CATEGORY_STANDING_PREFERENCE,
    CATEGORY_TOOL_SCHEMA_REPAIR,
    CATEGORY_USER_EDIT,
    DATASETS_SUBDIR,
    DATASET_MANIFEST_VERSION,
    DatasetExportResult,
    _DATASET_ID_RE,
    _EMAIL_ADDRESS_RE,
    _KV_SECRET_RE,
    _LOCAL_PATH_RE,
    _SAFE_EXAMPLE_EMAIL_DOMAINS,
    _SECRET_PATTERN_RE,
    _SKIP_EDIT_FIELDS,
    _UNTRUSTED_MARKER_RE,
    _collect_facts,
    _has_disallowed_email,
    _load_tainted_turn_ids,
    _matches_non_standing_fact,
    _normalize_whitespace,
    _standing_system_prompt,
    _task_tainted_ids,
    _utc_now,
    _utc_stamp,
    check_text_safety,
    validate_behavior_example,
)
from .lora_extractors import (
    _SAFE_TOOL_TEMPLATES,
    _approval_has_taint_markers,
    _build_malformed_slip,
    _examples_from_artifact_changes,
    _extract_standing_preference_examples,
    _extract_tool_repair_examples,
    _extract_user_edit_examples,
    _make_schema_repair_example,
    _sanitize_envelope_arguments,
)
from .lora_registry import LORA_DIR_NAME
from .persistence import atomic_write_bytes, atomic_write_json


def _validate_dataset_id(dataset_id: str) -> str:
    cleaned = str(dataset_id or "").strip()
    if not cleaned or ".." in cleaned or not _DATASET_ID_RE.fullmatch(cleaned):
        raise JarvisError(
            "dataset_id must be 1-128 characters of letters, digits, '.', '_' or '-' "
            "(starting with a letter or digit, without '..')."
        )
    return cleaned


def resolve_datasets_dir(state_dir: Path, output_dir: Path | None = None) -> Path:
    """Return `<state_dir>/lora/datasets/` (or a verified custom directory when explicitly provided)."""
    if output_dir is not None:
        return Path(output_dir).resolve(strict=False)
    return (Path(state_dir) / LORA_DIR_NAME / DATASETS_SUBDIR).resolve(strict=False)


def export_behavior_dataset(
    state,
    state_dir: Path,
    *,
    base_model_id: str,
    dataset_id: str | None = None,
    output_dir: Path | None = None,
    extra_approvals: Sequence[Mapping[str, Any]] | None = None,
    repair_proposals: Sequence[str | Mapping[str, Any]] | None = None,
) -> DatasetExportResult:
    """Export a sanitized, behavior-only JSONL dataset and manifest under `<state_dir>/lora/datasets/`."""
    if not isinstance(base_model_id, str) or not base_model_id.strip():
        raise JarvisError("base_model_id must be a non-empty string.")
    resolved_base_model_id = base_model_id.strip()
    resolved_dataset_id = _validate_dataset_id(dataset_id or f"behavior-{_utc_stamp()}")

    excluded: Counter[str] = Counter()
    with state.transaction("BEGIN") as db:
        tainted_turn_ids = _load_tainted_turn_ids(db, state.project)
        tainted_task_ids = _task_tainted_ids(db, state.project, tainted_turn_ids)
        standing_facts, non_standing_facts = _collect_facts(state, db, tainted_turn_ids, excluded)

        pref_examples = _extract_standing_preference_examples(
            state, db, standing_facts, tainted_turn_ids, non_standing_facts, excluded
        )
        edit_examples = _extract_user_edit_examples(
            state,
            db,
            standing_facts,
            tainted_turn_ids,
            tainted_task_ids,
            non_standing_facts,
            excluded,
            extra_approvals=extra_approvals,
        )
        repair_examples = _extract_tool_repair_examples(
            state,
            db,
            tainted_turn_ids,
            tainted_task_ids,
            non_standing_facts,
            excluded,
            repair_proposals=repair_proposals,
        )

    all_examples: list[BehaviorExample] = [*pref_examples, *edit_examples, *repair_examples]
    counts_by_category: dict[str, int] = {category: 0 for category in ALL_CATEGORIES}
    source_turn_ids: set[int] = set()
    lines: list[str] = []
    for example in all_examples:
        counts_by_category[example.category] = counts_by_category.get(example.category, 0) + 1
        if example.source_turn_id is not None:
            source_turn_ids.add(int(example.source_turn_id))
        lines.append(json.dumps(example.to_jsonl_record(), ensure_ascii=False))

    jsonl_text = ("\n".join(lines) + "\n") if lines else ""
    jsonl_bytes = jsonl_text.encode("utf-8")
    digest = hashlib.sha256(jsonl_bytes).hexdigest()

    datasets_dir = resolve_datasets_dir(state_dir, output_dir=output_dir)
    datasets_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = datasets_dir / f"{resolved_dataset_id}.jsonl"
    manifest_path = datasets_dir / f"{resolved_dataset_id}.manifest.json"
    created_at = _utc_now()

    atomic_write_bytes(dataset_path, jsonl_bytes)
    manifest_payload = {
        "version": DATASET_MANIFEST_VERSION,
        "dataset_id": resolved_dataset_id,
        "created_at": created_at,
        "project": state.project,
        "base_model_id": resolved_base_model_id,
        "dataset_file": dataset_path.name,
        "total_examples": len(all_examples),
        "counts_by_category": counts_by_category,
        "excluded_counts": dict(sorted(excluded.items())),
        "source_turn_ids": sorted(source_turn_ids),
        "standing_fact_keys": sorted(standing_facts.keys()),
        "sha256": digest,
    }
    atomic_write_json(manifest_path, manifest_payload)

    return DatasetExportResult(
        dataset_id=resolved_dataset_id,
        dataset_path=dataset_path,
        manifest_path=manifest_path,
        project=state.project,
        base_model_id=resolved_base_model_id,
        created_at=created_at,
        total_examples=len(all_examples),
        counts_by_category=counts_by_category,
        excluded_counts=dict(sorted(excluded.items())),
        source_turn_ids=tuple(sorted(source_turn_ids)),
        standing_fact_keys=tuple(sorted(standing_facts.keys())),
        sha256=digest,
    )
