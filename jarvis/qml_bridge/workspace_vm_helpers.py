"""Pure-Python view-model formatters and snapshot builders for WorkspaceVM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..diagnostics import request_dump_summary
from .app_state_models import format_relative_time

EXPLAIN_CHARS = 4000
KIND_NAMES = {
    "user": "you",
    "project": "project",
    "organization": "organization",
    "contact": "contact",
    "other": "new name",
}
_CHECKS = {
    "turn": {"changed": "That message was edited after Jarvis read it.", "missing": "That chat turn no longer exists."},
    "file": {"changed": "The file has changed since then.", "missing": "The file is no longer there."},
    "edit": {"changed": "That objective's staged facts have changed since.", "missing": "That objective was deleted."},
}


def merge_view(row: dict[str, Any]) -> dict[str, Any]:
    """A merge suggestion for the Memory panel: which name may be which entity, and how alike they are."""
    same = row["alias"] == row["similar_to"]
    return {
        "mergeId": int(row["id"]),
        "entityName": row["entity_name"],
        "entityKind": KIND_NAMES.get(row["entity_kind"], row["entity_kind"]),
        "intoName": row["into_name"],
        "intoKind": KIND_NAMES.get(row["into_kind"], row["into_kind"]),
        "reason": (
            f"Both are called “{row['alias']}”"
            if same
            else f"“{row['alias']}” is like “{row['similar_to']}” ({round(row['similarity'] * 100)}% similar)"
        ),
    }


def explanation_view(result: dict[str, Any]) -> dict[str, Any]:
    """Plain text for the Memory panel from Memory.explain(), with the chat or file the newest source opens."""
    lines, task_id, path = [], -1, ""
    for source in result["sources"]:
        kind, when = source["kind"], str(source["captured_at"])[:16]
        if kind == "turn":
            lines.append(f"From {source['label']}, {when}.")
            if source.get("quote"):
                lines.append(f"Quote: “{source['quote']}”")
            if source.get("text"):
                text = source["text"]
                lines.append("You said: “" + (text if len(text) <= EXPLAIN_CHARS else text[:EXPLAIN_CHARS] + "…") + "”")
            task_id = source["task_id"] if source.get("task_id") is not None else task_id
        elif kind == "file":
            lines.append(f"From the file {source['path']}, read {when}.")
            path = source["path"] if source["check"] != "missing" else path
        elif kind == "email":
            lines.append(f"From the Fastmail message {source['message_id']}, read {when}.")
        elif source.get("task_id") is not None:
            lines.append(f"You staged it on objective {source['task_id']}, {when}.")
        else:
            lines.append(f"You saved it yourself ({source['note']}), {when}.")
        note = _CHECKS.get(kind, {}).get(source["check"])
        if note:
            lines.append(note)
    if result["status"] == "conflict":
        lines.insert(0, "These sources disagree:")
    return {"text": "\n".join(lines), "taskId": task_id, "path": path}


def build_knowledge_tree(
    folder_groups: list[Any],
    collapsed_folders: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    folders: list[dict[str, Any]] = []
    tree_rows: list[dict[str, Any]] = []
    for group in folder_groups:
        expanded = group.name not in collapsed_folders
        doc_dicts = [
            {
                "kind": "doc",
                "folder": group.name,
                "docPath": d.path,
                "displayPath": d.display_path,
                "sectionCount": d.section_count,
                "flag": d.flag,
                "flagDetail": d.flag_detail or (f"sha256:{d.sha256_short}" if d.sha256_short else ""),
            }
            for d in group.docs
        ]
        folders.append(
            {
                "name": group.name,
                "isRoot": group.is_root,
                "docCount": len(group.docs),
                "issueCount": group.issue_count,
                "expanded": expanded,
                "docs": doc_dicts,
            }
        )
        tree_rows.append(
            {
                "kind": "folder",
                "name": group.name,
                "isRoot": group.is_root,
                "docCount": len(group.docs),
                "issueCount": group.issue_count,
                "expanded": expanded,
            }
        )
        if expanded:
            tree_rows.extend(doc_dicts)
    return folders, tree_rows


def summarize_knowledge_roots(snap: Any) -> tuple[list[dict[str, Any]], str, str, str]:
    roots = [
        {
            "path": str(r.get("path") or ""),
            "label": str(r.get("label") or Path(str(r.get("path") or "")).name or ""),
            "indexed": bool(r.get("indexed", False)),
        }
        for r in snap.roots
        if r.get("path")
    ]
    if len(roots) > 1:
        names = [r["label"] for r in roots]
        folder_name = f"{len(names)} folders"
        folder_full = "\n".join(r["path"] for r in roots)
    elif len(roots) == 1:
        folder_name = roots[0]["label"]
        folder_full = roots[0]["path"]
    else:
        raw_root = snap.selected_root or snap.indexed_root
        if raw_root:
            p = Path(raw_root)
            folder_name = p.name or str(p)
            folder_full = str(p)
        else:
            folder_name = "Not indexed"
            folder_full = ""
    sync_label = f"Synced {format_relative_time(snap.last_success)}" if snap.last_success else "Not synced yet"
    return roots, folder_name, folder_full, sync_label


def build_diagnostics_rows(context: Any) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if context is None:
        return rows
    cfg = context.config
    registry = getattr(context, "model_registry", None)
    rows.append({"label": "Backend", "value": str(getattr(cfg, "backend", "llama"))})
    if registry is not None:
        try:
            active = registry.active_profile
            caps = active.effective_capabilities()
            rows.append({"label": "Active Model", "value": str(active.name)})
            rows.append({"label": "Architecture", "value": "MoE" if active.is_moe else "Dense"})
            running = getattr(getattr(context, "model_switcher", None), "running_profile", None)
            tuning = (running if running is not None and running.id == active.id else active).tuning
            context_value = f"{int(tuning.context_length)} tok"
            if tuning.context_length < active.tuning.context_length:
                context_value += f" (lowered from {int(active.tuning.context_length)})"
            rows.append({"label": "Context Window", "value": context_value})
            kv_k, kv_v = tuning.kv_cache_k, tuning.kv_cache_v
            rows.append({"label": "KV Cache", "value": kv_k if kv_k == kv_v else f"{kv_k}/{kv_v}"})
            if active.quant:
                rows.append({"label": "Quantization", "value": active.quant})
            cap_tags: list[str] = []
            if caps.vision:
                cap_tags.append("Vision")
            if caps.thinking_mode:
                cap_tags.append("Thinking")
            if caps.tool_calling:
                cap_tags.append("Tools")
            rows.append({"label": "Capabilities", "value": ", ".join(cap_tags) or "Text"})
        except Exception:
            model_val = str(getattr(cfg, "model", "") or "")
            if model_val:
                rows.append({"label": "Model", "value": model_val})
    else:
        model_val = str(getattr(cfg, "model", "") or "")
        if model_val:
            rows.append({"label": "Model", "value": model_val})
    rows.append({"label": "Project", "value": str(getattr(cfg, "project", "default"))})
    gov = context.governor
    if gov is not None:
        profile = getattr(gov, "active_profile", None)
        if profile is not None and registry is None:
            rows.append({"label": "Profile", "value": str(getattr(profile, "label", profile.id))})
            quant_val = str(getattr(profile, "quant", "") or "")
            if quant_val:
                rows.append({"label": "Quantization", "value": quant_val})
            rows.append({"label": "Context Window", "value": f"{getattr(profile, 'context_size', 4096)} tok"})
        hw = getattr(gov, "hardware", None)
        if hw is not None:
            gpu_name = str(getattr(hw, "gpu_name", "") or "CPU only")
            rows.append({"label": "Hardware", "value": gpu_name})
            total_vram = int(getattr(hw, "total_vram_mib", 0) or 0)
            free_vram = int(getattr(hw, "free_vram_mib", 0) or 0)
            if total_vram > 0:
                rows.append(
                    {
                        "label": "VRAM",
                        "value": f"{(total_vram - free_vram) / 1024:.1f} / {total_vram / 1024:.1f} GB",
                    }
                )
            ram_avail = int(getattr(hw, "ram_available_mib", 0) or 0)
            ram_total = int(getattr(hw, "ram_total_mib", 0) or 0)
            if ram_total > 0:
                rows.append(
                    {
                        "label": "System RAM",
                        "value": f"{ram_avail / 1024:.1f} GB free / {ram_total / 1024:.1f} GB",
                    }
                )
    dumps = request_dump_summary(cfg)
    rows.append(
        {
            "label": "Request dumps",
            "value": (
                f"On, {dumps['files']} of {dumps['keep']} kept in {dumps['folder']}"
                if dumps["dump_requests"]
                else f"Off. Folder: {dumps['folder']}"
            ),
        }
    )
    return rows


def build_interrupted_run_rows(
    interrupted_runs: list[Any],
    tasks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    titles = {task["taskId"]: task["goal"] for task in tasks}
    kinds = {
        "turn": "Reply",
        "screen_review": "Screen review",
        "workspace": "Code edit",
        "knowledge_sync": "Knowledge sync",
        "tool": "Tool action",
        "mail_triage": "Mail triage",
    }
    rows: list[dict[str, Any]] = []
    for run in interrupted_runs:
        folder = str((run.checkpoint or {}).get("folder") or "")
        resumable = bool(run.can_resume and (run.durable or run.kind == "knowledge_sync" and folder))
        if resumable:
            detail = "Continues after the last finished step." if run.durable else "Safe to run again."
        elif run.side_effect_committed:
            detail = "It may have changed something before Jarvis closed. Check before you repeat it."
        else:
            detail = "It did not finish. Ask again to get an answer."
        subject = titles.get(run.task_id) or ("" if folder == "None" else Path(folder).name)
        kind = kinds.get(run.kind, run.kind)
        if subject == kind:
            subject = ""
        rows.append(
            {
                "runId": run.run_id,
                "taskId": -1 if run.task_id is None else int(run.task_id),
                "title": f"{kind}: {subject}" if subject else kind,
                "detail": detail,
                "canResume": resumable,
            }
        )
    return rows


def build_task_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "taskId": int(r["id"]),
            "goal": str(r.get("goal") or f"Task #{r['id']}"),
            "role": str(r.get("role") or "admin"),
            "status": str(r.get("status") or "active"),
        }
        for r in reversed(rows[-40:])
    ]


def build_memory_suggestion_rows(pending_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "suggestionId": int(row["id"]),
            "memKey": row["key"],
            "memValue": row["value"],
            "quote": row["quote"],
            "replacesKey": row["replaces_key"] or "",
            "replacesValue": row["replaces_value"] or "",
            "conflictsText": "; ".join(f"{item['key']}: {item['value']}" for item in row["conflicts"]),
            "provenance": f"{row['source']}, {row['captured_at'][:16]}",
        }
        for row in pending_rows
    ]

