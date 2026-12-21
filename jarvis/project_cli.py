"""CLI commands that use the current project's knowledge, memory and outreach ledger."""

import json
from pathlib import Path

from .config import JarvisError
from .core import section_evidence
from .entities import Entities
from .knowledge import Knowledge
from .ledger import Ledger, OutreachDraft, outreach_key
from .lora_dataset import export_behavior_dataset
from .lora_registry import LoraRegistry, VALID_ADAPTER_STATUSES
from .lora_train import resolve_training_base_model, train_lora
from .memory import Memory, parse_when
from .model_server import build_llama_lifecycle
from .outreach import Outreach
from .resource_governor import ResourceGovernor
from .runtime import make_runtime
from .skill_bank import SKILL_STATUSES, SkillBank
from .sleep_cycle import SleepCycle, sleep_status
from .tool_flow import ToolFlow


COMMANDS = {"knowledge", "memory", "outreach", "sleep", "compiled-skills", "lora"}


def register(commands):
    knowledge = commands.add_parser("knowledge", help="Sync or search the current project's local documents")
    knowledge = knowledge.add_subparsers(dest="action", required=True)
    knowledge.add_parser("sync", help="Reconcile the current project's selected folder")
    knowledge.add_parser("search").add_argument("query")

    memory = commands.add_parser("memory", help="Run sprint jobs or manage sourced project memory")
    memory = memory.add_subparsers(dest="action", required=True)
    memory.add_parser("run")
    memory.add_parser("jobs")
    listing = memory.add_parser("list")
    listing.add_argument("--history", action="store_true")
    listing.add_argument("--as-of", help="Facts as they stood on a date (YYYY-MM-DD) or at a time")
    why = memory.add_parser("why", help="Show the exact source of a saved fact")
    why.add_argument("key")
    why.add_argument("--as-of", help="The source of the fact as it stood on a date (YYYY-MM-DD) or at a time")
    for name in ("set", "forget"):
        edit = memory.add_parser(name)
        edit.add_argument("key")
        if name == "set":
            edit.add_argument("value")
        edit.add_argument("--source", required=True, help="Short provenance note")
        edit.add_argument("--since", help="When it became true (or stopped being true), if not now: YYYY-MM-DD")
        edit.add_argument("--entity", help="Who or what the fact is about, by name or entity ID, if not the first "
                                           "part of the key")
    memory.add_parser("entities", help="List the people, organizations and projects facts are about")
    memory.add_parser("merges", help="Check new names and list suggested merges")
    for name, text in (("merge", "Merge two entities as suggested"), ("keep-apart", "Dismiss a merge suggestion")):
        memory.add_parser(name, help=text).add_argument("id", type=int, help="Merge suggestion ID")

    outreach = commands.add_parser("outreach", help="Import historical contact data, dedupe and draft locally")
    outreach = outreach.add_subparsers(dest="action", required=True)
    outreach.add_parser("import").add_argument("file", type=Path, help="UTF-8 JSON ledger batch")
    outreach.add_parser("lookup").add_argument("email")
    draft = outreach.add_parser("draft")
    draft.add_argument("id", type=int, help="Active or waiting objective ID")
    draft.add_argument("email")
    draft.add_argument("--query", help="Search the project index for up to three evidence excerpts")
    draft.add_argument("--mode", choices=("fast", "thinking"), default="fast")
    draft.add_argument("--copy", action="store_true", help="Print only subject and body to stdout")
    draft.add_argument("--save-draft", action="store_true", help="Also save the generated email to Fastmail Drafts via MCP")
    draft.add_argument("--intent-id", help="Optional write idempotency ID when using --save-draft")

    sleep = commands.add_parser("sleep", help="Run or inspect the Tier A Sleep-Cycle consolidation worker")
    sleep = sleep.add_subparsers(dest="action", required=True)
    sleep_run = sleep.add_parser("run", help="Replay sleep_queue, check entity merges, and compact stale threads")
    sleep_run.add_argument("--force", action="store_true", help="Bypass AC power and idle time gates")
    sleep_run.add_argument(
        "--compile-skills", action="store_true", help="Also run overnight skill compilation during this pass"
    )
    sleep.add_parser("status", help="Show sleep-cycle gate state, pending queue counts, and recent runs")

    compiled = commands.add_parser("compiled-skills", help="List, inspect, approve, or disable compiled skills")
    compiled = compiled.add_subparsers(dest="action", required=True)
    compiled_list = compiled.add_parser("list", help="List compiled skills for the current project")
    compiled_list.add_argument("--status", choices=SKILL_STATUSES, help="Filter by compiled skill status")
    compiled.add_parser("inspect", help="Show full code, schemas, and assertions for a compiled skill").add_argument(
        "id", type=int, help="Compiled skill ID"
    )
    compiled.add_parser("approve", help="Promote a pending_approval compiled skill to active").add_argument(
        "id", type=int, help="Compiled skill ID"
    )
    compiled_disable = compiled.add_parser("disable", help="Disable a compiled skill")
    compiled_disable.add_argument("id", type=int, help="Compiled skill ID")
    compiled_disable.add_argument("--reason", help="Optional reason for disabling the skill")

    lora = commands.add_parser("lora", help="Manage local LoRA GGUF adapters and behavior-only offline training")
    lora = lora.add_subparsers(dest="action", required=True)
    lora_list = lora.add_parser("list", help="List registered LoRA adapters and active configuration")
    lora_list.add_argument("--base-model", help="Filter adapters by base model ID")
    lora_list.add_argument("--status", choices=sorted(VALID_ADAPTER_STATUSES), help="Filter by adapter status")
    lora_activate = lora.add_parser("activate", help="Activate a registered LoRA adapter")
    lora_activate.add_argument("adapter_id", help="Registered LoRA adapter ID")
    lora_activate.add_argument("--scale", type=float, help="Optional LoRA scale (> 0 and <= 2.0)")
    lora.add_parser("disable", help="Disable the currently active LoRA adapter")
    lora.add_parser("rollback", help="Restore the previously active LoRA adapter or disable LoRA")
    lora_export = lora.add_parser(
        "export-dataset",
        help="Export a sanitized, behavior-only JSONL fine-tuning dataset and manifest",
    )
    lora_export.add_argument("--base-model", help="Target base model ID (defaults to active model)")
    lora_export.add_argument("--dataset-id", help="Optional custom dataset identifier")
    lora_train = lora.add_parser(
        "train",
        help="Run hardware-gated offline Unsloth direct-GGUF LoRA training",
    )
    lora_train.add_argument(
        "--dry-run",
        action="store_true",
        help="Run hardware/power gates, export dataset, and verify training plan without launching training",
    )
    lora_train.add_argument("--base-model", help="Target base model ID (defaults to active model)")
    lora_train.add_argument("--dataset", type=Path, help="Optional pre-exported JSONL dataset path")
    lora_train.add_argument("--dataset-id", help="Optional custom dataset identifier when exporting")
    lora_train.add_argument("--adapter-id", help="Optional versioned LoRA adapter ID")
    lora_train.add_argument("--scale", type=float, help="Optional LoRA scale (> 0 and <= 2.0)")


def run(args, config, state, backend, output, *, confirm=None):
    """confirm asks the user to approve a draft written from outside content."""
    if args.command == "knowledge":
        knowledge = Knowledge(state)
        if args.action == "sync":
            result = knowledge.sync(config.knowledge_root)
            if result["status"] == "ready":
                # Preserve the existing CLI receipt for a clean scan.
                del result["status"], result["issues"]
            output(result)
        else:
            with state.transaction("BEGIN") as db:
                output(section_evidence(knowledge.search(db, args.query)))
        return
    if args.command == "memory":
        memory = Memory(state)
        if args.action == "run":
            output(memory.run())
        elif args.action in {"entities", "merges", "merge", "keep-apart"}:
            entities = Entities(state)
            if args.action == "entities":
                output(entities.list())
            elif args.action == "merges":
                entities.compare_new()
                output(entities.pending())
            else:
                output(entities.accept(args.id) if args.action == "merge" else entities.dismiss(args.id))
        elif args.action == "why":
            output(memory.explain(args.key, as_of=parse_when(args.as_of, end_of_day=True) if args.as_of else None))
        elif args.action in {"jobs", "list"}:
            with state.transaction("BEGIN") as db:
                if args.action == "jobs":
                    output(memory.jobs(db))
                else:
                    as_of = parse_when(args.as_of, end_of_day=True) if args.as_of else None
                    output(memory.resolve(db, history=args.history, as_of=as_of))
        else:
            entity = int(args.entity) if args.entity and args.entity.isdigit() else args.entity
            result = memory.edit(args.key, getattr(args, "value", None), args.source, valid_from=args.since,
                                 entity=entity)
            # A new name may be someone Jarvis already knows: `memory merges` lists what to decide.
            result["merge_suggestions"] = len(Entities(state).compare_new())
            output(result)
        return
    if args.command == "sleep":
        if args.action == "status":
            output(sleep_status(config, state))
        else:
            runtime = make_runtime(config, backend)
            governor = ResourceGovernor()
            compile_override = True if getattr(args, "compile_skills", False) else None
            result = SleepCycle(config, state, runtime, governor=governor).run(
                force=bool(args.force),
                compile_skills=compile_override,
            )
            output(result)
        return
    if args.command == "compiled-skills":
        bank = SkillBank(state)
        if args.action == "list":
            rows = bank.list(status=args.status)
            output([
                {
                    "id": row["id"],
                    "name": row["name"],
                    "version": row["version"],
                    "intent_pattern": row["intent_pattern"],
                    "status": row["status"],
                    "pass_count": row["pass_count"],
                    "fail_count": row["fail_count"],
                    "has_fuzzy_step": row["fuzzy_prompt_template"] is not None,
                    "source_trace_ids": row["source_trace_ids"],
                    "last_error": row["last_error"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
                for row in rows
            ])
        elif args.action == "inspect":
            skill = bank.get(args.id)
            if skill is None:
                raise JarvisError(f"Compiled skill {args.id} was not found in project {state.project}.")
            output(skill)
        elif args.action == "approve":
            output(bank.approve(args.id))
        else:
            output(bank.disable(args.id, reason=args.reason))
        return
    if args.command == "lora":
        lora_cfg = config.lora if isinstance(config.lora, dict) else {}
        default_scale = float(lora_cfg.get("default_scale", 1.0))
        registry = LoraRegistry(config.state_dir, default_scale=default_scale)
        if args.action == "list":
            adapters = registry.list_adapters(base_model_id=args.base_model, status=args.status)
            output({
                "enabled": bool(lora_cfg.get("enabled", False)),
                "config_active_adapter": str(lora_cfg.get("active_adapter", "") or ""),
                "default_scale": default_scale,
                "lora_dir": str(registry.lora_dir),
                "active_adapter_id": registry.active_adapter_id,
                "adapters": [adapter.to_dict() for adapter in adapters],
            })
        elif args.action == "activate":
            adapter = registry.activate(args.adapter_id, scale=args.scale)
            output({
                "status": "activated",
                "enabled": bool(lora_cfg.get("enabled", False)),
                "adapter": adapter.to_dict(),
            })
        elif args.action == "disable":
            output(registry.disable())
        elif args.action == "rollback":
            output(registry.rollback())
        elif args.action == "export-dataset":
            if state is None:
                raise JarvisError("Project state is required to export a LoRA behavior dataset.")
            base_id, _, _ = resolve_training_base_model(config, state, base_model_id=args.base_model)
            exported = export_behavior_dataset(
                state,
                config.state_dir,
                base_model_id=base_id,
                dataset_id=args.dataset_id,
            )
            output(exported.to_dict())
        else:
            if state is None:
                raise JarvisError("Project state is required to run LoRA training.")
            governor = ResourceGovernor()
            lifecycle = build_llama_lifecycle(config)
            result = train_lora(
                config,
                state,
                dry_run=bool(args.dry_run),
                base_model_id=args.base_model,
                dataset_path=args.dataset,
                dataset_id=args.dataset_id,
                adapter_id=args.adapter_id,
                scale=args.scale,
                governor=governor,
                lifecycle=lifecycle,
            )
            output(result)
        return
    if args.action == "draft":
        runtime = make_runtime(config, backend)
        # A new version for the same person in the same objective is allowed.
        key = outreach_key(args.id, "draft", args.email.strip().lower())
        result = Outreach(config, state).draft(runtime, args.id, args.email, args.query, args.mode, own=frozenset({key}))
        if args.save_draft:
            payload = json.dumps({
                "to": [result["to"]],
                "subject": result["subject"],
                "body": result["body"],
                "format": "text",
            })
            receipt = ToolFlow(config, state).direct(
                args.id, "email_draft_create", payload, args.intent_id, confirm=confirm,
                taint=() if args.query is None else ("document",),
                outreach=OutreachDraft(key, "outreach draft", frozenset({key})))
            result["fastmail_draft"] = receipt.as_dict()
        if args.copy:
            print(f"Subject: {result['subject']}\n\n{result['body']}")
        else:
            output(result)
        return
    ledger = Ledger(state)
    if args.action == "import":
        result = ledger.import_json(args.file.read_text(encoding="utf-8-sig"))
        result["merge_suggestions"] = len(Entities(state).compare_new())
        output(result)
    else:
        with state.transaction("BEGIN") as db:
            output(ledger.lookup(db, args.email))
