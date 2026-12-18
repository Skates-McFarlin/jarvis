"""CLI commands that use the current project's knowledge, memory and outreach ledger."""

import json
from pathlib import Path

from .core import section_evidence
from .entities import Entities
from .knowledge import Knowledge
from .ledger import Ledger, OutreachDraft, outreach_key
from .memory import Memory, parse_when
from .outreach import Outreach
from .resource_governor import ResourceGovernor
from .runtime import make_runtime
from .sleep_cycle import SleepCycle, sleep_status
from .tool_flow import ToolFlow


COMMANDS = {"knowledge", "memory", "outreach", "sleep"}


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
    sleep.add_parser("status", help="Show sleep-cycle gate state, pending queue counts, and recent runs")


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
            result = SleepCycle(config, state, runtime, governor=governor).run(force=bool(args.force))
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
