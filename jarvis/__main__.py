import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

from . import agent_cli, bridge_cli, credentials_cli, exec_cli, guidance, project_cli
from .config import Config, JarvisError, ROLES
from .credentials import isolate_environment
from .handoff import Spec, export_spec, validate_export
from .hardware import QUANTS, run_hardware
from .hardware_probe import probe_hardware
from .opt_bench import render_markdown_report, run_opt_benchmark
from .resource_governor import ResourceGovernor
from .runtime import make_runtime
from .screen_capture import Capture, DesktopCapture, Rect
from .screen_review import ScreenResult
from .state import State
from .stop_hooks import recheck
from .suite import Jsonl, bench, cancellation, lifecycle, load_fixture, probe
from .tool_flow import Receipt, ToolFlow
from .tool_schema import TOOLS, ToolError
from .turns import Turns
from .vision_hardware import PROFILES, benchmark as vision_benchmark, serve as vision_serve
from .workspace import Workspace


def role_name(value):
    name = value.removeprefix("@")
    if name not in ROLES:
        raise argparse.ArgumentTypeError(f"Choose one of {', '.join(ROLES)}.")
    return name


def count(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Use a nonnegative integer.")
    return number


def positive_count(value):
    number = count(value)
    if number == 0:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return number


def window_handle(value):
    try:
        handle = int(value, 0)
        if handle > 0:
            return handle
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use a positive window handle from screenshot-targets.")


def parser():
    cli = argparse.ArgumentParser(prog="jarvis", description="Local Jarvis CLI and text inference baseline.")
    cli.add_argument("--config", type=Path, help="Configuration file (default: local override or jarvis.toml)")
    cli.add_argument("--backend", choices=("llama", "ollama"), help="Override the configured backend")
    commands = cli.add_subparsers(dest="command", required=True)
    workspace = commands.add_parser("workspace", help="Inspect, preview, and verify a selected local project")
    workspace.add_argument("folder", type=Path)
    workspace.add_argument("goal")
    workspace.add_argument("--max-fix-rounds", type=count, default=2,
                           help="Maximum repair proposals after a failed check (default: 2)")
    commands.add_parser("roles", help="List the four role presets")
    commands.add_parser("skills", help="List the Markdown skills Jarvis can load, and any it cannot use")
    commands.add_parser("sprint", help="Show objective completion count and context generation")
    task = commands.add_parser("task", help="Manage objective records").add_subparsers(dest="action", required=True)
    task.add_parser("list")
    start = task.add_parser("start", help="Open an objective")
    start.add_argument("goal")
    start.add_argument("--role", type=role_name, default="admin")
    start.add_argument("--from-task", type=int, help="Reuse explicit state from a completed objective")
    for action in ("show", "complete", "cancel"):
        task.add_parser(action).add_argument("id", type=int)
    plan = task.add_parser("plan", help="Turn plan mode on or off. Jarvis only reads until you approve a plan")
    plan.add_argument("id", type=int)
    plan.add_argument("mode", choices=("on", "off"))
    update = task.add_parser("update", help="Patch explicit state and mark a task active or waiting")
    update.add_argument("id", type=int)
    update.add_argument("--file", type=Path, help="UTF-8 JSON state patch")
    update.add_argument("--status", choices=("active", "waiting"))
    ask = commands.add_parser("ask", help="Stream a turn for an existing objective. Press Ctrl+C to cancel.")
    ask.add_argument("id", type=int)
    prompt = ask.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--text")
    prompt.add_argument("--file", type=Path, help="Read a UTF-8 user message from a file")
    prompt.add_argument("--tool", choices=[name for name, spec in TOOLS.items() if not spec.managed],
                        help="Execute one explicit, schema-validated tool operation")
    arguments = ask.add_mutually_exclusive_group()
    arguments.add_argument("--arguments", help="JSON arguments for --tool")
    arguments.add_argument("--arguments-file", type=Path, help="UTF-8 JSON arguments for --tool")
    ask.add_argument("--intent-id", help="Stable retry ID for an explicit tool write")
    ask.add_argument("--tool-mode", choices=("envelope", "native", "off"),
                     help="Proposal protocol for text requests (default: envelope)")
    ask.add_argument("--evidence-query", help="Answer from matching project document sections with tools disabled")
    online = ask.add_mutually_exclusive_group()
    online.add_argument("--online", dest="online", action="store_const", const=True, help="Force a public lookup")
    online.add_argument("--offline", dest="online", action="store_const", const=False, help="Disable web for this turn")
    ask.add_argument("--public-query", action="append", default=[], metavar="TERMS",
                     help="Supply standalone public terms instead of using the request text. Repeat up to twice.")
    ask.add_argument("--mode", choices=("fast", "thinking"), default="fast")
    screen = commands.add_parser("screenshot", help="Review an explicitly selected visible area locally")
    screen.add_argument("question", nargs="?", default="")
    screen.add_argument("--task", type=int, help="Associate the redacted event with a task")
    target = screen.add_mutually_exclusive_group()
    target.add_argument("--monitor", type=positive_count, help="Capture a one-based monitor")
    target.add_argument("--window", type=window_handle, help="Capture a window handle (default: foreground)")
    screen.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Native-resolution target-relative physical pixels")
    screen.add_argument("--ocr-only", action="store_true", help="Read labels from the picture without model inference")
    screen.add_argument("--audit", action="store_true", help="Save a local audit containing the capture and answer")
    commands.add_parser("screenshot-targets", help="List visible windows and monitor coordinates without capturing")
    commands.add_parser("screenshot-events", help="Show redacted screenshot provenance for the active project")
    serve = commands.add_parser("vision-serve", help="Start a verified, local Qwen text and vision server")
    serve.add_argument("--placement", choices=PROFILES[1:], default="unified-cpu")
    vision = commands.add_parser("vision-bench", help="Compare text-only, CPU projector, and GPU projector profiles")
    vision.add_argument("--out", type=Path, required=True)
    vision.add_argument("--desktop-load", required=True, help="Describe the applications active during the run")
    vision.add_argument("--capture-mode", choices=("window", "monitor", "fixture"), default="window",
                        help="Capture the synthetic fixture through MSS or feed it directly")
    vision.add_argument("--monitor", type=positive_count, default=1, help="Monitor to display the synthetic fixture")
    for command in (serve, vision):
        command.add_argument("--server", type=Path)
        command.add_argument("--model-dir", type=Path)
    search = commands.add_parser("search", help="Inspect public search results and page excerpts without inference")
    search.add_argument("query", help="Standalone public terms")
    search.add_argument("--also", metavar="TERMS", help="Optional second public query")
    commands.add_parser("tool-events", help="Show redacted tool telemetry for an objective").add_argument("id", type=int)
    commands.add_parser("probe", help="Check live text streaming, modes, cancellation and runtime details")
    hw_probe = commands.add_parser("hardware-probe", help="Probe host GPU VRAM, backends, RAM, and selected governor profile")
    hw_probe.add_argument("--server", type=Path, help="Optional llama-server path to query available device backends")
    opt_bench = commands.add_parser("opt-bench", help="Run Step 11A reproducible optimization benchmark suite")
    opt_bench.add_argument("--mode", choices=("auto", "live", "harness"), default="auto")
    opt_bench.add_argument("--repeats", type=positive_count, default=2)
    opt_bench.add_argument("--server", type=Path, help="Path to llama-server.exe")
    opt_bench.add_argument("--model-dir", type=Path, help="Folder holding GGUF and mmproj weights")
    opt_bench.add_argument("--json-out", type=Path, help="Write structured JSON benchmark report")
    opt_bench.add_argument("--md-out", type=Path, help="Write formatted Markdown benchmark report")
    commands.add_parser("demo", help="Stream a synthetic sprint and cancellation demo in an isolated database")
    spec = commands.add_parser("spec", help="Prepare a local Antigravity specification and manifest").add_subparsers(
        dest="action", required=True)
    spec.add_parser("export", help="Validate and export approved specification JSON").add_argument("source", type=Path)
    spec.add_parser("verify", help="Verify a prepared bundle and its approved inputs").add_argument("bundle", type=Path)
    spec.add_parser("schema", help="Print the specification input schema")
    agent_cli.register(commands)
    project_cli.register(commands)
    exec_cli.register(commands)
    credentials_cli.register(commands)
    bridge_cli.add_subparser(commands)
    for name, help_text in (
        ("bench", "Write fixture results against an already running server"),
        ("hardware", "Launch both pinned local llama.cpp CUDA profiles and write results"),
    ):
        benchmark = commands.add_parser(name, help=help_text)
        benchmark.add_argument("--out", type=Path, required=True, help="Append a run to a JSONL file")
        benchmark.add_argument("--repeats", type=positive_count, default=3)
        benchmark.add_argument("--warmups", type=count, default=1)
        if name == "hardware":
            benchmark.add_argument("--server", type=Path, help="Path to the pinned llama-server.exe")
            benchmark.add_argument("--model-dir", type=Path, help="External folder holding the pinned GGUFs")
            benchmark.add_argument("--quant", choices=QUANTS, action="append", help="Optional profile subset")
    return cli


def output(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def show_text(chunk):
    print(chunk, end="", flush=True)


def show_source_answer(chunk):
    # Source-derived output may contain terminal controls, including clipboard escape sequences.
    show_text(re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", chunk))


def confirm_untrusted(request):
    """Ask in the terminal before a turn that read outside content writes anything."""
    # Keep standard output for the receipt, and drop terminal controls that the content may contain.
    text = f"\n{request.summary}\n\n{request.details}\n\nType approve to continue: "
    print(re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", text), end="", file=sys.stderr, flush=True)
    try:
        return input().strip().lower() == "approve"
    except EOFError:
        return False


def task_command(args, config, state):
    match args.action:
        case "list":
            output(state.list_tasks())
        case "start":
            output(state.status(state.create(args.role, args.goal, args.from_task)))
        case "show":
            output(state.status(args.id))
        case "update":
            if args.file is None and args.status is None:
                raise JarvisError("Supply --file, --status or both.")
            patch = json.loads(args.file.read_text(encoding="utf-8-sig")) if args.file else {}
            state.update(args.id, patch, args.status)
            output(state.status(args.id))
        case "cancel":
            state.update(args.id, {}, "canceled")
            output(state.status(args.id))
        case "plan":
            state.set_plan_mode(args.id, args.mode == "on")
            output(state.status(args.id) | {"plan_mode": state.plan_mode(args.id)})
        case "complete":
            if state.status(args.id)["status"] == "active":
                recheck(config, state, args.id)
            output(state.complete(args.id))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "roles":
            output({f"@{name}": description for name, description in ROLES.items()})
            return 0
        local = Path("jarvis.local.toml")
        config = Config.load(args.config or (local if local.is_file() else Path("jarvis.toml")))
        isolate_environment(config)
        backend = args.backend or config.backend
        if args.command == "skills":
            output({"folder": str(guidance.skills_root(config)), "skills": [
                {"name": skill.name, "description": skill.description, "triggers": skill.triggers,
                 **({"problem": skill.problem} if skill.problem else {})} for skill in guidance.list_skills(config)]})
            return 0
        if args.command == "credentials":
            output(credentials_cli.run(args, config))
            return 0
        if args.command == "agent":
            return agent_cli.run_command(args, config, backend)
        if args.command == "workspace":
            state = State(config.state_dir / "jarvis.sqlite3", config.project)
            agent = Workspace(config, state, make_runtime(config, backend), args.folder, args.goal)
            print(f"Task {agent.task} | {agent.folder.root}", flush=True)
            preview = agent.propose(lambda step: print(step, file=sys.stderr))
            while True:
                show_source_answer(preview.display() + "\n")
                try:
                    approval = input("\nType apply to approve this preview: ")
                except (EOFError, KeyboardInterrupt):
                    show_source_answer(agent.reject().display() + "\n")
                    return 130
                if approval.strip() != "apply":
                    result = agent.reject()
                    show_source_answer(result.display() + "\n")
                    return int(not result.verified)
                result = agent.apply(lambda step: print(step, file=sys.stderr))
                show_source_answer(result.display() + "\n")
                if result.status == "canceled":
                    return 130
                if result.status != "check_failed" or agent.fix_round >= args.max_fix_rounds:
                    return int(result.status != "applied")
                try:
                    follow = input("\nChecks failed. Type fix to propose a repair (or Enter to stop): ")
                except (EOFError, KeyboardInterrupt):
                    return 1
                if follow.strip().lower() != "fix":
                    return 1
                preview = agent.propose_fix(lambda step: print(step, file=sys.stderr))
        if args.command == "spec":
            if args.action == "export":
                output({"state": "prepared", "bundle": str(export_spec(config, args.source))})
            elif args.action == "verify":
                output(validate_export(config, args.bundle).model_dump())
            else:
                output(Spec.model_json_schema())
            return 0
        if args.command == "bridge":
            return bridge_cli.run(args, config, backend)
        if args.command == "search":
            raw = json.dumps({"queries": [args.query] + ([args.also] if args.also is not None else [])})
            result = ToolFlow(config, None).lookup_web(raw)
            print(json.dumps(result.as_dict(), indent=2))
            return 1 if result.status == "unavailable" else 0
        if args.command == "vision-serve":
            vision_serve(config, args.server, args.model_dir, args.placement)
            return 0
        if args.command == "vision-bench":
            with Jsonl(args.out) as sink:
                passed = vision_benchmark(config, sink, args.server, args.model_dir, args.desktop_load,
                                          args.capture_mode, args.monitor)
            return 0 if passed else 1
        if args.command == "screenshot-targets":
            capture = DesktopCapture()
            output({"windows": [{"handle": hex(handle), "title": title} for handle, title in capture.choices()],
                    "monitors": [{"number": number, "bounds": bounds.box}
                                 for number, bounds in enumerate(capture.monitor_choices(), 1)]})
            return 0
        if args.command in {"screenshot", "screenshot-events"}:
            state = State(config.state_dir / "jarvis.sqlite3", config.project)
            if args.command == "screenshot-events":
                output(state.screen_events())
                return 0
            target = "monitor" if args.monitor else "window" if args.window else "foreground"
            selection = Capture(target, args.monitor or 1, args.window, Rect(*args.crop) if args.crop else None)
            result = Turns(config, state, make_runtime(config, backend)).review_screen(
                args.task, args.question, selection, audit=args.audit, ocr_only=args.ocr_only,
            )
            if result.canceled:
                return 130
            show_source_answer(result.text + "\n")
            if result.audit_path:
                print(f"Audit saved to {result.audit_path}")
            return 0 if result.source != "none" else 1
        if args.command in {"task", "sprint", "ask", "tool-events"} | project_cli.COMMANDS | exec_cli.COMMANDS:
            state = State(config.state_dir / "jarvis.sqlite3", config.project)
            if args.command in exec_cli.COMMANDS:
                return exec_cli.run(args, config, state, backend, output)
            if args.command in project_cli.COMMANDS:
                project_cli.run(args, config, state, backend, output, confirm=confirm_untrusted)
                return 0
            if args.command == "task":
                task_command(args, config, state)
                return 0
            if args.command == "sprint":
                output(state.status())
                return 0
            if args.command == "tool-events":
                output(state.tool_events(args.id))
                return 0
            if args.tool:
                if args.tool_mode is not None or args.evidence_query is not None or args.online is not None or args.public_query:
                    raise JarvisError("Tool mode, online controls and evidence options apply to text requests.")
                raw = (args.arguments_file.read_text(encoding="utf-8-sig") if args.arguments_file
                       else args.arguments if args.arguments is not None else "{}")
                receipt = ToolFlow(config, state).direct(args.id, args.tool, raw, args.intent_id,
                                                         confirm=confirm_untrusted)
                print(json.dumps(receipt.as_dict(), indent=2))
                return 0
            if any(value is not None for value in (args.arguments, args.arguments_file, args.intent_id)):
                raise JarvisError("Use --tool with tool arguments or an intent ID.")
            if args.evidence_query is not None and args.tool_mode not in {None, "off"}:
                raise JarvisError("Evidence queries run with tools disabled.")
            runtime = make_runtime(config, backend)
            text = args.file.read_text(encoding="utf-8-sig") if args.file else args.text
            try:
                result = Turns(config, state, runtime).ask(
                    args.id, text, args.mode, show_source_answer, tool_mode=args.tool_mode,
                    evidence_query=args.evidence_query, online=args.online, public_queries=args.public_query,
                    local_input=args.file is not None, confirm=confirm_untrusted,
                )
                if isinstance(result, Receipt):
                    print(json.dumps(result.as_dict(), indent=2), end="")
                    return 0
            finally:
                print()
            if result.canceled:
                print("Turn canceled. The objective is still open.", file=sys.stderr)
                return 130
            if isinstance(result, ScreenResult):
                return 0 if result.source != "none" else 1
            if not result.usable:
                raise JarvisError(f"No complete answer (finish reason: {result.finish_reason}).")
            return 0
        config.state_dir.mkdir(parents=True, exist_ok=True)
        fixture, fixture_hash = load_fixture(config)
        if args.command == "hardware-probe":
            hw = probe_hardware(server=args.server)
            gov = ResourceGovernor(hardware=hw)
            output(gov.status())
            return 0
        if args.command == "opt-bench":
            report = run_opt_benchmark(
                config,
                mode=args.mode,
                server=args.server,
                model_dir=args.model_dir,
                repeats=args.repeats,
            )
            if args.json_out:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            if args.md_out:
                args.md_out.parent.mkdir(parents=True, exist_ok=True)
                args.md_out.write_text(render_markdown_report(report), encoding="utf-8")
            output({
                "execution_mode": report["execution_mode"],
                "live_runtime_status": report["live_runtime_status"],
                "hardware_tier": report["host_hardware"]["hardware_tier"],
                "results_count": len(report["results"]),
                "governor_deferral_passed": report["governor_deferral_check"]["passed"],
                "json_out": str(args.json_out) if args.json_out else None,
                "md_out": str(args.md_out) if args.md_out else None,
            })
            return 0
        if args.command == "hardware":
            with Jsonl(args.out) as sink:
                passed = run_hardware(config, fixture, fixture_hash, sink, args.server, args.model_dir,
                                      args.repeats, args.warmups, tuple(dict.fromkeys(args.quant or QUANTS)))
            print(f"Results written to {args.out}")
            return 0 if passed else 1
        runtime = make_runtime(config, backend)
        if args.command == "probe":
            result = probe(config, runtime, fixture, backend)
            output(result)
            return 0 if result["status"] == "pass" else 1
        if args.command == "bench":
            with Jsonl(args.out) as sink:
                passed = bench(config, runtime, fixture, fixture_hash, backend, sink, args.repeats, args.warmups)
            print(f"Results written to {args.out}")
            return 0 if passed else 1
        if args.command == "demo":
            def emit(label, chunk):
                if chunk is None:
                    print(f"\n[{label}] ", end="", flush=True)
                else:
                    show_text(chunk)

            demo = lifecycle(config, runtime, fixture, emit)
            print("\n\n[cancellation and recovery] ", end="", flush=True)
            canceled = cancellation(config, runtime, fixture, backend, show_text)
            print("\n")
            output({"lifecycle": demo, "cancellation": canceled})
            return 0 if demo["status"] == canceled["status"] == "pass" else 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except ToolError as exc:
        print(f"Jarvis tool [{exc.code}]: {exc}", file=sys.stderr)
        return 130 if exc.code == "canceled" else 1
    except (JarvisError, OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        print(f"Jarvis: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
