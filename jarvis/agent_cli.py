"""Interactive repo-scoped CLI / REPL for Jarvis's unified CodingAgent."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from .agent_steps import checks_verdict
from .agent_loop import CodingAgent, PermissionMode
from .agent_session import list_agent_sessions
from .agent_vision import BrowserTabInspector, inspect_screen_for_agent
from .bridge_api import bridge_port
from .chrome_dev_bridge import ChromeDevClient
from .config import Config, JarvisError
from .runtime import make_runtime
from .state import State
from .taint import ConfirmRequest
from .tool_schema import ToolError

_ANSI_RESET = "\x1b[0m"
_ANSI_GREEN = "\x1b[32m"
_ANSI_RED = "\x1b[31m"
_ANSI_CYAN = "\x1b[36m"
_ANSI_BOLD = "\x1b[1m"


def _colorize_diff(text: str, *, color: bool | None = None) -> str:
    """Colorize unified diff lines with ANSI escape sequences when writing to a TTY."""
    if not text:
        return text
    use_color = (sys.stdout.isatty() if color is None else bool(color)) and not os.environ.get("NO_COLOR")
    if not use_color:
        return text
    out: list[str] = []
    for line in text.splitlines():
        if line.startswith(("+++ ", "--- ", "diff --git ")):
            out.append(f"{_ANSI_BOLD}{line}{_ANSI_RESET}")
        elif line.startswith("@@"):
            out.append(f"{_ANSI_CYAN}{line}{_ANSI_RESET}")
        elif line.startswith("+"):
            out.append(f"{_ANSI_GREEN}{line}{_ANSI_RESET}")
        elif line.startswith("-"):
            out.append(f"{_ANSI_RED}{line}{_ANSI_RESET}")
        else:
            out.append(line)
    return "\n".join(out)


def register(commands) -> None:
    agent = commands.add_parser(
        "agent",
        help="Run the unified coding agent in a workspace (single-shot or interactive REPL)",
    )
    agent.add_argument("folder", nargs="?", type=Path, default=Path("."), help="Workspace folder (default: current directory)")
    agent.add_argument("goal", nargs="?", default="", help="Optional one-shot goal; omit to open an interactive session")
    agent.add_argument(
        "--permission",
        choices=("plan", "ask", "auto_edit"),
        default="ask",
        help="Permission mode: plan (read-only), ask (confirm edits/commands), auto_edit (auto-apply workspace edits)",
    )
    agent.add_argument("--mode", choices=("fast", "thinking"), default="fast", help="Inference mode (fast or thinking)")
    agent.add_argument("--max-steps", type=int, default=24, help="Maximum tool steps per turn (default: 24)")
    agent.add_argument(
        "--resume",
        nargs="?",
        const="last",
        default=None,
        metavar="SESSION_ID",
        help="Resume a previous saved session ('last' or explicit session id)",
    )
    agent.add_argument("--no-save", action="store_true", help="Do not persist session transcripts to disk")
    agent.add_argument("--no-web", action="store_true", help="Disable public web search tool")
    agent.add_argument("--no-verify", action="store_true", help="Skip automatic stop-hook checks after edits")
    agent.add_argument("--no-chrome", action="store_true", help="Disable live Chrome Dev Bridge tab inspection tools")
    agent.add_argument("--no-vision", action="store_true", help="Disable Windows screen/vision inspection tool")


def _cli_confirm(req: ConfirmRequest) -> bool | str:
    if not sys.stdin.isatty():
        return False
    print(f"\n[Approval required] {req.summary}", file=sys.stderr)
    preview_text = (req.content or req.details or "").strip()
    if preview_text:
        lines = preview_text.splitlines()
        shown = "\n".join(lines[:40])
        print(_colorize_diff(shown, color=sys.stderr.isatty()), file=sys.stderr)
        if len(lines) > 40:
            print(f"... ({len(lines) - 40} more lines)", file=sys.stderr)
    try:
        answer = input("Approve? [y]es / [a]lways (session) / [N]o: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        return False
    if answer in {"a", "always"}:
        return "always"
    return answer in {"y", "yes"}


def _print_event(event: dict[str, Any]) -> None:
    kind = event.get("type")
    if kind == "tool_start":
        print(f"  -> {event['tool']}", file=sys.stderr, flush=True)
    elif kind == "checks":
        verdict = checks_verdict(event)
        print(f"  [checks {verdict}]", file=sys.stderr, flush=True)
    elif kind == "steered":
        print("  [steered mid-turn]", file=sys.stderr, flush=True)


def _run_turn_cancellable(agent: CodingAgent, goal: str) -> tuple[bool, Any]:
    """Run one agent turn while catching Ctrl+C cleanly to cancel only the active turn."""
    try:
        result = agent.run(goal, on_text=lambda chunk: print(chunk, end="", flush=True))
        if result.text and not result.text.endswith("\n"):
            print()
        return False, result
    except KeyboardInterrupt:
        agent.cancel.set()
        print("\nTurn canceled.", file=sys.stderr)
        agent.cancel.clear()
        return True, None


def run_command(args, config: Config, backend: str) -> int:
    root = args.folder.resolve()
    if not root.is_dir():
        raise JarvisError(f"Workspace folder does not exist: {root}")
    state = State(config.state_dir / "jarvis.sqlite3", config.project)
    runtime = make_runtime(config, backend)
    perm: PermissionMode = args.permission

    browser_inspector = None
    if not getattr(args, "no_chrome", False):
        client = ChromeDevClient.from_state_dir(config.state_dir, port=bridge_port(config))
        if client is not None:
            browser_inspector = BrowserTabInspector(client, config, runtime)

    inspect_cb = None
    if not getattr(args, "no_vision", False):
        inspect_cb = lambda q: inspect_screen_for_agent(config, state, runtime, q)

    agent = CodingAgent(
        config,
        state,
        runtime,
        root,
        permission_mode=perm,
        confirm=_cli_confirm,
        inspect_screen=inspect_cb,
        browser_inspector=browser_inspector,
        enable_web=not args.no_web,
        verify_stop_hooks=not args.no_verify,
        max_steps=max(1, int(args.max_steps)),
        mode=args.mode,
        on_event=_print_event,
        auto_save_session=not getattr(args, "no_save", False),
    )
    try:
        resume_target = getattr(args, "resume", None)
        if resume_target:
            resumed = agent.resume_session(resume_target)
            msg_count = len(resumed.get("messages") or [])
            print(f"Resumed session {agent.session_id} ({msg_count} messages).", file=sys.stderr)

        if args.goal and args.goal.strip():
            canceled, result = _run_turn_cancellable(agent, args.goal.strip())
            if canceled or result is None:
                return 130
            return 0 if result.verified else 1

        print(f"Jarvis agent · {root} · mode={agent.permission_mode} · session={agent.session_id}")
        print(
            "Commands: /plan, /ask, /auto, /diff, /undo, /compact, /sessions, /resume, /rules, /mcp, /chrome, /reset, /exit"
        )
        while True:
            try:
                line = input(f"\n[{agent.permission_mode}]> ").strip()
            except EOFError:
                print()
                return 0
            except KeyboardInterrupt:
                print("\nUse /exit or Ctrl+D to quit.")
                continue
            if not line:
                continue
            if line in {"/exit", "/quit"}:
                return 0
            if line == "/plan":
                agent.set_permission_mode("plan")
                print("Switched to plan mode (read-only).")
                continue
            if line == "/ask":
                agent.set_permission_mode("ask")
                print("Switched to ask mode (confirm edits and commands).")
                continue
            if line == "/auto":
                agent.set_permission_mode("auto_edit")
                print("Switched to auto_edit mode (checkpointed edits auto-apply).")
                continue
            if line == "/diff":
                diff_out = agent.workspace.session_diff()
                print(_colorize_diff(diff_out) if diff_out else "No edits made in this session.")
                continue
            if line == "/undo":
                try:
                    reverted = agent.workspace.undo_last_checkpoint()
                    print(f"Reverted {reverted['path']} ({reverted['status']}).")
                except ToolError as exc:
                    print(f"Undo failed: {exc}")
                continue
            if line == "/compact":
                count = agent.compact()
                print(f"Compacted {count} earlier tool outputs.")
                continue
            if line == "/sessions":
                rows = list_agent_sessions(config.state_dir, workspace_root=root, limit=15)
                if not rows:
                    print("No saved sessions for this workspace.")
                else:
                    for item in rows:
                        mark = "*" if item.get("session_id") == agent.session_id else " "
                        print(
                            f"  {mark} {item['session_id']}  msgs={item.get('message_count', 0)}"
                            f"  edits={len(item.get('modified_files') or [])}"
                            f"  mode={item.get('permission_mode', 'ask')}"
                        )
                continue
            if line == "/resume" or line.startswith("/resume "):
                target = line.partition(" ")[2].strip() or "last"
                try:
                    resumed = agent.resume_session(target)
                    print(f"Resumed session {agent.session_id} ({len(resumed.get('messages') or [])} messages).")
                except (JarvisError, ToolError) as exc:
                    print(f"Resume failed: {exc}")
                continue
            if line == "/rules" or line.startswith("/rules "):
                sub = line.partition(" ")[2].strip().lower()
                if sub == "clear":
                    agent.always_allow.clear()
                    print("Cleared all session auto-approval rules.")
                elif not agent.always_allow:
                    print("No session auto-approval rules active.")
                else:
                    print("Active session auto-approval rules (use `/rules clear` to reset):")
                    for rule in sorted(agent.always_allow):
                        print(f"  - {rule}")
                continue
            if line == "/mcp":
                if agent.mcp is None:
                    print("No MCP servers configured.")
                else:
                    agent._refresh_mcp_tools()
                    print(f"Servers: {', '.join(agent.mcp.server_names()) or 'none'}")
                    for fn_name, (srv, tool) in sorted(agent._mcp_dispatch.items()):
                        print(f"  {fn_name} -> {srv}.{tool}")
                continue
            if line == "/chrome":
                if agent.browser_inspector is None:
                    print("Chrome Dev Bridge not paired. Run `jarvis bridge pair` and start Jarvis Desktop or `jarvis bridge serve`.")
                else:
                    try:
                        st = agent.browser_inspector.status()
                        print(f"Chrome Dev Bridge: connected={st.get('connected')} (last_seen={st.get('last_seen_age_s')}s)")
                        if st.get("connected"):
                            tabs = agent.browser_inspector.list_tabs().get("tabs") or []
                            for t in tabs[:15]:
                                star = "*" if t.get("active") else " "
                                print(f"  {star} [{t.get('id')}] {t.get('title')} — {t.get('url')}")
                    except ToolError as exc:
                        print(f"Chrome Dev Bridge error: {exc}")
                continue
            if line == "/reset":
                agent.reset()
                print(f"Conversation reset (new session={agent.session_id}).")
                continue
            try:
                _run_turn_cancellable(agent, line)
            except (ToolError, JarvisError) as exc:
                print(f"\nError: {exc}", file=sys.stderr)
    finally:
        agent.close()
