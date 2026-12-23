"""Comprehensive tests for Phase 2 unified coding harness upgrades.

Covers:
1. Streamable HTTP MCP transport (JSON + SSE, session lifecycle, config validation) and direct native MCP tool projection.
2. AST/structural symbol outlines, ripgrep/fast_search safety, and git_log.
3. Approval-gated shell command classification, execution, and secret redaction.
4. Incremental workspace file tools (edit_file, write_file, delete_file) with reversible undo checkpoints.
5. Unified CodingAgent loop: permission modes (plan/ask/auto_edit), parallel read-only batching,
   continuous stop-hook repair without history wipe, direct MCP + workspace composition, compaction, and CLI.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from jarvis.__main__ import parser as cli_parser
from jarvis.agent_loop import CodingAgent
from jarvis.agent_shell import classify_command, run_shell_command
from jarvis.config import Config, EXPANDED_HARNESS, JarvisError
from jarvis.mcp_client import McpManager, projected_mcp_tool_name
from jarvis.mcp_config import parse_server_config
from jarvis.runtime import Llama, Result
from jarvis.state import State
from jarvis.tool_flow import ToolFlow
from jarvis.tool_schema import ToolError
from jarvis.workspace_files import Folder
from jarvis.workspace_git import GitView
from jarvis.workspace_symbols import extract_symbols
from jarvis.workspace_tools import WorkspaceToolExecutor
from tests.baseline import ROOT


class _MockHttpMcpServer:
    """Minimal Streamable HTTP MCP server supporting JSON and SSE responses plus session IDs."""

    def __init__(self, *, use_sse: bool = False) -> None:
        self.use_sse = use_sse
        self.calls: list[tuple[str, dict]] = []
        self.deleted_sessions: list[str] = []
        self.session_id = "sess-phase2-001"
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_DELETE(self):  # noqa: N802
                sid = self.headers.get("Mcp-Session-Id")
                if sid:
                    owner.deleted_sessions.append(sid)
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                frame = json.loads(self.rfile.read(length).decode("utf-8"))
                method = frame.get("method")
                req_id = frame.get("id")
                if method == "notifications/initialized":
                    self.send_response(HTTPStatus.ACCEPTED)
                    self.end_headers()
                    return
                if method == "initialize":
                    result = {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {"tools": {}, "resources": {}},
                        "serverInfo": {"name": "mock-http-mcp", "version": "1.0"},
                    }
                elif method == "tools/list":
                    result = {
                        "tools": [
                            {
                                "name": "lookup_doc",
                                "description": "Look up API docs by topic.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"topic": {"type": "string"}},
                                    "required": ["topic"],
                                },
                            },
                            {
                                "name": "create_ticket",
                                "description": "Create an issue ticket.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"title": {"type": "string"}},
                                    "required": ["title"],
                                },
                            },
                        ]
                    }
                elif method == "tools/call":
                    params = frame.get("params") or {}
                    tool_name = params.get("name", "")
                    args = params.get("arguments") or {}
                    owner.calls.append((tool_name, args))
                    result = {
                        "content": [{"type": "text", "text": f"ok:{tool_name}:{json.dumps(args, sort_keys=True)}"}]
                    }
                else:
                    result = {}

                resp_frame = {"jsonrpc": "2.0", "id": req_id, "result": result}
                if owner.use_sse:
                    body = (
                        'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"p":1}}\n\n'
                        f"data: {json.dumps(resp_frame)}\n\n"
                    ).encode("utf-8")
                    ctype = "text/event-stream"
                else:
                    body = json.dumps(resp_frame).encode("utf-8")
                    ctype = "application/json"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Mcp-Session-Id", owner.session_id)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/mcp"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


class _FakeLlama(Llama):
    def __init__(self, endpoint, replies):
        super().__init__(endpoint, 30.0, 24576)
        self._replies = iter(replies)
        self.seen_requests: list[dict] = []

    def generate(self, messages, mode_name, mode, on_text=None, cancel_after_first=False, **kwargs):
        self.seen_requests.append({
            "messages": [dict(m) for m in messages],
            "tools": list(kwargs.get("tools") or ()),
            "parallel_tool_calls": kwargs.get("parallel_tool_calls"),
        })
        reply = next(self._replies)
        if on_text is not None and reply.text:
            on_text(reply.text)
        return reply


class Phase2McpHttpAndProjectionTests(unittest.TestCase):
    def test_http_mcp_config_validation(self):
        cfg = parse_server_config(
            "docs",
            {"url": "http://127.0.0.1:8787/mcp", "read_only_tools": ["lookup_doc"], "headers": {"X-App": "jarvis"}},
            ROOT,
            5.0,
        )
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.transport, "http")
        self.assertEqual(cfg.url, "http://127.0.0.1:8787/mcp")
        self.assertEqual(cfg.headers, (("X-App", "jarvis"),))

        # Non-loopback http:// must be rejected (requires https://).
        with self.assertRaises(JarvisError):
            parse_server_config("remote", {"url": "http://example.com/mcp", "read_only_tools": ["a"]}, ROOT, 5.0)
        # Embedded credentials must be rejected.
        with self.assertRaises(JarvisError):
            parse_server_config("remote", {"url": "https://user:pass@example.com/mcp"}, ROOT, 5.0)
        # Browser server cannot use http transport.
        with self.assertRaises(JarvisError):
            parse_server_config("browser", {"url": "http://127.0.0.1:9999/mcp", "kind": "browser"}, ROOT, 5.0)

    def test_streamable_http_json_and_sse_and_direct_projection(self):
        for use_sse in (False, True):
            with self.subTest(use_sse=use_sse), _MockHttpMcpServer(use_sse=use_sse) as srv:
                mgr = McpManager.from_tools(
                    {
                        "mcp_servers": {
                            "docs": {
                                "url": srv.url,
                                "read_only_tools": ["lookup_doc"],
                                "tools": ["create_ticket"],
                                "timeout_seconds": 5.0,
                            }
                        }
                    },
                    ROOT,
                    5.0,
                )
                assert mgr is not None
                try:
                    defs, dispatch = mgr.projected_tools()
                    ro_name = projected_mcp_tool_name("docs", "lookup_doc")
                    wr_name = projected_mcp_tool_name("docs", "create_ticket")
                    self.assertEqual(ro_name, "mcp__docs__lookup_doc")
                    self.assertEqual(dispatch[ro_name], ("docs", "lookup_doc"))
                    self.assertEqual(dispatch[wr_name], ("docs", "create_ticket"))
                    self.assertEqual(len(defs), 2)

                    ro_defs, ro_dispatch = mgr.projected_tools(read_only_only=True)
                    self.assertEqual(list(ro_dispatch), [ro_name])
                    self.assertEqual(len(ro_defs), 1)

                    out = mgr.call_tool("docs", "lookup_doc", {"topic": "hooks"})
                    self.assertIn("lookup_doc", out)
                    self.assertIn("hooks", out)
                finally:
                    mgr.close()
                self.assertEqual(srv.deleted_sessions, [srv.session_id])

    def test_toolflow_projects_and_executes_direct_mcp_function(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with _MockHttpMcpServer(use_sse=False) as srv:
            base_cfg = Config.load(ROOT / "jarvis.toml")
            cfg = replace(
                base_cfg,
                state_dir=temp / "state",
                context=24576,
                harness=EXPANDED_HARNESS,
                tools={
                    **base_cfg.tools,
                    "mcp_servers": {
                        "docs": {
                            "url": srv.url,
                            "read_only_tools": ["lookup_doc"],
                            "timeout_seconds": 5.0,
                        }
                    },
                },
            )
            state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
            task_id = state.create("admin", "Lookup docs")
            replies = [
                Result(
                    finish_reason="tool_calls",
                    tool_calls=[{
                        "index": 0,
                        "id": "call_mcp_0",
                        "type": "function",
                        "function": {"name": "mcp__docs__lookup_doc", "arguments": '{"topic":"kv-cache"}'},
                    }],
                ),
                Result(text="KV cache docs retrieved.", finish_reason="stop"),
            ]
            runtime = _FakeLlama(cfg.endpoints["llama"], replies)
            flow = ToolFlow(cfg, state, runtime)
            try:
                from jarvis.routing_rules import Route, expanded_tool_candidates
                route = Route(expanded_tool_candidates(flow.allowed("admin")), None, "model_choice")
                reply = flow.ask(task_id, "Check docs for kv-cache", "fast", "native", None, route=route)
                self.assertEqual(reply.text, "KV cache docs retrieved.")
                self.assertEqual(srv.calls, [("lookup_doc", {"topic": "kv-cache"})])
                tool_names = [t["function"]["name"] for t in runtime.seen_requests[0]["tools"]]
                self.assertIn("mcp__docs__lookup_doc", tool_names)
            finally:
                flow.close()


class Phase2NavigationAndShellTests(unittest.TestCase):
    def test_extract_symbols_python_ts_qml_markdown_and_syntax_fallback(self):
        py_src = (
            "class Engine:\n"
            "    def start(self, host, port=8080):\n"
            "        return True\n\n"
            "    async def stop(self):\n"
            "        pass\n\n"
            "def main():\n"
            "    pass\n"
        )
        py_syms = extract_symbols("app/engine.py", py_src)
        self.assertEqual([(s["name"], s["kind"], s["line"]) for s in py_syms], [
            ("Engine", "class", 1),
            ("Engine.start", "method", 2),
            ("Engine.stop", "async_method", 5),
            ("main", "function", 8),
        ])
        self.assertIn("def start(self, host, port)", py_syms[1]["signature"])

        ts_syms = extract_symbols(
            "ui/App.tsx",
            "export interface Props { id: string }\nexport const Panel = (p: Props) => null;\nfunction render() {}\n",
        )
        self.assertEqual([s["name"] for s in ts_syms], ["Props", "Panel", "render"])

        md_syms = extract_symbols("README.md", "# Title\n\n## Install\nText\n### Usage\n")
        self.assertEqual([(s["name"], s["kind"]) for s in md_syms], [("Title", "h1"), ("Install", "h2"), ("Usage", "h3")])

        broken_py = "def ok():\n    pass\nclass Broken(:\n"
        fallback = extract_symbols("broken.py", broken_py)
        self.assertEqual([s["name"] for s in fallback], ["ok", "Broken"])

    def test_fast_search_respects_path_safety_and_git_log(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        repo = temp / "repo"
        repo.mkdir()
        (repo / "src.py").write_text("needle_token = 123\n", encoding="utf-8")
        (repo / ".env").write_text("needle_token = SECRET\n", encoding="utf-8")
        (repo / "secret.key").write_text("needle_token = KEY\n", encoding="utf-8")
        (repo / ".gitignore").write_text("*.pyc\n# needle_token\n", encoding="utf-8")

        folder = Folder(repo)
        res = folder.fast_search("needle_token", ".", threading.Event(), limit=20)
        matched_paths = sorted(hit[0] for hit in res["matches"])
        self.assertEqual(matched_paths, [".gitignore", "src.py"])

        # Also verify pure-Python fallback works identically when rg is missing.
        with patch.object(Folder, "_ripgrep_exe", return_value=None):
            fallback = folder.fast_search("needle_token", ".", threading.Event(), limit=20)
        self.assertEqual(sorted(hit[0] for hit in fallback["matches"]), [".gitignore", "src.py"])

        if shutil.which("git"):
            for args in (
                ["init", "-q"],
                ["add", "src.py"],
                ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-q", "-m", "Initial commit"],
            ):
                subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
            log_out = GitView(folder, threading.Event()).log(limit=5)
            self.assertEqual(log_out["count"], 1)
            self.assertEqual(log_out["commits"][0]["subject"], "Initial commit")

    def test_shell_classifier_and_redaction(self):
        self.assertEqual(classify_command("git status")[0], "read_only")
        self.assertEqual(classify_command("git log -n 5")[0], "read_only")
        self.assertEqual(classify_command("python --version")[0], "read_only")
        self.assertEqual(classify_command("pytest -q")[0], "check")
        self.assertEqual(classify_command("python -m pytest tests/test_a.py")[0], "check")
        self.assertEqual(classify_command("git status; echo done")[0], "mutating")
        self.assertEqual(classify_command('python -c "print(1)"')[0], "mutating")
        self.assertEqual(classify_command("diskpart")[0], "blocked")
        self.assertEqual(classify_command("rm -rf /")[0], "blocked")
        self.assertEqual(classify_command("type .jarvis/bridge-auth.dpapi")[0], "blocked")

        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out = run_shell_command(
            "Write-Output 'token=supersecret123 sk-1234567890abcdef'",
            temp,
            threading.Event(),
            timeout=15.0,
        )
        self.assertEqual(out["exit_code"], 0)
        self.assertNotIn("supersecret123", out["output"])
        self.assertNotIn("sk-1234567890abcdef", out["output"])
        self.assertIn("<secret>", out["output"])

    def test_workspace_tools_incremental_edits_and_undo_checkpoints(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        repo = temp / "repo"
        repo.mkdir()
        (repo / "calc.py").write_bytes(b"def add(a, b):\r\n    return a - b\r\n")

        execu = WorkspaceToolExecutor(repo, threading.Event())
        # Must read before editing.
        with self.assertRaises(ToolError) as caught:
            execu.preview_edit("calc.py", "a - b", "a + b")
        self.assertEqual(caught.exception.code, "uninspected")

        execu.read_file("calc.py", 1, 50)
        edit, diff_text = execu.preview_edit("calc.py", "return a - b", "return a + b")
        self.assertIn("-    return a - b", diff_text)
        self.assertIn("+    return a + b", diff_text)
        execu.apply_edit(edit)
        # CRLF preserved!
        self.assertEqual((repo / "calc.py").read_bytes(), b"def add(a, b):\r\n    return a + b\r\n")

        # Create new file, then undo create, then undo edit.
        create_op, _ = execu.preview_write("extra.py", "VALUE = 1\n")
        execu.apply_write(create_op)
        self.assertTrue((repo / "extra.py").is_file())

        rev1 = execu.undo_last_checkpoint()
        self.assertEqual(rev1["status"], "reverted_create")
        self.assertFalse((repo / "extra.py").exists())

        rev2 = execu.undo_last_checkpoint()
        self.assertEqual(rev2["status"], "reverted_edit")
        self.assertEqual((repo / "calc.py").read_bytes(), b"def add(a, b):\r\n    return a - b\r\n")


@unittest.skipUnless(sys.platform == "win32", "Windows workspace file scope")
class Phase2UnifiedCodingAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.repo = self.temp / "repo"
        self.repo.mkdir()
        (self.repo / "settings.py").write_text('DEFAULT_LABEL = "Old"\n', encoding="utf-8")
        (self.repo / "panel.py").write_text(
            "from settings import DEFAULT_LABEL\n\ndef label():\n    return DEFAULT_LABEL\n",
            encoding="utf-8",
        )
        base_cfg = Config.load(ROOT / "jarvis.toml")
        self.config = replace(base_cfg, state_dir=self.temp / "state", context=24576)
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)

    def test_unified_agent_parallel_reads_mcp_edit_and_continuous_stop_hook_repair(self):
        with _MockHttpMcpServer(use_sse=False) as srv:
            cfg = replace(
                self.config,
                tools={
                    **self.config.tools,
                    "mcp_servers": {
                        "docs": {
                            "url": srv.url,
                            "read_only_tools": ["lookup_doc"],
                            "tools": ["create_ticket"],
                            "timeout_seconds": 5.0,
                        }
                    },
                },
            )
            replies = [
                # Step 0: parallel read-only batch combining workspace + symbols + direct HTTP MCP tool!
                Result(
                    finish_reason="tool_calls",
                    tool_calls=[
                        {"index": 0, "id": "c0", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"settings.py"}'}},
                        {"index": 1, "id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"panel.py"}'}},
                        {"index": 2, "id": "c2", "type": "function", "function": {"name": "mcp__docs__lookup_doc", "arguments": '{"topic":"labels"}'}},
                    ],
                ),
                # Step 1: edit only settings.py (deliberately breaking panel.py's import).
                Result(
                    finish_reason="tool_calls",
                    tool_calls=[{
                        "index": 0,
                        "id": "c3",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps({
                                "path": "settings.py",
                                "before": 'DEFAULT_LABEL = "Old"',
                                "after": 'DISPLAY_LABEL = "Maple"',
                            }),
                        },
                    }],
                ),
                # Step 2: model tries to finish -> stop-hook python_source_check catches broken panel.py import
                # and feeds failure back into the SAME continuous conversation!
                Result(text="Renamed constant in settings.py.", finish_reason="stop"),
                # Step 3: model fixes panel.py immediately (without re-reading!) because history/observations stay intact.
                Result(
                    finish_reason="tool_calls",
                    tool_calls=[{
                        "index": 0,
                        "id": "c4",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps({
                                "path": "panel.py",
                                "before": "from settings import DEFAULT_LABEL\n\ndef label():\n    return DEFAULT_LABEL",
                                "after": "from settings import DISPLAY_LABEL\n\ndef label():\n    return DISPLAY_LABEL",
                            }),
                        },
                    }],
                ),
                # Step 4: model finishes cleanly; stop-hook passes!
                Result(text="Renamed DEFAULT_LABEL to DISPLAY_LABEL in both files and verified.", finish_reason="stop"),
            ]
            runtime = _FakeLlama(cfg.endpoints["llama"], replies)
            agent = CodingAgent(
                cfg,
                self.state,
                runtime,
                self.repo,
                permission_mode="auto_edit",
                enable_web=False,
                verify_stop_hooks=True,
            )
            try:
                res = agent.run("Rename DEFAULT_LABEL to DISPLAY_LABEL = 'Maple' everywhere.")
            finally:
                agent.close()

            self.assertTrue(res.verified)
            self.assertEqual(res.modified_files, ["settings.py", "panel.py"])
            self.assertIn("DISPLAY_LABEL", (self.repo / "panel.py").read_text(encoding="utf-8"))
            self.assertEqual(srv.calls, [("lookup_doc", {"topic": "labels"})])
            # KV-cache invariant: system prompt stayed 100% identical across all 5 model steps!
            sys_prompts = {req["messages"][0]["content"] for req in runtime.seen_requests}
            self.assertEqual(len(sys_prompts), 1)
            # Step 3 kept the full continuous history including step 0's parallel read outputs!
            self.assertGreater(len(runtime.seen_requests[3]["messages"]), 6)

    def test_permission_modes_plan_ask_and_auto_edit_guardrails(self):
        # 1. Plan mode: omits mutating tools and blocks edit_file / mutating shell.
        plan_replies = [
            Result(
                finish_reason="tool_calls",
                tool_calls=[
                    {"index": 0, "id": "p0", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"settings.py","before":"Old","after":"New"}'}},
                ],
            ),
            Result(text="Plan only: would update settings.py.", finish_reason="stop"),
        ]
        rt_plan = _FakeLlama(self.config.endpoints["llama"], plan_replies)
        plan_agent = CodingAgent(self.config, self.state, rt_plan, self.repo, permission_mode="plan", enable_web=False)
        res = plan_agent.run("Change Old to New")
        plan_tool_names = [t["function"]["name"] for t in rt_plan.seen_requests[0]["tools"]]
        self.assertNotIn("edit_file", plan_tool_names)
        self.assertEqual(res.tool_calls[0]["status"], "plan_mode")
        self.assertEqual((self.repo / "settings.py").read_text(encoding="utf-8"), 'DEFAULT_LABEL = "Old"\n')

        # 2. Ask mode: declining confirmation prevents edit from touching disk.
        ask_prompts: list[str] = []

        def deny(req):
            ask_prompts.append(req.summary)
            return False

        ask_replies = [
            Result(finish_reason="tool_calls", tool_calls=[{"index": 0, "id": "a0", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"settings.py"}'}}]),
            Result(finish_reason="tool_calls", tool_calls=[{"index": 0, "id": "a1", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"settings.py","before":"Old","after":"New"}'}}]),
            Result(text="Understood, edit skipped.", finish_reason="stop"),
        ]
        rt_ask = _FakeLlama(self.config.endpoints["llama"], ask_replies)
        ask_agent = CodingAgent(self.config, self.state, rt_ask, self.repo, permission_mode="ask", confirm=deny, enable_web=False)
        ask_res = ask_agent.run("Edit settings.py")
        self.assertEqual(ask_prompts, ["Edit settings.py"])
        self.assertEqual(ask_res.tool_calls[1]["status"], "confirmation_denied")
        self.assertEqual((self.repo / "settings.py").read_text(encoding="utf-8"), 'DEFAULT_LABEL = "Old"\n')

        # 3. Auto-edit mode: still asks approval for mutating shell commands!
        shell_prompts: list[str] = []
        auto_replies = [
            Result(finish_reason="tool_calls", tool_calls=[{"index": 0, "id": "s0", "type": "function", "function": {"name": "run_command", "arguments": '{"command":"python -c \\"print(1)\\""}'}}]),
            Result(text="Command was declined.", finish_reason="stop"),
        ]
        rt_auto = _FakeLlama(self.config.endpoints["llama"], auto_replies)
        auto_agent = CodingAgent(
            self.config, self.state, rt_auto, self.repo, permission_mode="auto_edit",
            confirm=lambda req: (shell_prompts.append(req.summary), False)[1], enable_web=False,
        )
        auto_res = auto_agent.run("Run python snippet")
        self.assertEqual(len(shell_prompts), 1)
        self.assertEqual(auto_res.tool_calls[0]["status"], "confirmation_denied")

    def test_compaction_and_cli_subcommand_registration(self):
        rt = _FakeLlama(self.config.endpoints["llama"], [])
        agent = CodingAgent(self.config, self.state, rt, self.repo, permission_mode="ask", enable_web=False)
        agent.messages.append({"role": "user", "content": "Inspect repo"})
        for idx in range(6):
            agent.messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{idx}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
            agent.messages.append({"role": "tool", "tool_call_id": f"c{idx}", "content": "x" * 1000})
        compacted = agent.compact(keep_recent=4)
        self.assertGreaterEqual(compacted, 4)
        self.assertIn("[Compacted earlier tool result", agent.messages[3]["content"])

        parsed = cli_parser().parse_args(["agent", ".", "--permission", "auto_edit", "--max-steps", "30", "--no-web"])
        self.assertEqual((parsed.command, parsed.permission, parsed.max_steps, parsed.no_web), ("agent", "auto_edit", 30, True))


if __name__ == "__main__":
    unittest.main()
