"""Tests for Fastmail MCP draft creation, routing, and ToolFlow integration."""

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from jarvis.config import Config
from jarvis.fastmail_mcp import FastmailMcpClient
from jarvis.routing import lexical_route
from jarvis.runtime import Result
from jarvis.state import State
from jarvis.tool_flow import ToolFlow
from jarvis.tool_schema import ToolError, envelope_schema, parse_envelope


class _MockFastmailState:
    def __init__(self, *, sse=False, fail_auth=False, tool_error=False):
        self.sse = sse
        self.fail_auth = fail_auth
        self.tool_error = tool_error
        self.calls = []


def _start_mock_mcp(state: _MockFastmailState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
            state.calls.append({
                "auth": self.headers.get("Authorization"),
                "session": self.headers.get("Mcp-Session-Id"),
                "body": body,
            })
            if state.fail_auth or self.headers.get("Authorization") != "Bearer test-secret-token":
                self.send_response(401)
                self.end_headers()
                return

            method = body.get("method")
            req_id = body.get("id")
            if method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return

            if method == "initialize":
                payload = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fastmail-mock", "version": "1.0"},
                    },
                }
            elif method == "tools/call":
                if state.tool_error:
                    payload = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "isError": True,
                            "content": [{"type": "text", "text": "Invalid identity address"}],
                        },
                    }
                else:
                    payload = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": '{"emailId": "M-draft-42"}'}],
                        },
                    }
            else:
                payload = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Unknown method"}}

            self.send_response(200)
            self.send_header("Mcp-Session-Id", "sess-123")
            if state.sse:
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(f"event: message\ndata: {json.dumps(payload)}\n\n".encode("utf-8"))
            else:
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode("utf-8"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}/mcp"


class _StubRuntime:
    def __init__(self, reply_text: str):
        self.reply_text = reply_text
        self.seen_messages = []

    def generate(self, messages, mode, mode_cfg, on_text=None, **options):
        self.seen_messages.append(messages)
        return Result(text=self.reply_text, finish_reason="stop")


class FastmailMcpTests(unittest.TestCase):
    def _make_config(self, tmpdir: Path, fastmail_toml: str = "") -> Config:
        base = Path("jarvis.toml").read_text(encoding="utf-8")
        cfg_path = tmpdir / "jarvis.toml"
        cfg_path.write_text(base + "\n" + fastmail_toml, encoding="utf-8")
        return Config.load(cfg_path)

    def test_client_json_and_sse_create_draft(self):
        for sse in (False, True):
            with self.subTest(sse=sse):
                mock_state = _MockFastmailState(sse=sse)
                server, url = _start_mock_mcp(mock_state)
                try:
                    client = FastmailMcpClient({
                        "url": url,
                        "token_env": "TEST_FM_TOKEN",
                        "from_address": "me@example.com",
                        "timeout_seconds": 5.0,
                    })
                    with patch.dict(os.environ, {"TEST_FM_TOKEN": "test-secret-token"}):
                        out = client.create_draft(
                            to=["alice@example.com"],
                            cc=["bob@example.com"],
                            subject="Lunch Thursday",
                            body="Does 1pm work?",
                            fmt="markdown",
                        )
                    self.assertEqual(out["draft_id"], "M-draft-42")
                    self.assertEqual([c["body"]["method"] for c in mock_state.calls], [
                        "initialize", "notifications/initialized", "tools/call",
                    ])
                    self.assertEqual(mock_state.calls[1]["session"], "sess-123")
                    self.assertEqual(mock_state.calls[2]["session"], "sess-123")
                    call_params = mock_state.calls[2]["body"]["params"]
                    self.assertEqual(call_params["name"], "draft_email")
                    self.assertEqual(call_params["arguments"], {
                        "mode": "new",
                        "subject": "Lunch Thursday",
                        "body": "Does 1pm work?",
                        "format": "markdown",
                        "to": [{"email": "alice@example.com"}],
                        "cc": [{"email": "bob@example.com"}],
                        "from": "me@example.com",
                    })
                finally:
                    server.shutdown()
                    server.server_close()

    def test_client_auth_and_error_handling(self):
        mock_state = _MockFastmailState(fail_auth=True)
        server, url = _start_mock_mcp(mock_state)
        try:
            client = FastmailMcpClient({"url": url, "token_env": "TEST_FM_MISSING"})
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TEST_FM_MISSING", None)
                with self.assertRaises(ToolError) as ctx:
                    client.create_draft(subject="Hi", body="Test")
                self.assertEqual(ctx.exception.code, "missing_credentials")

            with patch.dict(os.environ, {"TEST_FM_MISSING": "wrong-token"}):
                with self.assertRaises(ToolError) as ctx:
                    client.create_draft(subject="Hi", body="Test")
                self.assertEqual(ctx.exception.code, "fastmail_auth")
        finally:
            server.shutdown()
            server.server_close()

        err_state = _MockFastmailState(tool_error=True)
        server2, url2 = _start_mock_mcp(err_state)
        try:
            client = FastmailMcpClient({"url": url2, "token": "test-secret-token"})
            with self.assertRaises(ToolError) as ctx:
                client.create_draft(subject="Hi", body="Test")
            self.assertEqual(ctx.exception.code, "fastmail_draft_failed")
            self.assertIn("Invalid identity", str(ctx.exception))
        finally:
            server2.shutdown()
            server2.server_close()

    def test_routing_only_triggers_when_explicitly_requested(self):
        allowed = {"file_read", "draft_create", "email_draft_create"}
        # Explicit requests route to email_draft_create without requiring a .md/.txt target.
        for prompt in (
            "Add an email to my drafts folder for alice@example.com about Thursday lunch",
            "Save this email to my Fastmail drafts",
            "Push that email to Fastmail",
            "Put a draft email in my drafts folder saying hello",
        ):
            with self.subTest(prompt=prompt):
                route = lexical_route(prompt, allowed)
                self.assertEqual(route.decision, "propose")
                self.assertEqual(route.names, ("email_draft_create",))
                self.assertIsNone(route.target)

        # Ordinary email drafting requests must NOT auto-push to Fastmail.
        for prompt in (
            "Write an email to alice@example.com about Thursday lunch",
            "Draft a quick reply to Bob saying thanks",
            "Don't save this email to my Fastmail drafts",
            "How do I add an email to my Fastmail drafts folder?",
        ):
            with self.subTest(prompt=prompt):
                route = lexical_route(prompt, allowed)
                self.assertEqual(route.decision, "text")

        # Local file drafts still route to draft_create.
        local_route = lexical_route("Save a draft to notes.md", allowed)
        self.assertEqual(local_route.decision, "propose")
        self.assertEqual(local_route.names, ("draft_create",))
        self.assertEqual(local_route.target, "notes.md")

    def test_tool_flow_direct_replay_and_two_turn_ask(self):
        mock_state = _MockFastmailState()
        server, url = _start_mock_mcp(mock_state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmpdir = Path(tmp)
                config = self._make_config(
                    tmpdir,
                    f'[tools.fastmail]\nurl = "{url}"\ntoken = "test-secret-token"\n',
                )
                state = State(config.state_dir / "state.db", config.project)
                task_id = state.create("admin", "Email Alice")

                # Verify envelope schema has no $defs and parses cleanly.
                schema = envelope_schema(["email_draft_create"])
                self.assertNotIn("$defs", json.dumps(schema))
                raw_env = json.dumps({
                    "action": "email_draft_create",
                    "arguments": {
                        "to": ["alice@example.com"],
                        "subject": "Thursday lunch",
                        "body": "Hi Alice, does Thursday at 1pm work?",
                    },
                })
                parsed = parse_envelope(raw_env)
                self.assertEqual(parsed.action, "email_draft_create")

                flow = ToolFlow(config, state)
                payload = json.dumps({
                    "to": ["alice@example.com"],
                    "subject": "Thursday lunch",
                    "body": "Hi Alice, does Thursday at 1pm work?",
                })
                receipt1 = flow.direct(task_id, "email_draft_create", payload, "fm-intent-1")
                self.assertEqual(receipt1.status, "created")
                self.assertEqual(receipt1.tool, "email_draft_create")
                self.assertIn("M-draft-42", receipt1.target)
                self.assertEqual(len(mock_state.calls), 3)

                # Replay with same intent ID must not call Fastmail again.
                receipt2 = flow.direct(task_id, "email_draft_create", payload, "fm-intent-1")
                self.assertEqual(receipt2.status, "replayed")
                self.assertEqual(len(mock_state.calls), 3)

                # Two-turn ask: record a prior assistant draft in history, then ask to save to Fastmail drafts.
                task_row, _, _, gen = state.snapshot(task_id, 0)
                state.save_turn(
                    task_row, gen,
                    "Write an email to alice@example.com about Thursday lunch",
                    "Subject: Thursday lunch\n\nHi Alice, does Thursday at 1pm work?",
                )
                stub = _StubRuntime(raw_env)
                flow_with_rt = ToolFlow(config, state, stub)
                receipt3 = flow_with_rt.ask(
                    task_id,
                    "Add that email to my Fastmail drafts",
                    "fast",
                    "envelope",
                    lambda _: None,
                )
                self.assertEqual(receipt3.status, "created")
                self.assertEqual(len(mock_state.calls), 6)
                # Confirm prior assistant draft was provided as reference context.
                joined = "\n".join(m["content"] for m in stub.seen_messages[0])
                self.assertIn("Hi Alice, does Thursday at 1pm work?", joined)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
