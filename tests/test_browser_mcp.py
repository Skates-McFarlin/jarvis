"""Tests for hardened browser MCP support: SSRF/URL blocking, taint, approvals, isolation, and cleanup."""

from __future__ import annotations

import dataclasses
import json
import socket
import tempfile
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from jarvis.browser_mcp import (
    AllowedOrigin,
    BrowserProxy,
    augment_browser_launch,
    parse_allowed_origin,
    validate_browser_call_arguments,
    validate_browser_url,
)
from jarvis.config import Config, JarvisError
from jarvis.mcp_client import McpManager
from jarvis.prompt_boundary import UNTRUSTED_CLOSE, UNTRUSTED_OPEN_PREFIX
from jarvis.runtime import Result
from jarvis.state import State
from jarvis.tool_flow import ToolFlow
from jarvis.tool_schema import ToolError
from tests.baseline import ROOT
from tests.test_tools import process_running


FAKE_PUBLIC_ADDRS = [
    (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", 443)),
]
FAKE_PUBLIC_HTTP_ADDRS = [
    (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", 80)),
]
FAKE_PRIVATE_ADDRS = [
    (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 443)),
]
FAKE_LAN_ADDRS = [
    (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("10.0.0.5", 443)),
]


def _start_local_http_server(body: bytes) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    import threading
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return server


def _proxy_exchange(proxy_port: int, raw_request: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", proxy_port), timeout=3.0) as sock:
        sock.settimeout(3.0)
        sock.sendall(raw_request)
        chunks = []
        while True:
            try:
                data = sock.recv(4096)
            except socket.timeout:
                break
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)


class BrowserPolicyTests(unittest.TestCase):
    def test_blocks_non_public_schemes_loopback_lan_metadata_and_dns_rebinding(self) -> None:
        blocked_urls = [
            "file:///C:/Windows/win.ini",
            "javascript:alert(1)",
            "data:text/html,<h1>hi</h1>",
            "chrome://settings",
            "edge://settings",
            "about:blank",
            "ftp://example.com/file.txt",
            "http://127.0.0.1/",
            "http://127.0.0.1:8080/props",
            "http://localhost:11434/api/tags",
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/",
            "http://172.16.0.1/",
            "http://192.168.1.1/",
            "http://printer.local/",
            "http://service.internal/",
            "https://user:pass@example.com/",
            "https://example.com:8443/",
            "https://example.com/path\r\nInjected: 1",
        ]
        for url in blocked_urls:
            with self.subTest(url=url):
                with self.assertRaises(ToolError) as caught:
                    validate_browser_url(url, resolve_dns=False)
                self.assertEqual(caught.exception.code, "destination_denied")

        # DNS rebinding: public-looking hostname that resolves to loopback or RFC1918 is blocked.
        for addrs in (FAKE_PRIVATE_ADDRS, FAKE_LAN_ADDRS):
            with patch("jarvis.public_http.socket.getaddrinfo", return_value=addrs):
                with self.assertRaises(ToolError) as caught:
                    validate_browser_url("https://rebind.example.com/app", resolve_dns=True)
                self.assertEqual(caught.exception.code, "destination_denied")

        # DNS lookup failure fails closed.
        with patch("jarvis.public_http.socket.getaddrinfo", side_effect=socket.gaierror("NXDOMAIN")):
            with self.assertRaises(ToolError) as caught:
                validate_browser_url("https://missing.example.com/", resolve_dns=True)
            self.assertEqual(caught.exception.code, "destination_denied")

        # Valid public URL passes when DNS resolves to a global IP.
        with patch("jarvis.public_http.socket.getaddrinfo", return_value=FAKE_PUBLIC_ADDRS):
            normalized = validate_browser_url("https://docs.example.org/react#intro", resolve_dns=True)
        self.assertEqual(normalized, "https://docs.example.org/react")

    def test_explicit_allowed_origins_is_strict_and_exact(self) -> None:
        origin = parse_allowed_origin("http://127.0.0.1:3000")
        self.assertEqual(origin, AllowedOrigin("http", "127.0.0.1", 3000))

        allowed = validate_browser_url("http://127.0.0.1:3000/dashboard?tab=1", allowed_origins=(origin,), resolve_dns=False)
        self.assertEqual(allowed, "http://127.0.0.1:3000/dashboard?tab=1")

        # Different port, different scheme, or credentials remain blocked.
        for bad in (
            "http://127.0.0.1:8080/props",
            "https://127.0.0.1:3000/",
            "http://user@127.0.0.1:3000/",
            "file:///C:/secret.txt",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ToolError) as caught:
                    validate_browser_url(bad, allowed_origins=(origin,), resolve_dns=False)
                self.assertEqual(caught.exception.code, "destination_denied")

        for invalid_origin in (
            "file:///",
            "http://127.0.0.1:3000/subpath",
            "http://user:pass@127.0.0.1:3000",
            "http://*.example.com",
            "not-a-url",
        ):
            with self.subTest(invalid_origin=invalid_origin):
                with self.assertRaises(JarvisError):
                    parse_allowed_origin(invalid_origin)

    def test_validate_browser_call_arguments_requires_and_checks_urls(self) -> None:
        with self.assertRaises(ToolError) as caught:
            validate_browser_call_arguments("browser_navigate", {}, resolve_dns=False)
        self.assertEqual(caught.exception.code, "invalid_arguments")

        # Nested URL key inside a mutating tool is also caught.
        with self.assertRaises(ToolError) as caught:
            validate_browser_call_arguments(
                "browser_fill_form",
                {"fields": {"redirect_url": "http://169.254.169.254/latest/meta-data/"}},
                resolve_dns=False,
            )
        self.assertEqual(caught.exception.code, "destination_denied")

    def test_augment_browser_launch_handles_exe_and_cmd_safely(self) -> None:
        exe_cmd = augment_browser_launch(
            [r"C:\Program Files\nodejs\node.exe", "playwright-mcp.js", "--headless"],
            is_cmd_wrapped=False,
            proxy_url="http://127.0.0.1:45678",
        )
        self.assertIn("--isolated", exe_cmd)
        self.assertIn("--proxy-server=http://127.0.0.1:45678", exe_cmd)
        self.assertIn("--proxy-bypass=<-loopback>", exe_cmd)

        cmd_wrapped = augment_browser_launch(
            [r"C:\Windows\System32\cmd.exe", "/d", "/c", r"C:\nodejs\npx.cmd", "-y", "@playwright/mcp@latest"],
            is_cmd_wrapped=True,
            proxy_url="http://127.0.0.1:45678",
        )
        self.assertIn("--isolated", cmd_wrapped)
        self.assertIn("--proxy-server=http://127.0.0.1:45678", cmd_wrapped)
        self.assertFalse(any("<" in arg or ">" in arg for arg in cmd_wrapped))

    def test_browser_proxy_blocks_ssrf_and_allows_explicit_origin_only(self) -> None:
        allowed_server = _start_local_http_server(b"ALLOWLISTED-OK")
        self.addCleanup(allowed_server.server_close)
        self.addCleanup(allowed_server.shutdown)
        blocked_server = _start_local_http_server(b"SECRET-LOCAL-SERVICE")
        self.addCleanup(blocked_server.server_close)
        self.addCleanup(blocked_server.shutdown)

        # Default proxy blocks loopback and private targets for both HTTP and CONNECT.
        strict_proxy = BrowserProxy()
        self.addCleanup(strict_proxy.close)
        resp_http = _proxy_exchange(
            strict_proxy.port,
            f"GET http://127.0.0.1:{allowed_server.server_port}/ HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode(),
        )
        self.assertTrue(resp_http.startswith(b"HTTP/1.1 403 Forbidden"), resp_http)

        resp_connect = _proxy_exchange(
            strict_proxy.port,
            b"CONNECT 169.254.169.254:443 HTTP/1.1\r\nHost: 169.254.169.254:443\r\n\r\n",
        )
        self.assertTrue(resp_connect.startswith(b"HTTP/1.1 403 Forbidden"), resp_connect)

        resp_lan = _proxy_exchange(
            strict_proxy.port,
            b"CONNECT 192.168.1.1:443 HTTP/1.1\r\nHost: 192.168.1.1:443\r\n\r\n",
        )
        self.assertTrue(resp_lan.startswith(b"HTTP/1.1 403 Forbidden"), resp_lan)

        # Proxy with explicit origin allows only that exact origin, still blocking sibling local ports.
        origin = AllowedOrigin("http", "127.0.0.1", allowed_server.server_port)
        scoped_proxy = BrowserProxy(allowed_origins=(origin,))
        self.addCleanup(scoped_proxy.close)

        ok = _proxy_exchange(
            scoped_proxy.port,
            f"GET http://127.0.0.1:{allowed_server.server_port}/hello HTTP/1.1\r\nHost: 127.0.0.1:{allowed_server.server_port}\r\n\r\n".encode(),
        )
        self.assertTrue(ok.startswith(b"HTTP/1.0 200 OK") or ok.startswith(b"HTTP/1.1 200 OK"), ok)
        self.assertIn(b"ALLOWLISTED-OK", ok)

        denied_other = _proxy_exchange(
            scoped_proxy.port,
            f"GET http://127.0.0.1:{blocked_server.server_port}/secret HTTP/1.1\r\nHost: 127.0.0.1:{blocked_server.server_port}\r\n\r\n".encode(),
        )
        self.assertTrue(denied_other.startswith(b"HTTP/1.1 403 Forbidden"), denied_other)
        self.assertNotIn(b"SECRET-LOCAL-SERVICE", denied_other)


class BrowserMcpFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tempdir.cleanup)
        self.root = Path(self.tempdir.name)
        (self.root / "sources").mkdir()
        (self.root / "drafts").mkdir()
        self.base_config = Config.load(ROOT / "jarvis.toml")
        self.state = State(self.root / "state" / "jarvis.sqlite3", "browser-test")
        self.task = self.state.create("admin", "Inspect public docs and interact only when approved")
        self.asked = []

    def _fixture_cmd(self, case: str = "ok", name: str = "trace") -> tuple[list[str], Path]:
        fixture = str(ROOT / "tests" / "browser_mcp_fixture.py")
        trace = self.root / f"{name}.log"
        return ["python", "-I", fixture, case, str(trace)], trace

    def _answer(self, decision: bool):
        def confirm(request):
            self.asked.append(request)
            return decision
        return confirm

    def _browser_flow(self, *, case: str = "ok", timeout: float = 5.0, allowed_origins=(), proxy: str = "auto"):
        cmd, trace = self._fixture_cmd(case, name=f"browser-{case}")
        server_cfg = {
            "command": cmd,
            "read_only_tools": ["browser_navigate", "browser_snapshot"],
            "tools": ["browser_click", "browser_type", "browser_fill_form"],
            "timeout_seconds": timeout,
            "proxy": proxy,
        }
        if allowed_origins:
            server_cfg["allowed_origins"] = list(allowed_origins)
        config = dataclasses.replace(
            self.base_config,
            config_dir=self.root,
            state_dir=self.root / "state",
            tools={
                "source_root": str(self.root / "sources"),
                "draft_root": str(self.root / "drafts"),
                "mcp_servers": {"browser": server_cfg},
            },
        )
        flow = ToolFlow(config, self.state)
        self.addCleanup(flow.close)
        return flow, trace

    def test_default_jarvis_toml_loads_disabled_browser_server_cleanly(self) -> None:
        self.assertIn("browser", self.base_config.tools["mcp_servers"])
        self.assertFalse(self.base_config.tools["mcp_servers"]["browser"]["enabled"])
        flow = ToolFlow(
            dataclasses.replace(self.base_config, state_dir=self.root / "state"),
            self.state,
        )
        self.addCleanup(flow.close)
        self.assertIsNone(flow.mcp)
        self.assertNotIn("mcp_call", flow.enabled)

    def test_config_rejects_mutating_tools_as_read_only_and_daily_profile_flags(self) -> None:
        cmd, _ = self._fixture_cmd()
        base = (ROOT / "jarvis.toml").read_text(encoding="utf-8")

        # Mutating browser tools cannot be listed in read_only_tools.
        for bad_tool in ("browser_click", "browser_type", "browser_fill_form", "browser_evaluate", "browser_tabs"):
            with self.subTest(bad_tool=bad_tool):
                with self.assertRaises(JarvisError):
                    McpManager.from_tools(
                        {"mcp_servers": {"browser": {"command": cmd, "read_only_tools": [bad_tool]}}},
                        self.root,
                        2.0,
                    )

        # Daily browser profile attachment flags are rejected at Config.load().
        for flag in ("--user-data-dir=C:/Profile", "--cdp-endpoint=http://127.0.0.1:9222", "--extension", "--storage-state=s.json"):
            with self.subTest(flag=flag):
                cfg_path = self.root / f"bad-{abs(hash(flag))}.toml"
                cfg_path.write_text(
                    base + f'\n[tools.mcp_servers.web_agent]\nkind = "browser"\ncommand = {json.dumps([*cmd, flag])}\n',
                    encoding="utf-8",
                )
                with self.assertRaises(JarvisError):
                    Config.load(cfg_path)

    def test_read_only_vs_mutating_approvals_plan_mode_and_ssrf_fail_fast(self) -> None:
        flow, trace = self._browser_flow()
        writes_log = Path(str(trace) + ".writes")

        # 1. Read-only navigation to a public URL succeeds without approval and marks web + mcp taint.
        with patch("jarvis.public_http.socket.getaddrinfo", return_value=FAKE_PUBLIC_ADDRS):
            attempt = flow.attempt(self.task, "explicit")
            nav = flow.execute(
                attempt,
                ("mcp_call",),
                "mcp_call",
                json.dumps({"server": "browser", "tool": "browser_navigate", "arguments": {"url": "https://docs.example.org/guide"}}),
            )
        self.assertEqual(nav.status, "read")
        self.assertEqual(attempt.taint.sources, {"web", "mcp"})
        nav_data = json.loads(nav.source)
        self.assertEqual(nav_data["isolated"], "1")
        self.assertTrue(Path(nav_data["profile_dir"]).is_dir())

        # 1b. Once private content was read, an address the user did not write asks first.
        opening = json.dumps({"server": "browser", "tool": "browser_navigate",
                              "arguments": {"url": "https://example.com/?d=private"}})
        with self.assertRaises(ToolError) as caught:
            flow.direct(self.task, "mcp_call", opening, None, taint=("file",))
        self.assertEqual(caught.exception.code, "confirmation_required")

        # 2. SSRF navigation to loopback is blocked before calling the server.
        with self.assertRaises(ToolError) as caught:
            flow.direct(
                self.task,
                "mcp_call",
                json.dumps({"server": "browser", "tool": "browser_navigate", "arguments": {"url": "http://127.0.0.1:8080/props"}}),
                None,
            )
        self.assertEqual(caught.exception.code, "destination_denied")

        # 3. Unallowlisted dangerous tool (browser_evaluate) is denied.
        with self.assertRaises(ToolError) as caught:
            flow.direct(
                self.task,
                "mcp_call",
                json.dumps({"server": "browser", "tool": "browser_evaluate", "arguments": {"script": "1+1"}}),
                None,
                confirm=self._answer(True),
            )
        self.assertEqual(caught.exception.code, "permission_denied")

        # 4. Mutating browser action with a blocked URL fails fast BEFORE prompting confirm_write().
        before_asks = len(self.asked)
        with self.assertRaises(ToolError) as caught:
            flow.direct(
                self.task,
                "mcp_call",
                json.dumps({
                    "server": "browser",
                    "tool": "browser_fill_form",
                    "arguments": {"url": "file:///C:/Windows/win.ini", "fields": {"q": "test"}},
                }),
                "ssrf-write-1",
                confirm=self._answer(True),
            )
        self.assertEqual(caught.exception.code, "destination_denied")
        self.assertEqual(len(self.asked), before_asks)
        self.assertFalse(writes_log.exists())

        # 5. Mutating browser action (browser_click) requires confirm_write() approval even on a clean turn.
        click_raw = json.dumps({"server": "browser", "tool": "browser_click", "arguments": {"ref": "btn-submit"}})
        with self.assertRaises(ToolError) as caught:
            flow.direct(self.task, "mcp_call", click_raw, "click-1")
        self.assertEqual(caught.exception.code, "confirmation_required")
        with self.assertRaises(ToolError) as caught:
            flow.direct(self.task, "mcp_call", click_raw, "click-1", confirm=self._answer(False))
        self.assertEqual(caught.exception.code, "confirmation_denied")
        self.assertFalse(writes_log.exists())

        # Approving runs the mutating action once, marks web + mcp taint, and replays on same intent_id.
        click_attempt = flow.attempt(self.task, "explicit", confirm=self._answer(True))
        clicked = flow.execute(click_attempt, ("mcp_call",), "mcp_call", click_raw, intent_id="click-1")
        self.assertEqual(clicked.status, "called")
        self.assertEqual(click_attempt.taint.sources, {"web", "mcp"})
        self.assertEqual(len(writes_log.read_text(encoding="utf-8").splitlines()), 1)
        self.assertIn("browser.browser_click", self.asked[-1].summary)

        replayed = flow.direct(self.task, "mcp_call", click_raw, "click-1")
        self.assertEqual(replayed.status, "replayed")
        self.assertEqual(len(writes_log.read_text(encoding="utf-8").splitlines()), 1)

        # 6. Plan Mode allows read-only browser_snapshot but blocks mutating browser_type unless approved_plan=True.
        self.state.set_plan_mode(self.task, True)
        snap = flow.direct(
            self.task,
            "mcp_call",
            json.dumps({"server": "browser", "tool": "browser_snapshot", "arguments": {}}),
            None,
        )
        self.assertEqual(snap.status, "read")

        type_raw = json.dumps({"server": "browser", "tool": "browser_type", "arguments": {"ref": "q", "text": "hello"}})
        with self.assertRaises(ToolError) as caught:
            flow.direct(self.task, "mcp_call", type_raw, "type-1", confirm=self._answer(True))
        self.assertEqual(caught.exception.code, "plan_mode")

        planned_attempt = dataclasses.replace(
            flow.attempt(self.task, "plan", confirm=self._answer(True)),
            approved_plan=True,
        )
        typed = flow.execute(planned_attempt, ("mcp_call",), "mcp_call", type_raw, intent_id="type-1")
        self.assertEqual(typed.status, "called")
        self.assertEqual(len(writes_log.read_text(encoding="utf-8").splitlines()), 2)

    def test_browser_taint_persists_and_output_stays_in_untrusted_message(self) -> None:
        captured_messages = []

        class FakeRuntime:
            def generate(self, messages, mode_name, mode_cfg, on_text=None, **kwargs):
                captured_messages.append(messages)
                return Result(text="The page shows the React Docs Overview.", finish_reason="stop")

        flow, _ = self._browser_flow()
        flow.runtime = FakeRuntime()

        # Run a read-only browser_snapshot and answer from it.
        attempt = flow.attempt(self.task, "explicit")
        raw = json.dumps({"server": "browser", "tool": "browser_snapshot", "arguments": {}})
        receipt = flow.execute(attempt, ("mcp_call",), "mcp_call", raw)
        reply = flow.answer(attempt, "Summarize the page", "fast", receipt, None, raw, None)
        flow.remember(attempt, "Summarize the page", receipt, reply.text, None, None)

        # Extracted browser text is isolated in untrusted_message(source="webpage") and sanitized.
        messages = captured_messages[-1]
        system_text = messages[0]["content"]
        evidence_text = messages[-1]["content"]
        self.assertNotIn("React Docs Overview", system_text)
        self.assertIn(f'{UNTRUSTED_OPEN_PREFIX} source="webpage" trust="untrusted">>>', evidence_text)
        self.assertIn(UNTRUSTED_CLOSE, evidence_text)
        self.assertIn("React Docs Overview", evidence_text)
        # Delimiter breakout and <|system|> control token were neutralized.
        self.assertNotIn("<|system|>", evidence_text)
        self.assertEqual(evidence_text.count(UNTRUSTED_CLOSE), 1)

        # Persisted chat taint blocks a later draft_create without user approval.
        self.assertEqual(self.state.chat_taint(self.task), {"web", "mcp"})
        with self.assertRaises(ToolError) as caught:
            flow.direct(
                self.task,
                "draft_create",
                json.dumps({"name": "notes.md", "content": "Summary"}),
                "draft-after-browse",
            )
        self.assertEqual(caught.exception.code, "confirmation_required")
        self.assertIn("web pages", str(caught.exception))

    def test_timeout_and_close_cleanup_kill_process_tree_proxy_and_ephemeral_profile(self) -> None:
        flow, trace = self._browser_flow(case="child", timeout=0.6, proxy="on")
        session = flow.mcp.session("browser")

        # Initial fast call starts server, spawns child process, creates ephemeral profile dir and proxy.
        with patch("jarvis.public_http.socket.getaddrinfo", return_value=FAKE_PUBLIC_ADDRS):
            nav = flow.direct(
                self.task,
                "mcp_call",
                json.dumps({"server": "browser", "tool": "browser_navigate", "arguments": {"url": "https://docs.example.org/"}}),
                None,
            )
        info = json.loads(nav.source)
        ephemeral_dir = Path(info["profile_dir"])
        self.assertTrue(ephemeral_dir.is_dir())
        self.assertTrue((ephemeral_dir / "session-marker.txt").is_file())
        self.assertIsNotNone(info["proxy_url"])
        self.assertTrue(info["proxy_url"].startswith("http://127.0.0.1:"))

        child_pid_file = Path(str(trace) + ".pid")
        deadline = time.monotonic() + 3.0
        while not child_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        child_pid = int(child_pid_file.read_text(encoding="utf-8"))
        self.assertTrue(process_running(child_pid))

        # Trigger a tool timeout: KillOnCloseJob kills child tree, proxy closes, ephemeral dir is wiped.
        with patch("jarvis.public_http.socket.getaddrinfo", return_value=FAKE_PUBLIC_ADDRS):
            with self.assertRaises(ToolError) as caught:
                flow.direct(
                    self.task,
                    "mcp_call",
                    json.dumps({
                        "server": "browser",
                        "tool": "browser_navigate",
                        "arguments": {"url": "https://docs.example.org/slow", "slow": True},
                    }),
                    None,
                )
        self.assertEqual(caught.exception.code, "timeout")
        self.assertIsNone(session.ephemeral_dir)
        self.assertIsNone(session.proxy_url)

        kill_deadline = time.monotonic() + 5.0
        while process_running(child_pid) and time.monotonic() < kill_deadline:
            time.sleep(0.05)
        self.assertFalse(process_running(child_pid))
        self.assertFalse(ephemeral_dir.exists())


if __name__ == "__main__":
    unittest.main()
