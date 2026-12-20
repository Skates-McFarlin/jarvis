"""The credential process: what it accepts, what it returns, and where a key can be seen."""

import base64
import gc
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from jarvis import credentials as module
from jarvis.config import Config, JarvisError
from jarvis.credential_broker import Broker
from jarvis.credentials import Credentials, isolate_environment, seal, store_path
from jarvis.fastmail_mcp import FastmailMcpClient
from jarvis.fastmail_transport import FastmailTransport
from jarvis.public_http import HttpReply
from jarvis.tool_schema import ToolError
from jarvis.web_search import BraveSearch
from tests.baseline import ROOT
from tests.test_fastmail_mcp import _MockFastmailState, _start_mock_mcp


SECRET = "test-secret-token"
ENV = ("FASTMAIL_MCP_TOKEN", "BRAVE_SEARCH_API_KEY", "BRAVE_API_KEY")


def frame(action, arguments, secret=SECRET):
    return {"id": 7, "action": action, "arguments": arguments,
            "credential": base64.b64encode(seal(secret).blob).decode()}


class CredentialCase(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        for name in ENV:
            os.environ.pop(name, None)
        self.enterContext(patch.dict(module._isolated, clear=True))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        self.mail = _MockFastmailState()
        server, self.url = _start_mock_mcp(self.mail)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def config(self, extra=""):
        path = self.folder / "jarvis.toml"
        path.write_text((ROOT / "jarvis.toml").read_text(encoding="utf-8") +
                        f'\n[tools.fastmail]\nurl = "{self.url}"\n{extra}', encoding="utf-8")
        return Config.load(path)


class BoundaryTests(CredentialCase):
    def test_only_listed_actions_with_exact_arguments_run(self):
        broker = Broker({"fastmail": {"url": self.url}})
        session = broker.answer(frame("fastmail.open", {}))["result"]["session"]
        calls = len(self.mail.calls)
        draft = {"session": session, "subject": "Hi", "body": "Text", "format": "text", "to": [], "cc": [], "bcc": []}
        refused = [
            ("fastmail.send_email", {}), ("fastmail.call", {"tool": "delete_email"}), (["fastmail.open"], {}),
            ("fastmail.open", {"url": "https://evil.example/"}),
            ("fastmail.draft_email", {**draft, "mode": "edit"}), ("fastmail.draft_email", {**draft, "from": "a@b.example"}),
            ("fastmail.search_email", {"session": session, "query": "", "limit": 5000}),
            ("brave.search", {"query": "x", "count": 1, "seconds": 1.0, "url": "https://evil.example/"}),
        ]
        for action, arguments in refused:
            with self.subTest(action=action, arguments=arguments):
                self.assertIn("error", broker.answer(frame(action, arguments)))
        self.assertEqual(len(self.mail.calls), calls)
        unknown = broker.answer(frame("fastmail.read_email", {"session": 99, "id": "M-1"}))
        self.assertEqual(unknown["error"]["code"], "mcp_unavailable")

    def test_replies_and_failures_never_carry_the_key(self):
        web = Mock()
        web.request.return_value = HttpReply(200, {}, f'{{"echo":"{SECRET}"}}'.encode())
        broker = Broker({}, web=web)
        query = {"query": "ferry", "count": 1, "seconds": 1.0}
        echoed = broker.answer(frame("brave.search", query))
        self.assertIn("[credential removed]", echoed["result"]["body"])
        for error in (ValueError(f"Invalid header value b'Bearer {SECRET}'"), ToolError("x", f"bad {SECRET}")):
            web.request.side_effect = error
            self.assertNotIn(SECRET, json.dumps(broker.answer(frame("brave.search", query))))
        leaked = broker.answer(frame("brave.search", {**query, "query": f"what is {SECRET}"}))
        self.assertEqual(leaked["error"]["code"], "private_query")
        for value in ("two words", "line\nbreak"):
            reply = broker.answer(frame("brave.search", query, secret=value))
            self.assertEqual(reply["error"]["code"], "invalid_credentials")
        damaged = broker.answer({**frame("brave.search", query), "credential": "AAAA"})
        self.assertEqual(damaged["error"]["code"], "invalid_credentials")


class ClientTests(CredentialCase):
    def test_the_key_is_used_by_another_process_and_absent_from_config(self):
        config = self.config(f'token = "{SECRET}"\n')
        self.assertNotIn(SECRET, repr(config))
        self.assertNotIn(SECRET, repr(vars(config.credentials)))
        self.assertNotIn(SECRET.encode(), config.tools["fastmail"]["token"].blob)
        client = FastmailMcpClient.from_config(config)
        self.assertIn("Boiler service", client.search())
        self.assertEqual({call["auth"] for call in self.mail.calls}, {f"Bearer {SECRET}"})
        child = config.credentials._process._child
        self.assertNotEqual(child.pid, os.getpid())
        self.assertNotIn(SECRET, str(child.args))

    def test_environment_keys_are_removed_before_other_programs_start(self):
        os.environ.update(FASTMAIL_MCP_TOKEN=SECRET, BRAVE_API_KEY="brave-test-key", CUSTOM_MAIL="custom-test-key")
        config = self.config('token_env = "CUSTOM_MAIL"\n')
        isolate_environment(config)
        seen = subprocess.run([sys.executable, "-c", "import os; print(dict(os.environ))"], capture_output=True,
                              text=True, timeout=60).stdout
        for name in (*ENV, "CUSTOM_MAIL", SECRET, "brave-test-key", "custom-test-key"):
            self.assertNotIn(name, seen)
        self.assertEqual([config.credentials.source(name) for name in ("fastmail", "brave")], ["environment"] * 2)
        # A changed copy of the config still finds the keys.
        self.assertEqual(replace(config, backend="ollama").credentials.source("fastmail"), "environment")

    def test_stored_key_works_and_takes_priority(self):
        config = self.config('token = "wrong-token"\n')
        client = FastmailMcpClient.from_config(config)
        with self.assertRaises(ToolError) as caught:
            client.search()
        self.assertEqual(caught.exception.code, "fastmail_auth")
        config.credentials.store("fastmail", seal(SECRET))
        self.assertNotIn(SECRET.encode(), store_path(config.state_dir, "fastmail").read_bytes())
        self.assertIn("Boiler service", client.search())  # No restart is needed.
        self.assertTrue(config.credentials.delete("fastmail"))
        self.assertEqual(config.credentials.source("fastmail"), "config")

    def test_process_restarts_after_it_stops_and_a_lost_draft_is_reported_as_unknown(self):
        config = self.config(f'token = "{SECRET}"\n')
        client = FastmailMcpClient.from_config(config)
        client.search()
        first = config.credentials._process
        first.close()
        self.assertIn("Boiler service", client.search())
        self.assertIsNot(config.credentials._process, first)

        def stop(params):
            config.credentials._process.close()
            return {"emailId": "M-1"}
        self.mail.tool_result = stop
        with self.assertRaises(ToolError) as caught:
            client.create_draft(subject="Hi", body="Text")
        self.assertEqual(caught.exception.code, "outcome_unknown")

    def test_a_draft_is_unknown_only_when_fastmail_may_have_saved_it(self):
        def answer(status, body=b"", length=None):
            def reply(handler):
                handler.send_response(status)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Length", str(len(body) if length is None else length))
                handler.end_headers()
                handler.wfile.write(body)
            return reply

        def reject(handler):
            req_id = self.mail.calls[-1]["body"]["id"]
            body = json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"message": "Bad address"}}).encode()
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        config = self.config(f'token = "{SECRET}"\ntimeout_seconds = 1\n')
        client = FastmailMcpClient.from_config(config)
        cases = [
            ("stalled", lambda handler: time.sleep(2), "outcome_unknown", "timeout"),
            ("dropped", lambda handler: None, "outcome_unknown", "mcp_unavailable"),
            ("cut short", answer(200, b'{"json', 500), "outcome_unknown", "mcp_protocol"),
            ("gateway error", answer(504), "outcome_unknown", "mcp_unavailable"),
            ("unreadable", answer(200, b"<html>"), "outcome_unknown", "mcp_protocol"),
            ("refused", answer(400), "mcp_unavailable", "mcp_unavailable"),
            ("no access", answer(403), "fastmail_auth", "fastmail_auth"),
            ("rejected", reject, "fastmail_draft_failed", "fastmail_failed"),
        ]
        for name, reply, draft, search in cases:
            self.mail.reply = reply
            for code, ask in ((draft, lambda: client.create_draft(subject="Hi", body="Text")), (search, client.search)):
                before = sum(1 for c in self.mail.calls if c["body"]["method"] == "tools/call")
                with self.subTest(name, code=code), self.assertRaises(ToolError) as caught:
                    ask()
                self.assertEqual(caught.exception.code, code)
                after = sum(1 for c in self.mail.calls if c["body"]["method"] == "tools/call")
                self.assertEqual(after - before, 1, f"{name} ({code}) must not auto-retry")

    def test_a_draft_that_was_never_sent_is_not_unknown(self):
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            transport = FastmailTransport(f"http://127.0.0.1:{unused.getsockname()[1]}/mcp", 1)
            with self.assertRaises(ToolError) as caught:
                transport.call(SECRET, None, "draft_email", {})
        self.assertIn(caught.exception.code, {"mcp_unavailable", "timeout"})

    def test_canceling_a_draft_after_it_was_asked_for_is_unknown(self):
        process = module._Process.__new__(module._Process)
        process.closed, process._waiting, process._ids = False, {}, iter(range(1, 9))
        cancel = threading.Event()
        process._send = lambda frame: cancel.set()
        for action, code in (("fastmail.draft_email", "outcome_unknown"), ("fastmail.search_email", "canceled")):
            with self.subTest(action), self.assertRaises(ToolError) as caught:
                process.request(action, "", {}, time.monotonic() + 5, cancel)
            self.assertEqual(caught.exception.code, code)

    def test_calls_run_side_by_side(self):
        config = self.config(f'token = "{SECRET}"\n')
        client = FastmailMcpClient.from_config(config)
        both = threading.Barrier(2, timeout=20)
        original = self.mail.tool_result
        self.mail.tool_result = lambda params: (both.wait(), original(params))[1]
        results = []
        workers = [threading.Thread(target=lambda: results.append(client.search())) for _ in range(2)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(40)
        self.assertEqual(len(results), 2)

    def test_search_can_be_canceled_and_respects_its_deadline(self):
        credentials = Credentials({}, self.folder)
        credentials.store("brave", seal("brave-test-key"))
        process = module._Process.__new__(module._Process)
        process.closed, process._waiting, process._ids = False, {}, iter(range(1, 9))
        process._send = lambda frame: None
        credentials._process = process
        cancel = threading.Event()
        threading.Timer(0.1, cancel.set).start()
        for event, seconds, code in ((cancel, 30, "canceled"), (None, 0.2, "timeout")):
            started = time.monotonic()
            with self.subTest(code=code), self.assertRaises(ToolError) as caught:
                BraveSearch(credentials).search("ferry", count=1, deadline=started + seconds, cancel=event)
            self.assertEqual(caught.exception.code, code)
            self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(process._waiting, {})

    def test_process_stops_with_its_owner(self):
        credentials = Credentials({"fastmail": {"url": self.url, "token": SECRET}}, None)
        credentials.call("fastmail", "open", {}, seconds=20)
        reader = credentials._process._reader
        del credentials
        gc.collect()
        reader.join(10)  # It ends when the process on the other side has closed its output.
        self.assertFalse(reader.is_alive())


class CommandTests(CredentialCase):
    def jarvis(self, *arguments, stdin=""):
        done = subprocess.run([sys.executable, "-m", "jarvis", "--config", str(self.folder / "jarvis.toml"),
                               "credentials", *arguments], cwd=ROOT, input=stdin, capture_output=True, text=True,
                              timeout=60)
        self.assertNotIn(SECRET, done.stdout + done.stderr)
        return done

    def test_set_status_import_and_delete(self):
        config = self.config()
        self.assertEqual(json.loads(self.jarvis("status").stdout), {"fastmail": "not set", "brave": "not set"})
        self.assertEqual(self.jarvis("import", "fastmail").returncode, 1)
        self.assertEqual(self.jarvis("set", "fastmail", stdin="two words\n").returncode, 1)
        self.assertEqual(self.jarvis("set", "fastmail", stdin=SECRET + "\n").returncode, 0)
        self.assertEqual(json.loads(self.jarvis("status").stdout)["fastmail"], "stored")
        self.assertIn("Boiler service", FastmailMcpClient.from_config(config).search())
        self.assertEqual(json.loads(self.jarvis("delete", "fastmail").stdout), {"fastmail": "deleted", "now": "not set"})

        os.environ["FASTMAIL_MCP_TOKEN"] = SECRET
        self.assertIn("FASTMAIL_MCP_TOKEN", json.loads(self.jarvis("import", "fastmail").stdout)["next"])
        del os.environ["FASTMAIL_MCP_TOKEN"]
        self.assertIn("Boiler service", FastmailMcpClient.from_config(config).search())

    def test_empty_inline_token_is_refused(self):
        with self.assertRaises(JarvisError):
            self.config('token = " "\n')


if __name__ == "__main__":
    unittest.main()
