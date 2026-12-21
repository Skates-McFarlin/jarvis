"""Unit tests for Layer 3 workflow trace capture, sanitization, and outcome semantics."""

from __future__ import annotations

import ast
import json
import sqlite3
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from jarvis.config import COMPACT_HARNESS, EXPANDED_HARNESS, Config, Endpoint, Mode
from jarvis.routing import Route
from jarvis.runtime import Result
from jarvis.skill_traces import (
    completed_traces_for_intent,
    list_workflow_traces,
    normalize_intent_signature,
    summarize_arguments,
    summarize_output,
)
from jarvis.state import State
from jarvis.tool_flow import Receipt, ToolFlow
from jarvis.tool_schema import ToolError


class _FakeRuntime:
    """Deterministic fake LLM runtime for testing compact and expanded ToolFlow runs."""

    def __init__(self, *replies):
        self._replies = list(replies)
        self.calls: list[list[dict]] = []

    def generate(self, messages, mode_name, mode, on_text=None, **kwargs):
        self.calls.append(messages)
        if not self._replies:
            raise AssertionError("FakeRuntime ran out of scripted replies.")
        item = self._replies.pop(0)
        if callable(item):
            item = item(messages, kwargs)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, Result):
            reply = item
        else:
            reply = Result(text=str(item), finish_reason="stop", chunks=1)
        if on_text is not None and reply.text and not reply.canceled:
            on_text(reply.text)
        return reply


class _FakeMcp:
    """Minimal fake MCP manager exposing one read-only browser-like tool."""

    has_resources = False
    has_servers = True

    def __init__(self, payload: str):
        self.payload = payload

    def is_allowed_tool(self, server: str, tool: str) -> bool:
        return server == "demo" and tool == "fetch_items"

    def is_read_only_tool(self, server: str, tool: str) -> bool:
        return True

    def is_browser_server(self, server: str) -> bool:
        return False

    def taint_sources(self, server: str) -> tuple[str, ...]:
        return ("mcp",)

    def call_tool(self, server: str, tool: str, arguments: dict, cancel=None) -> str:
        return self.payload


class _FakeFastmail:
    """Minimal fake Fastmail client for testing email trace sanitization."""

    def __init__(self, search_text: str, email_body: str):
        self.search_text = search_text
        self.email_body = email_body

    def search(self, query: str, limit: int) -> str:
        return self.search_text

    def read(self, query: str) -> str:
        return self.email_body

    def create_draft(self, *, to, cc, bcc, subject, body, body_format="markdown"):
        return "draft-fake-1"


def _make_config(folder: Path, *, expanded: bool = False, extra_tools: dict | None = None) -> Config:
    tools = {
        "source_root": str(folder / "sources"),
        "draft_root": str(folder / "drafts"),
        "clipboard_read": True,
        "clipboard_write": True,
        "clipboard_fixture": str(folder / "clipboard.txt"),
    }
    if extra_tools:
        tools.update(extra_tools)
    return Config(
        state_dir=folder / "state",
        fixtures_dir=folder / "fixtures",
        backend="llama",
        project="demo",
        context=8192,
        timeout_seconds=10.0,
        max_history_pairs=4,
        max_prompt_bytes=16000,
        endpoints={"llama": Endpoint("http://127.0.0.1:8080", "fake-model")},
        modes={
            "fast": Mode(512, 0.0, 0.9, 20, None),
            "thinking": Mode(512, 0.0, 0.9, 20, None),
        },
        hardware={},
        tools=tools,
        config_dir=folder,
        search={"automatic": False, "provider": "off"},
        harness=EXPANDED_HARNESS if expanded else COMPACT_HARNESS,
    )


class SkillTracesSchemaAndBoundaryTests(unittest.TestCase):
    def test_zero_gui_imports_in_skill_traces(self):
        path = Path(__file__).resolve().parent.parent / "jarvis" / "skill_traces.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        forbidden = {"PySide6", "PyQt5", "PyQt6", "qasync"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

    def test_state_creates_workflow_traces_table_and_indexes(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        state = State(tmp / "state.db", "demo")
        with state.transaction("BEGIN") as db:
            cols = {row["name"] for row in db.execute("PRAGMA table_info(workflow_traces)").fetchall()}
            indexes = {
                row["name"]: [
                    info["name"]
                    for info in db.execute(f"PRAGMA index_info({row['name']})").fetchall()
                ]
                for row in db.execute("PRAGMA index_list(workflow_traces)").fetchall()
            }
        expected_cols = {
            "id", "project", "run_id", "task_id", "intent_signature", "harness_tier",
            "steps_json", "step_count", "outcome", "taint_sources_json", "duration_ms", "created_at",
        }
        self.assertTrue(expected_cols <= cols, cols)
        self.assertIn(["project", "intent_signature", "outcome"], indexes.values())
        self.assertIn(["project", "created_at"], indexes.values())

    def test_delete_task_cleans_up_workflow_traces(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        cfg = _make_config(tmp, expanded=False)
        (tmp / "sources").mkdir()
        (tmp / "sources" / "brief.txt").write_text("Short factual brief.", encoding="utf-8")
        state = State(cfg.state_dir / "state.db", cfg.project)
        task_id = state.create("admin", "Disposable task")
        runtime = _FakeRuntime(
            '{"action":"file_read","arguments":{"path":"brief.txt"}}',
            "The brief is ready.",
        )
        flow = ToolFlow(cfg, state, runtime)
        flow.ask(task_id, "Read brief.txt", "fast", "envelope", None)
        self.assertEqual(len(list_workflow_traces(state)), 1)
        state.delete_task(task_id)
        self.assertEqual(list_workflow_traces(state), [])


class IntentSignatureNormalizationTests(unittest.TestCase):
    def test_structurally_equivalent_requests_match(self):
        a = normalize_intent_signature(
            "Please read C:\\Users\\sample\\sources\\report_q1.txt and save a draft to summary_2026.md?"
        )
        b = normalize_intent_signature(
            "Can you read notes.txt and save a draft to drafts/out.md"
        )
        self.assertEqual(a, b)
        self.assertIn("<file:.txt>", a)
        self.assertIn("<file:.md>", a)
        self.assertNotIn("sample", a)
        self.assertNotIn("report_q1", a)
        self.assertNotIn("summary_2026", a)
        # Normalization must be idempotent.
        self.assertEqual(normalize_intent_signature(a), a)

    def test_secrets_emails_urls_quotes_and_dates_are_stripped(self):
        raw = (
            "Search emails from alice@example.test about \"Quarterly Plan\" "
            "after:2026-01-15 with api_key=sk-secret00000000000000 "
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig123 "
            "and check https://private.example.test/api?token=ghp_00000000000000000000"
        )
        sig = normalize_intent_signature(raw)
        for forbidden in (
            "alice@example.test",
            "Quarterly Plan",
            "2026-01-15",
            "sk-secret",
            "eyJhbGci",
            "ghp_",
            "private.example.test",
        ):
            self.assertNotIn(forbidden.casefold(), sig.casefold())
        self.assertIn("<email>", sig)
        self.assertIn("<text>", sig)
        self.assertIn("after:<date>", sig)
        self.assertIn("<secret>", sig)
        self.assertIn("<url>", sig)

    def test_contractions_and_empty_fallback(self):
        sig = normalize_intent_signature("Don't overwrite notes.md; compare leads.csv with exclusions.csv")
        self.assertIn("don't", sig)
        self.assertIn("<file:.md>", sig)
        self.assertIn("<file:.csv>", sig)
        self.assertEqual(
            normalize_intent_signature("", fallback_tools=("file_read", "draft_create")),
            "workflow:file_read+draft_create",
        )


class WorkflowTraceCaptureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        self.sources = self.tmp / "sources"
        self.drafts = self.tmp / "drafts"
        self.sources.mkdir()
        self.drafts.mkdir()
        (self.tmp / "clipboard.txt").write_text("CLIPBOARD_SENTINEL_SECRET_991", encoding="utf-8")

    def test_multi_step_read_then_write_records_ordered_sanitized_trace(self):
        cfg = _make_config(self.tmp, expanded=True)
        state = State(cfg.state_dir / "state.db", cfg.project)
        task_id = state.create("admin", "Multi-step trace")
        (self.sources / "brief.txt").write_text(
            "FILE_SECRET_BODY_ALPHA sk-testsecret123456789012\nLine two content.",
            encoding="utf-8",
        )
        runtime = _FakeRuntime(
            '{"action":"file_read","arguments":{"path":"brief.txt"}}',
            json.dumps({
                "action": "draft_create",
                "arguments": {
                    "name": "summary.md",
                    "content": "DRAFT_SECRET_BODY_BETA alice@example.test",
                },
            }),
        )
        fake_events = SimpleNamespace(run_id="run-multi-001", tool_progress=lambda **kw: None)
        flow = ToolFlow(cfg, state, runtime, on_event=fake_events, confirm=lambda req: True)
        route = Route(("file_read", "draft_create"), None, "propose")

        receipt = flow.ask(
            task_id,
            "Read brief.txt and save a summary draft to summary.md",
            "fast",
            "envelope",
            None,
            route=route,
        )
        self.assertIsInstance(receipt, Receipt)
        self.assertEqual(receipt.status, "created")

        traces = list_workflow_traces(state)
        self.assertEqual(len(traces), 1)
        trace = traces[0]
        self.assertEqual(trace["run_id"], "run-multi-001")
        self.assertEqual(trace["task_id"], task_id)
        self.assertEqual(trace["harness_tier"], "expanded")
        self.assertEqual(trace["outcome"], "completed")
        self.assertEqual(trace["step_count"], 2)
        self.assertEqual(trace["taint_sources"], ["file"])
        self.assertGreaterEqual(trace["duration_ms"], 0)
        self.assertEqual(
            trace["intent_signature"],
            normalize_intent_signature("Read other.txt and save a summary draft to out.md"),
        )

        steps = trace["steps"]
        self.assertEqual([s["tool"] for s in steps], ["file_read", "draft_create"])
        self.assertEqual(steps[0]["arguments"]["keys"], ["path"])
        self.assertEqual(steps[0]["arguments"]["safe_literals"]["path_ext"], ".txt")
        self.assertEqual(steps[0]["arguments"]["safe_literals"]["path_role"], "sources")
        self.assertEqual(steps[0]["output"]["format"], "text")
        self.assertGreater(steps[0]["output"]["source_chars"], 0)
        self.assertFalse(steps[0]["llm_synthesis_followed"])

        self.assertEqual(steps[1]["arguments"]["keys"], ["content", "name"])
        self.assertEqual(steps[1]["arguments"]["schema"]["content"]["type"], "str")
        self.assertEqual(steps[1]["arguments"]["safe_literals"]["name_ext"], ".md")
        self.assertEqual(steps[1]["arguments"]["safe_literals"]["name_role"], "drafts")
        self.assertFalse(steps[1]["llm_synthesis_followed"])

        raw_blob = trace["intent_signature"] + trace["steps_json"] + trace["taint_sources_json"]
        for secret in ("FILE_SECRET_BODY_ALPHA", "DRAFT_SECRET_BODY_BETA", "sk-testsecret", "alice@example.test"):
            self.assertNotIn(secret, raw_blob)

    def test_multi_step_reads_with_llm_synthesis_marks_synthesis_flag(self):
        cfg = _make_config(self.tmp, expanded=True)
        state = State(cfg.state_dir / "state.db", cfg.project)
        task_id = state.create("admin", "Multi-step synthesis")
        (self.sources / "notes.txt").write_text("SOURCE_PRIVATE_TEXT_111", encoding="utf-8")
        (self.drafts / "leads.csv").write_text(
            "name,email\nAcme,lead@example.test\nBeta,contact@example.test\n",
            encoding="utf-8",
        )
        runtime = _FakeRuntime(
            '{"action":"file_read","arguments":{"path":"notes.txt"}}',
            '{"action":"draft_read","arguments":{"path":"leads.csv"}}',
            '{"action":"none","arguments":{}}',
            "Synthesized comparison answer.",
        )
        flow = ToolFlow(cfg, state, runtime)
        route = Route(("file_read", "draft_read"), None, "propose")
        reply = flow.ask(task_id, "Read notes.txt and inspect leads.csv", "fast", "envelope", None, route=route)
        self.assertTrue(reply.usable)

        traces = list_workflow_traces(state)
        self.assertEqual(len(traces), 1)
        trace = traces[0]
        self.assertEqual(trace["outcome"], "completed")
        self.assertEqual(trace["step_count"], 2)
        self.assertEqual(trace["taint_sources"], ["file", "list"])
        steps = trace["steps"]
        self.assertEqual([s["tool"] for s in steps], ["file_read", "draft_read"])
        self.assertFalse(steps[0]["llm_synthesis_followed"])
        self.assertTrue(steps[1]["llm_synthesis_followed"])
        self.assertEqual(steps[1]["output"]["format"], "csv_preview")
        self.assertEqual(steps[1]["output"]["row_count"], 2)
        self.assertEqual(steps[1]["output"]["column_count"], 2)
        self.assertNotIn("SOURCE_PRIVATE_TEXT_111", trace["steps_json"])
        self.assertNotIn("lead@example.test", trace["steps_json"])

    def test_single_tool_structured_list_compare_and_batch_run_sanitization(self):
        cfg = _make_config(self.tmp, expanded=False)
        state = State(cfg.state_dir / "state.db", cfg.project)
        task_id = state.create("admin", "Structured single-tool workflows")
        (self.drafts / "prospects.csv").write_text(
            "name,email\nAlpha,a@example.test\nBeta,b@example.test\n",
            encoding="utf-8",
        )
        (self.drafts / "exclusions.csv").write_text(
            "email\na@example.test\n",
            encoding="utf-8",
        )
        runtime = _FakeRuntime(
            json.dumps({
                "action": "list_compare",
                "arguments": {
                    "file": "prospects.csv",
                    "other": "exclusions.csv",
                    "match_on": "email",
                    "keep": "non_matches",
                    "save_as": "filtered.csv",
                },
            }),
        )
        flow = ToolFlow(cfg, state, runtime, confirm=lambda req: True)
        route = Route(("list_compare",), None, "propose")
        receipt = flow.ask(
            task_id,
            "Compare prospects.csv with exclusions.csv keeping non_matches",
            "fast",
            "envelope",
            None,
            route=route,
        )
        self.assertEqual(receipt.status, "created")

        traces = list_workflow_traces(state)
        self.assertEqual(len(traces), 1)
        trace = traces[0]
        self.assertEqual(trace["harness_tier"], "compact")
        self.assertEqual(trace["outcome"], "completed")
        self.assertEqual(trace["step_count"], 1)
        literals = trace["steps"][0]["arguments"]["safe_literals"]
        self.assertEqual(literals["match_on"], "email")
        self.assertEqual(literals["keep"], "non_matches")
        self.assertEqual(literals["file_ext"], ".csv")
        self.assertEqual(literals["other_ext"], ".csv")
        self.assertEqual(literals["save_as_ext"], ".csv")
        self.assertEqual(literals["file_role"], "drafts")
        self.assertNotIn("a@example.test", trace["steps_json"])
        self.assertNotIn("b@example.test", trace["steps_json"])

        # Verify batch_run structural AST summary excludes raw script strings and secrets.
        script = (
            'for row in read_csv("prospects.csv"):\n'
            '    if row["email"]:\n'
            '        draft_create("out.md", "SECRET_TEMPLATE_TOKEN sk-0123456789abcdef1234")\n'
            'print("PRINTED_PRIVATE_LINE_777")\n'
        )
        batch_args = summarize_arguments(
            "batch_run",
            {"summary": "Send secret merge for alice@example.test", "script": script},
            source_root=self.sources,
            draft_root=self.drafts,
        )
        self.assertEqual(batch_args["safe_literals"]["batch_calls"], ["draft_create", "print", "read_csv"])
        self.assertEqual(batch_args["safe_literals"]["batch_file_exts"], [".csv", ".md"])
        self.assertEqual(batch_args["safe_literals"]["batch_loops"], 1)
        self.assertEqual(batch_args["safe_literals"]["batch_branches"], 1)
        serialized_batch = json.dumps(batch_args)
        for secret in ("SECRET_TEMPLATE_TOKEN", "sk-0123456789", "PRINTED_PRIVATE_LINE_777", "alice@example.test"):
            self.assertNotIn(secret, serialized_batch)

        batch_out = summarize_output(
            Receipt(
                "created",
                "batch_run",
                "out.md",
                summary="Created 1 draft",
                message="Created 1 draft.",
                output="PRINTED_PRIVATE_LINE_777\nsecond line",
            ),
            source_root=self.sources,
            draft_root=self.drafts,
        )
        self.assertTrue(batch_out["has_output"])
        self.assertEqual(batch_out["output_lines"], 2)
        self.assertEqual(batch_out["target_ext"], ".md")
        self.assertNotIn("PRINTED_PRIVATE_LINE_777", json.dumps(batch_out))

    def test_sanitization_of_mcp_email_and_clipboard_payloads(self):
        cfg = _make_config(self.tmp, expanded=True)
        state = State(cfg.state_dir / "state.db", cfg.project)
        task_id = state.create("admin", "Sanitization check")

        # 1. MCP call with JSON payload + sensitive arguments + safe flags.
        mcp_payload = json.dumps({
            "items": [
                {"id": "1", "body": "MCP_UNTRUSTED_WEB_BODY_888", "token": "ghp_11111111111111111111"},
                {"id": "2", "body": "MCP_SECOND_SECRET_999"},
            ],
            "next_page": "cursor-xyz",
        })
        runtime = _FakeRuntime(
            json.dumps({
                "action": "mcp_call",
                "arguments": {
                    "server": "demo",
                    "tool": "fetch_items",
                    "arguments": {
                        "api_key": "sk-mcpsecret0000000000000",
                        "body": "RAW_MCP_ARG_BODY_555",
                        "include_meta": True,
                        "limit": 5,
                    },
                },
            }),
            '{"action":"none","arguments":{}}',
            "MCP answer complete.",
        )
        flow = ToolFlow(cfg, state, runtime)
        flow.mcp = _FakeMcp(mcp_payload)
        flow.enabled.add("mcp_call")
        route = Route(("mcp_call",), None, "propose")
        reply = flow.ask(task_id, "Fetch items from MCP with api_key=sk-mcpsecret0000000000000", "fast", "envelope", None, route=route)
        self.assertTrue(reply.usable)

        # 2. Email search + email read via fake Fastmail.
        runtime_mail = _FakeRuntime(
            '{"action":"email_search","arguments":{"query":"from:alice@example.test in:sent is:unread","limit":3}}',
            '{"action":"email_read","arguments":{"query":"subject:SecretPlan"}}',
            '{"action":"none","arguments":{}}',
            "Email answer complete.",
        )
        flow_mail = ToolFlow(cfg, state, runtime_mail)
        flow_mail.fastmail = _FakeFastmail(
            search_text="EMAIL_SEARCH_RAW_444 from alice@example.test",
            email_body="EMAIL_BODY_RAW_SECRET_333 Bearer supersecrettoken12345",
        )
        flow_mail.enabled.update(("email_search", "email_read"))
        mail_route = Route(("email_search", "email_read"), None, "propose")
        mail_reply = flow_mail.ask(
            task_id,
            "Check sent emails from alice@example.test about SecretPlan",
            "fast",
            "envelope",
            None,
            route=mail_route,
        )
        self.assertTrue(mail_reply.usable)

        # 3. Direct clipboard_read & clipboard_write.
        flow_clip = ToolFlow(cfg, state, None, confirm=lambda req: True)
        flow_clip.direct(task_id, "clipboard_read", "{}", None)
        flow_clip.direct(
            task_id,
            "clipboard_write",
            json.dumps({"text": "CLIPBOARD_WRITE_SECRET_666 AKIA1234567890ABCDEF"}),
            "clip-write-1",
        )

        traces = list_workflow_traces(state)
        self.assertEqual(len(traces), 4)
        all_stored = "\n".join(
            t["intent_signature"] + t["steps_json"] + t["taint_sources_json"] for t in traces
        )
        for forbidden in (
            "MCP_UNTRUSTED_WEB_BODY_888",
            "MCP_SECOND_SECRET_999",
            "RAW_MCP_ARG_BODY_555",
            "sk-mcpsecret",
            "ghp_11111111111111111111",
            "EMAIL_SEARCH_RAW_444",
            "EMAIL_BODY_RAW_SECRET_333",
            "supersecrettoken",
            "alice@example.test",
            "SecretPlan",
            "CLIPBOARD_SENTINEL_SECRET_991",
            "CLIPBOARD_WRITE_SECRET_666",
            "AKIA1234567890ABCDEF",
        ):
            self.assertNotIn(forbidden, all_stored)

        # Verify structural metadata was preserved on MCP and Email traces.
        mcp_trace = next(t for t in traces if t["steps"][0]["tool"] == "mcp_call")
        mcp_step = mcp_trace["steps"][0]
        self.assertEqual(mcp_step["arguments"]["safe_literals"]["mcp_server"], "demo")
        self.assertEqual(mcp_step["arguments"]["safe_literals"]["mcp_tool"], "fetch_items")
        self.assertIs(mcp_step["arguments"]["safe_literals"]["arg_include_meta"], True)
        self.assertEqual(mcp_step["arguments"]["safe_literals"]["arg_limit"], 5)
        self.assertEqual(mcp_step["output"]["format"], "json_object")
        self.assertEqual(mcp_step["output"]["list_counts"], {"items": 2})

        mail_trace = next(t for t in traces if t["steps"][0]["tool"] == "email_search")
        self.assertEqual(mail_trace["step_count"], 2)
        self.assertEqual(
            mail_trace["steps"][0]["arguments"]["safe_literals"]["query_filters"],
            ["from", "in:sent", "is:unread"],
        )
        self.assertEqual(mail_trace["steps"][0]["arguments"]["safe_literals"]["limit"], 3)
        self.assertEqual(mail_trace["taint_sources"], ["email", "mcp"])

    def test_failed_and_canceled_runs_are_never_recorded_as_completed(self):
        cfg = _make_config(self.tmp, expanded=True)
        state = State(cfg.state_dir / "state.db", cfg.project)
        task_id = state.create("admin", "Failure and cancellation")
        (self.sources / "brief.txt").write_text("Brief content.", encoding="utf-8")

        # 1. Step 1 succeeds, step 2 denied by user -> recorded as 'failed', never 'completed'.
        runtime_deny = _FakeRuntime(
            '{"action":"file_read","arguments":{"path":"brief.txt"}}',
            '{"action":"draft_create","arguments":{"name":"out.md","content":"hello"}}',
        )
        flow_deny = ToolFlow(cfg, state, runtime_deny, confirm=lambda req: False)
        route = Route(("file_read", "draft_create"), None, "propose")
        with self.assertRaises(ToolError) as denied_exc:
            flow_deny.ask(task_id, "Read brief.txt and save out.md", "fast", "envelope", None, route=route)
        self.assertEqual(denied_exc.exception.code, "confirmation_denied")

        # 2. Step 1 succeeds, step 2 canceled via cancel event -> recorded as 'canceled', never 'completed'.
        cancel_ev = threading.Event()
        def _cancel_on_second_call(_messages, _kwargs):
            cancel_ev.set()
            return Result(text="", canceled=True, finish_reason=None)

        runtime_cancel = _FakeRuntime(
            '{"action":"file_read","arguments":{"path":"brief.txt"}}',
            _cancel_on_second_call,
        )
        flow_cancel = ToolFlow(cfg, state, runtime_cancel)
        with self.assertRaises(ToolError) as canceled_exc:
            flow_cancel.ask(
                task_id,
                "Read brief.txt and save out.md",
                "fast",
                "envelope",
                None,
                cancel=cancel_ev,
                route=route,
            )
        self.assertEqual(canceled_exc.exception.code, "canceled")

        # 3. Single-step compact read succeeds, then synthesis reply is canceled -> 'canceled'.
        cfg_compact = _make_config(self.tmp, expanded=False)
        runtime_compact_cancel = _FakeRuntime(
            '{"action":"file_read","arguments":{"path":"brief.txt"}}',
            Result(text="partial", canceled=True, finish_reason=None),
        )
        flow_compact = ToolFlow(cfg_compact, state, runtime_compact_cancel)
        reply = flow_compact.ask(task_id, "Read brief.txt", "fast", "envelope", None)
        self.assertTrue(reply.canceled)

        # 4. Step 0 fails before any tool executes (not_found) -> skipped, never 'completed'.
        runtime_missing = _FakeRuntime('{"action":"file_read","arguments":{"path":"missing.txt"}}')
        flow_missing = ToolFlow(cfg_compact, state, runtime_missing)
        with self.assertRaises(ToolError) as missing_exc:
            flow_missing.ask(task_id, "Read missing.txt", "fast", "envelope", None)
        self.assertEqual(missing_exc.exception.code, "not_found")

        # Verify ZERO 'completed' traces exist for any of these runs.
        self.assertEqual(list_workflow_traces(state, outcome="completed"), [])
        self.assertEqual(
            completed_traces_for_intent(state, normalize_intent_signature("Read brief.txt and save out.md")),
            [],
        )
        all_traces = list_workflow_traces(state)
        outcomes = [t["outcome"] for t in all_traces]
        self.assertEqual(outcomes.count("failed"), 1)
        self.assertEqual(outcomes.count("canceled"), 2)
        self.assertNotIn("completed", outcomes)

    def test_trace_logging_failure_never_breaks_chat_turn(self):
        cfg = _make_config(self.tmp, expanded=False)
        state = State(cfg.state_dir / "state.db", cfg.project)
        task_id = state.create("admin", "Resilient turn")
        (self.sources / "brief.txt").write_text("Brief content.", encoding="utf-8")
        runtime = _FakeRuntime(
            '{"action":"file_read","arguments":{"path":"brief.txt"}}',
            "Turn completed cleanly.",
        )
        flow = ToolFlow(cfg, state, runtime)
        with patch("jarvis.skill_traces.record_workflow_trace", side_effect=sqlite3.OperationalError("database is locked")):
            reply = flow.ask(task_id, "Read brief.txt", "fast", "envelope", None)
        self.assertTrue(reply.usable)
        self.assertEqual(reply.text, "Turn completed cleanly.")
        self.assertEqual(len(state.history(task_id)), 1)


if __name__ == "__main__":
    unittest.main()
