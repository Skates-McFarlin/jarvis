"""Phase 4 polish tests: fuzzy edit_file, instant syntax checks, live streaming, envelope fallback,
dynamic tool pruning, managed background processes, multi-turn desktop sessions, and coding eval harness.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path

from jarvis.agent_loop import CodingAgent
from jarvis.agent_shell import BackgroundProcessManager
from jarvis.chrome_dev_bridge import ChromeDevBridge
from jarvis.agent_vision import BrowserTabInspector
from jarvis.config import Config
from jarvis.runtime import Llama, Ollama, Result
from jarvis.runtime_controller import RuntimeController
from jarvis.runtime_events import RunCompletedEvent, TokenDeltaEvent
from jarvis.state import State
from jarvis.tool_schema import ToolError
from jarvis.workspace_tools import WorkspaceToolExecutor
from tests.baseline import ROOT
from tests.evals.coding_agent_eval import run_coding_eval


class _StreamingLlama(Llama):
    def __init__(self, endpoint, replies, *, chunks_per_text: tuple[str, ...] = ()) -> None:
        super().__init__(endpoint, 30.0, 24576)
        self._replies = iter(replies)
        self._chunks = chunks_per_text
        self.seen: list[dict] = []

    def generate(self, messages, mode_name, mode, on_text=None, cancel_after_first=False, **kwargs):
        self.seen.append({
            "messages": [dict(m) for m in messages],
            "tools": [t["function"]["name"] for t in (kwargs.get("tools") or ())],
            "envelope": kwargs.get("envelope"),
        })
        reply = next(self._replies)
        if on_text is not None and reply.text and not reply.tool_calls:
            for piece in (self._chunks or (reply.text,)):
                on_text(piece)
        return reply


class _FakeOllama(Ollama):
    def __init__(self, endpoint, replies) -> None:
        super().__init__(endpoint, 30.0, 24576)
        self._replies = iter(replies)
        self.seen: list[dict] = []

    def generate(self, messages, mode_name, mode, on_text=None, cancel_after_first=False, **kwargs):
        self.seen.append({"envelope": kwargs.get("envelope"), "tools": kwargs.get("tools")})
        return next(self._replies)


class Phase4WorkspaceEditAndSyntaxTests(unittest.TestCase):
    def test_fuzzy_indent_tolerant_edit_and_line_window_disambiguation(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        repo = temp / "repo"
        repo.mkdir()
        src = (
            "class Calc:\r\n"
            "    def first(self):\r\n"
            "        return 1\r\n"
            "\r\n"
            "    def second(self):\r\n"
            "        return 1\r\n"
        )
        (repo / "calc.py").write_bytes(src.encode("utf-8"))
        execu = WorkspaceToolExecutor(repo, threading.Event())
        execu.read_file("calc.py", 1, 50)

        # Model omits 4 leading spaces in `before` for a unique block -> fuzzy match re-indents cleanly!
        edit, diff_text = execu.preview_edit(
            "calc.py",
            "def first(self):\n    return 1",
            "def first(self):\n    return 42",
        )
        self.assertIn("+        return 42", diff_text)
        res = execu.apply_edit(edit)
        self.assertNotIn("syntax_warning", res)
        updated = (repo / "calc.py").read_bytes().decode("utf-8")
        self.assertIn("        return 42\r\n", updated)

        # Now create duplicate snippet and disambiguate with start_line/end_line.
        (repo / "dup.py").write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")
        execu.read_file("dup.py", 1, 10)
        with self.assertRaises(ToolError):
            execu.preview_edit("dup.py", "x = 1", "x = 9")
        edit2, _ = execu.preview_edit("dup.py", "x = 1", "x = 9", start_line=3, end_line=3)
        execu.apply_edit(edit2)
        self.assertEqual((repo / "dup.py").read_text(encoding="utf-8"), "x = 1\ny = 2\nx = 9\n")

    def test_instant_post_edit_syntax_diagnostics_for_python_json_toml(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        repo = temp / "repo"
        repo.mkdir()
        (repo / "broken.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
        execu = WorkspaceToolExecutor(repo, threading.Event())
        execu.read_file("broken.py", 1, 20)

        edit, _ = execu.preview_edit("broken.py", "def ok():", "def ok(:")
        res = execu.apply_edit(edit)
        self.assertIn("syntax_warning", res)
        self.assertEqual(res["syntax_warning"]["language"], "python")
        self.assertEqual(res["syntax_warning"]["line"], 1)

        op_json, _ = execu.preview_write("bad.json", '{"a": 1, }')
        res_json = execu.apply_write(op_json)
        self.assertEqual(res_json["syntax_warning"]["language"], "json")

        op_toml, _ = execu.preview_write("bad.toml", "[section\nx = 1\n")
        res_toml = execu.apply_write(op_toml)
        self.assertEqual(res_toml["syntax_warning"]["language"], "toml")


class Phase4AgentLoopAndDesktopSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.repo = self.temp / "repo"
        self.repo.mkdir()
        (self.repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        base_cfg = Config.load(ROOT / "jarvis.toml")
        self.config = replace(base_cfg, state_dir=self.temp / "state", context=24576)
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)

    def test_live_streaming_no_duplicate_and_dynamic_tool_pruning(self):
        bridge = ChromeDevBridge()  # Not connected yet!
        inspector = BrowserTabInspector(bridge, self.config)
        rt = _StreamingLlama(
            self.config.endpoints["llama"],
            [Result(text="Hello world!", finish_reason="stop")],
            chunks_per_text=("Hello ", "world!"),
        )
        # Compact context (16384) + offline Chrome -> chrome tools & redundant git tools pruned.
        compact_cfg = replace(self.config, context=16384)
        agent = CodingAgent(
            compact_cfg,
            self.state,
            rt,
            self.repo,
            permission_mode="ask",
            browser_inspector=inspector,
            enable_web=False,
        )
        streamed: list[str] = []
        res = agent.run("Say hi", on_text=streamed.append)
        self.assertEqual(res.text, "Hello world!")
        self.assertEqual(streamed, ["Hello ", "world!"])  # Streamed live once, never duplicated!
        tools0 = rt.seen[0]["tools"]
        self.assertNotIn("list_browser_tabs", tools0)
        self.assertNotIn("git_status", tools0)
        self.assertNotIn("check_background_process", tools0)

        # Once Chrome extension heartbeats, Chrome tools dynamically appear!
        bridge.record_heartbeat()
        rt2 = _StreamingLlama(self.config.endpoints["llama"], [Result(text="Ready.", finish_reason="stop")])
        agent.runtime = rt2
        agent.run("Check again")
        self.assertIn("inspect_browser_tab", rt2.seen[0]["tools"])

    def test_ollama_envelope_mode_and_llama_malformed_native_envelope_fallback(self):
        # 1. Ollama runs cleanly through JSON envelope mode!
        ollama = _FakeOllama(
            self.config.endpoints["ollama"],
            [
                Result(text='{"action":"read_file","arguments":{"path":"app.py"}}', finish_reason="stop"),
                Result(text='{"action":"final","response":"VALUE is 1."}', finish_reason="stop"),
            ],
        )
        agent = CodingAgent(self.config, self.state, ollama, self.repo, permission_mode="ask", enable_web=False)
        res = agent.run("What is VALUE in app.py?")
        self.assertEqual(res.text, "VALUE is 1.")
        self.assertIsNotNone(ollama.seen[0]["envelope"])

        # 2. Llama emits malformed native tool_calls -> recovers via one-shot envelope fallback!
        flaky_llama = _StreamingLlama(
            self.config.endpoints["llama"],
            [
                Result(finish_reason="tool_calls", tool_calls=[]),  # incomplete_proposal triggers fallback
                Result(text='{"action":"read_file","arguments":{"path":"app.py"}}', finish_reason="stop"),
                Result(text="Recovered and read VALUE=1.", finish_reason="stop"),
            ],
        )
        agent2 = CodingAgent(self.config, self.state, flaky_llama, self.repo, permission_mode="ask", enable_web=False)
        res2 = agent2.run("Read app.py")
        self.assertEqual(res2.text, "Recovered and read VALUE=1.")
        self.assertIsNotNone(flaky_llama.seen[1]["envelope"])

    def test_background_process_manager_and_agent_lifecycle(self):
        mgr = BackgroundProcessManager()
        try:
            started = mgr.start(
                "Write-Output 'server_ready_port_9999'; Start-Sleep -Seconds 30",
                self.repo,
                startup_wait=0.6,
            )
            self.assertTrue(started["running"])
            proc_id = started["id"]
            st = mgr.status(proc_id)
            self.assertTrue(st["running"])
            stopped = mgr.stop(proc_id)
            self.assertTrue(stopped["stopped"])
            self.assertEqual(mgr.list_processes(), [])
        finally:
            mgr.stop_all()

    def test_desktop_multi_turn_persistent_coding_agent_and_eval_harness(self):
        deltas: list[str] = []
        completed: list[RunCompletedEvent] = []
        done = threading.Event()

        def sink(ev):
            if isinstance(ev, TokenDeltaEvent):
                deltas.append(ev.text)
            elif isinstance(ev, RunCompletedEvent):
                completed.append(ev)
                done.set()

        controller = RuntimeController(sink=sink, flush_interval_ms=5)
        try:
            # Turn 1: read + edit VALUE = 1 -> VALUE = 2
            rt1 = _StreamingLlama(
                self.config.endpoints["llama"],
                [
                    Result(finish_reason="tool_calls", tool_calls=[{"index": 0, "id": "t1_0", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"app.py"}'}}]),
                    Result(finish_reason="tool_calls", tool_calls=[{"index": 0, "id": "t1_1", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"app.py","before":"VALUE = 1","after":"VALUE = 2"}'}}]),
                    Result(text="Set VALUE to 2.", finish_reason="stop"),
                ],
            )
            controller.submit_coding_agent(
                self.config, self.state, rt1, self.repo, "Set VALUE to 2",
                permission_mode="auto_edit", enable_vision=False, keep_alive=True,
            )
            self.assertTrue(done.wait(timeout=10.0))
            persistent_agent = completed[0].result["agent"]
            self.assertIn("Set VALUE to 2.", "".join(deltas))

            # Turn 2: follow-up on the SAME persistent agent modifies VALUE = 2 -> VALUE = 3 WITHOUT re-reading!
            done.clear()
            rt2 = _StreamingLlama(
                self.config.endpoints["llama"],
                [
                    Result(finish_reason="tool_calls", tool_calls=[{"index": 0, "id": "t2_0", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"app.py","before":"VALUE = 2","after":"VALUE = 3"}'}}]),
                    Result(text="Updated VALUE to 3.", finish_reason="stop"),
                ],
            )
            controller.submit_coding_agent(
                self.config, self.state, rt2, self.repo, "Now set it to 3",
                permission_mode="auto_edit", enable_vision=False,
                existing_agent=persistent_agent, keep_alive=True,
            )
            self.assertTrue(done.wait(timeout=10.0))
            self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), "VALUE = 3\n")
            persistent_agent.close()
        finally:
            controller.shutdown()

        # Verify reproducible coding eval harness passes 100% in harness mode!
        report = run_coding_eval(mode="harness")
        self.assertEqual(report["passed"], report["total"])
        self.assertEqual(report["pass_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
