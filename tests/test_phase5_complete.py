"""Phase 5 verification tests: interactive Chrome actions, session persistence, mid-turn steering,
subfolder AGENTS.md loading, always-allow rules, Ollama envelope compaction, CLI UX, and Desktop Chat Code mode.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from jarvis.agent_cli import _colorize_diff, _run_turn_cancellable, register
from jarvis.agent_loop import CodingAgent
from jarvis.agent_session import list_agent_sessions, load_agent_session
from jarvis.agent_vision import BrowserTabInspector
from jarvis.chrome_dev_bridge import ChromeDevBridge
from jarvis.config import Config
from jarvis.runtime import Llama, Result
from jarvis.runtime_controller import RuntimeController
from jarvis.runtime_events import (
    RunCompletedEvent,
    RunStartedEvent,
    SteeringAppliedEvent,
    TokenDeltaEvent,
)
from jarvis.state import State
from jarvis.prompt_boundary import untrusted_message
from jarvis.taint import Approval
from tests.baseline import ROOT


def _tc(call_id: str, name: str, arguments: str, index: int = 0) -> dict:
    return {"index": index, "id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class _ScriptedLlama(Llama):
    """Minimal scripted Llama stub for deterministic CodingAgent loop tests."""

    def __init__(self, endpoint, replies: list[Result], *, on_call=None):
        super().__init__(endpoint, 30.0, 24576)
        self._replies = list(replies)
        self._on_call = on_call
        self.calls: list[list[dict]] = []

    def generate(self, messages, mode_name, mode, on_text=None, cancel_after_first=False, **kwargs):
        self.calls.append([dict(m) for m in messages])
        if self._on_call is not None:
            self._on_call(len(self.calls), messages)
        reply = self._replies.pop(0)
        if on_text is not None and reply.text and not reply.tool_calls:
            on_text(reply.text)
        return reply


def _make_config(state_dir: Path) -> Config:
    base_cfg = Config.load(ROOT / "jarvis.toml")
    return replace(base_cfg, state_dir=state_dir, context=24576)


class _FakeDevBridge(ChromeDevBridge):
    """In-memory ChromeDevBridge stand-in that replies immediately to commands."""

    def __init__(self):
        super().__init__()
        self.record_heartbeat()
        self.invocations: list[tuple[str, dict]] = []

    def dispatch(self, action: str, params=None, *, timeout: float = 15.0, cancel=None):
        payload = dict(params or {})
        self.invocations.append((action, payload))
        if action == "reload_tab":
            return {"ok": True, "reloaded": True, "tab": {"id": 7, "url": "http://localhost:3000/"}}
        if action == "browser_navigate":
            return {"ok": True, "navigated": True, "tab": {"id": 7, "url": payload.get("url", "")}}
        if action == "browser_click":
            return {"ok": True, "clicked": True, "selector": payload.get("selector", "")}
        if action == "browser_type":
            return {"ok": True, "typed": True, "selector": payload.get("selector", ""), "length": len(payload.get("text", ""))}
        return {"ok": True}


class Phase5CompleteTests(unittest.TestCase):
    def test_interactive_browser_actions_respect_plan_and_approval_gates(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            state_dir = Path(tmp) / "state"
            cfg = _make_config(state_dir)
            state = State(state_dir / "jarvis.sqlite3", cfg.project)
            bridge = _FakeDevBridge()
            inspector = BrowserTabInspector(bridge, cfg, runtime=None)

            # Plan mode: reload_browser_tab allowed, browser_click blocked
            runtime_plan = _ScriptedLlama(
                cfg.endpoints["llama"],
                [
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c1", "reload_browser_tab", '{"tab_id": 7}'),
                    ]),
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c2", "browser_click", '{"selector": "#submit"}'),
                    ]),
                    Result(text="Checked browser in plan mode.", finish_reason="stop"),
                ],
            )
            agent_plan = CodingAgent(
                cfg, state, runtime_plan, root,
                permission_mode="plan",
                browser_inspector=inspector,
                enable_web=False,
                auto_save_session=False,
            )
            try:
                res = agent_plan.run("Reload and click submit")
                self.assertEqual(res.tool_calls[0], {"tool": "reload_browser_tab", "status": "ok"})
                self.assertEqual(res.tool_calls[1], {"tool": "browser_click", "status": "plan_mode"})
                self.assertEqual([a for a, _ in bridge.invocations], ["reload_tab"])
            finally:
                agent_plan.close()

            # Ask mode: mutating browser actions require confirm() approval
            bridge.invocations.clear()
            asked = []

            def confirm_browser(req):
                asked.append(req.tool)
                return req.tool != "browser_navigate"

            runtime_ask = _ScriptedLlama(
                cfg.endpoints["llama"],
                [
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c1", "browser_navigate", '{"url": "http://localhost:3000/app"}'),
                    ]),
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c2", "browser_click", '{"selector": "button.save"}'),
                    ]),
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c3", "browser_type", '{"selector": "input.name", "text": "demo"}'),
                    ]),
                    Result(text="Done.", finish_reason="stop"),
                ],
            )
            agent_ask = CodingAgent(
                cfg, state, runtime_ask, root,
                permission_mode="ask",
                confirm=confirm_browser,
                browser_inspector=inspector,
                enable_web=False,
                auto_save_session=False,
            )
            try:
                res = agent_ask.run("Navigate, click, and type")
                self.assertEqual(asked, ["browser_navigate", "browser_click", "browser_type"])
                self.assertEqual(res.tool_calls[0]["status"], "confirmation_denied")
                self.assertEqual(res.tool_calls[1]["status"], "ok")
                self.assertEqual(res.tool_calls[2]["status"], "ok")
                # Each action first asks the page what it would reach, for the approval card.
                self.assertEqual([a for a, _ in bridge.invocations],
                                 ["describe_target", "browser_click", "describe_target", "browser_type"])
            finally:
                agent_ask.close()

    def test_session_persistence_resume_and_secret_scrubbing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            state_dir = Path(tmp) / "state"
            cfg = _make_config(state_dir)
            state = State(state_dir / "jarvis.sqlite3", cfg.project)

            runtime = _ScriptedLlama(
                cfg.endpoints["llama"],
                [Result(text="Saved note without leaking sk-secret1234567890abcdef1234567890.", finish_reason="stop")],
            )
            agent = CodingAgent(
                cfg, state, runtime, root,
                permission_mode="ask",
                enable_web=False,
                auto_save_session=True,
            )
            try:
                agent.always_allow.add("edit_file")
                agent.run("Remember this context")
                sid = agent.session_id
            finally:
                agent.close()

            sessions = list_agent_sessions(state_dir, workspace_root=root)
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["session_id"], sid)

            raw = load_agent_session(state_dir, "last", workspace_root=root)
            serialized = str(raw)
            self.assertNotIn("sk-secret1234567890abcdef1234567890", serialized)
            self.assertIn("edit_file", raw["always_allow"])

            agent2 = CodingAgent(
                cfg,
                state,
                _ScriptedLlama(cfg.endpoints["llama"], [Result(text="Resumed ok.", finish_reason="stop")]),
                root,
                permission_mode="ask",
                enable_web=False,
                auto_save_session=False,
            )
            try:
                agent2.resume_session("last")
                self.assertEqual(agent2.session_id, sid)
                self.assertIn("edit_file", agent2.always_allow)
                self.assertGreaterEqual(len(agent2.messages), 3)
            finally:
                agent2.close()

    def test_mid_turn_steering_injected_between_steps(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            (root / "a.txt").write_text("hello\n", encoding="utf-8")
            state_dir = Path(tmp) / "state"
            cfg = _make_config(state_dir)
            state = State(state_dir / "jarvis.sqlite3", cfg.project)
            events: list[dict] = []

            agent_ref: list[CodingAgent] = []

            def on_call(idx, _msgs):
                if idx == 1 and agent_ref:
                    agent_ref[0].steer("Actually keep it short.")

            runtime = _ScriptedLlama(
                cfg.endpoints["llama"],
                [
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c1", "read_file", '{"path": "a.txt"}'),
                    ]),
                    Result(text="Short answer.", finish_reason="stop"),
                ],
                on_call=on_call,
            )

            agent = CodingAgent(
                cfg, state, runtime, root,
                permission_mode="plan",
                enable_web=False,
                auto_save_session=False,
                on_event=events.append,
            )
            agent_ref.append(agent)
            try:
                res = agent.run("Inspect a.txt")
                self.assertEqual(res.text, "Short answer.")
                self.assertTrue(any(e.get("type") == "steered" for e in events))
                second_call_msgs = runtime.calls[1]
                self.assertTrue(
                    any("Actually keep it short." in str(m.get("content", "")) for m in second_call_msgs),
                    "Steered redirect message must be present before step 2",
                )
            finally:
                agent.close()

    def test_dynamic_subfolder_rules_without_mutating_system_prompt(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            sub = root / "pkg" / "nested"
            sub.mkdir(parents=True)
            (root / "pkg" / "AGENTS.md").write_text("Always return pure functions in pkg/.", encoding="utf-8")
            (sub / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            state_dir = Path(tmp) / "state"
            cfg = _make_config(state_dir)
            state = State(state_dir / "jarvis.sqlite3", cfg.project)

            runtime = _ScriptedLlama(
                cfg.endpoints["llama"],
                [
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c1", "read_file", '{"path": "pkg/nested/calc.py"}'),
                    ]),
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c2", "read_file", '{"path": "pkg/nested/calc.py"}'),
                    ]),
                    Result(text="Read calc.py.", finish_reason="stop"),
                ],
            )
            agent = CodingAgent(
                cfg, state, runtime, root,
                permission_mode="plan",
                enable_web=False,
                auto_save_session=False,
            )
            try:
                original_sys = agent.messages[0]["content"]
                agent.run("Read calc.py twice")
                self.assertEqual(agent.messages[0]["content"], original_sys)
                tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
                self.assertEqual(len(tool_msgs), 2)
                self.assertIn("Always return pure functions in pkg/.", tool_msgs[0]["content"])
                self.assertNotIn("Always return pure functions in pkg/.", tool_msgs[1]["content"])
            finally:
                agent.close()

    def test_always_allow_session_rules(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            (root / "demo.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
            state_dir = Path(tmp) / "state"
            cfg = _make_config(state_dir)
            state = State(state_dir / "jarvis.sqlite3", cfg.project)

            prompts = []

            def confirm_always(req):
                prompts.append(req.tool)
                return Approval(changes={"always": True})

            runtime = _ScriptedLlama(
                cfg.endpoints["llama"],
                [
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c0", "read_file", '{"path": "demo.py"}'),
                    ]),
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c1", "edit_file", '{"path": "demo.py", "before": "a = 1", "after": "a = 10"}'),
                    ]),
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c2", "edit_file", '{"path": "demo.py", "before": "b = 2", "after": "b = 20"}'),
                    ]),
                    Result(text="Updated both.", finish_reason="stop"),
                ],
            )
            agent = CodingAgent(
                cfg, state, runtime, root,
                permission_mode="ask",
                confirm=confirm_always,
                enable_web=False,
                verify_stop_hooks=False,
                auto_save_session=False,
            )
            try:
                agent.run("Update a and b")
                self.assertEqual(prompts, ["edit_file"], "Second edit_file must be auto-approved via always_allow")
                self.assertIn("edit_file", agent.always_allow)
                self.assertEqual((root / "demo.py").read_text(encoding="utf-8"), "a = 10\nb = 20\n")
            finally:
                agent.close()

    def test_compact_shrinks_ollama_user_envelope_tool_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            state_dir = Path(tmp) / "state"
            cfg = _make_config(state_dir)
            state = State(state_dir / "jarvis.sqlite3", cfg.project)
            agent = CodingAgent(
                cfg, state, _ScriptedLlama(cfg.endpoints["llama"], []), root,
                permission_mode="plan",
                enable_web=False,
                auto_save_session=False,
            )
            try:
                agent.messages.append({"role": "user", "content": "Genuine user message " + ("x" * 1000)})
                agent.messages.append(
                    untrusted_message(
                        {"content": "A" * 1500},
                        source="file",
                        label="Untrusted tool output from read_file (JSON data):",
                    )
                )
                for i in range(6):
                    agent.messages.append({"role": "assistant", "content": f"step {i}"})

                compacted = agent.compact(keep_recent=4)
                self.assertEqual(compacted, 1)
                self.assertIn("Genuine user message", agent.messages[1]["content"])
                self.assertIn("Compacted earlier envelope tool result", agent.messages[2]["content"])
            finally:
                agent.close()

    def test_cli_colorize_diff_and_turn_cancel(self):
        sample = "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new"
        colored = _colorize_diff(sample, color=True)
        self.assertIn("\x1b[32m+new\x1b[0m", colored)
        self.assertIn("\x1b[31m-old\x1b[0m", colored)
        self.assertEqual(_colorize_diff(sample, color=False), sample)

        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers()
        register(sub)
        parsed = parser.parse_args(["agent", ".", "--resume", "last", "--no-save"])
        self.assertEqual(parsed.resume, "last")
        self.assertTrue(parsed.no_save)

        fake_agent = SimpleNamespace(cancel=threading.Event())

        def interrupt_run(_goal, on_text=None):
            raise KeyboardInterrupt()

        fake_agent.run = interrupt_run
        canceled, result = _run_turn_cancellable(fake_agent, "hello")  # type: ignore[arg-type]
        self.assertTrue(canceled)
        self.assertIsNone(result)
        self.assertFalse(fake_agent.cancel.is_set(), "Cancel event should be reset for the next REPL turn")

    def test_submit_coding_agent_chat_surface_and_steering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            (root / "notes.txt").write_text("v1\n", encoding="utf-8")
            state_dir = Path(tmp) / "state"
            cfg = _make_config(state_dir)
            state = State(state_dir / "jarvis.sqlite3", cfg.project)
            events = []
            done = threading.Event()
            handle_box = []

            def on_event(ev):
                events.append(ev)
                if isinstance(ev, RunCompletedEvent):
                    done.set()

            def on_call(idx, _msgs):
                if idx == 1 and handle_box:
                    handle_box[0].steering.add("m1", "Keep response to one line.")

            runtime = _ScriptedLlama(
                cfg.endpoints["llama"],
                [
                    Result(text="", finish_reason="tool_calls", tool_calls=[
                        _tc("c1", "read_file", '{"path": "notes.txt"}'),
                    ]),
                    Result(text="Read notes.txt cleanly.", finish_reason="stop"),
                ],
                on_call=on_call,
            )

            controller = RuntimeController(sink=on_event, flush_interval_ms=5)
            try:
                task_id = state.create("admin", "Chat coding test")
                handle = controller.submit_coding_agent(
                    cfg, state, runtime, root, "Read notes.txt",
                    permission_mode="plan",
                    surface_kind="chat",
                    task_id=task_id,
                    enable_vision=False,
                    auto_save_session=False,
                )
                handle_box.append(handle)
                self.assertTrue(done.wait(timeout=10.0), "Chat coding agent run timed out")
            finally:
                controller.shutdown()

            started = [e for e in events if isinstance(e, RunStartedEvent)]
            self.assertTrue(started and started[0].kind == "chat")
            self.assertEqual(started[0].task_id, task_id)
            self.assertTrue(any(isinstance(e, TokenDeltaEvent) for e in events))
            self.assertTrue(any(isinstance(e, SteeringAppliedEvent) and e.message_ids == ("m1",) for e in events))
            completed = [e for e in events if isinstance(e, RunCompletedEvent)]
            self.assertTrue(completed and "Read notes.txt cleanly." in completed[0].text)

    def test_workspace_vm_chrome_polling_emits_only_on_flip(self):
        from jarvis.qml_bridge.workspace_vm import WorkspaceVM

        bridge = ChromeDevBridge()
        fake_ctx = SimpleNamespace(bridge_server=SimpleNamespace(dev_bridge=bridge))
        vm = WorkspaceVM(context=None, app_state=None, chat_vm=None)
        vm._context = fake_ctx
        vm._chrome_dev_connected = vm.chromeDevConnected
        emits = []
        vm.codeEditChanged.connect(lambda: emits.append(vm.chromeDevConnected))

        vm._poll_chrome_dev_status()
        self.assertEqual(emits, [])
        bridge.record_heartbeat()
        vm._poll_chrome_dev_status()
        vm._poll_chrome_dev_status()
        self.assertEqual(emits, [True])


if __name__ == "__main__":
    unittest.main()
