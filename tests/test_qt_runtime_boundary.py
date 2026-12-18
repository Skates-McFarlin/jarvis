"""Targeted tests for Step 2A: runtime/Qt event boundary, backpressure, cancellation, and shutdown."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from PySide6.QtCore import QCoreApplication, QEventLoop, QThread

from jarvis.config import Config, Endpoint, Mode
from jarvis.qt_adapter import QtRuntimeAdapter
from jarvis.runtime import Result
from jarvis.runtime_events import (
    EventDispatcher,
    EventEmitter,
    PermissionRequestedEvent,
    PermissionResolvedEvent,
    PhaseChangedEvent,
    RunCanceledEvent,
    RunCompletedEvent,
    RunErrorEvent,
    RunStartedEvent,
    TokenDeltaEvent,
    ToolProgressEvent,
)
from jarvis.state import State
from jarvis.tool_flow import ToolFlow
from jarvis.turns import Turns


JARVIS_DIR = Path(__file__).resolve().parent.parent / "jarvis"
RUNTIME_MODULES = (
    "turns.py",
    "core.py",
    "runtime.py",
    "state.py",
    "tool_flow.py",
    "voice.py",
    "knowledge.py",
    "screen_review.py",
    "workspace.py",
    "desktop_turn.py",
    "runtime_events.py",
    "runtime_controller.py",
    "recovery.py",
    "run_store.py",
    "mail_triage.py",
    "memory_suggest.py",
    "sleep_queue.py",
    "sleep_cycle.py",
    "model_server.py",
    "exec_cli.py",
)


def _get_or_create_qt_app() -> QCoreApplication:
    app = QCoreApplication.instance()
    if app is None:
        app = QCoreApplication([])
    return app


def _process_until(app: QCoreApplication, predicate, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for Qt event condition.")
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.005)


def _make_config(folder: Path) -> Config:
    return Config(
        state_dir=folder / "state",
        fixtures_dir=folder / "fixtures",
        backend="llama",
        project="demo",
        context=4096,
        timeout_seconds=10.0,
        max_history_pairs=4,
        max_prompt_bytes=12000,
        endpoints={"llama": Endpoint("http://127.0.0.1:8080", "qwen3.5-9b")},
        modes={"fast": Mode(256, 0.2, 0.9, 20, None)},
        hardware={},
        tools={
            "source_root": str(folder / "sources"),
            "draft_root": str(folder / "drafts"),
            "roles": {"admin": ["file_read", "draft_create"], "marketing": ["file_read"]},
        },
        config_dir=folder,
        search={"automatic": False},
    )


class _StreamingRuntime:
    def __init__(self, chunks, *, delay: float = 0.0, gate: threading.Event | None = None):
        self.chunks = list(chunks)
        self.delay = delay
        self.gate = gate
        self.worker_threads: list[int] = []

    def generate(self, messages, mode_name, mode, on_text=None, cancel_after_first=False, **kwargs):
        cancel = kwargs.get("cancel")
        self.worker_threads.append(threading.get_ident())
        emitted = []
        for idx, chunk in enumerate(self.chunks):
            if cancel is not None and cancel.is_set():
                return Result(text="".join(emitted), canceled=True, finish_reason=None, chunks=len(emitted))
            if self.gate is not None and idx == 1:
                while not self.gate.is_set():
                    if cancel is not None and cancel.is_set():
                        return Result(text="".join(emitted), canceled=True, finish_reason=None, chunks=len(emitted))
                    time.sleep(0.01)
            emitted.append(chunk)
            if on_text is not None:
                on_text(chunk)
            if self.delay:
                time.sleep(self.delay)
        return Result(text="".join(emitted), finish_reason="stop", chunks=len(emitted))


class ImportBoundaryTests(unittest.TestCase):
    def test_zero_pyside6_or_qasync_imports_in_runtime_modules(self):
        forbidden = {"PySide6", "PyQt5", "PyQt6", "qasync"}
        for filename in RUNTIME_MODULES:
            path = JARVIS_DIR / filename
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden, f"{filename} imports forbidden module {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden, f"{filename} imports from forbidden module {node.module}")

    def test_qt_adapter_uses_no_qasync_qtimer_or_qtwidgets(self):
        path = JARVIS_DIR / "qt_adapter.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], {"qasync"})
                    self.assertFalse(alias.name.startswith("PySide6.QtWidgets"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotEqual(node.module.split(".")[0], "qasync")
                self.assertFalse(node.module.startswith("PySide6.QtWidgets"))
                for alias in node.names:
                    self.assertNotEqual(alias.name, "QTimer", "Qt adapter must not use UI-side QTimer polling.")


class QtRuntimeAdapterTests(unittest.TestCase):
    def setUp(self):
        self.app = _get_or_create_qt_app()
        self.tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = _make_config(self.tmpdir)
        self.state = State(self.config.state_dir, self.config.project)
        self.adapter = QtRuntimeAdapter(app=self.app, auto_connect_quit=False, flush_interval_ms=25.0)

    def tearDown(self):
        self.adapter.shutdown(timeout=3.0)

    def test_cross_thread_queued_delivery_and_monotonic_event_ids(self):
        task_id = self.state.create("admin", "Cross thread turn")
        runtime = _StreamingRuntime(["Hello ", "from ", "Qwen ", "3.5 9B."], delay=0.005)
        turns = Turns(self.config, self.state, runtime)

        gui_tid = threading.get_ident()
        slot_tids: list[int] = []
        slot_qthreads: list[QThread] = []
        received = []
        tokens = []
        completed = []

        def on_event(ev):
            slot_tids.append(threading.get_ident())
            slot_qthreads.append(QThread.currentThread())
            received.append(ev)

        self.adapter.event_received.connect(on_event)
        self.adapter.token_delta.connect(tokens.append)
        self.adapter.run_completed.connect(completed.append)

        handle = self.adapter.submit_turn(turns, task_id, "Say hello", online=False, tool_mode="off")
        _process_until(self.app, lambda: len(completed) == 1)

        # Inference ran off the GUI thread.
        self.assertTrue(runtime.worker_threads)
        self.assertTrue(all(tid != gui_tid for tid in runtime.worker_threads))

        # Every Qt signal slot executed on the GUI thread.
        self.assertTrue(slot_tids)
        self.assertTrue(all(tid == gui_tid for tid in slot_tids))
        self.assertTrue(all(qt is self.app.thread() for qt in slot_qthreads))

        # Stable turn_id/run_id and strictly increasing sequence numbers.
        self.assertTrue(all(ev.turn_id == handle.turn_id and ev.run_id == handle.run_id for ev in received))
        sequences = [ev.sequence for ev in received]
        self.assertEqual(sequences, sorted(sequences))
        self.assertEqual(len(sequences), len(set(sequences)))

        # Full streamed text matches and was persisted to State.
        self.assertIsInstance(received[0], RunStartedEvent)
        self.assertIsInstance(received[-1], RunCompletedEvent)
        streamed = "".join(ev.text for ev in tokens)
        self.assertIn("Hello from Qwen 3.5 9B.", streamed)
        history = self.state.history(task_id)
        self.assertEqual(len(history), 1)
        self.assertIn("Hello from Qwen 3.5 9B.", history[0]["final_text"])

    def test_token_coalescing_backpressure_and_lossless_control_events(self):
        received = []
        tokens = []
        tools = []
        completed = []

        self.adapter.event_received.connect(received.append)
        self.adapter.token_delta.connect(tokens.append)
        self.adapter.tool_progress.connect(tools.append)
        self.adapter.run_completed.connect(completed.append)

        def flood_worker(handle, emitter: EventEmitter, _permissions):
            emitter.run_started(kind="turn", prompt="fast local inference")
            for i in range(1000):
                emitter.token_delta(f"t{i} ")
            # Interleaved lossless tool event must flush prior tokens first and never be dropped.
            emitter.tool_progress("file_read", "execute", "running", "reading notes.md", tool_call_id="call-1")
            for i in range(1000, 2000):
                emitter.token_delta(f"t{i} ")
            emitter.tool_progress("file_read", "outcome", "read", "done", tool_call_id="call-1")
            emitter.run_completed(status="completed", text="done")

        self.adapter.submit_custom(flood_worker, kind="turn")
        _process_until(self.app, lambda: len(completed) == 1)

        # 2,000 token deltas coalesced into a small number of batched Qt deliveries.
        stats = self.adapter.controller.dispatcher.stats()
        self.assertEqual(stats.received_tokens, 2000)
        self.assertLess(len(tokens), 50)
        self.assertGreater(sum(ev.coalesced_count for ev in tokens), 1999)

        # Zero lost characters.
        expected_text = "".join(f"t{i} " for i in range(2000))
        self.assertEqual("".join(ev.text for ev in tokens), expected_text)

        # Lossless control events delivered in exact causal order.
        self.assertEqual(len(tools), 2)
        self.assertEqual(tools[0].tool_call_id, "call-1")
        self.assertEqual(tools[0].stage, "execute")
        self.assertEqual(tools[1].stage, "outcome")

        # Tokens emitted before the first ToolProgressEvent arrived before it.
        first_tool_idx = received.index(tools[0])
        before_tool_text = "".join(ev.text for ev in received[:first_tool_idx] if isinstance(ev, TokenDeltaEvent))
        self.assertEqual(before_tool_text, "".join(f"t{i} " for i in range(1000)))

    def test_bounded_queue_applies_explicit_backpressure(self):
        delivered = []

        def slow_sink(event):
            time.sleep(0.01)
            delivered.append(event)

        dispatcher = EventDispatcher(
            slow_sink,
            flush_interval_ms=20.0,
            max_queue_size=4,
            max_coalesced_chars=128,
        )
        emitter = EventEmitter(dispatcher.emit, turn_id="t1", run_id="r1")
        try:
            for i in range(12):
                emitter.phase_changed(f"phase-{i}")
            self.assertTrue(dispatcher.flush(timeout=3.0))
            stats = dispatcher.stats()
            self.assertGreater(stats.backpressure_waits, 0)
            self.assertEqual(len(delivered), 12)
        finally:
            self.assertTrue(dispatcher.close(drain=True, timeout=2.0))

    def test_mid_stream_cooperative_cancellation(self):
        task_id = self.state.create("admin", "Cancel mid-stream")
        gate = threading.Event()
        runtime = _StreamingRuntime(["First chunk ", "Second chunk ", "Third chunk"], gate=gate)
        turns = Turns(self.config, self.state, runtime)

        tokens = []
        canceled = []
        completed = []
        self.adapter.token_delta.connect(tokens.append)
        self.adapter.run_canceled.connect(canceled.append)
        self.adapter.run_completed.connect(completed.append)

        handle = self.adapter.submit_turn(turns, task_id, "Stream something long", online=False, tool_mode="off")
        _process_until(self.app, lambda: any("First chunk" in ev.text for ev in tokens))

        self.assertTrue(self.adapter.cancel_run(handle.run_id))
        _process_until(self.app, lambda: len(canceled) == 1)

        self.assertEqual(len(completed), 0)
        self.assertIsInstance(canceled[0], RunCanceledEvent)
        self.assertEqual(canceled[0].run_id, handle.run_id)
        # Canceled turn must not be saved as a completed history turn.
        self.assertEqual(self.state.history(task_id), [])

    def test_stop_reaches_a_turn_that_waits_for_the_database(self):
        self.adapter.controller.set_state(self.state)
        task_id = self.state.create("admin", "Busy database")
        runtime = _StreamingRuntime(["Too late"])
        turns = Turns(self.config, self.state, runtime)
        canceled, completed = [], []
        self.adapter.run_canceled.connect(canceled.append)
        self.adapter.run_completed.connect(completed.append)

        with self.state.transaction("BEGIN IMMEDIATE"):  # Another writer, such as a knowledge sync.
            began = time.monotonic()
            handle = self.adapter.submit_turn(turns, task_id, "Say hello", online=False, tool_mode="off")
            waited = time.monotonic() - began
            self.assertTrue(self.adapter.cancel_turn(handle.turn_id))
        _process_until(self.app, lambda: canceled or completed)
        _process_until(self.app, lambda: not self.adapter.active_runs())

        self.assertEqual((len(canceled), len(completed)), (1, 0))
        self.assertEqual(runtime.worker_threads, [])
        self.assertEqual(self.state.history(task_id), [])
        self.assertEqual(self.adapter.controller.journal.run(handle.run_id)["status"], "canceled")
        self.assertLess(waited, 0.5)  # The window must not freeze while the database is busy.

    def test_permission_checks_and_idempotency_preserved(self):
        # Role "marketing" is only allowed file_read, NOT draft_create.
        marketing_task = self.state.create("marketing", "Marketing task")
        admin_task = self.state.create("admin", "Admin task")
        flow = ToolFlow(self.config, self.state)

        errors = []
        completed = []
        perm_requests = []
        self.adapter.run_error.connect(errors.append)
        self.adapter.run_completed.connect(completed.append)
        self.adapter.permission_requested.connect(perm_requests.append)

        # 1. Existing role permission check still blocks disallowed tool.
        payload = json.dumps({"name": "note.md", "content": "hello"})
        self.adapter.submit_tool_action(flow, marketing_task, "draft_create", payload, intent_id="intent-deny-1")
        _process_until(self.app, lambda: len(errors) == 1)
        self.assertEqual(errors[0].code, "permission_denied")

        # 2. Gated tool approval + duplicate approval idempotency + ToolFlow tool_writes replay idempotency.
        self.adapter.submit_tool_action(
            flow, admin_task, "draft_create", payload,
            intent_id="intent-write-1", require_permission=True, summary="Create draft note.md",
        )
        _process_until(self.app, lambda: len(perm_requests) == 1)
        req_id = perm_requests[0].request_id
        self.assertTrue(self.adapter.approve_permission(req_id))
        # Duplicate resolution must be a safe no-op.
        self.assertFalse(self.adapter.approve_permission(req_id))
        self.assertFalse(self.adapter.deny_permission(req_id))
        _process_until(self.app, lambda: len(completed) == 1)
        self.assertEqual(completed[0].status, "created")

        # Replaying the exact same intent_id returns "replayed" (existing ToolFlow idempotency).
        self.adapter.submit_tool_action(flow, admin_task, "draft_create", payload, intent_id="intent-write-1")
        _process_until(self.app, lambda: len(completed) == 2)
        self.assertEqual(completed[1].status, "replayed")

    def test_permission_wait_unblocks_and_clean_about_to_quit_teardown(self):
        # Wire a fresh adapter directly to app.aboutToQuit to verify real Qt teardown path.
        quit_adapter = QtRuntimeAdapter(app=self.app, auto_connect_quit=True, flush_interval_ms=25.0, shutdown_timeout=3.0)
        perm_requests = []
        shutdown_reports = []
        worker_exited = threading.Event()
        worker_decision_holder = []

        quit_adapter.permission_requested.connect(perm_requests.append)
        quit_adapter.shutdown_completed.connect(shutdown_reports.append)

        def waiting_worker(handle, emitter: EventEmitter, permissions):
            emitter.run_started(kind="workspace", prompt="Needs approval")
            try:
                decision = permissions.request(
                    emitter,
                    tool="workspace_apply",
                    summary="Apply proposed edits",
                    tool_call_id="perm-call-1",
                    cancel=handle.cancel,
                )
                worker_decision_holder.append(decision)
                emitter.run_canceled(reason=decision.reason, tool_call_id="perm-call-1")
            finally:
                worker_exited.set()

        quit_adapter.submit_custom(waiting_worker, kind="workspace")
        _process_until(self.app, lambda: len(perm_requests) == 1)
        self.assertIsInstance(perm_requests[0], PermissionRequestedEvent)
        self.assertEqual(len(quit_adapter.active_runs()), 1)

        # Trigger Qt's aboutToQuit signal directly (same signal fired on QApplication exit).
        started = time.monotonic()
        self.app.aboutToQuit.emit()
        elapsed = time.monotonic() - started

        # Teardown must unblock the permission waiter, join the worker, and not deadlock.
        self.assertTrue(worker_exited.is_set())
        self.assertEqual(len(worker_decision_holder), 1)
        self.assertEqual(worker_decision_holder[0].decision, "canceled")
        self.assertEqual(len(shutdown_reports), 1)
        report = shutdown_reports[0]
        self.assertTrue(report.clean)
        self.assertEqual(report.alive_threads, ())
        self.assertEqual(report.unblocked_permissions, 1)
        self.assertGreaterEqual(report.joined_count, 1)
        self.assertLess(elapsed, 2.0)

        # Calling shutdown again is idempotent.
        second = quit_adapter.shutdown()
        self.assertIs(second, report)


if __name__ == "__main__":
    unittest.main()
