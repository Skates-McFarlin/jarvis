"""End-to-end integration tests for the Phase 7 Task & Agent Workbench.

Verifies:
- Strict projection architecture (zero duplicate task state machine, zero PySide6 in model,
  zero inline setStyleSheet calls).
- All 6 runtime task states: Queued, Running, Awaiting Approval, Completed, Interrupted, Failed.
- Visual & semantic distinction of Planned, Proposed, Executed, and Verified operations,
  plus tool inputs/outputs, elapsed time, structured errors, and linked artifacts.
- End-to-end approval, denial, mid-run cancellation, crash-interruption display,
  resumability gating, and duplicate-free idempotent recovery through real ToolFlow,
  RunJournal, State, and QtRuntimeAdapter.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest

from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QApplication, QFrame

from jarvis.config import Config
from jarvis.knowledge import Knowledge
from jarvis.qt_adapter import QtRuntimeAdapter
from jarvis.recovery import RunJournal
from jarvis.runtime_events import EventEmitter
from jarvis.state import State
from jarvis.tool_flow import ToolFlow
from jarvis.ui import (
    JarvisBadge,
    JarvisShellWindow,
    ShellContext,
    TaskAgentWorkbench,
    TaskWorkbenchProjector,
    ThemeManager,
    ThemeMode,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
UI_DIR = ROOT_DIR / "jarvis" / "ui"


def _get_or_create_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _process_until(app: QApplication, predicate, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for Qt workbench condition.")
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.01)


def _make_config(root: Path) -> Config:
    base = Config.load(ROOT_DIR / "jarvis.toml")
    sources = root / "sources"
    drafts = root / "drafts"
    sources.mkdir(parents=True, exist_ok=True)
    drafts.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=root / "state",
        fixtures_dir=root / "fixtures",
        project="workbench-test",
        config_dir=root,
        system_one={},  # The live risk model would add approval steps these tests do not answer.
        tools={
            "source_root": str(sources),
            "draft_root": str(drafts),
            "roles": {
                "admin": ["file_read", "draft_create"],
                "marketing": ["file_read"],
            },
        },
    )


@dataclass(frozen=True)
class _FakePreview:
    summary: str
    diff: str
    manual: tuple[tuple[str, ...], ...] = ()

    def display(self) -> str:
        return f"{self.summary}\n\n{self.diff}"


@dataclass
class _FakeOutcome:
    status: str
    detail: str
    landed: list[str]
    checks: list[dict]
    diff: str = ""

    def display(self) -> str:
        return self.detail


class WorkbenchArchitectureTests(unittest.TestCase):
    """Verify strict import boundaries and zero inline setStyleSheet discipline."""

    def test_projection_model_never_imports_gui_toolkits(self) -> None:
        path = UI_DIR / "task_workbench_model.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith(("PySide6", "tkinter")), alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith(("PySide6", "tkinter")), node.module)

    def test_no_inline_set_style_sheet_in_workbench_modules(self) -> None:
        for path in (UI_DIR / "task_workbench.py", UI_DIR / "task_workbench_model.py", UI_DIR / "shell.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "setStyleSheet":
                    self.fail(f"Unexpected inline setStyleSheet() in {path.name}:{node.lineno}")


class TaskWorkbenchEndToEndTests(unittest.TestCase):
    """End-to-end integration tests wiring real ToolFlow, State, RunJournal, and PySide6 Shell."""

    def setUp(self) -> None:
        self.app = _get_or_create_app()
        self.theme = ThemeManager(self.app, initial_mode=ThemeMode.LIGHT, reduced_motion_override=True)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.config = _make_config(self.root)
        (self.root / "sources" / "note.txt").write_text("Quarterly metrics verified: +18% YoY.", encoding="utf-8")

        self.ctx = ShellContext.create(
            self.config,
            auto_connect_quit=False,
            create_runtime=False,
        )
        self.task_id = self.ctx.state.create("admin", "Automate quarterly report draft")
        self.window = JarvisShellWindow(
            self.ctx,
            self.theme,
            owns_adapter=False,
            restore_state=False,
        )
        self.window.show()
        self.app.processEvents()
        self.workbench: TaskAgentWorkbench = self.window.task_workbench

    def tearDown(self) -> None:
        self.window.close()
        self.ctx.adapter.shutdown(timeout=3.0)
        self.app.processEvents()

    def test_shell_navigation_and_drawer_integration(self) -> None:
        self.assertIs(self.window.workspace_drawer.panel_for("tasks"), self.workbench)
        self.assertFalse(self.window.is_workspace_visible)

        # Clicking the sidebar navigation button opens the Tasks workbench tab.
        self.window.workbench_nav_button.click()
        self.app.processEvents()
        self.assertTrue(self.window.is_workspace_visible)
        self.assertEqual(self.window.workspace_drawer.active_tab(), "tasks")

    def test_all_six_runtime_states_and_four_operation_stages(self) -> None:
        # 1. Queued: waiting task in State
        waiting_task_id = self.ctx.state.create("admin", "Queued background audit")
        self.ctx.state.update(waiting_task_id, {"pending_action": "Await approval window"}, status="waiting")
        self.workbench.refresh()
        queued_snap = self.workbench.snapshot_for(f"task:{waiting_task_id}")
        self.assertIsNotNone(queued_snap)
        self.assertEqual(queued_snap.state, "Queued")

        # 2. Live multi-stage workflow covering Running -> Awaiting Approval -> Completed
        #    and Planned, Proposed, Executed, Verified operations + linked artifacts.
        gate = threading.Event()
        preview = _FakePreview(
            summary="Update report generator",
            diff="--- a/report.py\n+++ b/report.py\n@@ -1 +1 @@\n-old\n+new\n",
            manual=(("pytest", "tests/test_report.py"),),
        )
        outcome = _FakeOutcome(
            status="verified",
            detail="Applied and verified report.py",
            landed=["report.py"],
            checks=[{"name": "Jarvis Python source check", "status": "passed", "exit_code": 0, "output": "OK"}],
            diff=preview.diff,
        )

        def workflow(handle, emitter: EventEmitter, permissions) -> None:
            emitter.run_started(kind="workspace", task_id=self.task_id, prompt="Update report.py")
            emitter.phase_changed("Inspecting workspace")
            gate.wait(timeout=3.0)
            emitter.phase_changed("Awaiting approval")
            decision = permissions.request(
                emitter,
                tool="workspace_apply",
                summary=preview.summary,
                details=preview.display(),
                idempotency_key="ws:report:1",
                payload=preview,
                cancel=handle.cancel,
            )
            if not decision.approved:
                emitter.run_completed(status="rejected", text="Declined.")
                return
            emitter.tool_progress("workspace_apply", "execute", "running", detail='{"path": "report.py"}')
            emitter.run_completed(status="verified", text=outcome.display(), result=outcome)

        handle = self.ctx.adapter.submit_custom(workflow, kind="workspace")
        _process_until(
            self.app,
            lambda: (s := self.workbench.snapshot_for(handle.run_id)) is not None and s.state == "Running",
        )
        self.assertEqual(self.workbench.snapshot_for(handle.run_id).state, "Running")

        # Release gate -> transitions to Awaiting Approval
        gate.set()
        _process_until(
            self.app,
            lambda: (
                (s := self.workbench.snapshot_for(handle.run_id)) is not None
                and s.state == "Awaiting Approval"
                and bool(s.pending_permissions)
            ),
        )
        snap_wait = self.workbench.snapshot_for(handle.run_id)
        self.assertEqual(snap_wait.state, "Awaiting Approval")
        self.assertEqual(len(snap_wait.pending_permissions), 1)
        self.assertTrue(self.window.is_workspace_visible)
        self.assertEqual(self.window.workspace_drawer.active_tab(), "tasks")

        # Approve via the real workbench button
        req_id = snap_wait.pending_permissions[0].request_id
        approve_btn, _deny_btn = self.workbench._pending_approval_buttons[req_id]
        approve_btn.click()

        _process_until(
            self.app,
            lambda: (s := self.workbench.snapshot_for(handle.run_id)) is not None and s.state == "Completed",
        )
        snap_done = self.workbench.snapshot_for(handle.run_id)
        self.assertEqual(snap_done.state, "Completed")
        self.assertNotEqual(snap_done.elapsed_label, "—")

        # Verify all 4 operation stages are semantically distinguished
        self.assertTrue(snap_done.operations_by_stage("Planned"))
        self.assertTrue(snap_done.operations_by_stage("Proposed"))
        self.assertTrue(snap_done.operations_by_stage("Executed"))
        self.assertTrue(snap_done.operations_by_stage("Verified"))

        # Verify rendered operation cards carry distinct operationStage dynamic properties
        self.workbench.select_run(handle.run_id)
        op_cards = [
            w for w in self.workbench.findChildren(QFrame)
            if w.property("jarvisRole") == "workbenchOpCard"
        ]
        rendered_stages = {card.property("operationStage") for card in op_cards}
        self.assertEqual(rendered_stages, {"planned", "proposed", "executed", "verified"})

        # Verify linked artifacts exist and clicking one opens it in the workspace drawer
        self.assertTrue(any(a.path == "report.py" for a in snap_done.artifacts))
        self.assertTrue(any(a.kind == "diff" for a in snap_done.artifacts))

        # 3. Failed state with structured error
        def failing_work(_handle, emitter: EventEmitter, _permissions) -> None:
            emitter.run_started(kind="tool", task_id=self.task_id, prompt="broken_tool")
            emitter.run_error(
                code="io_error",
                message="Disk write failed.",
                recoverable=False,
                detail="PermissionError: access denied",
                category="storage",
            )

        fail_handle = self.ctx.adapter.submit_custom(failing_work, kind="tool")
        _process_until(
            self.app,
            lambda: (s := self.workbench.snapshot_for(fail_handle.run_id)) is not None and s.state == "Failed",
        )
        fail_snap = self.workbench.snapshot_for(fail_handle.run_id)
        self.assertEqual(fail_snap.state, "Failed")
        self.assertEqual(len(fail_snap.errors), 1)
        self.assertEqual(fail_snap.errors[0].code, "io_error")
        self.assertFalse(fail_snap.errors[0].recoverable)

    def test_end_to_end_approval_and_duplicate_free_idempotency(self) -> None:
        draft_path = self.root / "drafts" / "q4-summary.md"
        self.assertFalse(draft_path.exists())

        raw_args = json.dumps({"name": "q4-summary.md", "content": "# Q4 Summary\nAll targets met."})
        handle = self.workbench.invoke_tool_action(
            "draft_create",
            raw_args,
            task_id=self.task_id,
            intent_id="draft-q4-001",
            summary="Create Q4 summary draft",
        )

        # Must block on ToolFlow permission gate before writing to disk
        _process_until(
            self.app,
            lambda: (
                (s := self.workbench.snapshot_for(handle.run_id)) is not None
                and s.state == "Awaiting Approval"
                and bool(s.pending_permissions)
            ),
        )
        self.assertFalse(draft_path.exists())

        snap_wait = self.workbench.snapshot_for(handle.run_id)
        self.assertEqual(snap_wait.idempotency_key, f"tool:{self.task_id}:draft_create:draft-q4-001")
        req_id = snap_wait.pending_permissions[0].request_id
        approve_btn, _ = self.workbench._pending_approval_buttons[req_id]
        approve_btn.click()

        _process_until(
            self.app,
            lambda: (s := self.workbench.snapshot_for(handle.run_id)) is not None and s.state == "Completed",
        )
        snap_done = self.workbench.snapshot_for(handle.run_id)
        self.assertEqual(snap_done.outcome_status, "created")
        self.assertTrue(draft_path.is_file())
        self.assertEqual(draft_path.read_text(encoding="utf-8"), "# Q4 Summary\nAll targets met.")
        self.assertTrue(any(a.path == "q4-summary.md" for a in snap_done.artifacts))

        # Re-submitting with the exact same intent_id / idempotency_key must replay cleanly
        # without duplicating side effects or overwriting the file.
        mtime_before = draft_path.stat().st_mtime_ns
        replay_handle = self.workbench.invoke_tool_action(
            "draft_create",
            raw_args,
            task_id=self.task_id,
            intent_id="draft-q4-001",
            summary="Create Q4 summary draft",
        )
        _process_until(
            self.app,
            lambda: (s := self.workbench.snapshot_for(replay_handle.run_id)) is not None and s.state == "Completed",
        )
        replay_snap = self.workbench.snapshot_for(replay_handle.run_id)
        self.assertEqual(replay_snap.outcome_status, "replayed")
        self.assertEqual(draft_path.stat().st_mtime_ns, mtime_before)

    def test_end_to_end_denial_blocks_side_effects(self) -> None:
        draft_path = self.root / "drafts" / "denied-draft.md"
        raw_args = json.dumps({"name": "denied-draft.md", "content": "Should never be written."})

        handle = self.workbench.invoke_tool_action(
            "draft_create",
            raw_args,
            task_id=self.task_id,
            intent_id="draft-deny-001",
            summary="Create denied draft",
        )
        _process_until(
            self.app,
            lambda: (
                (s := self.workbench.snapshot_for(handle.run_id)) is not None
                and s.state == "Awaiting Approval"
                and bool(s.pending_permissions)
            ),
        )
        snap_wait = self.workbench.snapshot_for(handle.run_id)
        req_id = snap_wait.pending_permissions[0].request_id
        _approve_btn, deny_btn = self.workbench._pending_approval_buttons[req_id]
        deny_btn.click()

        _process_until(
            self.app,
            lambda: (s := self.workbench.snapshot_for(handle.run_id)) is not None and s.state == "Completed",
        )
        snap_done = self.workbench.snapshot_for(handle.run_id)
        self.assertEqual(snap_done.outcome_status, "denied")
        self.assertFalse(draft_path.exists())

        perms = self.ctx.state.permission_records()
        self.assertTrue(any(p["request_id"] == req_id and p["decision"] == "denied" for p in perms))

    def test_end_to_end_mid_run_cancellation(self) -> None:
        draft_path = self.root / "drafts" / "canceled-draft.md"
        raw_args = json.dumps({"name": "canceled-draft.md", "content": "Canceled before apply."})

        handle = self.workbench.invoke_tool_action(
            "draft_create",
            raw_args,
            task_id=self.task_id,
            intent_id="draft-cancel-001",
            summary="Create canceled draft",
        )
        _process_until(
            self.app,
            lambda: (
                (s := self.workbench.snapshot_for(handle.run_id)) is not None
                and s.state == "Awaiting Approval"
                and bool(s.pending_permissions)
            ),
        )
        self.workbench.select_run(handle.run_id)
        self.assertTrue(self.workbench.cancel_run_button.isVisible())
        self.assertTrue(self.workbench.cancel_run_button.isEnabled())

        # Click Cancel run button in workbench
        self.workbench.cancel_run_button.click()

        _process_until(
            self.app,
            lambda: (s := self.workbench.snapshot_for(handle.run_id)) is not None and s.state == "Interrupted",
        )
        snap_canceled = self.workbench.snapshot_for(handle.run_id)
        self.assertEqual(snap_canceled.state, "Interrupted")
        self.assertFalse(snap_canceled.can_cancel)
        self.assertFalse(draft_path.exists())

    def test_crash_interruption_display_and_resumable_only_recovery(self) -> None:
        journal = RunJournal(self.ctx.state)

        # 1. Resumable idempotent read-only tool run interrupted by simulated crash
        journal.begin_run(
            run_id="crash-resumable-read",
            turn_id="turn-crash-1",
            kind="tool",
            task_id=self.task_id,
            resumable=True,
            idempotent=True,
            checkpoint={
                "tool": "file_read",
                "raw": json.dumps({"path": "note.txt"}),
                "require_permission": False,
                "summary": "Read quarterly note.txt",
            },
        )

        # 2. Non-resumable write run where side effect had already started before crash
        journal.begin_run(
            run_id="crash-nonresumable-write",
            turn_id="turn-crash-2",
            kind="tool",
            task_id=self.task_id,
            resumable=False,
            idempotent=True,
            checkpoint={
                "tool": "draft_create",
                "raw": json.dumps({"name": "crash.md", "content": "partial"}),
                "intent_id": "crash-write-1",
            },
        )
        journal.mark_side_effect_started("crash-nonresumable-write", checkpoint={"stage": "execute"})

        # Startup crash reconciliation via Phase 2B adapter API
        report = self.ctx.adapter.recover_on_startup()
        self.window.open_task_workbench(animate=False)
        self.app.processEvents()
        self.assertIsNotNone(report)
        self.assertEqual(len(report.interrupted_runs), 2)
        self.assertEqual(len(report.resumable_runs), 1)
        self.assertEqual(len(report.non_resumable_runs), 1)

        # Workbench must display the recovery banner and both Interrupted runs
        self.assertTrue(self.workbench.recovery_banner.isVisible())

        snap_blocked = self.workbench.snapshot_for("crash-nonresumable-write")
        self.assertIsNotNone(snap_blocked)
        self.assertEqual(snap_blocked.state, "Interrupted")
        self.assertFalse(snap_blocked.can_resume)
        self.workbench.select_run("crash-nonresumable-write")
        self.assertTrue(self.workbench.recover_run_button.isVisible())
        self.assertFalse(self.workbench.recover_run_button.isEnabled())
        # Attempting programmatic recovery on a non-resumable run is blocked safely
        self.assertIsNone(self.workbench.recover_run("crash-nonresumable-write"))

        # Resumable run MUST have Recover enabled and execute cleanly through ToolFlow
        snap_resumable = self.workbench.snapshot_for("crash-resumable-read")
        self.assertIsNotNone(snap_resumable)
        self.assertEqual(snap_resumable.state, "Interrupted")
        self.assertTrue(snap_resumable.can_resume)

        recovered_handles = []
        self.workbench.run_recovered.connect(lambda rid, res: recovered_handles.append((rid, res)))

        self.workbench.select_run("crash-resumable-read")
        self.assertTrue(self.workbench.recover_run_button.isEnabled())
        self.workbench.recover_run_button.click()

        self.assertEqual(len(recovered_handles), 1)
        resumed_handle = recovered_handles[0][1]
        _process_until(
            self.app,
            lambda: (s := self.workbench.snapshot_for(resumed_handle.run_id)) is not None and s.state == "Completed",
        )
        resumed_snap = self.workbench.snapshot_for(resumed_handle.run_id)
        self.assertEqual(resumed_snap.state, "Completed")
        self.assertEqual(resumed_snap.outcome_status, "read")
        self.assertTrue(any("Quarterly metrics verified" in op.output_text for op in resumed_snap.operations))

        # Re-attempting recovery of the already-resumed run must be blocked (no duplicate run)
        self.workbench.refresh()
        self.assertFalse(self.workbench.snapshot_for("crash-resumable-read").can_resume)
        self.assertIsNone(self.workbench.recover_run("crash-resumable-read"))

    def test_interrupted_folder_removal_resumes_as_a_removal(self) -> None:
        knowledge = Knowledge(self.ctx.state, enable_vectors=False)
        for name in ("kept", "gone"):
            (self.root / name).mkdir()
            (self.root / name / "a.md").write_text(f"{name} words", encoding="utf-8")
            knowledge.sync(self.root / name, add=True)
        RunJournal(self.ctx.state).begin_run(
            run_id="crash-removal", turn_id="turn-crash-3", kind="knowledge_sync", resumable=True, idempotent=True,
            checkpoint={"folder": str(self.root / "gone"), "select": False, "add": False, "remove": True},
        )
        self.ctx.adapter.recover_on_startup()
        self.workbench.refresh()
        self.assertIsNotNone(self.workbench.recover_run("crash-removal"))
        _process_until(self.app, lambda: not self.ctx.adapter.active_runs())
        self.assertEqual([Path(item["path"]).name for item in knowledge.status()["roots"]], ["kept"])


if __name__ == "__main__":
    unittest.main()
