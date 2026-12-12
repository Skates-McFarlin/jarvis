"""Tool runs through the desktop adapter: approval, denial, cancel, replay and crash recovery."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from jarvis.app_context import ShellContext
from jarvis.config import Config
from jarvis.errors import RecoveryError
from jarvis.recovery import RunJournal
from jarvis.tool_flow import ToolFlow

ROOT = Path(__file__).resolve().parents[1]


class ToolApprovalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        for name in ("sources", "drafts"):
            (self.root / name).mkdir()
        (self.root / "sources" / "note.txt").write_text("Quarterly metrics verified.", encoding="utf-8")
        config = replace(
            Config.load(ROOT / "jarvis.toml"), state_dir=self.root / "state", project="approval-test",
            config_dir=self.root,
            system_one={},  # The live risk model would add approval steps these tests do not answer.
            tools={"source_root": str(self.root / "sources"), "draft_root": str(self.root / "drafts"),
                   "roles": {"admin": ["file_read", "draft_create"]}},
        )
        self.ctx = ShellContext.create(config, auto_connect_quit=False, create_runtime=False)
        self.addCleanup(self.ctx.adapter.shutdown, timeout=3.0)
        self.adapter = self.ctx.adapter
        self.flow = ToolFlow(config, self.ctx.state, None)
        self.task_id = self.ctx.state.create("admin", "Draft the quarterly report")
        self.requests, self.completed, self.canceled = [], {}, []
        self.adapter.permission_requested.connect(self.requests.append)
        self.adapter.run_completed.connect(lambda event: self.completed.__setitem__(event.run_id, event))
        self.adapter.run_canceled.connect(lambda event: self.canceled.append(event.run_id))

    def wait(self, condition, timeout: float = 5.0) -> None:
        stop = time.monotonic() + timeout
        while not condition() and time.monotonic() < stop:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(condition(), "Timed out.")

    def create_draft(self, name: str, *, asks: bool = True):
        before = len(self.requests)
        handle = self.adapter.submit_tool_action(
            self.flow, self.task_id, "draft_create", json.dumps({"name": name, "content": "Targets met."}),
            intent_id=name.replace(".", "-"), require_permission=True, summary="Create a draft",
        )
        if asks:
            self.wait(lambda: len(self.requests) > before)
            self.assertFalse((self.root / "drafts" / name).exists())
        return handle

    def status(self, handle) -> str:
        self.wait(lambda: handle.run_id in self.completed)
        return self.completed[handle.run_id].status

    def test_approved_write_happens_once(self) -> None:
        path = self.root / "drafts" / "summary.md"
        handle = self.create_draft("summary.md")
        self.adapter.approve_permission(self.requests[-1].request_id)
        self.assertEqual(self.status(handle), "created")
        self.assertEqual(path.read_text(encoding="utf-8"), "Targets met.")
        written = path.stat().st_mtime_ns
        self.assertEqual(self.status(self.create_draft("summary.md", asks=False)), "replayed")
        self.assertEqual(path.stat().st_mtime_ns, written)

    def test_denied_write_leaves_no_file(self) -> None:
        handle = self.create_draft("denied.md")
        request_id = self.requests[-1].request_id
        self.adapter.deny_permission(request_id, "no")
        self.assertEqual(self.status(handle), "denied")
        self.assertFalse((self.root / "drafts" / "denied.md").exists())
        self.assertIn((request_id, "denied"),
                      [(row["request_id"], row["decision"]) for row in self.ctx.state.permission_records()])

    def test_cancel_while_waiting_for_approval_leaves_no_file(self) -> None:
        handle = self.create_draft("canceled.md")
        self.assertTrue(self.adapter.cancel_run(handle.run_id))
        self.wait(lambda: handle.run_id in self.canceled)
        self.assertFalse((self.root / "drafts" / "canceled.md").exists())

    def test_only_the_safe_interrupted_run_resumes_and_only_once(self) -> None:
        journal = RunJournal(self.ctx.state)
        journal.begin_run(run_id="read", turn_id="t1", kind="tool", task_id=self.task_id, resumable=True,
                          idempotent=True, checkpoint={"tool": "file_read", "raw": json.dumps({"path": "note.txt"})})
        journal.begin_run(run_id="write", turn_id="t2", kind="tool", task_id=self.task_id, resumable=False,
                          idempotent=True, checkpoint={"tool": "draft_create"})
        journal.mark_side_effect_started("write", checkpoint={"stage": "execute"})
        report = self.adapter.recover_on_startup()
        self.assertEqual([run.run_id for run in report.resumable_runs], ["read"])
        self.assertEqual([run.run_id for run in report.non_resumable_runs], ["write"])

        def execute(run):
            return self.adapter.submit_tool_action(self.flow, run.task_id, run.checkpoint["tool"], run.checkpoint["raw"])

        with self.assertRaises(RecoveryError):
            self.adapter.resume_interrupted_run("write", execute)
        self.assertEqual(self.status(self.adapter.resume_interrupted_run("read", execute)), "read")
        with self.assertRaises(RecoveryError):
            self.adapter.resume_interrupted_run("read", execute)


if __name__ == "__main__":
    unittest.main()
