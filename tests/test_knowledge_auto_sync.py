"""Automatic knowledge syncing in the main desktop app, driven through its view-model."""

import os
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from jarvis.app_context import ShellContext
from jarvis.config import Config
from jarvis.knowledge import Knowledge
from jarvis.qml_app import create_qml_shell

ROOT = Path(__file__).resolve().parents[1]
FAST = {"poll_ms": 20, "startup_delay": 0.0, "debounce": 0.1, "burst_limit": 1.0, "retry": 0.3}


@unittest.skipUnless(sys.platform == "win32", "Folder watching uses Windows notifications.")
class KnowledgeAutoSyncTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        config = replace(Config.load(ROOT / "jarvis.toml"), state_dir=self.base / "state", project="auto-sync",
                         system_one={})
        self.ctx = ShellContext.create(config, create_runtime=False, auto_connect_quit=False)
        self.addCleanup(self.ctx.adapter.shutdown, timeout=3.0)
        self.session = create_qml_shell(self.ctx, enable_system_tray=False, enable_mica=False, show_window=False,
                                        app=self.app)
        self.addCleanup(self.session.close)
        self.vm = self.session.workspace_vm
        self.finished = []
        self.vm.knowledgeAutoSyncFinished.connect(self.finished.append)

    def write(self, relative, text):
        path = self.base / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def wait(self, condition, timeout=20.0):
        stop = time.monotonic() + timeout
        while not condition() and time.monotonic() < stop:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(condition(), "Timed out.")

    def pause(self, seconds):
        stop = time.monotonic() + seconds
        while time.monotonic() < stop:
            self.app.processEvents()
            time.sleep(0.01)

    def index(self, *folders):
        knowledge = Knowledge(self.ctx.state, enable_vectors=False)
        for folder in folders:
            knowledge.sync(self.base / folder, add=True)
        self.vm.refreshKnowledge()

    def start(self):
        """Start watching and let the startup catch-up finish."""
        self.session.start_knowledge_auto_sync(**FAST)
        self.wait(lambda: self.finished)

    def found(self, word):
        knowledge = Knowledge(self.ctx.state, enable_vectors=False)
        with self.ctx.state.transaction("BEGIN") as db:
            return {row["path"] for row in knowledge.search(db, word)}

    def test_edits_in_every_folder_are_indexed_without_a_journal_entry(self):
        self.write("one/a.md", "original alpha\n")
        self.write("two/b.md", "original bravo\n")
        self.index("one", "two")
        self.write("one/closed.md", "zebrawood edited while closed\n")
        self.start()
        self.assertEqual(self.found("zebrawood"), {"one/closed.md"})

        self.write("one/a.md", "quokka\n")
        self.write("two/new.md", "narwhal\n")
        self.wait(lambda: self.found("quokka") and self.found("narwhal"))
        (self.base / "two" / "b.md").unlink()
        self.wait(lambda: not self.found("bravo"))
        self.wait(lambda: not self.ctx.adapter.controller.active_runs())
        with self.ctx.state.transaction("BEGIN") as db:
            self.assertEqual(db.execute("SELECT count(*) FROM workflow_runs").fetchone()[0], 0)

    def test_files_that_are_never_indexed_do_not_cause_a_sync(self):
        self.write("one/a.md", "alpha\n")
        self.index("one")
        self.start()
        count = len(self.finished)
        self.write("one/server.log", "noise\n")
        self.write("one/node_modules/lib/index.js", "noise\n")
        self.pause(0.6)
        self.assertEqual(len(self.finished), count)

    def test_waits_for_active_work(self):
        self.write("one/a.md", "alpha\n")
        self.index("one")
        self.start()
        count, release = len(self.finished), Event()
        self.addCleanup(release.set)
        self.ctx.adapter.submit_custom(lambda handle, emitter, permissions: release.wait(20), kind="turn")
        self.write("one/a.md", "quokka\n")
        self.pause(0.6)
        self.assertEqual(len(self.finished), count)
        release.set()
        self.wait(lambda: self.found("quokka"))

    def test_cancel_pauses_until_the_next_manual_sync(self):
        self.write("one/a.md", "alpha\n")
        self.index("one")
        self.start()
        self.vm.syncKnowledge()
        self.vm.cancelKnowledgeSync()
        self.wait(lambda: not self.ctx.adapter.controller.active_runs())
        self.write("one/a.md", "quokka\n")
        self.pause(0.6)
        self.assertFalse(self.found("quokka"))
        self.vm.syncKnowledge()
        self.wait(lambda: self.found("quokka"))
        self.wait(lambda: not self.ctx.adapter.controller.active_runs())
        self.write("one/a.md", "narwhal\n")
        self.wait(lambda: self.found("narwhal"))

    def test_missing_folder_keeps_its_passages_and_syncs_when_it_returns(self):
        self.write("one/a.md", "alpha\n")
        self.index("one")
        away = (self.base / "one").rename(self.base / "away")
        self.start()
        self.assertEqual(self.found("alpha"), {"a.md"})
        (away / "a.md").write_text("quokka\n", encoding="utf-8")
        away.rename(self.base / "one")
        self.wait(lambda: self.found("quokka"))


if __name__ == "__main__":
    unittest.main()
