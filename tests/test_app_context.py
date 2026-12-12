"""The services the window shares, and the conversation branches saved in its database."""

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from jarvis.app_context import ShellContext
from jarvis.config import Config
from jarvis.core import Core
from jarvis.state import State
from jarvis.turns import Turns

ROOT = Path(__file__).resolve().parents[1]


class AppContextTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))

    def test_every_service_shares_one_state_and_governor(self):
        config = replace(Config.load(ROOT / "jarvis.toml"), state_dir=self.root, project="context-test")
        context = ShellContext.create(config, auto_connect_quit=False)
        self.addCleanup(context.adapter.shutdown)
        self.assertIsInstance(context.core, Core)
        self.assertIsInstance(context.turns, Turns)
        for service in (context.core, context.turns):
            self.assertIs(service.state, context.state)
            self.assertIs(service.governor, context.governor)

    def test_switching_branches_keeps_both_versions(self):
        state = State(self.root / "jarvis.sqlite3", "branches")
        task_id = state.create("admin", "Branches")

        def save(user, answer, **kwargs):
            task = state.status(task_id)
            state.save_turn(task, 1, user, answer, **kwargs)
            return state.history(task_id)[-1]["id"]

        first = save("Prompt one", "Answer one")
        second = save("Prompt two", "Answer two")
        edited = save("Prompt one edited", "Edited answer", parent_turn_id=None)
        self.assertEqual(state.turn_lineage(task_id, edited)["sibling_ids"], [first, edited])
        self.assertEqual([row["id"] for row in state.history(task_id)], [edited])
        self.assertEqual([row["id"] for row in state.select_branch(task_id, first)], [first, second])
        self.assertEqual([row["id"] for row in state.select_branch(task_id, edited)], [edited])


if __name__ == "__main__":
    unittest.main()
