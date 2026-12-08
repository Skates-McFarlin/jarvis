"""Native Windows UI Automation and desktop workflow coverage."""

import sys
import tempfile
import threading
import time
import tkinter as tk
import unittest
from dataclasses import replace
from pathlib import Path

from jarvis.app_interaction import AppInteraction, SettingsTest, STEPS
from jarvis.config import Config
from jarvis.review_desktop import AppWindow, WorkspaceWindow
from jarvis.screen_desktop import ScreenWindow
from jarvis.state import State
from jarvis.tool_schema import ToolError
from tests.baseline import ROOT
from tests.fixture_server import fixture_server
from tests.test_workspace import ACTIONS, BASE, EXPECTED, GOAL, make_project, model, plan


@unittest.skipUnless(sys.platform == "win32", "Native Windows app interaction")
class AppInteractionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cancel = threading.Event()

    def app(self, variant="normal"):
        app = SettingsTest(self.root, variant=variant)
        self.addCleanup(app.dispose)
        return AppInteraction(app)

    def test_stop_midway_and_keep_setting_unsaved(self):
        flow = self.app()
        preview = flow.inspect("Cedar River", self.cancel)
        result = flow.apply(preview, self.cancel, lambda _: self.cancel.set())
        self.assertEqual(result.status, "stopped")
        self.assertEqual(result.completed, STEPS[:1])
        self.assertFalse(flow.app.settings.exists())
        self.assertEqual(flow.app.uia(preview.window, "read", "", threading.Event()), "Cedar River")
        with self.assertRaises(ToolError):
            flow.apply(preview)

    def test_changed_window_pauses_before_first_action(self):
        flow = self.app()
        preview = flow.inspect("Not written", self.cancel)
        flow.app.dispose()
        reopened = flow.app.open(self.cancel)
        self.assertNotEqual(reopened, preview.window)
        result = flow.apply(preview, self.cancel)
        self.assertEqual(result.status, "paused")
        self.assertEqual(result.completed, ())
        self.assertEqual(flow.app.uia(reopened, "read", "", self.cancel), "Guest")

    def test_missing_control_and_unexpected_dialog(self):
        missing = self.app("missing")
        with self.assertRaisesRegex(ToolError, "exactly one named control: Display name"):
            missing.inspect("Not written", self.cancel)
        self.assertFalse(missing.app.settings.exists())

        dialog = self.app("dialog")
        try:
            dialog.app.open(self.cancel)
        except ToolError as exc:
            self.assertEqual(exc.code, "unexpected_dialog")
        deadline = time.monotonic() + 5
        while len(dialog.app.visible_process_windows()) < 2 and time.monotonic() < deadline:
            time.sleep(0.025)
        with self.assertRaisesRegex(ToolError, "unexpected dialog"):
            dialog.inspect("Not written", self.cancel)
        self.assertFalse(dialog.app.settings.exists())

    def test_desktop_releases_workspace_and_app_approval_workflows(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        server = self.enterContext(fixture_server(model([*ACTIONS, plan()])))
        config = Config.load(ROOT / "jarvis.toml")
        endpoint = replace(config.endpoints["llama"], url=f"http://127.0.0.1:{server.server_port}")
        config = replace(config, state_dir=self.root / "state", endpoints=config.endpoints | {"llama": endpoint})
        state = State(config.state_dir / "jarvis.sqlite3", config.project)
        project = self.root / "project"
        make_project(project)
        workspace = WorkspaceWindow(root, config, state)
        screenshots = ScreenWindow(root, config, state)
        apps = AppWindow(root, config, screenshots)

        def pump_until(condition, panel):
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                root.update()
                if condition():
                    return
                time.sleep(0.02)
            self.fail(panel.status.get() + "\n" + panel.report.get("1.0", "end"))

        workspace.show()
        workspace.path = project
        workspace.value.set(GOAL)
        workspace.inspect_button.invoke()
        pump_until(lambda: workspace.preview is not None, workspace)
        self.assertIn("+++ b/settings.py", workspace.report.get("1.0", "end"))
        self.assertEqual((project / "settings.py").read_bytes(), BASE["settings.py"].encode())
        workspace.approve_button.invoke()
        pump_until(lambda: workspace.cancel is None, workspace)
        self.assertIn("passed (exit 0)", workspace.report.get("1.0", "end"))
        self.assertEqual((project / "settings.py").read_bytes(), EXPECTED["settings.py"].encode())
        workspace.hide()

        apps.show()
        apps.value.set("Maple & Cedar")
        apps.inspect_button.invoke()
        pump_until(lambda: apps.preview is not None, apps)
        self.assertIn("Current Display name: 'Guest'", apps.report.get("1.0", "end"))
        self.assertFalse(apps.interaction.app.settings.exists())
        apps.screenshot.invoke()
        self.assertEqual(screenshots.current_target(), apps.interaction.app.capture_target(apps.preview.window))
        screenshots.hide()
        apps.approve_button.invoke()
        pump_until(lambda: apps.cancel is None, apps)
        self.assertEqual(apps.status.get(), "Verified", apps.report.get("1.0", "end"))
        self.assertIn(STEPS[-1], apps.report.get("1.0", "end"))
        self.assertEqual(apps.interaction.app.settings.read_text(encoding="utf-8"), "Maple & Cedar")
        apps.window.destroy()
        root.update()
