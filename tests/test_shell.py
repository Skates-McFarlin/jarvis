"""Tests for the Phase 4 PySide6 unified adaptive desktop application shell."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from PySide6.QtCore import QEventLoop, QRect, QSize, QTimer, Qt
from PySide6.QtWidgets import QAbstractItemView, QApplication, QLabel, QStackedWidget

from jarvis.app_interaction import AppInteraction
from jarvis.config import Config
from jarvis.core import Core
from jarvis.desktop_turn import DesktopTurn
from jarvis.qt_adapter import QtRuntimeAdapter
from jarvis.runtime_events import EventEmitter
from jarvis.state import State
from jarvis.turns import Turns
from jarvis.ui import (
    HistoryItem,
    HistoryListView,
    JarvisShellWindow,
    LayoutMode,
    RuntimeStatusIndicator,
    SecondaryWorkspaceDrawer,
    ShellContext,
    ThemeManager,
    ThemeMode,
    WORKSPACE_TAB_KEYS,
    is_rect_visible_on_screens,
    validate_rect_on_screens,
)
from jarvis.workspace import Workspace


ROOT_DIR = Path(__file__).resolve().parent.parent
UI_DIR = ROOT_DIR / "jarvis" / "ui"


def _get_or_create_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_config(state_dir: Path) -> Config:
    base = Config.load(ROOT_DIR / "jarvis.toml")
    from dataclasses import replace

    return replace(base, state_dir=state_dir, project="shell-test")


def _process_events(ms: int = 30) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def _process_until(condition, timeout: float = 5.0) -> None:
    """Process events until the condition holds. The caller's assertions report a timeout."""
    stop = time.monotonic() + timeout
    while not condition() and time.monotonic() < stop:
        _process_events(10)


class ShellArchitectureTests(unittest.TestCase):
    """Verify design-system styling discipline and Phase 2 adapter wiring."""

    def test_no_inline_set_style_sheet_in_shell_modules(self) -> None:
        targets = [
            UI_DIR / "layout_state.py",
            UI_DIR / "history_model.py",
            UI_DIR / "workspace_drawer.py",
            UI_DIR / "status_indicator.py",
            UI_DIR / "shell.py",
            ROOT_DIR / "jarvis" / "qt_app.py",
        ]
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "setStyleSheet":
                    self.fail(f"Unexpected inline setStyleSheet() in {path.name}:{node.lineno}")

    def test_shell_context_wires_phase2_layer(self) -> None:
        _get_or_create_app()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_config(Path(tmp))
            ctx = ShellContext.create(cfg, auto_connect_quit=False, create_runtime=True)
            try:
                self.assertIsInstance(ctx.state, State)
                self.assertIsInstance(ctx.adapter, QtRuntimeAdapter)
                self.assertIsInstance(ctx.core, Core)
                self.assertIsInstance(ctx.turns, Turns)
                self.assertIs(ctx.workspace_cls, Workspace)
                self.assertIs(ctx.app_interaction_cls, AppInteraction)
                self.assertIs(ctx.desktop_turn_cls, DesktopTurn)
            finally:
                ctx.adapter.shutdown()


class HistoryBenchmarkAndFilterTests(unittest.TestCase):
    """Verify QAbstractListModel + QListView(setUniformItemSizes(True)) + QSortFilterProxyModel."""

    def test_5000_item_load_scroll_and_filter_under_10ms(self) -> None:
        app = _get_or_create_app()
        theme = ThemeManager(app, initial_mode=ThemeMode.LIGHT, reduced_motion_override=True)
        view = HistoryListView(theme_manager=theme)
        self.assertTrue(view.uniformItemSizes())
        view.resize(280, 520)
        view.show()

        items = [
            HistoryItem(
                task_id=i + 1,
                goal=f"Conversation {i + 1}: {'quarterly budget review' if i % 250 == 0 else 'general task'}",
                role="admin" if i % 2 == 0 else "spec_prep",
                status="active" if i % 3 else "completed",
                project="shell-test",
                subtitle="General · Active",
                search_text=f"conversation {i + 1} {'quarterly budget review' if i % 250 == 0 else 'general task'}",
            )
            for i in range(5000)
        ]

        t0 = time.perf_counter()
        view.source_model.set_items(items)
        load_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(view.source_model.rowCount(), 5000)
        self.assertEqual(view.proxy_model.rowCount(), 5000)
        self.assertLess(load_ms, 10.0, f"5,000-item model load took {load_ms:.2f} ms (limit <10 ms)")

        # Scroll across 5,000 items (middle and bottom)
        t1 = time.perf_counter()
        mid_idx = view.proxy_model.index(2500, 0)
        end_idx = view.proxy_model.index(4999, 0)
        view.scrollTo(mid_idx, QAbstractItemView.ScrollHint.PositionAtCenter)
        view.scrollTo(end_idx, QAbstractItemView.ScrollHint.PositionAtBottom)
        scroll_ms = (time.perf_counter() - t1) * 1000.0
        self.assertLess(scroll_ms, 10.0, f"5,000-item scroll took {scroll_ms:.2f} ms (limit <10 ms)")

        # Filter via QSortFilterProxyModel
        view.set_filter_query("quarterly budget")
        self.assertEqual(view.proxy_model.rowCount(), 20)
        view.set_filter_query("")
        self.assertEqual(view.proxy_model.rowCount(), 5000)
        view.close()


class ShellLayoutModesAndDrawerTests(unittest.TestCase):
    """Verify modes, shortcuts, reduced-motion transitions, drawer slots, and status indicator."""

    def setUp(self) -> None:
        self.app = _get_or_create_app()
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = _make_config(Path(self.tmp.name))
        self.theme = ThemeManager(
            self.app,
            initial_mode=ThemeMode.LIGHT,
            reduced_motion_override=True,
        )
        self.ctx = ShellContext.create(self.cfg, auto_connect_quit=False, create_runtime=False)
        self.window = JarvisShellWindow(
            self.ctx,
            self.theme,
            owns_adapter=False,
            restore_state=False,
        )
        self.window.show()

    def tearDown(self) -> None:
        self.window.close()
        self.ctx.adapter.shutdown()
        self.tmp.cleanup()

    def test_three_layout_modes_and_reduced_motion_collapse(self) -> None:
        # Default: Standard Conversation (sidebar visible, workspace hidden)
        self.assertEqual(self.window.layout_mode, LayoutMode.STANDARD_CONVERSATION)
        self.assertTrue(self.window.is_sidebar_visible)
        self.assertFalse(self.window.is_workspace_visible)

        # Compact Assistant hides both sidebar and workspace drawer instantaneously under reduced motion
        self.window.set_layout_mode(LayoutMode.COMPACT_ASSISTANT)
        self.assertEqual(self.window.layout_mode, LayoutMode.COMPACT_ASSISTANT)
        self.assertFalse(self.window.is_sidebar_visible)
        self.assertFalse(self.window.is_workspace_visible)
        self.assertFalse(self.window.is_panel_animating)

        # Expanded Workspace reveals both sidebar and secondary workspace drawer
        self.window.set_layout_mode(LayoutMode.EXPANDED_WORKSPACE)
        self.assertEqual(self.window.layout_mode, LayoutMode.EXPANDED_WORKSPACE)
        self.assertTrue(self.window.is_sidebar_visible)
        self.assertTrue(self.window.is_workspace_visible)
        self.assertFalse(self.window.is_panel_animating)

        # Toggle sidebar with reduced motion off starts a smooth animation
        self.theme.set_reduced_motion_override(False)
        self.window.toggle_sidebar()
        self.assertFalse(self.window.is_sidebar_visible)
        _process_until(lambda: not self.window.is_panel_animating)
        self.assertFalse(self.window.is_panel_animating)
        self.assertFalse(self.window.sidebar_panel.isVisible())

    def test_secondary_workspace_drawer_six_slots_and_replacement(self) -> None:
        drawer: SecondaryWorkspaceDrawer = self.window.workspace_drawer
        self.assertIsInstance(drawer.stack, QStackedWidget)
        self.assertEqual(
            drawer.tab_keys(),
            ("sources", "artifacts", "tasks", "diffs", "knowledge", "diagnostics"),
        )
        for key in WORKSPACE_TAB_KEYS:
            drawer.set_active_tab(key)
            self.assertEqual(drawer.active_tab(), key)
            self.assertIs(drawer.stack.currentWidget(), drawer.panel_for(key))

        # Prompts 5-9 slot replacement API
        custom_panel = QLabel("Live Diff Panel")
        self.window.set_workspace_panel("diffs", custom_panel)
        self.window.show_workspace_tab("diffs", animate=False)
        self.assertTrue(self.window.is_workspace_visible)
        self.assertIs(drawer.stack.currentWidget(), custom_panel)

    def test_discreet_status_indicator_driven_by_phase2_adapter_events(self) -> None:
        indicator: RuntimeStatusIndicator = self.window.status_indicator
        self.assertEqual(indicator.status_text, "Ready")
        self.assertEqual(indicator.tone, "neutral")

        observed_states: list[tuple[str, str]] = []
        self.ctx.adapter.event_received.connect(
            lambda _ev: observed_states.append((indicator.status_text, indicator.tone))
        )

        def worker(handle, emitter: EventEmitter, permissions) -> None:
            emitter.run_started(kind="turn", prompt="hello")
            emitter.phase_changed("Thinking", "Analyzing request")
            time.sleep(0.03)
            emitter.token_delta("Hello")
            time.sleep(0.03)
            emitter.run_completed(status="completed", text="Hello")

        self.ctx.adapter.submit_custom(worker, kind="turn")
        _process_until(lambda: indicator.tone == "success" and indicator.active_run_count == 0)

        self.assertEqual(indicator.status_text, "Ready")
        self.assertEqual(indicator.tone, "success")
        self.assertEqual(indicator.active_run_count, 0)
        self.assertTrue(any(tone == "accent" for _, tone in observed_states))

        # Verify error event transitions indicator cleanly without crashing
        def failing_worker(handle, emitter: EventEmitter, permissions) -> None:
            emitter.run_started(kind="turn", prompt="offline")
            emitter.run_error("connect_failed", "Backend offline", category="network")

        self.ctx.adapter.submit_custom(failing_worker, kind="turn")
        _process_until(lambda: indicator.tone == "danger")
        self.assertEqual(indicator.status_text, "Offline")
        self.assertEqual(indicator.tone, "danger")

    def test_responsive_resizing_preserves_usable_central_pane(self) -> None:
        for size in (QSize(680, 500), QSize(1180, 760), QSize(1600, 900)):
            self.window.resize(size)
            _process_events(20)
            self.assertGreaterEqual(self.window.center_panel.width(), 320)
            self.assertTrue(self.window.composer_slot.isVisible())
            self.assertTrue(self.window.conversation_slot.isVisible())


class PersistenceAndMonitorValidationTests(unittest.TestCase):
    """Verify geometry/mode/splitter persistence across restarts and disconnected-monitor safety."""

    def test_screen_validation_reclaims_disconnected_monitor_window(self) -> None:
        primary = QRect(0, 0, 1920, 1040)
        disconnected_rect = QRect(2300, 140, 1100, 720)

        self.assertFalse(is_rect_visible_on_screens(disconnected_rect, [primary]))
        clamped = validate_rect_on_screens(disconnected_rect, [primary])
        self.assertTrue(is_rect_visible_on_screens(clamped, [primary]))
        self.assertTrue(primary.contains(clamped))

    def test_geometry_mode_and_workspace_persist_across_restart_and_monitor_disconnect(self) -> None:
        app = _get_or_create_app()
        primary = QRect(0, 0, 1920, 1040)
        secondary = QRect(1920, 0, 1920, 1040)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_config(Path(tmp))
            theme = ThemeManager(app, initial_mode=ThemeMode.DARK, reduced_motion_override=True)

            # Session 1: dual-monitor setup, window placed on secondary monitor in Expanded Workspace
            ctx1 = ShellContext.create(cfg, auto_connect_quit=False, create_runtime=False)
            task_id = ctx1.state.create("admin", "Verify shell persistence")
            win1 = JarvisShellWindow(
                ctx1,
                theme,
                screens_provider=lambda: [primary, secondary],
                owns_adapter=False,
                restore_state=False,
            )
            win1.setGeometry(QRect(2100, 120, 1120, 700))
            win1.set_layout_mode(LayoutMode.EXPANDED_WORKSPACE, animate=False)
            win1.workspace_drawer.set_active_tab("diagnostics", emit_signal=False)
            win1.open_conversation(task_id)
            win1.main_splitter.setSizes([290, 510, 320])
            saved = win1.save_shell_state()
            win1.close()
            ctx1.adapter.shutdown()

            self.assertEqual(saved.layout_mode, LayoutMode.EXPANDED_WORKSPACE)
            self.assertEqual(saved.active_workspace_tab, "diagnostics")
            self.assertEqual(saved.active_task_id, task_id)
            self.assertTrue(bool(saved.geometry_b64))

            # Session 2: secondary monitor disconnected — only primary screen available
            ctx2 = ShellContext.create(cfg, auto_connect_quit=False, create_runtime=False)
            win2 = JarvisShellWindow(
                ctx2,
                theme,
                screens_provider=lambda: [primary],
                owns_adapter=False,
                restore_state=True,
            )
            try:
                self.assertEqual(win2.layout_mode, LayoutMode.EXPANDED_WORKSPACE)
                self.assertTrue(win2.is_sidebar_visible)
                self.assertTrue(win2.is_workspace_visible)
                self.assertEqual(win2.workspace_drawer.active_tab(), "diagnostics")
                self.assertEqual(win2._active_task_id, task_id)

                restored_rect = win2.geometry()
                self.assertTrue(
                    is_rect_visible_on_screens(restored_rect, [primary]),
                    f"Window reopened off-screen after monitor disconnect: {restored_rect}",
                )
                self.assertTrue(primary.contains(restored_rect))
            finally:
                win2.close()
                ctx2.adapter.shutdown()


class HighDpiShellRenderingTests(unittest.TestCase):
    """Verify clean 150% DPI rendering in an isolated Qt process."""

    def test_shell_renders_cleanly_at_150_percent_dpi(self) -> None:
        script = (
            "import tempfile\n"
            "from pathlib import Path\n"
            "from dataclasses import replace\n"
            "from PySide6.QtWidgets import QApplication\n"
            "from jarvis.config import Config\n"
            "from jarvis.ui import JarvisShellWindow, LayoutMode, ShellContext, ThemeManager, ThemeMode\n"
            "app = QApplication([])\n"
            "theme = ThemeManager(app, initial_mode=ThemeMode.LIGHT, reduced_motion_override=True)\n"
            "with tempfile.TemporaryDirectory() as tmp:\n"
            "    cfg = replace(Config.load(Path('jarvis.toml')), state_dir=Path(tmp), project='dpi-test')\n"
            "    ctx = ShellContext.create(cfg, auto_connect_quit=False, create_runtime=False)\n"
            "    win = JarvisShellWindow(ctx, theme, owns_adapter=False, restore_state=False)\n"
            "    win.set_layout_mode(LayoutMode.EXPANDED_WORKSPACE, animate=False)\n"
            "    win.resize(1200, 760)\n"
            "    win.show()\n"
            "    pixmap = win.grab()\n"
            "    assert pixmap.devicePixelRatio() >= 1.5, f'Expected DPR >= 1.5, got {pixmap.devicePixelRatio()}'\n"
            "    assert pixmap.width() >= 1700, f'Expected scaled physical width >= 1700, got {pixmap.width()}'\n"
            "    assert win.center_panel.width() >= 360\n"
            "    win.close()\n"
            "    ctx.adapter.shutdown()\n"
            "print('DPI_OK')\n"
        )
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["QT_SCALE_FACTOR"] = "1.5"
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"150% DPI shell render failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("DPI_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
