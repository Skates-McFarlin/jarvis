"""Tests and Windows latency benchmarks for Phase 6:
Universal Command Palette, Win32 Global Hotkey, Fast Warm Reopen, and Unified Input Pipeline.
"""

from __future__ import annotations

import ast
import ctypes
from ctypes import wintypes
from dataclasses import replace
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
import unittest

from PySide6.QtCore import QByteArray, QEventLoop, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from jarvis import app_interaction as app_interaction_mod
from jarvis.config import Config
from jarvis.knowledge import Knowledge
from jarvis.runtime import Result
from jarvis.screen_capture import Capture
from jarvis.state import State
from jarvis.tool_schema import TOOLS
from jarvis.ui import (
    CommandPalette,
    DEFAULT_GLOBAL_HOTKEY,
    ERROR_HOTKEY_ALREADY_REGISTERED,
    JarvisShellWindow,
    LayoutMode,
    PaletteRegistry,
    ShellContext,
    ThemeManager,
    ThemeMode,
    WM_HOTKEY,
    Win32GlobalHotkeyManager,
    parse_hotkey_spec,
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


def _make_config(state_dir: Path, *, tools_override: dict | None = None) -> Config:
    base = Config.load(ROOT_DIR / "jarvis.toml")
    tools = dict(base.tools)
    if tools_override:
        tools.update(tools_override)
    return replace(base, state_dir=state_dir, project="alpha", tools=tools, system_one={})


def _process_events(ms: int = 30) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


class _FakeRuntime:
    """Minimal deterministic Runtime for DesktopTurn / Turns integration tests."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate(self, messages, mode, settings, on_text=None, **_kwargs):
        self.calls.append({"messages": messages, "mode": mode})
        reply_text = f"Ack: {messages[-1]['content'][:80]}"
        if on_text is not None:
            on_text(reply_text)
        return Result(
            text=reply_text,
            finish_reason="stop",
            elapsed_ms=2.0,
            first_token_ms=1.0,
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        )


class _RecordingTurns:
    """Minimal Turns double verifying DesktopTurn / submit_turn / submit_screen_review routing."""

    def __init__(self, state: State) -> None:
        self.state = state
        self.ask_calls: list[dict] = []
        self.screen_calls: list[dict] = []

    def ask(self, task_id, text, mode="fast", on_text=None, **kwargs):
        self.ask_calls.append({"task_id": task_id, "text": text, "mode": mode, "kwargs": kwargs})
        reply = f"Handled: {text}"
        if on_text is not None:
            on_text(reply)
        return Result(
            text=reply,
            finish_reason="stop",
            elapsed_ms=1.5,
            first_token_ms=0.5,
            usage={"prompt_tokens": 5, "completion_tokens": 4},
        )

    def review_screen(self, task_id, text, capture, *, audit=False, ocr_only=False, cancel=None, on_text=None, on_status=None, **_kwargs):
        self.screen_calls.append({"task_id": task_id, "text": text, "capture": capture})
        if on_status is not None:
            on_status("Reviewing screenshot")
        reply = f"Screen reviewed: {text}"
        if on_text is not None:
            on_text(reply)
        return Result(
            text=reply,
            finish_reason="stop",
            elapsed_ms=2.0,
            first_token_ms=0.8,
            usage={"prompt_tokens": 8, "completion_tokens": 6},
        )


class _SimulatedHotkeyApi:
    """Deterministic Win32HotkeyApi double for testing conflict and rollback semantics."""

    def __init__(self, *, occupied: set[tuple[int, int]] | None = None) -> None:
        self.occupied: set[tuple[int, int]] = set(occupied or ())
        self.registered: dict[int, tuple[int, int]] = {}
        self.unregister_calls: list[int] = []

    def register_hotkey(self, hwnd: int | None, hotkey_id: int, modifiers: int, vk: int) -> tuple[bool, int]:
        combo = (modifiers, vk)
        if combo in self.occupied or combo in self.registered.values():
            return False, ERROR_HOTKEY_ALREADY_REGISTERED
        self.registered[hotkey_id] = combo
        return True, 0

    def unregister_hotkey(self, hwnd: int | None, hotkey_id: int) -> bool:
        self.unregister_calls.append(hotkey_id)
        return self.registered.pop(hotkey_id, None) is not None


class Phase6ArchitectureTests(unittest.TestCase):
    """Verify design-system styling discipline and dynamic registry sourcing."""

    def test_no_inline_set_style_sheet_in_phase6_modules(self) -> None:
        targets = [
            UI_DIR / "command_palette_model.py",
            UI_DIR / "command_palette.py",
            UI_DIR / "global_hotkey.py",
            UI_DIR / "shell.py",
            ROOT_DIR / "jarvis" / "qt_app.py",
        ]
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "setStyleSheet":
                    self.fail(f"Unexpected inline setStyleSheet() in {path.name}:{node.lineno}")

    def test_registry_sources_tools_permissions_and_app_interaction_dynamically(self) -> None:
        _get_or_create_app()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_default = _make_config(tmp_path, tools_override={"clipboard_read": False})
            state = State(tmp_path / "jarvis.sqlite3", "alpha")
            task_id = state.create("admin", "Inspect dynamic tools")

            reg_disabled = PaletteRegistry(
                config_provider=lambda: cfg_default,
                state_provider=lambda: state,
                active_task_id_provider=lambda: task_id,
            )
            items_disabled = {it.key: it for it in reg_disabled.collect_items("")}

            # Every registered tool in tool_schema.TOOLS must appear dynamically with its spec description.
            for tool_name, spec in TOOLS.items():
                key = f"tool:{tool_name}"
                self.assertIn(key, items_disabled)
                self.assertIn(spec.description, items_disabled[key].subtitle)

            # clipboard_read is disabled in config -> Disabled badge & enabled=False
            self.assertFalse(items_disabled["tool:clipboard_read"].enabled)
            self.assertEqual(items_disabled["tool:clipboard_read"].badge, "Disabled")

            # Enabling clipboard_read in config dynamically flips permission without code changes!
            cfg_enabled = _make_config(tmp_path, tools_override={"clipboard_read": True})
            reg_enabled = PaletteRegistry(
                config_provider=lambda: cfg_enabled,
                state_provider=lambda: state,
                active_task_id_provider=lambda: task_id,
            )
            items_enabled = {it.key: it for it in reg_enabled.collect_items("")}
            self.assertTrue(items_enabled["tool:clipboard_read"].enabled)
            self.assertEqual(items_enabled["tool:clipboard_read"].badge, "Approval")

            # AppInteraction item dynamically reflects app_interaction.APP and STEPS.
            app_items = [it for it in items_enabled.values() if it.action_kind == "invoke_app_interaction"]
            self.assertEqual(len(app_items), 1)
            self.assertIn(app_interaction_mod.APP, app_items[0].title)
            self.assertIn(app_interaction_mod.STEPS[0], app_items[0].subtitle)


class CommandPaletteInteractionAndLatencyTests(unittest.TestCase):
    """Verify Ctrl+K frameless modal palette, fuzzy search, keyboard-only navigation, and latency."""

    def setUp(self) -> None:
        self.app = _get_or_create_app()
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.cfg = _make_config(self.tmp_path)
        self.theme = ThemeManager(
            self.app,
            initial_mode=ThemeMode.LIGHT,
            reduced_motion_override=True,
        )
        self.ctx = ShellContext.create(self.cfg, auto_connect_quit=False, create_runtime=False)

        # Seed second project, conversations, artifacts, task state, and indexed knowledge.
        State(self.ctx.state.path, "beta")
        self.task_budget = self.ctx.state.create("admin", "Quarterly budget forecast")
        self.ctx.state.update(
            self.task_budget,
            {
                "constraints": ["Keep variance under 5%"],
                "facts": ["Q3 revenue finalized"],
                "artifacts": [str(self.tmp_path / "budget-summary.md")],
            },
        )
        (self.tmp_path / "budget-summary.md").write_text("# Budget Summary\nVariance: 2.1%\n", encoding="utf-8")

        self.task_spec = self.ctx.state.create("spec_prep", "Prepare onboarding specification")

        docs_dir = self.tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "architecture.md").write_text(
            "# Quantum Telemetry Pipeline\nThe telemetry collector aggregates latency histograms.\n",
            encoding="utf-8",
        )
        Knowledge(self.ctx.state).sync(docs_dir, select=True)

        self.window = JarvisShellWindow(
            self.ctx,
            self.theme,
            owns_adapter=False,
            restore_state=False,
        )
        self.window.show()
        _process_events(20)

    def tearDown(self) -> None:
        self.window.close()
        self.ctx.adapter.shutdown()
        self.tmp.cleanup()

    def test_frameless_modal_properties_and_open_filter_latency(self) -> None:
        palette: CommandPalette = self.window.command_palette
        self.assertTrue(bool(palette.windowFlags() & Qt.WindowType.FramelessWindowHint))
        self.assertEqual(palette.windowModality(), Qt.WindowModality.ApplicationModal)

        # Measure Ctrl+K warm open latency across 5 runs
        open_times_ms: list[float] = []
        filter_times_ms: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            self.window.open_command_palette()
            open_times_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertTrue(palette.isVisible())

            palette.search_input.setText("telemetry")
            t1 = time.perf_counter()
            count = palette.flush_filter()
            filter_times_ms.append((time.perf_counter() - t1) * 1000.0)
            self.assertGreater(count, 0)
            palette.hide()

        median_open = statistics.median(open_times_ms)
        median_filter = statistics.median(filter_times_ms)
        print(f"[Phase 6 Metric] Ctrl+K open median: {median_open:.2f} ms, filter median: {median_filter:.2f} ms")
        self.assertLess(median_open, 50.0, f"Command palette open too slow: {median_open:.2f} ms")
        self.assertLess(median_filter, 30.0, f"Command palette filter too slow: {median_filter:.2f} ms")

    def test_debounced_fuzzy_filter_and_keyboard_only_navigation(self) -> None:
        palette = self.window.command_palette
        self.window.open_command_palette()
        self.assertTrue(palette.isVisible())

        # Verify debounce delays immediate execution until timer fires
        filter_events: list[tuple[str, int]] = []
        palette.filter_applied.connect(lambda q, c: filter_events.append((q, c)))
        palette.search_input.setText("quarterly")
        self.assertEqual(len(filter_events), 0, "Filter should be debounced on keystroke")
        _process_events(80)
        self.assertGreaterEqual(len(filter_events), 1)
        self.assertGreater(palette.model.rowCount(), 0)

        # Keyboard-only Down/Up navigation
        self.assertEqual(palette.selected_row(), 0)
        QTest.keyClick(palette.search_input, Qt.Key.Key_Down)
        self.assertEqual(palette.selected_row(), 1 if palette.model.rowCount() > 1 else 0)
        QTest.keyClick(palette.search_input, Qt.Key.Key_Up)
        self.assertEqual(palette.selected_row(), 0)

        # Press Enter to open the matched conversation without knowing its task ID!
        QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
        self.assertFalse(palette.isVisible())
        self.assertEqual(self.window._active_task_id, self.task_budget)

        # Escape dismisses palette cleanly
        self.window.open_command_palette()
        self.assertTrue(palette.isVisible())
        QTest.keyClick(palette.search_input, Qt.Key.Key_Escape)
        self.assertFalse(palette.isVisible())

    def test_keyboard_only_knowledge_artifact_task_project_and_settings_actions(self) -> None:
        palette = self.window.command_palette

        # 1. Knowledge search hit -> opens Knowledge drawer with passage
        self.window.open_command_palette("Quantum Telemetry")
        top = palette.selected_item()
        self.assertIsNotNone(top)
        self.assertEqual(top.category, "Knowledge")
        QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
        self.assertTrue(self.window.is_workspace_visible)
        self.assertEqual(self.window.workspace_drawer.active_tab(), "knowledge")

        # 2. Artifact inspection -> opens Artifacts drawer with file content
        self.window.open_command_palette("budget-summary.md")
        top = palette.selected_item()
        self.assertIsNotNone(top)
        self.assertEqual(top.category, "Artifact")
        QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
        self.assertEqual(self.window.workspace_drawer.active_tab(), "artifacts")

        # 3. Task inspection -> opens Tasks drawer with constraints/facts
        self.window.open_command_palette("Inspect Task: Quarterly budget")
        top = palette.selected_item()
        self.assertIsNotNone(top)
        self.assertEqual(top.action_kind, "inspect_task")
        QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
        self.assertEqual(self.window.workspace_drawer.active_tab(), "tasks")

        # 4. Settings -> opens Settings inspector
        self.window.open_command_palette("Open Settings")
        top = palette.selected_item()
        self.assertIsNotNone(top)
        self.assertEqual(top.category, "Settings")
        QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
        self.assertEqual(self.window.workspace_drawer.active_tab(), "diagnostics")

        # 5. Project switching -> switches active project from alpha to beta
        self.window.open_command_palette("Switch Project: beta")
        top = palette.selected_item()
        self.assertIsNotNone(top)
        self.assertEqual(top.action_kind, "switch_project")
        QTest.keyClick(palette.search_input, Qt.Key.Key_Return)
        self.assertEqual(self.ctx.state.project, "beta")


class Win32GlobalHotkeyAndReopenTests(unittest.TestCase):
    """Verify Win32 RegisterHotKey, WM_HOTKEY native event filter, conflict reporting, and reopen latency."""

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

    def tearDown(self) -> None:
        self.ctx.adapter.shutdown()
        self.tmp.cleanup()

    def test_hotkey_spec_parser(self) -> None:
        parsed = parse_hotkey_spec("ctrl + alt + space")
        self.assertEqual(parsed.canonical, "Ctrl+Alt+Space")
        self.assertEqual(parsed.vk, 0x20)

        with self.assertRaises(ValueError):
            parse_hotkey_spec("Space")  # missing modifier
        with self.assertRaises(ValueError):
            parse_hotkey_spec("")

    def test_simulated_conflict_reporting_reconfigure_rollback_and_about_to_quit(self) -> None:
        parsed = parse_hotkey_spec("Ctrl+Alt+K")
        api = _SimulatedHotkeyApi(occupied={(parsed.modifiers | 0x4000, parsed.vk)})

        window = JarvisShellWindow(
            self.ctx,
            self.theme,
            owns_adapter=False,
            restore_state=False,
            hotkey_api=api,
        )
        try:
            window.show()
            conflicts: list[tuple[str, str]] = []
            window.hotkey_conflict.connect(lambda s, d: conflicts.append((s, d)))

            # Registering a valid free hotkey succeeds
            res_ok = window.configure_global_hotkey("Ctrl+Alt+J")
            self.assertTrue(res_ok.ok)
            self.assertFalse(res_ok.conflict)
            self.assertTrue(window.hotkey_manager.is_registered)

            # Reconfiguring to an occupied hotkey reports conflict and restores previous hotkey
            res_conflict = window.configure_global_hotkey("Ctrl+Alt+K")
            self.assertFalse(res_conflict.ok)
            self.assertTrue(res_conflict.conflict)
            self.assertEqual(res_conflict.error_code, ERROR_HOTKEY_ALREADY_REGISTERED)
            self.assertEqual(len(conflicts), 1)
            self.assertTrue(window.hotkey_banner.isVisible())
            self.assertEqual(window.hotkey_manager.active_spec, "Ctrl+Alt+J")

            # Native WM_HOTKEY message triggers summon_compact_assistant()
            window.set_layout_mode(LayoutMode.EXPANDED_WORKSPACE, animate=False)
            window.hide_to_background()
            self.assertFalse(window.isVisible())

            msg = wintypes.MSG()
            msg.message = WM_HOTKEY
            msg.wParam = int(window.hotkey_manager.hotkey_id)
            handled, _ = window.hotkey_manager._filter.nativeEventFilter(
                QByteArray(b"windows_generic_MSG"),
                ctypes.addressof(msg),
            )
            self.assertTrue(handled)
            self.assertTrue(window.isVisible())
            self.assertEqual(window.layout_mode, LayoutMode.COMPACT_ASSISTANT)

            # Unregister on quit cleans up Win32 registration
            old_id = window.hotkey_manager.hotkey_id
            window.hotkey_manager._on_about_to_quit()
            self.assertFalse(window.hotkey_manager.is_registered)
            self.assertIn(old_id, api.unregister_calls)
        finally:
            window.close()

    @unittest.skipUnless(sys.platform == "win32", "Real Win32 RegisterHotKey test requires Windows.")
    def test_real_win32_register_conflict_and_unregister(self) -> None:
        spec = "Ctrl+Alt+Shift+F11"
        mgr1 = Win32GlobalHotkeyManager(app=self.app, auto_connect_quit=False)
        mgr2 = Win32GlobalHotkeyManager(app=self.app, auto_connect_quit=False)
        try:
            r1 = mgr1.register(spec)
            if not r1.ok and r1.error_code == 5:
                self.skipTest("RegisterHotKey returned ERROR_ACCESS_DENIED (5) in non-interactive sandbox.")
            self.assertTrue(r1.ok, f"Real Win32 RegisterHotKey failed: {r1.message}")
            self.assertTrue(mgr1.is_registered)

            # Second registration on the same OS-wide hotkey must report Win32 conflict (1409)
            r2 = mgr2.register(spec)
            self.assertFalse(r2.ok)
            self.assertTrue(r2.conflict)
            self.assertEqual(r2.error_code, ERROR_HOTKEY_ALREADY_REGISTERED)

            # Unregistering first allows second to register cleanly
            self.assertTrue(mgr1.unregister())
            self.assertFalse(mgr1.is_registered)

            r3 = mgr2.register(spec)
            self.assertTrue(r3.ok, f"Re-register after unregister failed: {r3.message}")
        finally:
            mgr1.unregister()
            mgr2.unregister()

    def test_warm_window_hide_reopen_beats_tkinter_47_3ms(self) -> None:
        window = JarvisShellWindow(
            self.ctx,
            self.theme,
            owns_adapter=False,
            restore_state=False,
        )
        try:
            window.show()
            _process_events(30)

            reopen_ms: list[float] = []
            for _ in range(9):
                window.set_layout_mode(LayoutMode.STANDARD_CONVERSATION, animate=False)
                window.hide_to_background()
                self.app.processEvents()
                t0 = time.perf_counter()
                window.summon_compact_assistant()
                self.app.processEvents()
                reopen_ms.append((time.perf_counter() - t0) * 1000.0)
                self.assertTrue(window.isVisible())
                self.assertEqual(window.layout_mode, LayoutMode.COMPACT_ASSISTANT)

            median_ms = statistics.median(reopen_ms)
            print(f"[Phase 6 Metric] Warm hide->reopen median: {median_ms:.2f} ms (Tkinter baseline: 47.3 ms)")
            self.assertLess(
                median_ms,
                47.3,
                f"Window reopen median {median_ms:.2f} ms did not beat Tkinter's 47.3 ms regression",
            )
        finally:
            window.close()


class UnifiedInputPipelineTests(unittest.TestCase):
    """Verify text, voice, screenshot, file attachments, and tools unify through DesktopTurn / Turns."""

    def setUp(self) -> None:
        self.app = _get_or_create_app()
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        source_dir = self.tmp_path / "sources"
        source_dir.mkdir()
        (source_dir / "note.txt").write_text("Project Alpha milestone is Friday.", encoding="utf-8")

        self.cfg = _make_config(
            self.tmp_path,
            tools_override={"source_root": str(source_dir), "draft_root": str(self.tmp_path / "drafts")},
        )
        self.theme = ThemeManager(
            self.app,
            initial_mode=ThemeMode.LIGHT,
            reduced_motion_override=True,
        )
        self.ctx = ShellContext.create(self.cfg, auto_connect_quit=False, create_runtime=False)
        self.recording_turns = _RecordingTurns(self.ctx.state)
        self.ctx.turns = self.recording_turns  # type: ignore[assignment]

        self.window = JarvisShellWindow(
            self.ctx,
            self.theme,
            owns_adapter=False,
            restore_state=False,
            voice_handler=lambda: "Summarize today's priorities",
            screenshot_handler=lambda: Capture(),
        )
        self.window.show()

    def tearDown(self) -> None:
        self.window.close()
        self.ctx.adapter.shutdown()
        self.tmp.cleanup()

    def test_text_voice_screenshot_attachments_and_tool_unify_through_pipeline(self) -> None:
        dispatched: list[str] = []
        self.window.unified_input_dispatched.connect(lambda src, _h: dispatched.append(src))

        # 1. Text submission -> DesktopTurn -> Turns.ask
        self.window.composer_input.setPlainText("Hello Jarvis")
        self.window.submit_composer_prompt()
        _process_events(80)
        self.assertEqual(len(self.recording_turns.ask_calls), 1)
        self.assertEqual(self.recording_turns.ask_calls[0]["text"], "Hello Jarvis")

        # 2. Voice trigger -> DesktopTurn -> Turns.ask
        self.window.trigger_voice_input()
        _process_events(80)
        self.assertEqual(len(self.recording_turns.ask_calls), 2)
        self.assertEqual(self.recording_turns.ask_calls[1]["text"], "Summarize today's priorities")

        # 3. File attachment + Text -> DesktopTurn -> Turns.ask (and chips cleared)
        sample_file = self.tmp_path / "brief.md"
        sample_file.write_text("# Brief\nDetails\n", encoding="utf-8")
        self.assertTrue(self.window.attach_file(sample_file))
        self.assertTrue(self.window.attachments_row_widget.isVisible())
        self.window.composer_input.setPlainText("Review attached brief")
        self.window.submit_composer_prompt()
        _process_events(80)
        self.assertEqual(len(self.window.attached_files), 0)
        self.assertFalse(self.window.attachments_row_widget.isVisible())
        self.assertEqual(len(self.recording_turns.ask_calls), 3)
        self.assertIn("brief.md", self.recording_turns.ask_calls[2]["text"])

        # 4. Screenshot capture -> adapter.submit_screen_review -> Turns.ask_screen
        self.window.trigger_screenshot_capture()
        _process_events(80)
        self.assertEqual(len(self.recording_turns.screen_calls), 1)

        # 5. Tool invocation -> ToolFlow -> adapter.submit_tool_action (file_read on note.txt)
        completed_events: list[object] = []
        self.ctx.adapter.run_completed.connect(completed_events.append)
        self.window.invoke_registered_tool("file_read", raw_args='{"path": "note.txt"}')
        deadline = time.monotonic() + 5
        while not completed_events and time.monotonic() < deadline:
            _process_events(20)
        self.assertGreaterEqual(len(completed_events), 1)
        self.assertEqual(dispatched, ["text", "voice", "text", "screenshot", "tool"])


if __name__ == "__main__":
    unittest.main()
