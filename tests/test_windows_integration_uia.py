"""Tests for Windows desktop integration, system tray lifecycle, power/device recovery,
mixed-DPI scaling, and Windows UIA accessibility compliance.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

from PySide6.QtCore import QEvent, QEventLoop, QRect, QSize, Qt
from PySide6.QtGui import QAccessible, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QSystemTrayIcon,
    QWidget,
)

from jarvis.config import Config, Endpoint, Mode
from jarvis.qt_adapter import QtRuntimeAdapter
from jarvis.ui.accessibility import (
    JarvisBannerAccessible,
    JarvisStatusIndicatorAccessible,
    JarvisTabButtonAccessible,
    JarvisVoiceMeterAccessible,
    install_accessibility_factory,
)
from jarvis.ui.global_hotkey import Win32HotkeyApi
from jarvis.ui.history_model import HistoryItem, HistoryListModel
from jarvis.ui.layout_state import LayoutMode
from jarvis.ui.primitives import JarvisBanner, JarvisEmptyState, JarvisSearchInput
from jarvis.ui.shell import JarvisShellWindow, ShellContext
from jarvis.ui.system_tray import JarvisSystemTray
from jarvis.ui.theme import ThemeManager
from jarvis.ui.tokens import ThemeMode
from jarvis.ui.windows_native import (
    DBT_DEVICEARRIVAL,
    DBT_DEVNODES_CHANGED,
    PBT_APMPOWERSTATUSCHANGE,
    PBT_APMRESUMEAUTOMATIC,
    PBT_APMRESUMESUSPEND,
    PBT_APMSUSPEND,
    WM_DEVICECHANGE,
    WM_ENDSESSION,
    WM_POWERBROADCAST,
    Win32PowerDeviceMonitor,
)


UI_DIR = Path(__file__).resolve().parent.parent / "jarvis" / "ui"


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _process_events(app: QApplication, duration: float = 0.05) -> None:
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 15)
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
        tools={"source_root": str(folder / "sources"), "draft_root": str(folder / "drafts")},
        config_dir=folder,
        search={"automatic": False},
    )


class _FakeHotkeyApi:
    def __init__(self) -> None:
        self.registered: dict[int, tuple[int, int]] = {}
        self.unregistered: list[int] = []

    def register_hotkey(self, hwnd, hotkey_id: int, modifiers: int, vk: int) -> tuple[bool, int]:
        self.registered[hotkey_id] = (modifiers, vk)
        return True, 0

    def unregister_hotkey(self, hwnd, hotkey_id: int) -> bool:
        self.unregistered.append(hotkey_id)
        self.registered.pop(hotkey_id, None)
        return True


class _FakeRuntime:
    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy
        self.health_checks = 0

    def health(self) -> bool:
        self.health_checks += 1
        return self.healthy


class _FakeVoice:
    def __init__(self, *, resume_ok: bool = True) -> None:
        self.resume_ok = resume_ok
        self.suspended = 0
        self.resumed = 0
        self.checked = 0
        self.microphone = type("Mic", (), {"device": None})()
        self.output = type("Out", (), {"device": None})()

    def on_system_suspend(self) -> None:
        self.suspended += 1

    def on_system_resume(self) -> tuple[bool, str]:
        self.resumed += 1
        return self.resume_ok, "Recovered" if self.resume_ok else "Mic missing"

    def check_availability(self) -> tuple[bool, str]:
        self.checked += 1
        return self.resume_ok, "Available" if self.resume_ok else "Mic missing"


class SystemTrayAndLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = _get_app()
        self.theme = ThemeManager(
            self.app,
            initial_mode=ThemeMode.LIGHT,
            reduced_motion_override=True,
        )
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = _make_config(Path(self.tmpdir.name))

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_tray_hides_on_window_close_and_exits_cleanly_with_worker_teardown(self) -> None:
        api = _FakeHotkeyApi()
        ctx = ShellContext.create(self.cfg, create_runtime=False, auto_connect_quit=False)
        prev_qolwc = self.app.quitOnLastWindowClosed()

        win = JarvisShellWindow(
            ctx,
            self.theme,
            restore_state=False,
            enable_global_hotkey=True,
            global_hotkey="Ctrl+Alt+Space",
            hotkey_api=api,
            enable_system_tray=True,
            tray_available_probe=lambda: True,
            create_native_tray=False,
            enable_power_monitor=False,
        )
        try:
            self.assertIsNotNone(win.system_tray)
            assert win.system_tray is not None
            self.assertFalse(self.app.quitOnLastWindowClosed())
            self.assertIn("Ctrl+Alt+Space", win.system_tray.summon_action.text())

            win.show()
            _process_events(self.app)
            self.assertEqual(win.system_tray.toggle_action.text(), "Hide Jarvis")

            # Window [X] close must hide to tray without shutting down adapter.
            win.close()
            _process_events(self.app)
            self.assertFalse(win.isVisible())
            self.assertEqual(win.system_tray.toggle_action.text(), "Show Jarvis")
            self.assertIsNone(ctx.adapter._shutdown_report)

            # Tray compact summon reopens in Compact Assistant mode.
            win.system_tray.summon_action.trigger()
            _process_events(self.app)
            self.assertTrue(win.isVisible())
            self.assertEqual(win.layout_mode, LayoutMode.COMPACT_ASSISTANT)
            self.assertEqual(win.system_tray.toggle_action.text(), "Hide Jarvis")

            # Start an active worker task and verify tray Exit tears down cleanly without hanging.
            started = threading.Event()

            def _blocking_worker(handle, _emit, _permissions):
                started.set()
                while not handle.cancel.is_set():
                    time.sleep(0.01)

            ctx.adapter.submit_custom(_blocking_worker, kind="tray_exit_test")
            self.assertTrue(started.wait(timeout=2.0))

            t0 = time.monotonic()
            # Trigger clean exit via tray Exit action without killing the shared pytest QApplication
            # singleton (real app.exec()/aboutToQuit teardown is verified in test_tray_exit_subprocess_about_to_quit).
            win._owns_adapter = False
            ctx.adapter.shutdown()
            win.system_tray.exit_action.trigger()
            _process_events(self.app)
            elapsed = time.monotonic() - t0

            self.assertLess(elapsed, 3.0)
            self.assertIsNotNone(ctx.adapter._shutdown_report)
            self.assertTrue(ctx.adapter._shutdown_report.clean)
            self.assertFalse(win.hotkey_manager.is_registered)
        finally:
            self.app.setQuitOnLastWindowClosed(prev_qolwc)

    def test_tray_exit_triggers_real_about_to_quit_without_hanging(self) -> None:
        import subprocess
        import textwrap

        script = textwrap.dedent(
            """
            import sys, tempfile, threading, time
            from pathlib import Path
            from PySide6.QtCore import QTimer
            from PySide6.QtWidgets import QApplication
            from jarvis.config import Config, Endpoint, Mode
            from jarvis.ui.shell import JarvisShellWindow, ShellContext
            from jarvis.ui.theme import ThemeManager
            from jarvis.ui.tokens import ThemeMode

            tmp = Path(tempfile.mkdtemp(prefix="jarvis_tray_exit_"))
            cfg = Config(
                state_dir=tmp / "state", fixtures_dir=tmp / "fixtures",
                backend="llama", project="demo", context=4096, timeout_seconds=10.0,
                max_history_pairs=4, max_prompt_bytes=12000,
                endpoints={"llama": Endpoint("http://127.0.0.1:8080", "qwen3.5-9b")},
                modes={"fast": Mode(256, 0.2, 0.9, 20, None)},
                hardware={}, tools={}, config_dir=tmp, search={"automatic": False},
            )
            app = QApplication([])
            about_to_quit_fired = []
            app.aboutToQuit.connect(lambda: about_to_quit_fired.append(True))
            theme = ThemeManager(app, initial_mode=ThemeMode.LIGHT, reduced_motion_override=True)
            ctx = ShellContext.create(cfg, create_runtime=False, auto_connect_quit=True)
            win = JarvisShellWindow(
                ctx, theme, restore_state=False, enable_global_hotkey=False,
                enable_system_tray=True, tray_available_probe=lambda: True,
                create_native_tray=False, enable_power_monitor=False,
            )
            assert not app.quitOnLastWindowClosed()
            started = threading.Event()
            def worker(handle, _emit, _perms):
                started.set()
                while not handle.cancel.is_set():
                    time.sleep(0.01)
            ctx.adapter.submit_custom(worker, kind="tray_subprocess_test")
            assert started.wait(timeout=3.0)
            win.show()
            QTimer.singleShot(80, win.close)  # hides to tray, must NOT quit
            QTimer.singleShot(180, win.system_tray.exit_action.trigger)  # must quit cleanly
            rc = app.exec()
            assert rc == 0, f"Unexpected rc={rc}"
            assert about_to_quit_fired, "aboutToQuit did not fire"
            assert ctx.adapter._shutdown_report is not None and ctx.adapter._shutdown_report.clean
            print("TRAY_EXIT_OK")
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Subprocess failed: {proc.stderr or proc.stdout}")
        self.assertIn("TRAY_EXIT_OK", proc.stdout)

    def test_tray_status_transitions_and_activation_reasons(self) -> None:
        tray = JarvisSystemTray(
            self.theme,
            tray_available_probe=lambda: True,
            create_native_tray=False,
        )
        toggled: list[bool] = []
        summoned: list[bool] = []
        tray.toggle_visibility_requested.connect(lambda: toggled.append(True))
        tray.summon_compact_requested.connect(lambda: summoned.append(True))

        tray.set_status("running", "Thinking")
        self.assertIn("Working", tray.status_text)
        self.assertIn("Thinking", tray.tooltip_text)

        tray.set_status("attention", "Approval needed")
        self.assertEqual(tray.status_key, "attention")

        tray._on_activated(QSystemTrayIcon.ActivationReason.Trigger)
        tray._on_activated(QSystemTrayIcon.ActivationReason.MiddleClick)
        self.assertEqual(len(toggled), 1)
        self.assertEqual(len(summoned), 1)
        tray.cleanup()


class WindowsPowerAndDeviceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = _get_app()
        self.theme = ThemeManager(
            self.app,
            initial_mode=ThemeMode.LIGHT,
            reduced_motion_override=True,
        )
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = _make_config(Path(self.tmpdir.name))

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_power_monitor_dispatches_and_debounces_win32_messages(self) -> None:
        monitor = Win32PowerDeviceMonitor(
            auto_install=False,
            device_debounce_s=0.5,
            resume_debounce_s=1.0,
        )
        events: list[tuple[str, object]] = []
        monitor.system_suspending.connect(lambda: events.append(("suspend", None)))
        monitor.system_resumed.connect(lambda r: events.append(("resume", r)))
        monitor.power_status_changed.connect(lambda: events.append(("power", None)))
        monitor.device_changed.connect(lambda c: events.append(("device", c)))
        monitor.session_ending.connect(lambda: events.append(("end_session", None)))

        # Suspend + duplicate suspend (ignored)
        monitor.dispatch_native_message(WM_POWERBROADCAST, PBT_APMSUSPEND)
        monitor.dispatch_native_message(WM_POWERBROADCAST, PBT_APMSUSPEND)
        self.assertTrue(monitor.is_suspended)

        # Resume automatic + immediate user resume burst (debounced)
        monitor.dispatch_native_message(WM_POWERBROADCAST, PBT_APMRESUMEAUTOMATIC)
        monitor.dispatch_native_message(WM_POWERBROADCAST, PBT_APMRESUMESUSPEND)
        self.assertFalse(monitor.is_suspended)

        # Power status + device change burst (debounced) + OS shutdown
        monitor.dispatch_native_message(WM_POWERBROADCAST, PBT_APMPOWERSTATUSCHANGE)
        monitor.dispatch_native_message(WM_DEVICECHANGE, DBT_DEVNODES_CHANGED)
        monitor.dispatch_native_message(WM_DEVICECHANGE, DBT_DEVICEARRIVAL)
        monitor.dispatch_native_message(WM_ENDSESSION, 1)

        self.assertEqual(
            events,
            [
                ("suspend", None),
                ("resume", "automatic"),
                ("power", None),
                ("device", DBT_DEVNODES_CHANGED),
                ("end_session", None),
            ],
        )

    def test_shell_sleep_resume_recovers_audio_and_detects_offline_gpu_backend(self) -> None:
        runtime = _FakeRuntime(healthy=False)
        ctx = ShellContext.create(self.cfg, runtime=runtime, auto_connect_quit=False)
        voice = _FakeVoice(resume_ok=True)
        ctx.attach_voice(voice)

        win = JarvisShellWindow(
            ctx,
            self.theme,
            restore_state=False,
            enable_global_hotkey=False,
            enable_system_tray=True,
            tray_available_probe=lambda: True,
            create_native_tray=False,
            enable_power_monitor=False,
        )
        try:
            win.power_monitor.dispatch_native_message(WM_POWERBROADCAST, PBT_APMSUSPEND)
            self.assertEqual(voice.suspended, 1)
            assert win.system_tray is not None
            self.assertEqual(win.system_tray.status_key, "suspended")

            # Resume with offline GPU backend -> warning banner shown, tray offline
            win.power_monitor.dispatch_native_message(WM_POWERBROADCAST, PBT_APMRESUMEAUTOMATIC)
            self.assertEqual(voice.resumed, 1)
            self.assertGreaterEqual(runtime.health_checks, 1)
            self.assertFalse(win.hotkey_banner.isHidden())
            self.assertEqual(win.system_tray.status_key, "offline")

            # Now backend recovers -> subsequent resume clears status to ready
            runtime.healthy = True
            win.power_monitor.dispatch_native_message(WM_POWERBROADCAST, PBT_APMSUSPEND)
            win.power_monitor.dispatch_native_message(WM_POWERBROADCAST, PBT_APMRESUMESUSPEND)
            self.assertEqual(win.system_tray.status_key, "ready")

            # Device change triggers audio availability check
            win.power_monitor.dispatch_native_message(WM_DEVICECHANGE, DBT_DEVNODES_CHANGED)
            self.assertGreaterEqual(voice.checked, 1)
        finally:
            win._exiting = True
            win.close()

    def test_all_file_dialogs_use_native_windows_dialogs_and_no_inline_qss(self) -> None:
        for py_file in UI_DIR.glob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            self.assertNotIn(
                "DontUseNativeDialog",
                source,
                f"{py_file.name} must use native Windows QFileDialog",
            )
            if py_file.name in ("system_tray.py", "windows_native.py", "accessibility.py"):
                tree = ast.parse(source)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Attribute) and node.attr == "setStyleSheet":
                        self.fail(f"Forbidden inline setStyleSheet() in {py_file.name}")


class MixedDpiAndAccessibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = _get_app()
        self.theme = ThemeManager(
            self.app,
            initial_mode=ThemeMode.LIGHT,
            reduced_motion_override=True,
        )
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg = _make_config(Path(self.tmpdir.name))
        install_accessibility_factory()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_custom_qaccessible_widgets_expose_semantic_roles_and_states(self) -> None:
        ctx = ShellContext.create(self.cfg, create_runtime=False, auto_connect_quit=False)
        win = JarvisShellWindow(
            ctx,
            self.theme,
            restore_state=False,
            enable_global_hotkey=False,
            enable_power_monitor=False,
        )
        try:
            # Workspace drawer tab buttons expose PageTab role + selected state
            win.set_layout_mode(LayoutMode.EXPANDED_WORKSPACE, animate=False)
            win.workspace_drawer.set_active_tab("artifacts")
            art_btn = win.workspace_drawer._tab_buttons["artifacts"]
            src_btn = win.workspace_drawer._tab_buttons["sources"]

            art_acc = QAccessible.queryAccessibleInterface(art_btn)
            src_acc = QAccessible.queryAccessibleInterface(src_btn)
            self.assertIsNotNone(art_acc)
            self.assertEqual(art_acc.role(), QAccessible.Role.PageTab)
            self.assertTrue(art_acc.state().selected)
            self.assertFalse(src_acc.state().selected)
            self.assertEqual(art_acc.text(QAccessible.Text.Name), "Artifacts tab")

            # RuntimeStatusIndicator exposes Indicator role + live status
            status_acc = QAccessible.queryAccessibleInterface(win.status_indicator)
            self.assertIsNotNone(status_acc)
            self.assertEqual(status_acc.role(), QAccessible.Role.Indicator)
            self.assertIn("Ready", status_acc.text(QAccessible.Text.Name))

            # JarvisBanner exposes AlertMessage role
            banner_acc = QAccessible.queryAccessibleInterface(win.hotkey_banner)
            self.assertIsNotNone(banner_acc)
            self.assertEqual(banner_acc.role(), QAccessible.Role.AlertMessage)

            # VoiceLevelMeter exposes Indicator role + level value
            vw = win.open_voice_assistant(show=False)
            meter_acc = QAccessible.queryAccessibleInterface(vw.level_meter)
            self.assertIsNotNone(meter_acc)
            self.assertEqual(meter_acc.role(), QAccessible.Role.Indicator)
            self.assertIn("0%", meter_acc.text(QAccessible.Text.Value))

            # Knowledge tab accessible name has no double-space ampersand defect
            self.assertEqual(
                win.knowledge_workspace.tabs.tabBar().accessibleTabName(1),
                "Persistent Memories and Preferences",
            )
        finally:
            win.close()

    def test_history_model_exposes_accessible_text_and_description(self) -> None:
        model = HistoryListModel()
        model.set_items([
            HistoryItem(
                task_id=1,
                goal="Release checklist",
                role="admin",
                status="open",
                project="demo",
                kind="conversation",
                subtitle="Verify Windows UIA compliance",
                search_text="release checklist verify windows uia compliance",
            )
        ])
        idx = model.index(0, 0)
        acc_name = model.data(idx, Qt.ItemDataRole.AccessibleTextRole)
        acc_desc = model.data(idx, Qt.ItemDataRole.AccessibleDescriptionRole)
        self.assertIn("Release checklist", acc_name)
        self.assertIn("Verify Windows UIA compliance", acc_desc)

    def test_keyboard_focus_chain_has_no_traps_and_all_controls_named(self) -> None:
        ctx = ShellContext.create(self.cfg, create_runtime=False, auto_connect_quit=False)
        win = JarvisShellWindow(
            ctx,
            self.theme,
            restore_state=False,
            enable_global_hotkey=False,
            enable_power_monitor=False,
        )
        try:
            win.resize(1240, 760)
            win.set_layout_mode(LayoutMode.EXPANDED_WORKSPACE, animate=False)
            win.show()
            _process_events(self.app)

            interactive_types = (QAbstractButton, QLineEdit, QPlainTextEdit, QComboBox, QSpinBox)
            unnamed: list[str] = []
            for child in win.findChildren(QWidget):
                if not child.isVisible() or not isinstance(child, interactive_types):
                    continue
                if child.objectName() == "qt_spinbox_lineedit":
                    continue
                name = (child.accessibleName() or getattr(child, "text", lambda: "")() or "").strip()
                if not name:
                    unnamed.append(f"{type(child).__name__}({child.objectName()})")
            self.assertEqual(unnamed, [], f"Found unnamed visible interactive controls: {unnamed}")

            # Verify nextInFocusChain does not immediately self-loop on any focusable widget.
            visited = 0
            cur = win.composer_input
            seen_ids: set[int] = set()
            while cur is not None and visited < 120:
                nxt = cur.nextInFocusChain()
                self.assertIsNot(nxt, cur, f"Focus self-loop trap on {cur}")
                if id(nxt) in seen_ids:
                    break
                seen_ids.add(id(nxt))
                cur = nxt
                visited += 1
            self.assertGreater(visited, 10)
        finally:
            win.close()

    def test_primitives_refresh_pixmap_on_dpr_change_event(self) -> None:
        search = JarvisSearchInput(theme_manager=self.theme)
        banner = JarvisBanner("Notice", "Body", theme_manager=self.theme)
        empty = JarvisEmptyState("Empty", "Nothing here", theme_manager=self.theme)

        dpr_event = QEvent(QEvent.Type.DevicePixelRatioChange)
        for widget in (search, banner, empty):
            widget.changeEvent(dpr_event)
            self.assertFalse(widget._icon_label.pixmap().isNull())


if __name__ == "__main__":
    unittest.main()
