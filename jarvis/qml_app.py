"""Qt Quick (QML) desktop application bootstrap for the Jarvis shell.

Hard guardrails enforced here:
- Keeps QApplication (not QGuiApplication) so QSystemTrayIcon works on Windows.
- Calls QQuickStyle.setStyle("Basic") before instantiating QQmlApplicationEngine.
- Registers Python view-models via QQmlApplicationEngine.setExternalSingletonInstance.
- Applies optional Windows 11 DWM dark-mode titlebar + Mica backdrop with safe fallback.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

from PySide6.QtCore import QObject, QRect, Qt, QTimer, QUrl, Slot
from PySide6.QtGui import QGuiApplication, QWindow
from PySide6.QtQml import QQmlApplicationEngine, qmlRegisterSingletonType
from PySide6.QtQuickControls2 import QQuickStyle
from PySide6.QtWidgets import QApplication, QFileDialog

from .qml_bridge.app_state import AppState
from .qml_bridge.chat_vm import ChatVM
from .qml_bridge.composer_vm import ComposerVM
from .ui.shell import ShellContext
from .ui.frameless_snap import enable_native_snap
from .ui.system_tray import JarvisSystemTray, app_icon
from .ui.theme import ThemeManager
from .ui.tokens import ThemeMode
from .ui.windows_native import Win32PowerDeviceMonitor

QML_DIR = Path(__file__).resolve().parent / "qml"
MAIN_QML = QML_DIR / "Main.qml"

# Windows DWM attributes (Windows 11 22H2+ Mica & dark mode)
_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_SYSTEMBACKDROP_TYPE = 38
_DWMSBT_MAINWINDOW = 2  # Mica
_DWMSBT_NONE = 1


def apply_windows_dwm_style(window: QWindow, *, dark: bool = True, enable_mica: bool = True) -> bool:
    """Apply Windows 11 DWM immersive dark mode and optional Mica backdrop.

    Returns True if Mica backdrop was accepted by dwmapi, False on unsupported
    builds or non-Windows platforms (falling back cleanly to opaque surfaces).
    """
    if sys.platform != "win32":
        return False
    try:
        hwnd = int(window.winId())
        if not hwnd:
            return False
        dwmapi = ctypes.windll.dwmapi
        dark_val = ctypes.c_int(1 if dark else 0)
        dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(hwnd),
            ctypes.c_uint(_DWMWA_USE_IMMERSIVE_DARK_MODE),
            ctypes.byref(dark_val),
            ctypes.sizeof(dark_val),
        )
        if not enable_mica:
            return False
        backdrop = ctypes.c_int(_DWMSBT_MAINWINDOW)
        hr = dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(hwnd),
            ctypes.c_uint(_DWMWA_SYSTEMBACKDROP_TYPE),
            ctypes.byref(backdrop),
            ctypes.sizeof(backdrop),
        )
        return hr == 0
    except Exception:
        return False


def save_window_layout(window: QWindow | None, app_state: AppState) -> None:
    """Remember the window's size and place. A maximized window keeps its last normal size."""
    if window is None:
        return
    state = window.windowState()
    if state & Qt.WindowState.WindowMinimized:
        return
    values: dict[str, Any] = {"maximized": bool(state & Qt.WindowState.WindowMaximized)}
    if state == Qt.WindowState.WindowNoState and window.isVisible():
        geo = window.geometry()
        values["geometry"] = {"x": geo.x(), "y": geo.y(), "width": geo.width(), "height": geo.height()}
    app_state.window_layout.update(values)


def restore_window_layout(window: QWindow, app_state: AppState) -> None:
    """Put the window back where it was, if that place is still on a screen."""
    geo = app_state.window_layout.geometry()
    if geo is None:
        return
    rect = QRect(geo["x"], geo["y"], geo["width"], geo["height"])
    for screen in QGuiApplication.screens():
        visible = screen.availableGeometry().intersected(rect)
        if visible.width() >= 120 and visible.height() >= 80:
            window.setGeometry(rect)
            return


@dataclass
class QmlShellSession:
    """Owns the QQmlApplicationEngine, view-models, tray, and native monitors."""

    engine: QQmlApplicationEngine
    context: ShellContext
    app_state: AppState
    chat_vm: ChatVM
    composer_vm: ComposerVM
    workspace_vm: Any = None
    overlay_vm: Any = None
    tray: JarvisSystemTray | None = None
    power_monitor: Win32PowerDeviceMonitor | None = None
    root_window: QWindow | None = None
    warnings: list[str] | None = None
    knowledge_auto_sync: Any = None
    native_snap: Any = None
    layout_saver: Any = None

    def show(self) -> None:
        if self.root_window is not None:
            self.root_window.show()
            self.root_window.raise_()
            self.root_window.requestActivate()

    def hide(self) -> None:
        if self.root_window is not None:
            self.root_window.hide()

    def start_knowledge_auto_sync(self, **options: Any) -> None:
        """Index changes in knowledge folders as they happen."""
        if self.knowledge_auto_sync is not None or self.workspace_vm is None or self.context.state is None:
            return
        from .qml_bridge.knowledge_auto_sync import KnowledgeAutoSync

        self.knowledge_auto_sync = KnowledgeAutoSync(self.workspace_vm, self.context.state, **options)
        self.knowledge_auto_sync.start()

    def stop_knowledge_auto_sync(self) -> None:
        if self.knowledge_auto_sync is not None:
            self.knowledge_auto_sync.stop()
            self.knowledge_auto_sync = None

    def close(self) -> None:
        self.stop_knowledge_auto_sync()
        save_window_layout(self.root_window, self.app_state)
        if self.native_snap is not None:
            app = QApplication.instance()
            if app is not None:
                app.removeNativeEventFilter(self.native_snap)
            self.native_snap = None
        if self.tray is not None:
            self.tray.cleanup()
        if self.power_monitor is not None:
            self.power_monitor.uninstall()
        self.engine.deleteLater()


def create_qml_shell(
    context: ShellContext,
    *,
    theme_mode: str = "dark",
    enable_system_tray: bool = True,
    enable_mica: bool = True,
    show_window: bool = True,
    app: QApplication | None = None,
) -> QmlShellSession:
    """Instantiate QQuickStyle('Basic'), QQmlApplicationEngine, view-models, and tray."""
    # Guardrail 3: Must set Basic style BEFORE instantiating QQmlApplicationEngine.
    QQuickStyle.setStyle("Basic")

    # Register Theme.qml singleton under module "Jarvis" 1.0 so Main.qml and all
    # nested components/views/overlays can `import Jarvis 1.0` cleanly.
    qmlRegisterSingletonType(
        QUrl.fromLocalFile(str(QML_DIR / "Theme.qml")),
        "Jarvis",
        1,
        0,
        "Theme",
    )

    qt_app = app or QApplication.instance()
    engine = QQmlApplicationEngine()
    engine.addImportPath(str(QML_DIR.parent))
    engine.addImportPath(str(QML_DIR))

    warnings: list[str] = []
    engine.warnings.connect(lambda wlist: warnings.extend(w.toString() for w in wlist))

    app_state = AppState(context=context)
    app_state.setThemeMode(theme_mode)
    chat_vm = ChatVM(context=context, app_state=app_state)
    composer_vm = ComposerVM(context=context, app_state=app_state, chat_vm=chat_vm)

    # Optional VMs (Phases 3 & 4) — imported lazily if present so Phase 1 stays self-contained
    workspace_vm: Any = None
    overlay_vm: Any = None
    try:
        from .qml_bridge.workspace_vm import WorkspaceVM
        workspace_vm = WorkspaceVM(context=context, app_state=app_state, chat_vm=chat_vm)
    except ImportError:
        pass
    try:
        from .qml_bridge.overlay_vm import OverlayVM
        overlay_vm = OverlayVM(
            context=context,
            app_state=app_state,
            chat_vm=chat_vm,
            composer_vm=composer_vm,
            workspace_vm=workspace_vm,
        )
    except ImportError:
        pass

    # Guardrail 6: Register singleton instances cleanly on the engine.
    engine.setExternalSingletonInstance("Jarvis.Bridge", "AppState", app_state)
    engine.setExternalSingletonInstance("Jarvis.Bridge", "ChatVM", chat_vm)
    engine.setExternalSingletonInstance("Jarvis.Bridge", "ComposerVM", composer_vm)
    if workspace_vm is not None:
        engine.setExternalSingletonInstance("Jarvis.Bridge", "WorkspaceVM", workspace_vm)
    if overlay_vm is not None:
        engine.setExternalSingletonInstance("Jarvis.Bridge", "OverlayVM", overlay_vm)

    # Wire native file/folder pickers for QML composer and knowledge actions
    def _on_attach_file_requested() -> None:
        paths, _ = QFileDialog.getOpenFileNames(None, "Attach Files to Message")
        for path in paths:
            composer_vm.addAttachmentPath(path)

    composer_vm.attachFileRequested.connect(_on_attach_file_requested)

    if workspace_vm is not None and hasattr(workspace_vm, "selectKnowledgeFolderRequested"):
        def _on_select_knowledge_folder() -> None:
            chosen = QFileDialog.getExistingDirectory(None, "Add Project Knowledge Folder")
            if chosen:
                if hasattr(workspace_vm, "addKnowledgeFolder"):
                    workspace_vm.addKnowledgeFolder(chosen)
                else:
                    workspace_vm.setKnowledgeFolder(chosen)

        workspace_vm.selectKnowledgeFolderRequested.connect(_on_select_knowledge_folder)

    engine.load(QUrl.fromLocalFile(str(MAIN_QML)))
    roots = engine.rootObjects()
    root_window = roots[0] if roots and isinstance(roots[0], QWindow) else None

    if root_window is not None:
        root_window.setIcon(app_icon())
        restore_window_layout(root_window, app_state)
        if not show_window:
            root_window.setVisible(False)
        elif app_state.window_layout.get("maximized"):
            root_window.showMaximized()
        mica_ok = apply_windows_dwm_style(
            root_window,
            dark=(app_state.themeMode != "light"),
            enable_mica=enable_mica,
        )
        app_state.set_mica_enabled(mica_ok)

        def _on_theme_changed() -> None:
            apply_windows_dwm_style(
                root_window,
                dark=(app_state.themeMode != "light"),
                enable_mica=enable_mica,
            )

        app_state.themeModeChanged.connect(_on_theme_changed)

    # System tray integration (requires QApplication)
    tray: JarvisSystemTray | None = None
    if enable_system_tray and isinstance(qt_app, QApplication):
        tm = ThemeManager(qt_app, initial_mode=ThemeMode.DARK if theme_mode != "light" else ThemeMode.LIGHT)
        tray = JarvisSystemTray(theme_manager=tm, create_native_tray=True)
        tray.show()

        def _toggle_visibility() -> None:
            if root_window is None:
                return
            if root_window.isVisible():
                root_window.hide()
                tray.set_window_visible(False)
            else:
                root_window.show()
                root_window.raise_()
                root_window.requestActivate()
                tray.set_window_visible(True)

        def _summon_compact() -> None:
            app_state.setLayoutMode("compact")
            if root_window is not None:
                root_window.show()
                root_window.raise_()
                root_window.requestActivate()
                tray.set_window_visible(True)

        def _open_palette() -> None:
            if root_window is not None:
                root_window.show()
                root_window.raise_()
                root_window.requestActivate()
            if overlay_vm is not None and hasattr(overlay_vm, "openPalette"):
                overlay_vm.openPalette()

        def _open_voice() -> None:
            if overlay_vm is not None and hasattr(overlay_vm, "triggerVoiceHud"):
                overlay_vm.triggerVoiceHud()

        def _exit_app() -> None:
            tray.cleanup()
            if qt_app is not None:
                qt_app.quit()

        tray.toggle_visibility_requested.connect(_toggle_visibility)
        tray.summon_compact_requested.connect(_summon_compact)
        tray.open_palette_requested.connect(_open_palette)
        tray.open_voice_requested.connect(_open_voice)
        tray.exit_requested.connect(_exit_app)

        app_state.runtimeStatusChanged.connect(
            lambda: tray.set_status(app_state.runtimeStatus, app_state.runtimeStatusDetail)
        )

    # Native resize frame and Aero Snap for the frameless window (Windows only).
    native_snap = enable_native_snap(root_window) if root_window is not None and show_window else None

    # Save the window's place shortly after it stops moving, so a crash does not lose it.
    layout_saver: QTimer | None = None
    if root_window is not None:
        layout_saver = QTimer()
        layout_saver.setSingleShot(True)
        layout_saver.setInterval(800)
        layout_saver.timeout.connect(lambda: save_window_layout(root_window, app_state))
        for changed in (root_window.xChanged, root_window.yChanged,
                        root_window.widthChanged, root_window.heightChanged,
                        root_window.windowStateChanged):
            changed.connect(layout_saver.start)

    power_monitor: Win32PowerDeviceMonitor | None = None
    if qt_app is not None:
        power_monitor = Win32PowerDeviceMonitor(app=qt_app, auto_install=(sys.platform == "win32"))

    session = QmlShellSession(
        engine=engine,
        context=context,
        app_state=app_state,
        chat_vm=chat_vm,
        composer_vm=composer_vm,
        workspace_vm=workspace_vm,
        overlay_vm=overlay_vm,
        tray=tray,
        power_monitor=power_monitor,
        root_window=root_window,
        warnings=warnings,
        native_snap=native_snap,
        layout_saver=layout_saver,
    )

    # Keep session alive on the engine so Python GC never collects VMs prematurely
    engine.setProperty("_jarvis_session", session)  # type: ignore[arg-type]
    return session


def run_qml_app(
    context: ShellContext,
    *,
    theme_mode: str = "dark",
    enable_system_tray: bool = True,
    app: QApplication | None = None,
) -> int:
    """Launch the QML shell event loop and return the exit code."""
    qt_app = app or QApplication.instance()
    assert isinstance(qt_app, QApplication)
    session = create_qml_shell(
        context,
        theme_mode=theme_mode,
        enable_system_tray=enable_system_tray,
        show_window=True,
        app=qt_app,
    )
    if session.root_window is None:
        return 1
    if sys.platform == "win32":
        session.start_knowledge_auto_sync()
        qt_app.aboutToQuit.connect(session.stop_knowledge_auto_sync)
    return int(qt_app.exec())
