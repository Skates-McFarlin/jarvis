"""Qt Quick (QML) desktop application bootstrap for the Jarvis shell.

Hard guardrails enforced here:
- Keeps QApplication (not QGuiApplication) so QSystemTrayIcon works on Windows.
- Calls QQuickStyle.setStyle("Basic") before instantiating QQmlApplicationEngine.
- Registers Python view-models via QQmlApplicationEngine.setExternalSingletonInstance.
- Applies optional Windows 11 DWM dark-mode titlebar + Mica backdrop with safe fallback.
"""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

from PySide6.QtCore import QRect, Qt, QTimer, QUrl
from PySide6.QtGui import QGuiApplication, QWindow
from PySide6.QtQml import QQmlApplicationEngine, qmlRegisterSingletonType
from PySide6.QtQuickControls2 import QQuickStyle
from PySide6.QtWidgets import QApplication, QFileDialog

from .app_context import ShellContext
from .qml_bridge.app_state import AppState
from .qml_bridge.artifact_vm import ArtifactVM
from .qml_bridge.chat_vm import ChatVM
from .qml_bridge.coding_vm import CodingVM
from .qml_bridge.composer_vm import ComposerVM
from .qml_bridge.knowledge_auto_sync import KnowledgeAutoSync
from .qml_bridge.overlay_vm import OverlayVM
from .qml_bridge.quick_vm import QuickVM
from .qml_bridge.workspace_vm import WorkspaceVM
from .ui.frameless_snap import enable_native_snap
from .ui.global_hotkey import GlobalHotkey
from .ui.power_events import PowerEventFilter
from .ui.system_tray import JarvisSystemTray, app_icon
from .ui.theme import apply_theme
from .ui.tokens import DARK_THEME, LIGHT_THEME

DEFAULT_HOTKEY = "Ctrl+Alt+J"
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
    """Owns the QQmlApplicationEngine, view-models and tray."""

    engine: QQmlApplicationEngine
    context: ShellContext
    app_state: AppState
    chat_vm: ChatVM
    composer_vm: ComposerVM
    workspace_vm: WorkspaceVM
    artifact_vm: ArtifactVM
    coding_vm: CodingVM
    overlay_vm: OverlayVM
    quick_vm: QuickVM
    tray: JarvisSystemTray | None = None
    root_window: QWindow | None = None
    warnings: list[str] | None = None
    knowledge_auto_sync: Any = None
    native_snap: Any = None
    power_events: Any = None
    hotkey: Any = None
    layout_saver: Any = None

    def show(self) -> None:
        if self.root_window is not None:
            if self.root_window.windowState() & Qt.WindowState.WindowMinimized:
                self.root_window.setWindowState(Qt.WindowState.WindowNoState)
            self.root_window.show()
            self.root_window.raise_()
            self.root_window.requestActivate()
            if self.tray is not None:
                self.tray.set_window_visible(True)

    def hide(self) -> None:
        if self.root_window is not None:
            self.root_window.hide()

    def start_hotkey(self) -> None:
        """Open the quick overlay from any app with the configured shortcut."""
        app, keys = QApplication.instance(), self.context.config.overlay.get("hotkey", DEFAULT_HOTKEY).strip()
        if self.hotkey is not None or app is None or keys.lower() in ("", "off"):
            return
        self.hotkey = GlobalHotkey(self.quick_vm.summon)
        app.installNativeEventFilter(self.hotkey)
        if problem := self.hotkey.register(keys):
            self.app_state.showBanner(problem, "warning")

    def stop_hotkey(self) -> None:
        if self.hotkey is not None:
            self.hotkey.unregister()
            app = QApplication.instance()
            if app is not None:
                app.removeNativeEventFilter(self.hotkey)
            self.hotkey = None

    def start_knowledge_auto_sync(self, **options: Any) -> None:
        """Index changes in knowledge folders as they happen."""
        if self.knowledge_auto_sync is not None:
            return
        self.knowledge_auto_sync = KnowledgeAutoSync(self.workspace_vm, self.context.state, **options)
        self.knowledge_auto_sync.start()

    def stop_knowledge_auto_sync(self) -> None:
        if self.knowledge_auto_sync is not None:
            self.knowledge_auto_sync.stop()
            self.knowledge_auto_sync = None

    def close(self) -> None:
        self.stop_knowledge_auto_sync()
        self.stop_hotkey()
        self.quick_vm.close()
        self.coding_vm.shutdown()
        save_window_layout(self.root_window, self.app_state)
        if self.native_snap is not None:
            app = QApplication.instance()
            if app is not None:
                app.removeNativeEventFilter(self.native_snap)
            self.native_snap = None
        if self.power_events is not None:
            app = QApplication.instance()
            if app is not None:
                app.removeNativeEventFilter(self.power_events)
            self.power_events = None
        if self.tray is not None:
            self.tray.cleanup()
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

    workspace_vm = WorkspaceVM(context=context, app_state=app_state, chat_vm=chat_vm)
    composer_vm.follow_code_edit = workspace_vm.follow_code_edit
    coding_vm = CodingVM(context=context, app_state=app_state, chat_vm=chat_vm, workspace_vm=workspace_vm,
                         composer_vm=composer_vm)
    artifact_vm = ArtifactVM(context=context, app_state=app_state, chat_vm=chat_vm, workspace_vm=workspace_vm)
    coding_vm.diffRequested.connect(artifact_vm.openText)
    overlay_vm = OverlayVM(context=context, app_state=app_state, chat_vm=chat_vm, composer_vm=composer_vm,
                           coding_vm=coding_vm)
    quick_vm = QuickVM(context=context, app_state=app_state, chat_vm=chat_vm, overlay_vm=overlay_vm)

    # Guardrail 6: Register singleton instances cleanly on the engine.
    engine.setExternalSingletonInstance("Jarvis.Bridge", "AppState", app_state)
    engine.setExternalSingletonInstance("Jarvis.Bridge", "ChatVM", chat_vm)
    engine.setExternalSingletonInstance("Jarvis.Bridge", "ComposerVM", composer_vm)
    engine.setExternalSingletonInstance("Jarvis.Bridge", "WorkspaceVM", workspace_vm)
    engine.setExternalSingletonInstance("Jarvis.Bridge", "ArtifactVM", artifact_vm)
    engine.setExternalSingletonInstance("Jarvis.Bridge", "CodingVM", coding_vm)
    engine.setExternalSingletonInstance("Jarvis.Bridge", "OverlayVM", overlay_vm)
    engine.setExternalSingletonInstance("Jarvis.Bridge", "QuickVM", quick_vm)

    # Wire native file/folder pickers for QML composer and knowledge actions
    def _on_attach_file_requested() -> None:
        paths, _ = QFileDialog.getOpenFileNames(None, "Attach Files to Message")
        for path in paths:
            composer_vm.addAttachmentPath(path)

    composer_vm.attachFileRequested.connect(_on_attach_file_requested)

    def _on_select_knowledge_folder() -> None:
        chosen = QFileDialog.getExistingDirectory(None, "Add Project Knowledge Folder")
        if chosen:
            workspace_vm.addKnowledgeFolder(chosen)

    workspace_vm.selectKnowledgeFolderRequested.connect(_on_select_knowledge_folder)

    def _on_select_code_folder() -> None:
        chosen = QFileDialog.getExistingDirectory(None, "Choose the Project to Edit", workspace_vm.codeFolder)
        if chosen:
            workspace_vm.setCodeFolder(chosen)

    workspace_vm.selectCodeFolderRequested.connect(_on_select_code_folder)

    def _on_export_diagnostics(suggested: str) -> None:
        chosen, _ = QFileDialog.getSaveFileName(None, "Save Diagnostics Report", suggested, "Zip file (*.zip)")
        if chosen:
            workspace_vm.exportDiagnostics(chosen)

    workspace_vm.exportDiagnosticsRequested.connect(_on_export_diagnostics)

    engine.load(QUrl.fromLocalFile(str(MAIN_QML)))
    roots = engine.rootObjects()
    root_window = roots[0] if roots and isinstance(roots[0], QWindow) else None

    if root_window is not None:
        root_window.setIcon(app_icon())
        overlay_vm.attach_window(root_window)
        restore_window_layout(root_window, app_state)
        if not show_window:
            root_window.setVisible(False)
        elif app_state.window_layout.get("maximized"):
            root_window.showMaximized()
        apply_windows_dwm_style(
            root_window,
            dark=(app_state.themeMode != "light"),
            enable_mica=enable_mica,
        )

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
        tokens = LIGHT_THEME if theme_mode == "light" else DARK_THEME
        apply_theme(qt_app, tokens)
        tray = JarvisSystemTray(tokens)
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
            overlay_vm.openPalette()

        def _exit_app() -> None:
            tray.cleanup()
            if qt_app is not None:
                qt_app.quit()

        tray.toggle_visibility_requested.connect(_toggle_visibility)
        tray.summon_compact_requested.connect(_summon_compact)
        tray.open_palette_requested.connect(_open_palette)
        tray.open_voice_requested.connect(overlay_vm.triggerVoiceHud)
        tray.exit_requested.connect(_exit_app)

        app_state.runtimeStatusChanged.connect(
            lambda: tray.set_status(app_state.runtimeStatus, app_state.runtimeStatusDetail)
        )

    # Native resize frame and Aero Snap for the frameless window (Windows only).
    native_snap = enable_native_snap(root_window) if root_window is not None and show_window else None

    power_events: PowerEventFilter | None = None
    if sys.platform == "win32" and qt_app is not None:
        power_events = PowerEventFilter(context.adapter.on_voice_system_suspend,
                                        context.adapter.on_voice_system_resume)
        qt_app.installNativeEventFilter(power_events)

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

    session = QmlShellSession(
        engine=engine,
        context=context,
        app_state=app_state,
        chat_vm=chat_vm,
        composer_vm=composer_vm,
        workspace_vm=workspace_vm,
        artifact_vm=artifact_vm,
        coding_vm=coding_vm,
        overlay_vm=overlay_vm,
        quick_vm=quick_vm,
        tray=tray,
        root_window=root_window,
        warnings=warnings,
        native_snap=native_snap,
        power_events=power_events,
        layout_saver=layout_saver,
    )

    quick_vm.mainWindowRequested.connect(session.show)
    coding_vm.windowRequested.connect(session.show)

    # Keep session alive on the engine so Python GC never collects VMs prematurely
    engine.setProperty("_jarvis_session", session)  # type: ignore[arg-type]
    return session


def run_qml_app(
    context: ShellContext,
    *,
    theme_mode: str = "dark",
    enable_system_tray: bool = True,
    app: QApplication | None = None,
    on_started: Callable[[QmlShellSession], None] | None = None,
) -> int:
    """Launch the QML shell event loop and return the exit code. on_started runs once the window is open."""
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
        session.start_hotkey()
        qt_app.aboutToQuit.connect(session.stop_hotkey)
        session.start_knowledge_auto_sync()
        qt_app.aboutToQuit.connect(session.stop_knowledge_auto_sync)
    if on_started is not None:
        on_started(session)
    return int(qt_app.exec())
