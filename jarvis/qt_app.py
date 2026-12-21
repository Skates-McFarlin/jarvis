"""Entry point for the Jarvis desktop window."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from .app_context import ShellContext
from .config import Config
from .credentials import isolate_environment
from .model_server import build_llama_lifecycle
from .qml_app import QmlShellSession, run_qml_app
from .runtime_events import PermissionRequestedEvent, RunCanceledEvent, RunCompletedEvent, RunErrorEvent
from .ui.system_tray import app_icon


APP_USER_MODEL_ID = "Jarvis.Desktop"


def _set_taskbar_identity() -> None:
    """Group Jarvis under its own taskbar button and icon instead of pythonw.exe's."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except (AttributeError, OSError):
        pass


def build_parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="jarvis-qt", description="Jarvis desktop window.")
    cli.add_argument("--config", type=Path, help="Configuration file (default: jarvis.local.toml or jarvis.toml)")
    cli.add_argument("--backend", choices=("llama", "ollama"), help="Override the configured runtime backend")
    cli.add_argument(
        "--theme",
        choices=("system", "light", "dark", "high_contrast"),
        default="system",
        help="Initial theme mode",
    )
    cli.add_argument(
        "--no-tray",
        action="store_true",
        help="Disable the Windows system tray icon and exit when the last window closes",
    )
    return cli


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    local_cfg = Path("jarvis.local.toml")
    cfg_path = args.config or (local_cfg if local_cfg.is_file() else Path("jarvis.toml"))
    config = Config.load(cfg_path)
    isolate_environment(config)
    if args.backend:
        from dataclasses import replace
        config = replace(config, backend=args.backend)

    _set_taskbar_identity()
    app = QApplication.instance()
    if app is None:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        app = QApplication(sys.argv[:1])
    assert isinstance(app, QApplication)
    app.setApplicationName("Jarvis")
    app.setWindowIcon(app_icon())

    lifecycle = build_llama_lifecycle(config)
    context = ShellContext.create(config, lifecycle=lifecycle)
    context.adapter.recover_on_startup()

    def _cleanup_on_quit() -> None:
        if context.bridge_server is not None:
            context.bridge_server.stop(timeout=2.0)
        if context.sleep_scheduler is not None:
            context.sleep_scheduler.stop(timeout=2.0)
        if context.model_downloader is not None:
            context.model_downloader.cancel_all()
        if context.model_switcher is not None:
            context.model_switcher.shutdown()

    app.aboutToQuit.connect(_cleanup_on_quit)

    def on_started(session: QmlShellSession) -> None:
        app_state = session.app_state

        def after_other_process(event) -> None:
            # A headless run that ends or waits for an answer closes the server it started.
            if isinstance(event, (PermissionRequestedEvent, RunCanceledEvent, RunCompletedEvent, RunErrorEvent)):
                app_state.reclaim_model()

        context.adapter.remote_event.connect(after_other_process)
        app_state.load_active_model()
        if context.bridge_server is not None:
            try:
                context.bridge_server.start()
            except OSError:
                pass  # Port already bound by another Jarvis instance; keep desktop app running.
        if context.sleep_scheduler is not None:
            context.sleep_scheduler.start()

    context.adapter.follow_events()

    return run_qml_app(
        context,
        theme_mode="dark" if args.theme == "system" else args.theme,
        enable_system_tray=not args.no_tray,
        app=app,
        on_started=on_started,
    )


if __name__ == "__main__":
    raise SystemExit(main())
