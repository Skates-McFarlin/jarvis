"""Entry point for the Jarvis desktop window."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from .app_context import ShellContext
from .config import Config
from .credentials import isolate_environment
from .model_server import autoload_active_model, build_llama_lifecycle, reclaim_model
from .qml_app import run_qml_app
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
        if context.model_downloader is not None:
            context.model_downloader.cancel_all()
        if lifecycle is not None:
            lifecycle.unload_current(None)

    app.aboutToQuit.connect(_cleanup_on_quit)

    if lifecycle is not None and context.model_registry is not None and context.model_switcher is not None:
        def load_in_background(load) -> None:
            threading.Thread(
                target=load,
                args=(lifecycle, context.model_registry, context.model_switcher),
                name="jarvis-llama-autoload",
                daemon=True,
            ).start()

        def after_other_process(event) -> None:
            # A headless run that ends or waits for an answer closes the server it started.
            if isinstance(event, (PermissionRequestedEvent, RunCanceledEvent, RunCompletedEvent, RunErrorEvent)):
                load_in_background(reclaim_model)

        load_in_background(autoload_active_model)
        context.adapter.remote_event.connect(after_other_process)
    context.adapter.follow_events()

    return run_qml_app(
        context,
        theme_mode="dark" if args.theme == "system" else args.theme,
        enable_system_tray=not args.no_tray,
        app=app,
    )


if __name__ == "__main__":
    raise SystemExit(main())
