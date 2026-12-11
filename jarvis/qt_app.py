"""Runnable PySide6 desktop application entry point for the Jarvis shell."""

from __future__ import annotations

import argparse
import http.client
from pathlib import Path
import sys
import threading
from urllib.parse import urlsplit

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from .config import Config
from .model_registry import default_model_dir, discover_llama_server
from .model_switcher import SubprocessLlamaLifecycle
from .ui.shell import JarvisShellWindow, ShellContext
from .ui.system_tray import app_icon
from .ui.theme import ThemeManager
from .ui.tokens import ThemeMode
from .ui.voice_assistant import VoiceAssistantWindow


def _probe_llama_health(host: str, port: int) -> bool:
    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=1.5)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        resp.read()
        return resp.status == 200
    except OSError:
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def _build_llama_lifecycle(config: Config) -> SubprocessLlamaLifecycle | None:
    if config.backend != "llama":
        return None
    server_path = discover_llama_server()
    if server_path is None:
        return None
    endpoint = config.endpoints.get("llama")
    parsed = urlsplit(endpoint.url if endpoint is not None else "http://127.0.0.1:8080")
    host = parsed.hostname or "127.0.0.1"
    port = int(parsed.port or 8080)
    return SubprocessLlamaLifecycle(
        server_path,
        host=host,
        port=port,
        model_dir=default_model_dir(),
        health_check=lambda: _probe_llama_health(host, port),
    )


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
    cli = argparse.ArgumentParser(prog="jarvis-qt", description="Jarvis PySide6 desktop shell.")
    cli.add_argument("--config", type=Path, help="Configuration file (default: jarvis.local.toml or jarvis.toml)")
    cli.add_argument("--backend", choices=("llama", "ollama"), help="Override the configured runtime backend")
    cli.add_argument(
        "--theme",
        choices=("system", "light", "dark", "high_contrast"),
        default="system",
        help="Initial theme mode",
    )
    cli.add_argument(
        "--hotkey",
        type=str,
        default=None,
        help="Global Windows hotkey to summon Compact Assistant mode (e.g. Ctrl+Alt+Space)",
    )
    cli.add_argument(
        "--voice",
        action="store_true",
        help="Launch the dedicated compact Voice-First Assistant window independently",
    )
    cli.add_argument(
        "--no-tray",
        action="store_true",
        help="Disable the Windows system tray icon and exit when the last window closes",
    )
    cli.add_argument(
        "--ui",
        choices=("widgets", "qml"),
        default="qml",
        help="Select desktop UI shell backend (default: qml)",
    )
    return cli


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    local_cfg = Path("jarvis.local.toml")
    cfg_path = args.config or (local_cfg if local_cfg.is_file() else Path("jarvis.toml"))
    config = Config.load(cfg_path)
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

    lifecycle = _build_llama_lifecycle(config)
    context = ShellContext.create(config, lifecycle=lifecycle)
    context.adapter.recover_on_startup()

    def _cleanup_on_quit() -> None:
        if context.model_downloader is not None:
            context.model_downloader.cancel_all()
        if lifecycle is not None:
            lifecycle.unload_current(None)

    app.aboutToQuit.connect(_cleanup_on_quit)

    if lifecycle is not None and context.model_registry is not None and context.model_switcher is not None:
        def _autoload_active_model() -> None:
            if _probe_llama_health(lifecycle.host, lifecycle.port):
                context.model_switcher.refresh_server_context()
                return
            active_id = context.model_registry.active_model_id
            if context.model_registry.is_model_downloaded(active_id):
                try:
                    context.model_switcher.request_switch(
                        active_id,
                        force_reload=True,
                        reason="startup_autoload",
                    )
                except Exception:
                    pass

        threading.Thread(target=_autoload_active_model, name="jarvis-llama-autoload", daemon=True).start()

    if args.ui == "qml":
        from .qml_app import run_qml_app
        qml_theme = "dark" if args.theme == "system" else args.theme
        return run_qml_app(
            context,
            theme_mode=qml_theme,
            enable_system_tray=not args.no_tray,
            app=app,
        )

    theme_manager = ThemeManager(app, initial_mode=ThemeMode(args.theme))

    if args.voice:
        context.ensure_voice()
        voice_window = VoiceAssistantWindow(
            context,
            theme_manager,
            owns_adapter=True,
        )
        main_holder: list[JarvisShellWindow] = []

        def _handoff_to_main(task_id: int | None) -> None:
            if not main_holder:
                # Transfer adapter ownership cleanly to the main shell — zero duplicate runtime.
                voice_window._owns_adapter = False
                shell = JarvisShellWindow(
                    context,
                    theme_manager,
                    owns_adapter=True,
                    enable_global_hotkey=True,
                    global_hotkey=args.hotkey,
                    enable_system_tray=not args.no_tray,
                )
                shell._voice_window = voice_window
                main_holder.append(shell)
            shell = main_holder[0]
            shell.reopen_window(compact=False)
            shell.refresh_history()
            if isinstance(task_id, int):
                shell.open_conversation(task_id)

        voice_window.handoff_to_main_requested.connect(_handoff_to_main)
        voice_window.show()
        return int(app.exec())

    window = JarvisShellWindow(
        context,
        theme_manager,
        enable_global_hotkey=True,
        global_hotkey=args.hotkey,
        enable_system_tray=not args.no_tray,
    )
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
