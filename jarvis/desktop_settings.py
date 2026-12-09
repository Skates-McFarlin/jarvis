"""Persistent desktop preferences and setup controls."""

import json
import os
import tkinter as tk
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Thread
from tkinter import ttk

from .config import JarvisError
from .desktop_style import fit_window
from .errors import PersistenceError
from .persistence import CURRENT_SETTINGS_SCHEMA_VERSION, atomic_write_json, migrate_json_file
from .web_search import brave_token, resolve_provider


def _migrate_settings_v1_to_v2(data: dict) -> dict:
    migrated = dict(data)
    if not isinstance(migrated.get("drafts"), dict):
        migrated["drafts"] = {}
    if not isinstance(migrated.get("failed_drafts"), dict):
        migrated["failed_drafts"] = {}
    migrated["schema_version"] = 2
    return migrated


class DesktopSettings:
    def __init__(self, folder):
        self.path = Path(folder) / "desktop-settings.json"
        self.values = {"schema_version": CURRENT_SETTINGS_SCHEMA_VERSION}
        self.load_error = None
        self.migration_backup = None
        try:
            data, backup = migrate_json_file(
                self.path,
                target_version=CURRENT_SETTINGS_SCHEMA_VERSION,
                migrations={2: _migrate_settings_v1_to_v2},
            )
            if isinstance(data, dict):
                self.values = data
                self.migration_backup = backup
        except PersistenceError as exc:
            self.load_error = exc.to_structured()
            self.values = {"schema_version": CURRENT_SETTINGS_SCHEMA_VERSION}
        except (OSError, ValueError):
            self.values = {"schema_version": CURRENT_SETTINGS_SCHEMA_VERSION}

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.update({key: value})

    def update(self, values):
        if all(self.values.get(key) == value for key, value in values.items()):
            return
        candidate = {**self.values, **values, "schema_version": CURRENT_SETTINGS_SCHEMA_VERSION}
        atomic_write_json(self.path, candidate)
        self.values = candidate

    def draft(self, project, *, failed=False):
        drafts = self.get("failed_drafts" if failed else "drafts", {})
        value = drafts.get(project, "") if isinstance(drafts, dict) else ""
        return value if isinstance(value, str) else ""

    def store_draft(self, project, text, *, failed=False):
        field = "failed_drafts" if failed else "drafts"
        drafts = self.get(field, {})
        updated = drafts.copy() if isinstance(drafts, dict) else {}
        if text:
            updated[project] = text
        else:
            updated.pop(project, None)
        self.set(field, updated)


def search_status(config):
    provider = resolve_provider(config.search.get("provider", "auto"))
    if provider == "fixture":
        return "Fixture search"
    if provider == "exa":
        return "Web search ready"
    if provider != "brave":
        return "Web search unavailable"
    if brave_token():
        return "Web search configured"
    return "Web search needs setup"


def check_model(runtime, backend):
    try:
        runtime.health()
        details = runtime.diagnostics()
        if backend == "ollama" and not details.get("digest"):
            return "Ollama model not loaded"
        return "Local model ready"
    except (JarvisError, OSError, ValueError, AttributeError):
        return "Model unavailable"


class SettingsWindow:
    def __init__(self, app):
        self.app = app
        self.window = window = tk.Toplevel(app.root)
        window.withdraw()
        window.title("Jarvis Settings")
        window.protocol("WM_DELETE_WINDOW", window.withdraw)
        fit_window(window, 680, 530)
        pane = ttk.Frame(window, padding=18)
        pane.pack(fill="both", expand=True)
        ttk.Label(pane, text="Settings", style="Title.TLabel").pack(anchor="w", pady=(0, 8))
        self.connection = tk.StringVar(window, app.model)
        self.message = tk.StringVar(window)
        self.wake = tk.BooleanVar(window)
        tabs = ttk.Notebook(pane, takefocus=True)
        tabs.pack(fill="both", expand=True)
        tabs.enable_traversal()
        setup = self._page(tabs, "Setup")
        voice = self._page(tabs, "Voice")
        project = self._page(tabs, "Project")
        ttk.Label(setup, text="Local model", style="Heading.TLabel").pack(anchor="w")
        ttk.Label(setup, textvariable=self.connection).pack(anchor="w", pady=(3, 0))
        endpoint = app.config.endpoints[app.config.backend]
        ttk.Label(setup, text=f"{endpoint.model} · {endpoint.url}", style="Meta.TLabel").pack(anchor="w")
        model = ttk.Frame(setup)
        model.pack(anchor="w", pady=(6, 10))
        ttk.Button(model, text="Check model", command=app.check_connection).pack(side="left")
        ttk.Button(model, text="Open setup guide", command=self._guide).pack(side="left", padx=5)
        self.sample = ttk.Button(setup, text="Try a first message", style="Primary.TButton", command=self._sample)
        self.sample.pack(anchor="w", pady=(0, 10))
        ttk.Label(setup, text="Web search", style="Heading.TLabel").pack(anchor="w")
        ttk.Label(setup, text=search_status(app.config)).pack(anchor="w", pady=(3, 0))
        ttk.Label(setup, text=("Works without a key through Exa. To use Brave instead, set BRAVE_SEARCH_API_KEY and relaunch Jarvis. "
                               "Use Offline in the composer whenever you want to skip lookup."),
                  wraplength=490, style="Meta.TLabel").pack(anchor="w", fill="x")
        ttk.Label(voice, text="Audio devices", style="Heading.TLabel").pack(anchor="w")
        self.fields = {}
        self.devices = {}
        for field, label in (("input_device", "Microphone"), ("output_device", "Speakers")):
            ttk.Label(voice, text=label).pack(anchor="w", pady=(6, 2))
            selector = ttk.Combobox(voice, state="readonly", values=["System default"])
            selector.current(0)
            selector.pack(fill="x")
            self.fields[field] = selector
        ttk.Button(voice, text="Apply devices", command=self._audio).pack(anchor="w", pady=6)
        ttk.Checkbutton(voice, text="Listen for Hey Jarvis", variable=self.wake,
                        command=self._wake).pack(anchor="w")
        self.shortcut = ttk.Label(voice, text="", wraplength=480, style="Meta.TLabel")
        self.shortcut.pack(anchor="w", pady=(5, 0))
        self.project_title = ttk.Label(project, style="Heading.TLabel")
        self.project_title.pack(anchor="w")
        ttk.Button(project, text="Knowledge folder and sync", command=self._knowledge).pack(anchor="w", pady=6)
        ttk.Button(project, text="Export Antigravity spec", command=self._export).pack(anchor="w")
        ttk.Label(project, text="Role for new conversations").pack(anchor="w", pady=(10, 2))
        from .desktop_app import ROLES
        ttk.Combobox(project, textvariable=app.role, values=list(ROLES), state="readonly").pack(fill="x")
        ttk.Label(pane, textvariable=self.message, wraplength=520, style="Meta.TLabel").pack(anchor="w", pady=(4, 0))
        ttk.Button(pane, text="Done", command=window.withdraw).pack(anchor="e")
        window.bind("<Escape>", lambda _e: window.withdraw())
        self.audio_events = []
        self.loaded = False

    @staticmethod
    def _page(notebook, title):
        page = ttk.Frame(notebook, padding=13)
        notebook.add(page, text=title, underline=0)
        return page

    def show(self):
        self.project_title.configure(text=self.app.config.project)
        self.shortcut.configure(text=f"Hold {self.app.voice_shortcut} for push-to-talk. "
                                f"{self.app.screen.shortcut_name} previews a screen capture. "
                                "Ctrl+Enter sends a message. Escape stops a turn.")
        self.wake.set(bool(self.app.voice and self.app.voice.wake_info()[0]))
        self.window.deiconify()
        self.window.lift()
        self.sample.focus_set()
        if not self.loaded:
            self.loaded = True
            queue = self.audio_events

            def devices():
                try:
                    import sounddevice as sd
                    queue.append(list(sd.query_devices()))
                except Exception as exc:
                    queue.append(f"Audio device lookup failed ({type(exc).__name__}). Check Windows audio settings.")

            Thread(target=devices, name="jarvis-audio-devices", daemon=True).start()
            self.window.after(75, self._load_devices)

    def _load_devices(self):
        if not self.audio_events:
            self.window.after(75, self._load_devices)
            return
        rows = self.audio_events.pop()
        if isinstance(rows, str):
            self.message.set(rows)
            return
        for field, selector in self.fields.items():
            default = self.app.config.voice.get(field)
            current = self.app.settings.get(field, default)
            channel = "max_input_channels" if field == "input_device" else "max_output_channels"
            choices = {"System default": None}
            choices.update({f"{i} · {item['name']}": i for i, item in enumerate(rows) if item[channel]})
            self.devices[field] = choices
            selector.configure(values=list(choices))
            label = next((label for label, value in choices.items() if value == current), "System default")
            selector.set(label)

    def _audio(self):
        if not self.devices:
            self.message.set("Audio devices are unavailable. Connect a device and reopen Jarvis to retry.")
            return
        try:
            self.app.update_audio({field: self.devices[field].get(control.get()) for field, control in self.fields.items()})
            self.message.set("Audio devices saved. Use Talk to check your microphone.")
        except (JarvisError, OSError) as exc:
            self.message.set(str(exc))

    def _wake(self):
        try:
            self.app.toggle_wake(self.wake.get())
        except (JarvisError, OSError, ValueError) as exc:
            self.wake.set(False)
            self.message.set(str(exc))

    def _sample(self):
        self.window.withdraw()
        self.app.show()
        if not self.app._draft():
            self.app._set_draft("Help me make a short plan for a project I want to start.")
            self.app.save_draft()
        self.app._controls()

    def _guide(self):
        path = self.app.base.config_dir / "docs" / "Windows-Desktop-Setup.md"
        if not path.is_file():
            path = Path(__file__).resolve().parent.parent / "docs" / "Windows-Desktop-Setup.md"
        try:
            os.startfile(path)
        except OSError:
            self.message.set(f"Open {path.name} from the Jarvis folder.")

    def _knowledge(self):
        self.window.withdraw()
        self.app.open_knowledge()

    def _export(self):
        self.window.withdraw()
        self.app.export()
