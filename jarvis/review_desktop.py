"""Desktop previews and approval controls for workspace and Windows interactions."""

import sqlite3
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from queue import Empty, SimpleQueue
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

from .app_interaction import APP, AppInteraction, SettingsTest
from .config import JarvisError
from .desktop_style import fit_window
from .runtime import make_runtime
from .tool_schema import ToolError
from .workspace import Workspace


class ReviewWindow:
    def __init__(self, parent, title, input_label):
        self.window = tk.Toplevel(parent)
        self.window.withdraw()
        self.window.title(title)
        fit_window(self.window, 810, 610)
        self.window.minsize(610, 420)
        self.window.protocol("WM_DELETE_WINDOW", self.hide)
        self.window.bind("<Destroy>", self.destroyed, add=True)
        self.window.bind("<Escape>", lambda _: self.stop())
        self.events = SimpleQueue()
        self.cancel = None
        self.preview = None
        self.status = tk.StringVar(self.window)
        self.value = tk.StringVar(self.window)
        self.frame = ttk.Frame(self.window, padding=16)
        self.frame.pack(fill="both", expand=True)
        self.selection = ttk.Frame(self.frame)
        self.selection.pack(fill="x", pady=(0, 8))
        ttk.Label(self.frame, text=input_label).pack(anchor="w")
        self.entry = ttk.Entry(self.frame, textvariable=self.value)
        self.entry.pack(fill="x", pady=(3, 8))
        self.buttons = ttk.Frame(self.frame)
        self.buttons.pack(fill="x", pady=(0, 8))
        self.inspect_button = ttk.Button(self.buttons, text="Inspect and preview", command=self.inspect)
        self.approve_button = ttk.Button(self.buttons, text="Approve and run", command=self.approve)
        self.stop_button = ttk.Button(self.buttons, text="Stop", command=self.stop)
        for button in (self.inspect_button, self.approve_button, self.stop_button):
            button.pack(side="left", padx=(0, 7))
        ttk.Label(self.frame, textvariable=self.status, wraplength=720).pack(anchor="w", pady=(0, 6))
        self.report = ScrolledText(self.frame, state="disabled", wrap="word", font=("Consolas", 10))
        self.report.pack(fill="both", expand=True)
        self.controls()
        self.poll_id = None

    def controls(self):
        self.inspect_button.configure(state="disabled" if self.cancel or self.preview else "normal")
        self.entry.configure(state="disabled" if self.cancel or self.preview else "normal")
        self.approve_button.configure(state="normal" if self.preview and not self.cancel else "disabled")
        self.stop_button.configure(state="normal" if self.cancel or self.preview else "disabled")
        self.stop_button.configure(text="Decline" if self.preview and not self.cancel else "Stop")

    def show(self):
        self.window.deiconify()
        self.window.lift()
        self.entry.focus_set()

    def hide(self):
        self.stop()
        self.window.withdraw()

    def destroyed(self, event):
        if event.widget is self.window:
            if self.poll_id is not None:
                self.window.after_cancel(self.poll_id)
            if self.cancel:
                self.cancel.set()

    def stop(self):
        if self.cancel:
            self.cancel.set()
            self.status.set("Stopping…")
        elif self.preview:
            self.preview = None
            self.reject()
            self.controls()

    def reject(self):
        self.status.set("Preview declined.")
        self.set_report("No approved actions ran.")

    def set_report(self, content):
        self.report.configure(state="normal")
        self.report.delete("1.0", "end")
        self.report.insert("1.0", content)
        self.report.configure(state="disabled")

    def submit(self, operation, kind, status):
        cancel = self.cancel = threading.Event()
        self.controls()
        self.status.set(status)

        def progress(detail):
            self.events.put(("progress", detail))

        def work():
            try:
                self.events.put((kind, operation(cancel, progress)))
            except (ToolError, JarvisError, OSError, ValueError, sqlite3.Error, subprocess.SubprocessError) as exc:
                self.events.put(("error", str(exc)))

        threading.Thread(target=work, name="jarvis-desktop-review", daemon=True).start()
        self.poll_id = self.window.after(30, self.poll)

    def poll(self):
        self.poll_id = None
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "progress":
                    if not self.cancel.is_set():
                        self.status.set(value)
                    continue
                canceled = self.cancel.is_set()
                self.cancel = None
                if kind == "preview":
                    self.preview = value
                    if canceled:
                        self.stop()
                    else:
                        self.status.set("Review the proposal before approving.")
                        self.set_report(value.display())
                elif kind == "result":
                    self.status.set(value.status.replace("_", " ").capitalize())
                    self.set_report(value.display())
                else:
                    self.status.set(value)
                self.controls()
        except Empty:
            if self.cancel is not None:
                self.poll_id = self.window.after(30, self.poll)

    def approve(self):
        preview, self.preview = self.preview, None
        if preview is not None:
            self.submit(lambda cancel, progress: self.apply(preview, cancel, progress), "result", "Running approved actions…")


class WorkspaceWindow(ReviewWindow):
    def __init__(self, parent, config, state):
        self.config, self.state = config, state
        self.agent = None
        super().__init__(parent, "Jarvis Workspace", "Project goal")
        self.folder = tk.StringVar(self.window, "Choose the folder Jarvis will inspect.")
        self.path = None
        self.choose_button = ttk.Button(self.selection, text="Choose folder…", command=self.choose)
        self.choose_button.pack(side="left", padx=(0, 8))
        ttk.Label(self.selection, textvariable=self.folder, wraplength=560).pack(side="left")
        self.fix_button = ttk.Button(self.buttons, text="Propose fix", command=self.propose_fix, state="disabled")
        self.fix_button.pack(side="left", padx=(0, 7))

    def choose(self):
        folder = filedialog.askdirectory(parent=self.window, initialdir=self.path,
                                         title="Choose a workspace folder", mustexist=True)
        if folder:
            self.path = Path(folder)
            self.folder.set(folder)

    def controls(self):
        super().controls()
        if hasattr(self, "choose_button"):
            self.choose_button.configure(state="disabled" if self.cancel or self.preview else "normal")
        if hasattr(self, "fix_button"):
            can_fix = (
                not self.cancel
                and self.preview is None
                and self.agent is not None
                and self.agent.outcome is not None
                and self.agent.outcome.status == "check_failed"
            )
            self.fix_button.configure(state="normal" if can_fix else "disabled")

    def inspect(self):
        if self.path is None or not self.value.get().strip():
            self.status.set("Choose a workspace folder and enter a goal.")
            return
        path, goal = self.path, self.value.get()
        self.set_report("")

        def prepare(cancel, progress):
            runtime = make_runtime(self.config, self.config.backend)
            self.agent = Workspace(self.config, self.state, runtime, path, goal, cancel)
            return self.agent.propose(progress)

        self.submit(prepare, "preview", "Inspecting the selected workspace…")

    def apply(self, preview, cancel, progress):
        self.agent.cancel = cancel
        return self.agent.apply(progress)

    def propose_fix(self):
        if self.agent is None or self.agent.outcome is None or self.agent.outcome.status != "check_failed":
            return
        self.set_report("")

        def prepare(cancel, progress):
            self.agent.cancel = cancel
            return self.agent.propose_fix(progress)

        self.submit(prepare, "preview", "Inspecting failed check to propose a fix…")

    def reject(self):
        if self.agent is not None:
            result = self.agent.reject()
            self.status.set(result.detail)
            self.set_report(result.display())


class AppWindow(ReviewWindow):
    def __init__(self, parent, config, screenshots):
        self.config, self.screenshots = config, screenshots
        self.interaction = None
        super().__init__(parent, "Jarvis Windows Apps", "New Display name")
        ttk.Label(self.selection, text="Supported app").pack(side="left", padx=(0, 8))
        self.app = ttk.Combobox(self.selection, values=[APP], state="readonly")
        self.app.current(0)
        self.app.pack(side="left")
        self.screenshot = ttk.Button(self.buttons, text="Review selected window", command=self.review_screen,
                                     state="disabled")
        self.screenshot.pack(side="left", padx=(0, 7))

    def controls(self):
        super().controls()
        if hasattr(self, "screenshot"):
            self.screenshot.configure(state="normal" if self.preview and not self.cancel else "disabled")

    def inspect(self):
        text = self.value.get()
        self.set_report("")

        def prepare(cancel, progress):
            if self.interaction is None:
                self.interaction = AppInteraction(SettingsTest(self.config.state_dir))
            return self.interaction.inspect(text, cancel)

        self.submit(prepare, "preview", f"Inspecting {APP} with Windows UI Automation…")

    def apply(self, preview, cancel, progress):
        return self.interaction.apply(preview, cancel, progress)

    def reject(self):
        self.interaction.preview = None
        super().reject()

    def review_screen(self):
        if self.preview:
            try:
                self.screenshots.show_target(self.interaction.app.capture_target(self.preview.window))
            except ToolError as exc:
                self.status.set(str(exc))

    def destroyed(self, event):
        super().destroyed(event)
        if event.widget is self.window and self.interaction is not None:
            threading.Thread(target=self.interaction.app.dispose, name="jarvis-app-cleanup", daemon=True).start()
