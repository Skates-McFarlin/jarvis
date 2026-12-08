"""Small Windows tray client for push-to-talk, knowledge, and spec handoffs."""

import argparse
import sqlite3
import sys
import tkinter as tk
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from pydantic import ValidationError

from .config import Config, JarvisError
from .desktop import open_knowledge_window
from .handoff import export_spec
from .runtime import make_runtime
from .state import State
from .turns import Turns
from .voice import TERMINAL
from .voice_devices import local_voice
from .windows_tray import TrayIcon


class VoiceWindow:
    def __init__(self, root, config, *, voice=None, create_icon=TrayIcon):
        self.root, self.config = root, config
        self.state = State(config.state_dir / "jarvis.sqlite3", config.project)
        self.voice = voice if voice is not None else local_voice(
            config, Turns(config, self.state, make_runtime(config, config.backend)))
        self.events = SimpleQueue()
        self.icon = create_icon(self.events)
        self.held = None
        self.hold_source = None
        self.knowledge = None
        self.exporting = False
        self.tasks = []
        self.offline = tk.BooleanVar(root, True)
        self.wake = tk.BooleanVar(root, False)
        self.phase = tk.StringVar(root)
        self.details = tk.StringVar(root)
        self.shortcut = tk.StringVar(root)
        self.previous = None
        self.after_id = None
        self._build()
        self.show()
        self.poll()

    def _build(self):
        root = self.root
        root.title("Jarvis Voice")
        root.geometry("570x450")
        root.minsize(460, 370)
        root.protocol("WM_DELETE_WINDOW", root.withdraw)
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(5, weight=1)

        ttk.Label(frame, text=f"Project · {self.config.project}").grid(row=0, column=0, sticky="w")
        self.objective = ttk.Combobox(frame, state="readonly")
        self.objective.grid(row=1, column=0, sticky="ew", pady=(4, 12))
        self.objective.bind("<<ComboboxSelected>>", self._objective_changed)
        ttk.Label(frame, textvariable=self.phase, font=("Segoe UI", 12, "bold")).grid(row=2, column=0, sticky="w")

        tools = ttk.Frame(frame)
        tools.grid(row=3, column=0, sticky="w", pady=(8, 4))
        talk = ttk.Button(tools, text="Hold to talk")
        talk.pack(side="left")
        talk.bind("<ButtonPress-1>", self._press)
        talk.bind("<ButtonRelease-1>", self._release)
        talk.bind("<KeyPress-space>", self._press)
        talk.bind("<KeyRelease-space>", self._release)
        talk.bind("<FocusOut>", self._release)
        ttk.Button(tools, text="Cancel", command=self.cancel).pack(side="left", padx=(8, 12))
        ttk.Checkbutton(tools, text="Offline", variable=self.offline).pack(side="left")
        ttk.Checkbutton(tools, text="Hey Jarvis", variable=self.wake, command=self.toggle_wake).pack(side="left", padx=8)
        ttk.Label(frame, textvariable=self.shortcut).grid(row=4, column=0, sticky="w", pady=(0, 12))

        self.transcript = ScrolledText(frame, height=8, wrap="word", state="disabled", font=("Segoe UI", 10))
        self.transcript.grid(row=5, column=0, sticky="nsew")
        self.transcript.tag_configure("speaker", font=("Segoe UI", 10, "bold"))
        ttk.Label(frame, textvariable=self.details, wraplength=430).grid(row=6, column=0, sticky="w", pady=(6, 0))
        actions = ttk.Frame(frame)
        actions.grid(row=7, column=0, sticky="w", pady=(8, 0))
        ttk.Button(actions, text="Knowledge", command=self.open_knowledge).pack(side="left")
        ttk.Button(actions, text="Export Antigravity spec", command=self.export).pack(side="left", padx=8)
        root.bind("<Escape>", lambda _event: self.cancel())

    def refresh_tasks(self):
        chosen = self.task_id()
        self.tasks = [(row["id"], f'{row["goal"]} · {row["role"]}') for row in self.state.list_tasks()
                      if row["status"] in {"active", "waiting"}]
        self.objective.configure(values=[label for _, label in self.tasks] or ["Voice conversation"])
        index = next((i for i, (number, _) in enumerate(self.tasks) if number == chosen), len(self.tasks) - 1)
        self.objective.current(max(index, 0))

    def task_id(self, create=False):
        current = self.objective.current()
        if 0 <= current < len(self.tasks):
            return self.tasks[current][0]
        if create:
            task = self.state.create("admin", "Voice conversation")
            self.refresh_tasks()
            return task
        return None

    def _objective_changed(self, _event):
        if self.wake.get():
            self.voice.set_wake()
            self.wake.set(False)

    def show(self):
        self.refresh_tasks()
        self.root.deiconify()
        self.root.lift()

    def _press(self, _event=None, *, source="window"):
        if self.held is None:
            try:
                self.held = self.voice.start(self.task_id(create=True), offline=self.offline.get())
                self.hold_source = source
            except (JarvisError, sqlite3.Error) as exc:
                self.details.set(str(exc))
        return "break"

    def _release(self, _event=None, *, source="window"):
        if self.hold_source == source:
            self.voice.release(self.held)
            self.held = self.hold_source = None
        return "break"

    def cancel(self):
        self.held = self.hold_source = None
        self.voice.stop()

    def toggle_wake(self):
        try:
            self.voice.set_wake(self.task_id(create=True) if self.wake.get() else None)
        except (JarvisError, sqlite3.Error) as exc:
            self.details.set(str(exc))
            self.wake.set(False)

    def open_knowledge(self):
        try:
            if self.knowledge is None or not self.knowledge.winfo_exists():
                self.knowledge = open_knowledge_window(self.root, self.config)
            self.knowledge.deiconify()
            self.knowledge.lift()
        except (JarvisError, OSError, sqlite3.Error, tk.TclError) as exc:
            messagebox.showerror("Jarvis Knowledge", str(exc), parent=self.root)

    def export(self):
        if self.exporting:
            return
        self.root.deiconify()
        source = filedialog.askopenfilename(parent=self.root, title="Choose an approved specification",
                                            filetypes=[("Specification JSON", "*.json")])
        if not source:
            return
        self.exporting = True

        def write():
            try:
                outcome = ("exported", export_spec(self.config, source))
            except (JarvisError, OSError, ValueError, ValidationError) as exc:
                outcome = ("export_error", str(exc))
            self.events.put(outcome)

        Thread(target=write, daemon=True, name="jarvis-spec-export").start()

    def _report(self, action, value):
        match action:
            case "shortcut":
                self.shortcut.set(f"Global shortcut · hold {value}" if value else "Use Hold to talk in this window.")
            case "tray_error":
                self.root.protocol("WM_DELETE_WINDOW", self.close)
                self.details.set(value)
            case "exported":
                self.exporting = False
                messagebox.showinfo("Antigravity spec", f"Prepared for manual review.\n\n{value}", parent=self.root)
            case "export_error":
                self.exporting = False
                messagebox.showerror("Antigravity spec", value, parent=self.root)

    def poll(self):
        actions = {"show": self.show, "press": lambda: self._press(source="global"),
                   "release": lambda: self._release(source="global"), "cancel": self.cancel,
                   "knowledge": self.open_knowledge, "export": self.export, "quit": self.close}
        while True:
            try:
                action, value = self.events.get_nowait()
            except Empty:
                break
            if action in actions:
                actions[action]()
                if action == "quit":
                    return
            else:
                self._report(action, value)
        turn_id, phase, detail, prompt, response = current = self.voice.snapshot()
        enabled, wake_status, mic_on = self.voice.wake_info()
        self.wake.set(enabled)
        headline = (wake_status if mic_on and wake_status == "Listening for Hey Jarvis" else
                    f"{phase} · microphone {'on' if mic_on else 'off'}")
        self.phase.set(headline)
        self.icon.status = (headline, mic_on)
        if self.previous != current:
            self.details.set(detail)
            self._render(turn_id, prompt, response)
        if wake_status not in {"Wake word on", "Wake word off", "Listening for Hey Jarvis"} and phase in TERMINAL:
            self.details.set(wake_status)
        self.previous = current
        self.after_id = self.root.after(30, self.poll)

    def _render(self, turn_id, prompt, response):
        previous_id, _, _, previous_prompt, previous_text = self.previous or (None, "", "", "", "")
        self.transcript.configure(state="normal")
        if turn_id != previous_id or prompt != previous_prompt or not response.startswith(previous_text):
            self.transcript.delete("1.0", "end")
            if prompt:
                self.transcript.insert("end", "You\n", "speaker")
                self.transcript.insert("end", prompt + "\n\n")
            previous_text = ""
        if response:
            if not previous_text:
                self.transcript.insert("end", "Jarvis\n", "speaker")
            self.transcript.insert("end", response[len(previous_text):])
        self.transcript.configure(state="disabled")

    def close(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        self.voice.close()
        self.icon.close()
        self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Project configuration to open")
    args = parser.parse_args(argv)
    if sys.platform != "win32":
        parser.error("The Jarvis tray requires Windows.")
    folder = Path(__file__).resolve().parent.parent
    local = folder / "jarvis.local.toml"
    root = tk.Tk()
    root.withdraw()
    try:
        config = Config.load(args.config or (local if local.is_file() else folder / "jarvis.toml"))
        VoiceWindow(root, config)
        root.mainloop()
    except (JarvisError, OSError, ValueError, KeyError, sqlite3.Error, tk.TclError) as exc:
        messagebox.showerror("Jarvis Voice", str(exc), parent=root)
        root.destroy()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
